"""Step 4 - Use case 2: clear-to-build and revenue-at-risk simulation.

For each tool build in the next HORIZON_WEEKS: what is the probability that every part is on
hand by the kitting date, which parts block it, and how much revenue could slip past quarter-end?

Monte Carlo:
  1. Open PO line: arrival = confirmed date + model P50 + the model's own held-out error.
     Not-yet-ordered line: supplier's historical slip distribution.
  2. Errors are correlated: each run draws one shared shock per supplier and 4-week due period,
     plus line-level noise (hierarchical bootstrap of real past errors).
  3. Supply is allocated to builds first-come-first-served by kit date.
  4. A build is ready when its last part is. Repeat N_SIMS times.

Every function takes the as-of date explicitly, so the local demo, the rolling backtest and the
Databricks notebook all run exactly this code.
"""
import numpy as np
import pandas as pd
from scipy.stats import norm
from sklearn.metrics import brier_score_loss, roc_auc_score

from config import (BUILD_TO_SHIP_DAYS, DATA_DIR, HORIZON_WEEKS, LABEL_MATURITY_DAYS,
                    N_SIMS, PLANNING_BUFFER_DAYS,
                    SEED, TODAY)

NEVER = 999
HORIZON_BUCKETS = [0, 15, 36, 64]   # days until confirmed due: overdue | 0-14 | 15-35 | 36-63 | 64+
SHOCK_DAYS = 28                     # lines from one supplier due in the same 4 weeks share a shock
BLEND = 10                          # weight of all-supplier shocks vs. a supplier's own history
MIN_POOL = 50                       # smallest error pool used for a horizon bucket
TOP_K = 10                          # fixed length of the "builds to look at" list in the backtest


def days(s, today):
    return (pd.to_datetime(s) - today).dt.days.to_numpy()


def quarter_slack(build_date):
    """Days a build can slip before its shipment crosses quarter-end."""
    ship = pd.to_datetime(build_date) + pd.Timedelta(days=BUILD_TO_SHIP_DAYS)
    return (ship.dt.to_period("Q").dt.end_time.dt.normalize() - ship).dt.days.to_numpy()


def build_supply_demand(builds, bom, parts, erp, scored, today, horizon_weeks=HORIZON_WEEKS):
    horizon = builds[(builds.kit_date > today) &
                     (builds.kit_date <= today + pd.Timedelta(weeks=horizon_weeks))].copy()
    demand = horizon[["build_id", "product", "kit_date"]].merge(bom, on="product")
    demand = demand.rename(columns={"qty_per_tool": "qty"})

    future_builds = set(builds.build_id[builds.kit_date > today])
    received_early = erp[erp.received_date.notna() & erp.build_id.isin(future_builds)]
    on_hand = parts.set_index("part_id").safety_stock_units.add(
        received_early.groupby("part_id").qty.sum(), fill_value=0)

    open_lines = scored[scored.build_id.isin(future_builds)].copy()
    open_lines["kind"] = "open PO"
    ordered = set(zip(erp.build_id, erp.part_id))
    planned = demand[[k not in ordered for k in zip(demand.build_id, demand.part_id)]]
    planned = planned.merge(parts[["part_id", "supplier_id", "quoted_lead_days"]], on="part_id")
    # A part that has not been ordered yet cannot arrive sooner than its lead time
    need = planned.kit_date - pd.Timedelta(days=PLANNING_BUFFER_DAYS)
    earliest = today + pd.to_timedelta(planned.quoted_lead_days, unit="D")
    planned = planned.assign(kind="not yet ordered", need_date=need,
                             confirmed_date_asof=need.where(need >= earliest, earliest),
                             po_line_id="PLAN-" + planned.build_id + "-" + planned.part_id)
    cols = ["po_line_id", "build_id", "part_id", "supplier_id", "qty", "need_date",
            "confirmed_date_asof", "kind", "slip_p10", "slip_p50", "slip_p90"]
    supply = pd.concat([open_lines, planned], ignore_index=True)[cols]
    return horizon.reset_index(drop=True), demand, supply, on_hand


def sample_arrivals(supply, erp, resid, today, rng, n_sims=N_SIMS):
    """(n_sims x n_lines) matrix of arrival days relative to `today`.

    slip = model P50 + shock + line deviation, both taken from held-out model errors:
    * shock: shared by all lines a supplier has due in the same 4 weeks, because a disruption
      hits everything due while it lasts. Drawn from that supplier's past shocks, blended with
      all suppliers' shocks: a supplier with a quiet year can still be disrupted.
    * deviation: error minus its shock, from lines at the same distance from their due date.
    """
    def period(dates):
        return ((pd.to_datetime(dates) - pd.Timestamp("2000-01-03")).dt.days // SHOCK_DAYS).to_numpy()

    cal = resid.assign(period=period(resid.confirmed_date_asof))
    block = cal.groupby(["supplier_id", "period"]).residual
    cal["shock"] = block.transform("mean")
    cal["deviation"] = cal.residual - cal.shock
    blocks = cal[block.transform("size") >= 3].drop_duplicates(["supplier_id", "period"])
    pooled_shocks = np.sort(blocks.shock.to_numpy())
    shock_pools = {s: np.sort(g.to_numpy()) for s, g in blocks.groupby("supplier_id").shock}

    groups = pd.MultiIndex.from_arrays([supply.supplier_id, period(supply.confirmed_date_asof)])
    group_code, group_keys = pd.factorize(groups)
    sup_code, sup_names = pd.factorize(supply.supplier_id)
    shock = np.empty((n_sims, len(group_keys)))
    u_shock = np.empty_like(shock)             # where the shock sits in its pool (0..1)
    for i, (s, _) in enumerate(group_keys):
        own = shock_pools.get(s, pooled_shocks)
        u = rng.random(n_sims)
        use_own = rng.random(n_sims) < len(own) / (len(own) + BLEND)
        shock[:, i] = np.where(use_own, own[(u * len(own)).astype(int)],
                               pooled_shocks[(u * len(pooled_shocks)).astype(int)])
        u_shock[:, i] = np.clip(u, 1e-4, 1 - 1e-4)

    slip = np.empty((n_sims, len(supply)))
    base = days(supply.confirmed_date_asof, today)
    is_open = (supply.kind == "open PO").to_numpy()
    p50 = supply.slip_p50.to_numpy(dtype=float)
    cal_bucket = np.digitize(cal.days_to_confirmed_due, HORIZON_BUCKETS)
    line_bucket = np.digitize(base, HORIZON_BUCKETS)
    for b in np.unique(line_bucket[is_open]):
        pool = cal.deviation.to_numpy()[cal_bucket == b]
        pool = pool if len(pool) >= MIN_POOL else cal.deviation.to_numpy()
        cols = np.where(is_open & (line_bucket == b))[0]
        dev = pool[rng.integers(0, len(pool), (n_sims, len(cols)))]
        slip[:, cols] = p50[cols] + shock[:, group_code[cols]] + dev

    # Not yet ordered: slip of the supplier's lines due in the last 6 complete months (chosen by
    # due date so missing parts count too), drawn at a quantile that leans on the same shock
    end = today - pd.Timedelta(days=LABEL_MATURITY_DAYS)
    recent = erp[(erp.original_promise <= end) & (erp.original_promise > end - pd.Timedelta(days=182))]
    hist = (recent.received_date.where(recent.received_date <= today, today) - recent.original_promise).dt.days
    by_sup = {s: g.to_numpy() for s, g in hist.groupby(recent.supplier_id)}
    pooled = hist.to_numpy()
    for i in np.unique(sup_code[~is_open]):
        cols = np.where(~is_open & (sup_code == i))[0]
        arr = by_sup.get(sup_names[i], pooled)
        z = np.sqrt(0.5) * (norm.ppf(u_shock[:, group_code[cols]]) + rng.standard_normal((n_sims, len(cols))))
        slip[:, cols] = np.quantile(arr if len(arr) >= 20 else pooled, norm.cdf(z))

    return np.maximum(base[None, :] + np.round(slip), 1)    # still open, so tomorrow at best


def allocate(demand, supply, on_hand, arrivals):
    """FIFO allocation per part. Returns sorted demand and (n_sims x n_demand) part-ready days."""
    n_sims = arrivals.shape[0]
    demand = demand.sort_values(["part_id", "kit_date", "build_id"]).reset_index(drop=True)
    ready = np.zeros((n_sims, len(demand)))
    lines_of = supply.groupby("part_id").indices
    qty = supply.qty.to_numpy(dtype=float)
    row = np.arange(n_sims)[:, None]
    for part, rows in demand.groupby("part_id").indices.items():
        need = demand.qty.to_numpy(dtype=float)[rows].cumsum() - on_hand.get(part, 0)
        short = need > 1e-6                    # the rest is covered by stock (ready today = 0)
        if not short.any():
            continue
        idx = lines_of.get(part)
        if idx is None:
            ready[:, rows[short]] = NEVER
            continue
        a = arrivals[:, idx]
        order = np.argsort(a, axis=1)
        a, cum = a[row, order], np.cumsum(qty[idx][order], axis=1)
        # First arrival whose cumulative quantity covers the need: one searchsorted over all runs
        m, step = len(idx), max(cum[:, -1].max(), need.max()) + 1
        pos = np.searchsorted((cum + row * step).ravel(), (need[short] - 1e-6 + row * step).ravel())
        pos = pos.reshape(n_sims, -1) - row * m
        ready[:, rows[short]] = np.where(pos < m, a[row, np.minimum(pos, m - 1)], NEVER)
    return demand, ready


def summarise_builds(horizon, demand, ready, parts, today):
    """Per-build risk, and per (build, part) how often it blocks and what expediting it is worth.
    demand.kit_date is the day each part is needed: usually, but not always, the build's kit date."""
    h = horizon.reset_index(drop=True).copy()
    # A build already past its kit date is clear if all parts are here today, but has less slack
    slack = quarter_slack(h.build_date) + np.minimum(days(h.kit_date, today), 0)
    needed = np.maximum(days(demand.kit_date, today), 0)
    pinfo = parts.drop_duplicates("part_id").set_index("part_id")
    part_ids, rows_of = demand.part_id.to_numpy(), demand.groupby("build_id").indices
    sims = np.arange(ready.shape[0])
    delay = np.zeros((len(sims), len(h)))
    tops, blockers = [], []
    for i, b in enumerate(h.build_id):
        cols = rows_of[b]
        late = np.maximum(ready[:, cols] - needed[cols], 0)
        top = late.argmax(axis=1)
        delay[:, i] = late[sims, top]
        late[sims, top] = 0
        second = late.max(axis=1)              # delay left if only the top blocker were fixed
        blocked, missed = delay[:, i] > 0, delay[:, i] > slack[i]
        n = len(cols)
        block = np.bincount(top[blocked], minlength=n) / len(sims)
        saved = np.bincount(top[missed & blocked & (second <= slack[i])], minlength=n) / len(sims)
        driven = np.bincount(top[missed & blocked], minlength=n) / len(sims)
        ranked = [j for j in np.argsort(-block, kind="stable") if block[j] > 0]
        tops.append("; ".join(f"{part_ids[cols[j]]} ({pinfo.commodity[part_ids[cols[j]]]}, "
                              f"{pinfo.supplier_id[part_ids[cols[j]]]}) {block[j]:.0%}" for j in ranked[:3]))
        value = h.tool_value_musd[i]
        blockers += [(b, part_ids[cols[j]], block[j], driven[j] * value, saved[j] * value) for j in ranked]
    h["p_clear_to_build"] = (delay == 0).mean(axis=0)
    h["p_slip_gt_7d"] = (delay > 7).mean(axis=0)
    h["expected_delay_days"] = delay.mean(axis=0)
    h["p90_delay_days"] = np.percentile(delay, 90, axis=0)
    h["p_miss_quarter"] = (delay > slack[None, :]).mean(axis=0)
    h["revenue_at_risk_musd"] = h.p_miss_quarter * h.tool_value_musd
    h["top_blocking_parts"] = tops
    blockers = pd.DataFrame(blockers, columns=["build_id", "part_id", "p_blocks_build",
                                               "revenue_driven_musd", "revenue_saved_if_expedited_musd"])
    return h, delay, blockers


def expedite_list(blockers, supply, parts):
    """Rank blocking parts by the revenue that expediting them alone would protect."""
    x = blockers.merge(parts[["part_id", "commodity"]].drop_duplicates("part_id"), on="part_id")
    lines = supply.groupby(["build_id", "part_id"]).agg(
        po_line_id=("po_line_id", "first"), kind=("kind", "first"),
        supplier_id=("supplier_id", "first"), confirmed_date_asof=("confirmed_date_asof", "min"))
    x = x.merge(lines.reset_index(), on=["build_id", "part_id"], how="left")
    return x.sort_values(["revenue_saved_if_expedited_musd", "p_blocks_build"],
                         ascending=False).reset_index(drop=True)


def part_margins(demand, supply, on_hand, arrival_days, today):
    """For fixed arrivals: days each required part is ready after (+) or before (-) its kit date."""
    d, r = allocate(demand, supply, on_hand, np.maximum(np.asarray(arrival_days, float), 1)[None, :])
    return d[["build_id", "part_id"]].assign(margin=r[0] - days(d.kit_date, today))


def backtest(result, blockers, demand, supply, on_hand, erp, truth, today):
    """Compare with what really happened, and with rules a planner could use without ML."""
    h = result.copy()
    keys = pd.MultiIndex.from_frame(supply[["build_id", "part_id"]])
    actual_date = truth.set_index(["build_id", "part_id"]).received_date.reindex(keys).to_numpy()
    done = erp[(erp.received_date <= today) & (erp.received_date > today - pd.Timedelta(days=365))]
    avg = (done.received_date - done.original_promise).dt.days.groupby(done.supplier_id).mean()
    confirmed = days(supply.confirmed_date_asof, today)
    margins = {name: part_margins(demand, supply, on_hand, arrival, today) for name, arrival in {
        "actual": days(pd.Series(actual_date), today), "confirmed": confirmed,
        "supplier_avg": confirmed + supply.supplier_id.map(avg).fillna(0).to_numpy()}.items()}
    for name, m in margins.items():
        h[f"margin_{name}"] = h.build_id.map(m.groupby("build_id").margin.max())
    h["days_to_kit"], h["slack"] = days(h.kit_date, today), quarter_slack(h.build_date)
    h["actual_delay_days"] = np.maximum(h.margin_actual, 0)
    h["slipped"] = (h.actual_delay_days > 0).astype(int)
    h["missed_quarter"] = (h.actual_delay_days > h.slack).astype(int)

    # Was the part that really arrived last among the 3 parts each method points at?
    culprit = margins["actual"].sort_values("margin", ascending=False).drop_duplicates("build_id")
    culprit = h.build_id.map(culprit.set_index("build_id").part_id)
    lists = {"simulation": blockers.rename(columns={"p_blocks_build": "score"}),
             **{k: margins[k].rename(columns={"margin": "score"}) for k in ("confirmed", "supplier_avg")}}
    for name, x in lists.items():
        top3 = x.sort_values("score", ascending=False, kind="stable").groupby("build_id").head(3)
        named = set(zip(top3.build_id, top3.part_id))
        h[f"named_{name}"] = [int((b, p) in named) for b, p in zip(h.build_id, culprit)]
    return h


def backtest_stats(h):
    y, p, late = h.slipped, 1 - h.p_clear_to_build, h[h.slipped == 1]

    def auc(score):
        return roc_auc_score(y, score) if 0 < y.sum() < len(y) else np.nan

    def caught(score):
        return int(h.missed_quarter[score.sort_values(ascending=False, kind="stable").index[:TOP_K]].sum())

    return {
        "builds": len(h), "builds slipped": int(y.sum()),
        "AUC simulation": auc(p), "AUC confirmed dates": auc(h.margin_confirmed),
        "AUC supplier-average dates": auc(h.margin_supplier_avg), "AUC days to kit date": auc(h.days_to_kit),
        "Brier simulation": brier_score_loss(y, p),
        "predicted slip rate": float(p.mean()), "actual slip rate": float(y.mean()),
        "flagged by confirmed dates": int((h.margin_confirmed > 0).sum()),
        "flagged by simulation (P>=0.5)": int((p >= 0.5).sum()),
        "blocking part in top 3, simulation": float(late.named_simulation.mean()),
        "blocking part in top 3, confirmed dates": float(late.named_confirmed.mean()),
        "blocking part in top 3, supplier-average dates": float(late.named_supplier_avg.mean()),
        "quarter misses": int(h.missed_quarter.sum()),
        f"misses caught in top {TOP_K}, simulation": caught(h.revenue_at_risk_musd),
        f"misses caught in top {TOP_K}, least days to quarter-end": caught(-h.slack),
        "revenue at risk predicted ($M)": float(h.revenue_at_risk_musd.sum()),
        "revenue actually slipped ($M)": float(h.tool_value_musd[h.missed_quarter == 1].sum()),
    }


def simulate(builds, bom, parts, erp, scored, resid, today, n_sims=N_SIMS, seed=SEED):
    horizon, demand, supply, on_hand = build_supply_demand(builds, bom, parts, erp, scored, today)
    arrivals = sample_arrivals(supply, erp, resid, today, np.random.default_rng(seed), n_sims)
    ordered, ready = allocate(demand, supply, on_hand, arrivals)
    result, _, blockers = summarise_builds(horizon, ordered, ready, parts, today)
    return result, blockers, demand, supply, on_hand


def main():
    builds = pd.read_csv(DATA_DIR / "erp_builds.csv", parse_dates=["build_date", "kit_date"])
    bom, parts = pd.read_csv(DATA_DIR / "erp_bom.csv"), pd.read_csv(DATA_DIR / "erp_parts.csv")
    erp = pd.read_csv(DATA_DIR / "erp_po_lines.csv", parse_dates=["need_date", "original_promise", "received_date"])
    scored = pd.read_csv(DATA_DIR / "scored_open_po_lines.csv", parse_dates=["need_date", "confirmed_date_asof"])
    resid = pd.read_csv(DATA_DIR / "calibration_residuals.csv", parse_dates=["snapshot_date", "confirmed_date_asof"])
    truth = pd.read_csv(DATA_DIR / "truth_po_lines.csv", parse_dates=["received_date"])

    result, blockers, demand, supply, on_hand = simulate(builds, bom, parts, erp, scored, resid, TODAY)
    bt = backtest(result, blockers, demand, supply, on_hand, erp, truth, TODAY)
    stats = backtest_stats(bt)
    print(f"[4] {len(result)} builds, {len(demand):,} requirements, {len(supply):,} supply lines")
    for k, v in stats.items():
        print(f"    {k}: {v:.3f}" if isinstance(v, float) else f"    {k}: {v}")
    result.to_csv(DATA_DIR / "build_risk.csv", index=False)
    return dict(builds=bt, stats=stats, n_builds=len(result), expedite=expedite_list(blockers, supply, parts),
                n_supply=len(supply), n_open=int((supply.kind == "open PO").sum()))


if __name__ == "__main__":
    main()
