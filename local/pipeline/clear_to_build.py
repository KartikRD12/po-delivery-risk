"""Step 4 - Use case 2: clear-to-build and revenue-at-risk simulation.

For each tool build in the next HORIZON_WEEKS we ask: what is the probability that every part
is on hand by the kitting date, which parts are most likely to block it, and how much revenue
could slip past quarter-end?

Monte Carlo:
  1. For every open PO line, sample an arrival date: model P50 + the model's own historical
     error for POs at the same distance from their due date (held-out calibration slice).
     POs not yet placed use the supplier's historical slip distribution.
  2. Slips are correlated within a supplier: each simulation draws one historical
     "supplier-week shock" per supplier plus line-level noise (hierarchical bootstrap).
     Without this, joint failures - and therefore build risk - are badly underestimated.
  3. Allocate supply to builds first-come-first-served by kit date (simple MRP pegging).
  4. A build's ready date = latest part-ready date. Repeat N_SIMS times.

Finally we backtest against what really happened (truth file), which a real project would do
on past quarters.
"""
import numpy as np
import pandas as pd
from scipy.stats import norm
from sklearn.metrics import roc_auc_score, brier_score_loss

from config import (DATA_DIR, TODAY, HORIZON_WEEKS, N_SIMS,
                    BUILD_TO_SHIP_DAYS, SEED, PLANNING_BUFFER_DAYS)

NEVER = 999
HORIZON_BUCKETS = [0, 15, 36, 64]   # days until confirmed due: overdue | 0-14 | 15-35 | 36-63 | 64+


def days(s):
    return (pd.to_datetime(s) - TODAY).dt.days.to_numpy()


def quarter_end(d):
    return d.dt.to_period("Q").dt.end_time.dt.normalize()


def load_inputs():
    builds = pd.read_csv(DATA_DIR / "erp_builds.csv", parse_dates=["build_date", "kit_date"])
    bom = pd.read_csv(DATA_DIR / "erp_bom.csv")
    parts = pd.read_csv(DATA_DIR / "erp_parts.csv")
    erp = pd.read_csv(DATA_DIR / "erp_po_lines.csv",
                      parse_dates=["need_date", "original_promise", "received_date"])
    scored = pd.read_csv(DATA_DIR / "scored_open_po_lines.csv",
                         parse_dates=["need_date", "confirmed_date_asof"])
    truth = pd.read_csv(DATA_DIR / "truth_po_lines.csv", parse_dates=["received_date"])
    return builds, bom, parts, erp, scored, truth


def build_supply_demand(builds, bom, parts, erp, scored):
    horizon = builds[(builds.kit_date > TODAY) &
                     (builds.kit_date <= TODAY + pd.Timedelta(weeks=HORIZON_WEEKS))].copy()
    demand = horizon[["build_id", "product", "kit_date"]].merge(bom, on="product")
    demand = demand.rename(columns={"qty_per_tool": "qty"})

    future_builds = set(builds.build_id[builds.kit_date > TODAY])
    received_early = erp[erp.received_date.notna() & erp.build_id.isin(future_builds)]
    on_hand = parts.set_index("part_id").safety_stock_units.add(
        received_early.groupby("part_id").qty.sum(), fill_value=0)

    open_lines = scored[scored.build_id.isin(future_builds)].copy()
    open_lines["kind"] = "open PO"
    ordered = set(zip(erp.build_id, erp.part_id))
    planned = demand[[(b, p) not in ordered for b, p in zip(demand.build_id, demand.part_id)]]
    planned = planned.merge(parts[["part_id", "supplier_id"]], on="part_id")
    need = planned.kit_date - pd.Timedelta(days=PLANNING_BUFFER_DAYS)
    planned = planned.assign(kind="not yet ordered", need_date=need, confirmed_date_asof=need,
                             po_line_id="PLAN-" + planned.build_id + "-" + planned.part_id)
    cols = ["po_line_id", "build_id", "part_id", "supplier_id", "qty", "need_date",
            "confirmed_date_asof", "kind", "slip_p10", "slip_p50", "slip_p90"]
    supply = pd.concat([open_lines, planned], ignore_index=True)[cols]
    return horizon, demand, supply, on_hand


def sample_arrivals(supply, erp, rng):
    """Return an (N_SIMS x n_lines) matrix of arrival days relative to TODAY.

    Two-level (hierarchical) bootstrap of the model's own held-out errors:
      slip = model P50 + supplier-week shock + line-level deviation
    * supplier-week shock: mean error of one historical (supplier, week) block, drawn per
      supplier per simulation, so all of a supplier's lines move together. This reproduces
      the strong tail dependence seen in the data (a Gaussian copula does not).
    * line deviation: error minus its block mean, drawn from lines at the same distance
      from their due date (far-out POs are much less certain than next week's).
    """
    cal = pd.read_csv(DATA_DIR / "calibration_residuals.csv")
    block = cal.groupby(["supplier_id", "snapshot_date"]).residual.transform("mean")
    cal["deviation"] = cal.residual - block
    shocks = cal.assign(block=block).drop_duplicates(["supplier_id", "snapshot_date"])
    pooled_shocks = np.sort(shocks.block.to_numpy())
    shock_pools = {s: np.sort(g.to_numpy()) for s, g in shocks.groupby("supplier_id").block}

    sup_ids = list(supply.supplier_id.unique())
    s_idx = supply.supplier_id.map({s: i for i, s in enumerate(sup_ids)}).to_numpy()
    shock = np.zeros((N_SIMS, len(sup_ids)))
    u_sup = np.zeros_like(shock)               # where the shock sits in its pool (0..1)
    for i, s in enumerate(sup_ids):
        pool = shock_pools.get(s)
        pool = pool if pool is not None and len(pool) >= 8 else pooled_shocks
        k = rng.integers(0, len(pool), N_SIMS)
        shock[:, i], u_sup[:, i] = pool[k], (k + 0.5) / len(pool)

    slip = np.zeros((N_SIMS, len(supply)))
    is_open = (supply.kind == "open PO").to_numpy()
    p50 = supply.slip_p50.to_numpy()
    cal_bucket = np.digitize(cal.days_to_confirmed_due, HORIZON_BUCKETS)
    line_bucket = np.digitize(days(supply.confirmed_date_asof), HORIZON_BUCKETS)
    for b in np.unique(line_bucket[is_open]):
        pool = cal.deviation[cal_bucket == b].to_numpy()
        cols = np.where(is_open & (line_bucket == b))[0]
        dev = pool[rng.integers(0, len(pool), (N_SIMS, len(cols)))]
        slip[:, cols] = p50[cols] + shock[:, s_idx[cols]] + dev

    # Not-yet-ordered lines: supplier's empirical slip over the last 12 months, drawn at a
    # quantile that leans on the same supplier shock (keeps them correlated with open POs).
    hist = erp[erp.received_date.notna() & (erp.received_date > TODAY - pd.Timedelta(days=365))]
    hist_slip = (hist.received_date - hist.original_promise).dt.days
    by_sup = hist_slip.groupby(hist.supplier_id).apply(np.asarray).to_dict()
    pooled = hist_slip.to_numpy()
    for j in np.where(~is_open)[0]:
        arr = by_sup.get(supply.supplier_id.iat[j], pooled)
        z = np.sqrt(0.5) * norm.ppf(u_sup[:, s_idx[j]]) + np.sqrt(0.5) * rng.standard_normal(N_SIMS)
        slip[:, j] = np.quantile(arr if len(arr) >= 20 else pooled, norm.cdf(z))

    arrival = days(supply.confirmed_date_asof)[None, :] + np.round(slip)
    return np.maximum(arrival, 1)


def allocate(demand, supply, on_hand, arrivals):
    """FIFO pegging per part. Returns (N_SIMS x n_demand_rows) part-ready day."""
    n_sims = arrivals.shape[0]
    demand = demand.sort_values(["part_id", "kit_date", "build_id"]).reset_index(drop=True)
    ready = np.zeros((n_sims, len(demand)))
    rows = np.arange(n_sims)[:, None]
    for part, d in demand.groupby("part_id"):
        need = d.qty.cumsum().to_numpy() - on_hand.get(part, 0)
        idx = np.where(supply.part_id.to_numpy() == part)[0]
        if len(idx) == 0:
            ready[:, d.index] = np.where(need <= 0, 0, NEVER)
            continue
        order = np.argsort(arrivals[:, idx], axis=1)
        a_sorted = arrivals[:, idx][rows, order]
        cum_q = np.cumsum(supply.qty.to_numpy()[idx][order], axis=1)
        hit = cum_q[:, None, :] >= need[None, :, None]           # sims x demands x lines
        first = hit.argmax(axis=2)
        r = np.where(hit.any(axis=2), np.take_along_axis(a_sorted, first, axis=1), NEVER)
        ready[:, d.index] = np.where(need[None, :] <= 0, 0, r)
    return demand, ready


def summarise_builds(horizon, demand, ready, parts):
    kit = days(horizon.set_index("build_id").kit_date)
    b_ids = horizon.build_id.to_numpy()
    b_pos = {b: i for i, b in enumerate(b_ids)}
    col_build = demand.build_id.map(b_pos).to_numpy()

    n_sims = ready.shape[0]
    build_ready = np.zeros((n_sims, len(b_ids)))
    blocker = np.empty((n_sims, len(b_ids)), dtype=object)
    for i in range(len(b_ids)):
        cols = np.where(col_build == i)[0]
        sub = ready[:, cols]
        build_ready[:, i] = sub.max(axis=1)
        blocker[:, i] = demand.part_id.to_numpy()[cols][sub.argmax(axis=1)]
    delay = np.maximum(0, build_ready - kit[None, :])

    h = horizon.reset_index(drop=True).copy()
    ship = h.build_date + pd.Timedelta(days=BUILD_TO_SHIP_DAYS)
    slack = (quarter_end(ship) - ship).dt.days.to_numpy()
    h["p_clear_to_build"] = (delay == 0).mean(axis=0)
    h["p_slip_gt_7d"] = (delay > 7).mean(axis=0)
    h["expected_delay_days"] = delay.mean(axis=0)
    h["p90_delay_days"] = np.percentile(delay, 90, axis=0)
    h["p_miss_quarter"] = (delay > slack[None, :]).mean(axis=0)
    h["revenue_at_risk_musd"] = h.p_miss_quarter * h.tool_value_musd
    pinfo = parts.set_index("part_id")
    tops, share_rows = [], []
    for i, b in enumerate(b_ids):
        late = delay[:, i] > 0
        if late.sum() == 0:
            tops.append("")
            continue
        vc = pd.Series(blocker[late, i]).value_counts() / n_sims
        tops.append("; ".join(f"{p} ({pinfo.commodity[p]}, {pinfo.supplier_id[p]}) {s:.0%}"
                              for p, s in vc.head(3).items()))
        for p, s in vc.items():
            share_rows.append((b, p, s))
    h["top_blocking_parts"] = tops
    shares = pd.DataFrame(share_rows, columns=["build_id", "part_id", "p_blocks_build"])
    return h, delay, shares


def expedite_list(h, shares, supply, parts):
    """Rank (build, part) pairs by revenue at risk they drive."""
    x = shares.merge(h[["build_id", "p_miss_quarter", "tool_value_musd", "p_slip_gt_7d"]],
                     on="build_id")
    x["blocking_share"] = x.p_blocks_build / (1 - h.set_index("build_id").p_clear_to_build[x.build_id].to_numpy())
    x["revenue_driven_musd"] = x.blocking_share * x.p_miss_quarter * x.tool_value_musd
    x = x.merge(supply[["build_id", "part_id", "po_line_id", "kind", "supplier_id",
                        "confirmed_date_asof"]], on=["build_id", "part_id"], how="left")
    x = x.merge(parts[["part_id", "commodity"]], on="part_id")
    return x.sort_values("revenue_driven_musd", ascending=False)


def deterministic_delay(horizon, demand, supply, on_hand, arrival_days):
    d2, r = allocate(demand, supply, on_hand, arrival_days[None, :])
    h, delay, _ = summarise_builds(horizon, d2, r, pd.read_csv(DATA_DIR / "erp_parts.csv"))
    return delay[0]


def backtest(horizon, demand, supply, on_hand, truth, result):
    actual_arrival = days(supply.po_line_id.map(truth.set_index("po_line_id").received_date)
                          .fillna(supply.merge(truth, on=["build_id", "part_id"], how="left")
                                  .set_index(supply.index).received_date))
    actual = deterministic_delay(horizon, demand, supply, on_hand, np.maximum(actual_arrival, 1))
    naive = deterministic_delay(horizon, demand, supply, on_hand,
                                np.maximum(days(supply.confirmed_date_asof), 1))
    h = result.copy()
    h["actual_delay_days"] = actual
    h["naive_delay_days"] = naive
    ship = h.build_date + pd.Timedelta(days=BUILD_TO_SHIP_DAYS)
    slack = (quarter_end(ship) - ship).dt.days.to_numpy()
    h["actual_missed_quarter"] = (actual > slack).astype(int)
    y = (actual > 0).astype(int)
    flag_naive = naive > 0
    top_n = max(1, int(round(h.actual_missed_quarter.sum() * 1.5)))
    model_top = h.nlargest(top_n, "revenue_at_risk_musd").build_id
    naive_top = h[flag_naive].build_id
    missed = set(h.build_id[h.actual_missed_quarter == 1])
    stats = {
        "builds in horizon": len(h),
        "builds actually delayed": int(y.sum()),
        "AUC (model P(slip) vs actual delay)": roc_auc_score(y, 1 - h.p_clear_to_build) if 0 < y.sum() < len(y) else np.nan,
        "Brier (model)": brier_score_loss(y, 1 - h.p_clear_to_build),
        "naive flags (supplier dates say short)": int(flag_naive.sum()),
        "naive recall of delayed builds": (flag_naive & (y == 1)).sum() / max(1, y.sum()),
        "model recall of delayed builds (P(slip)>=0.5)": ((h.p_clear_to_build <= 0.5) & (y == 1)).sum() / max(1, y.sum()),
        "model precision (P(slip)>=0.5)": ((h.p_clear_to_build <= 0.5) & (y == 1)).sum() / max(1, (h.p_clear_to_build <= 0.5).sum()),
        "builds that actually missed quarter-end": len(missed),
        "actual revenue pushed to next quarter ($M)": h.tool_value_musd[h.actual_missed_quarter == 1].sum(),
        "model-predicted revenue at risk ($M)": h.revenue_at_risk_musd.sum(),
        f"quarter misses caught in model top-{top_n} list": len(missed & set(model_top)),
        "quarter misses caught by naive flags": len(missed & set(naive_top)),
    }
    calib = pd.DataFrame({"p": 1 - h.p_clear_to_build, "y": y})
    calib["bucket"] = pd.cut(calib.p, [0, .2, .4, .6, .8, 1.0], include_lowest=True)
    calib = calib.groupby("bucket", observed=True).agg(builds=("y", "size"),
                                                       predicted_p_slip=("p", "mean"),
                                                       actual_slip_rate=("y", "mean"))
    return h, stats, calib


def main():
    rng = np.random.default_rng(SEED)
    builds, bom, parts, erp, scored, truth = load_inputs()
    horizon, demand, supply, on_hand = build_supply_demand(builds, bom, parts, erp, scored)
    print(f"[4] horizon builds={len(horizon)} demand rows={len(demand)} supply lines={len(supply)} "
          f"(open POs {(supply.kind == 'open PO').sum()}, not yet ordered {(supply.kind != 'open PO').sum()})")
    arrivals = sample_arrivals(supply, erp, rng)
    demand_sorted, ready = allocate(demand, supply, on_hand, arrivals)
    result, delay, shares = summarise_builds(horizon, demand_sorted, ready, parts)
    exp = expedite_list(result, shares, supply, parts)
    bt, stats, calib = backtest(horizon, demand, supply, on_hand, truth, result)
    for k, v in stats.items():
        print(f"    {k}: {v:.3f}" if isinstance(v, float) else f"    {k}: {v}")
    result.to_csv(DATA_DIR / "build_risk.csv", index=False)
    return dict(builds=bt, stats=stats, calib=calib, expedite=exp, n_supply=len(supply),
                n_open=(supply.kind == "open PO").sum())


if __name__ == "__main__":
    main()
