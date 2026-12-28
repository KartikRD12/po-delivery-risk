"""Step 3 - Train and evaluate the PO delivery-risk models (use case 1).

Models (LightGBM):
  * two classifiers -> P(part arrives > 7 days, > 30 days after the current confirmed date)
  * quantile regressors at P10 / P50 / P90 -> a range of likely slip, which use case 2 needs

Validation is strictly time-based: train on older snapshots whose labels were known at the
cutoff, test on later snapshots. Results are compared to what a planner can do without ML.
"""
import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, brier_score_loss, mean_absolute_error

from config import (TODAY, TEST_START, TEST_END, OUT_DIR, DATA_DIR, SEED,
                    LABEL_MATURITY_DAYS, LATE_THRESHOLD_DAYS, VERY_LATE_DAYS, WATCH_WINDOW)
from features import load_erp, build_snapshots, reason_text, FEATURES

QUANTILES = [0.1, 0.5, 0.9]
PARAMS = dict(n_estimators=400, learning_rate=0.05, num_leaves=31, min_child_samples=50,
              subsample=0.8, subsample_freq=1, colsample_bytree=0.8, random_state=SEED, verbose=-1)


def set_threads(n):
    """Threads per LightGBM fit; use 1 when several fits run in parallel processes."""
    PARAMS["n_jobs"] = n


def fit_models(train, quantiles=QUANTILES, classifier=True):
    X, y = train[FEATURES], train.slip_vs_confirmed
    models = {}
    if classifier:
        for name, days in (("late", LATE_THRESHOLD_DAYS), ("very_late", VERY_LATE_DAYS)):
            models[name] = lgb.LGBMClassifier(**PARAMS).fit(X, (y > days).astype(int))
    for q in quantiles:
        models[q] = lgb.LGBMRegressor(objective="quantile", alpha=q, **PARAMS).fit(X, y)
    return models


def predict(models, df, widen=0.0):
    """widen = conformal adjustment (days) added on both sides of the P10-P90 interval."""
    out = pd.DataFrame(index=df.index)
    X = df[FEATURES]
    out["p_late"] = models["late"].predict_proba(X)[:, 1]
    out["p_very_late"] = np.minimum(models["very_late"].predict_proba(X)[:, 1], out.p_late)
    qs = np.column_stack([models[q].predict(X) if q in models else np.full(len(X), np.nan) for q in QUANTILES])
    if all(q in models for q in QUANTILES):
        qs.sort(axis=1)                     # guard against quantile crossing
    out["slip_p10"], out["slip_p50"], out["slip_p90"] = qs.T
    out["slip_p10"] -= widen
    out["slip_p90"] += widen
    return out


def mature(snaps, cutoff):
    """Training rows and labels exactly as they were known on `cutoff`.

    Keeps rows whose confirmed due date passed at least LABEL_MATURITY_DAYS ago. A part that has
    still not arrived gets the slip so far as its label: it is certainly late, and because that
    value lies above P10/P50/P90 the quantile loss treats it correctly."""
    due_ok = snaps.confirmed_date_asof <= cutoff - pd.Timedelta(days=LABEL_MATURITY_DAYS)
    rows = snaps[due_ok & (snaps.snapshot_date <= cutoff)].copy()
    arrival = rows.received_date.where(rows.received_date <= cutoff, cutoff)
    rows["slip_vs_confirmed"] = (arrival - rows.confirmed_date_asof).dt.days
    rows["is_late"] = (rows.slip_vs_confirmed > LATE_THRESHOLD_DAYS).astype(int)
    return rows


def heldout_errors(snaps, cutoff, coverage=0.80, windows=4, window_days=91):
    """Honest model errors from up to `windows` past quarters, using only data known on `cutoff`.

    For each quarter the model is refitted with what was known when it started and scored on the
    snapshots that followed. Returns
      * the P10-P90 widening (conformal / CQR), from the most recent quarter
      * all P50 errors, which step 4 samples from. Several quarters are needed because supplier
        disruptions are rare: one quiet quarter would make the future look too safe."""
    known = mature(snaps, cutoff)
    end, widen, errors = cutoff - pd.Timedelta(days=LABEL_MATURITY_DAYS), None, []
    for k in range(windows):
        start = end - pd.Timedelta(days=window_days)
        core = mature(snaps, start)
        cal = known[(known.snapshot_date > start) & (known.snapshot_date <= end)]
        if core.snapshot_date.nunique() < 13 or cal.empty:
            break
        X, y = cal[FEATURES], cal.slip_vs_confirmed
        m = fit_models(core, QUANTILES if k == 0 else [0.5], classifier=False)
        if k == 0:
            band = np.sort(np.column_stack([m[q].predict(X) for q in QUANTILES]), axis=1)
            miss = np.maximum(band[:, 0] - y, y - band[:, 2])
            widen = float(np.quantile(miss, min(1.0, coverage * (1 + 1 / len(cal)))))
        errors.append(cal[["supplier_id", "snapshot_date", "confirmed_date_asof",
                           "days_to_confirmed_due"]].assign(residual=y - m[0.5].predict(X), quarters_ago=k))
        end = start
    if not errors:
        raise ValueError("Not enough history to calibrate: about 12 months of PO snapshots are needed.")
    return widen, pd.concat(errors, ignore_index=True)


def time_split(snaps, test_start, test_end, known_on):
    """Out-of-time split: train on what was known at test_start; test labels as known on `known_on`."""
    test = mature(snaps, known_on)
    return mature(snaps, test_start), test[(test.snapshot_date >= test_start) & (test.snapshot_date <= test_end)]


def test_window(last_date, k=0, weeks=13):
    """k-th most recent test quarter. It ends 17 weeks back so lines due weeks later are known too."""
    end = last_date - pd.Timedelta(weeks=17 + 13 * k)
    return end - pd.Timedelta(weeks=weeks - 1), end


def rolling_po_backtest(snaps, changes, last_date, folds=4, latest=None):
    """Repeat the out-of-time test on several earlier quarters: is the result stable?

    Returns the model scores and the watch-list test (riskiest 5%), one row per quarter each.
    `latest` = (train, test, models) of the newest quarter, if they exist already."""
    rows, lists = [], []
    for k in range(folds):
        start, end = test_window(last_date, k)
        if k == 0 and latest:
            train, test, models = latest
        else:
            train, test = time_split(snaps, start, end, last_date)
            if len(test) < 500 or train.snapshot_date.nunique() < 26:
                break
            models = fit_models(train, [0.5])
        metrics = evaluate(train, test, models, 0.0)[0]
        conf, sup, ml = (metrics.iloc[i] for i in range(3))
        quarter = f"{start.date()} to {end.date()}"
        rows.append({"test quarter": quarter, "test rows": len(test), "late rate": test.is_late.mean(),
                     "not received yet": (~(test.received_date <= last_date)).mean(), "MAE confirmed": conf["MAE days"],
                     "MAE supplier avg": sup["MAE days"], "MAE model": ml["MAE days"],
                     "AUC supplier avg": sup["AUC late"], "AUC model": ml["AUC late"],
                     "precision top10%": ml["precision top10%"]})
        lists.append(evaluate_watch_list(train, test, models, changes, [0.05]).assign(**{"test quarter": quarter}))
    return pd.DataFrame(rows), pd.concat(lists, ignore_index=True) if lists else pd.DataFrame()


def top_reasons(model, df, k=3):
    """Per-row SHAP values from LightGBM -> the k features pushing risk up the most, as plain text."""
    if df.empty:
        return []
    contrib = model.predict(df[FEATURES], pred_contrib=True)[:, :-1]
    contrib[:, FEATURES.index("days_to_confirmed_due")] = 0         # every list shows the due date anyway
    values = [df[f].tolist() for f in FEATURES]          # plain Python numbers, also for 32-bit columns
    reasons = []
    for i, order in enumerate(np.argsort(-contrib, axis=1)):
        texts = []
        for j in order[contrib[i, order] > 0]:
            text = reason_text(FEATURES[j], values[j][i])
            if text and text not in texts:               # two inputs can say the same, e.g. "still the original date"
                texts.append(text)
            if len(texts) == k:
                break
        reasons.append("; ".join(texts))
    return reasons


def own_plant(df):
    """SAP stock transfers: the "supplier" is one of our own plants."""
    return df.supplier_id.astype(str).str.startswith("PLANT-")


def can_still_act(df):
    """Lines worth a call today: due in WATCH_WINDOW, not shipped in full yet, from an outside supplier."""
    return df.days_to_confirmed_due.between(*WATCH_WINDOW) & (df.shipped_stage < 2) & ~own_plant(df)


def watch_list(df, score):
    """The buyer's list, riskiest first. One row per supplier and part (its riskiest line): that is one phone call."""
    rows = df[can_still_act(df)]
    order = pd.DataFrame({"score": -score[rows.index], "due": rows.days_to_confirmed_due}).sort_values(["score", "due"], kind="stable")
    return rows.loc[order.index].drop_duplicates(["supplier_id", "part_id"])


def simple_rule(train, test, late):
    """What an analyst can do without ML: how often lines of the same supplier, with the same shipping status and
    time to the due date, were late before. Groups with little data lean towards the next larger group."""
    def groups(df):
        due = pd.cut(df.days_to_confirmed_due, [-np.inf, -1, 14, 30, 60, 90, np.inf], labels=False)
        return pd.DataFrame({"supplier": df.supplier_id.astype(str), "shipped": df.shipped_stage, "due": due})
    past, now, rate = groups(train), groups(test), late.mean()
    for cols in (["supplier"], ["supplier", "shipped"], ["supplier", "shipped", "due"]):
        seen = late.astype(float).groupby([past[c] for c in cols]).agg(["sum", "size"])
        seen = now.merge(seen, left_on=cols, right_index=True, how="left")[["sum", "size"]].fillna(0)
        rate = (seen["sum"] + 50 * rate) / (seen["size"] + 50)
    return rate


def days_of_warning(rows, changes):
    """Days from the forecast until SAP shows the first sign of trouble: the date is moved to a later day, or it passes."""
    moved = changes.loc[(changes.push_days > 0) & changes.po_line_id.isin(rows.po_line_id), ["po_line_id", "change_date"]]
    moved = rows[["po_line_id", "snapshot_date"]].reset_index(names="row").merge(moved, on="po_line_id")
    first_move = moved[moved.change_date > moved.snapshot_date].groupby("row").change_date.min().reindex(rows.index)
    return (first_move.fillna(rows.confirmed_date_asof).clip(upper=rows.confirmed_date_asof) - rows.snapshot_date).dt.days


def evaluate_watch_list(train, test, models, changes, shares=(0.01, 0.05, 0.10, 0.25)):
    """If buyers had received the riskiest x% of the watch list every week of the test: how many of those lines
    really came late? Compared with the same list made with the simple rule, and with all lines it could contain."""
    p, very_late = predict(models, test), test.slip_vs_confirmed > VERY_LATE_DAYS
    scores = {"model": p.p_late + p.p_very_late,
              "simple rule": simple_rule(train, test, train.is_late)
              + simple_rule(train, test, train.slip_vs_confirmed > VERY_LATE_DAYS)}
    lists = {name: [watch_list(week, score) for _, week in test.groupby("snapshot_date")] for name, score in scores.items()}
    everything = test.index[can_still_act(test)]
    rows = []
    for share in shares:
        top = {name: [w.index[:max(1, round(share * len(w)))] for w in weeks if len(w)] for name, weeks in lists.items()}
        top = {name: np.concatenate(weeks) if weeks else [] for name, weeks in top.items()} | {"all lines": everything}
        hits = test.loc[top["model"]]
        r = {"list": f"riskiest {share:.0%}", "rows checked": len(hits),        # a line can be on the list for several weeks
             "different PO lines": hits.po_line_id.nunique(), "suppliers": hits.supplier_id.nunique()}
        for label, late in (("late", test.is_late), ("very late", very_late)):
            r.update({f"{label}: {name}": late.loc[idx].mean() for name, idx in top.items()})
        for name, idx in top.items():                                 # every PO counts once: the first week it is on the list
            first = test.loc[idx, ["snapshot_date", "po_line_id", "is_late"]].sort_values("snapshot_date", kind="stable")
            r[f"late, each PO once: {name}"] = first.drop_duplicates("po_line_id").is_late.mean()
        for name in ("model", "all lines"):                           # many of these: ask whether the POs are on hold
            r[f"still not received: {name}"] = test.received_date.loc[top[name]].isna().mean()
        r["days of warning"] = days_of_warning(hits[hits.is_late == 1], changes).median()
        rows.append(r)
    return pd.DataFrame(rows)


def check_chances(models, test):
    """Does "80% chance" on the watch list mean that 80 of 100 such rows come late? All rows of the weekly test lists."""
    p = predict(models, test)
    rows = pd.concat([watch_list(week, p.p_late + p.p_very_late) for _, week in test.groupby("snapshot_date")])
    edges, tables = [0, 20, 40, 60, 80, 90, 100], []
    for alarm, chance, days in (("late", p.p_late, LATE_THRESHOLD_DAYS), ("very late", p.p_very_late, VERY_LATE_DAYS)):
        d = pd.DataFrame({"shown": chance[rows.index], "really": (rows.slip_vs_confirmed > days).astype(float)})
        group = pd.cut(100 * d.shown, edges, include_lowest=True, labels=[f"{a}-{b}%" for a, b in zip(edges, edges[1:])])
        t = d.groupby(group.astype(str).to_numpy()).agg(rows=("shown", "size"), shown=("shown", "mean"), really=("really", "mean"))
        tables.append(t.sort_values("shown").rename_axis("chance").reset_index().assign(alarm=alarm))
    return pd.concat(tables, ignore_index=True)[["alarm", "chance", "rows", "shown", "really"]]


MEASURES = {
    "rows": "how many rows were checked",
    "late rate": f"of 100 rows, how many came late (more than {LATE_THRESHOLD_DAYS} days)",
    "top of the list": "of 100 rows in the riskiest 5% of the watch list, how many came late",
    "precision": "of 100 rows called late (chance above 50%), how many came late",
    "recall": "of 100 late rows, how many were called late",
    "accuracy": "of 100 rows, how many were called right, late or on time",
    "AUC": "of 100 pairs (one late, one on time), how often the late one has the higher chance; 50 = coin toss",
    "MAE": "average error of the date, in days",
    "median error": "half of the dates were off by less than this, in days",
    "coverage": "of 100 rows, how many came inside the predicted range of days; target 80"}


def train_vs_test(train, test, models, widen=0.0):
    """All scores in one table: on the weeks the model has learned from (train), on the later quarter it has never seen
    (test), and for that quarter without ML (simple rule; for dates: the date in the ERP). Only lines that can be on the
    watch list. Train usually looks better, because the model has seen those answers; compare the two by AUC, which does
    not depend on the late rate. What counts is test against "test without ML": if they are about equal, the model has
    memorised the past instead of learning from it."""
    def scores(df, risk, chance, days, low=None, high=None):
        late, slip, called = df.is_late == 1, df.slip_vs_confirmed, chance > 0.5
        lists = [watch_list(week, risk).index for _, week in df.groupby("snapshot_date")]
        top = np.concatenate([w[:max(1, round(0.05 * len(w)))] for w in lists])
        error = (slip - days).abs()
        return {"rows": len(df), "late rate": 100 * late.mean(), "top of the list": 100 * late[top].mean(),
                "precision": 100 * late[called].mean(), "recall": 100 * called[late].mean(),
                "accuracy": 100 * (called == late).mean(),
                "AUC": 100 * roc_auc_score(late, chance) if late.nunique() == 2 else np.nan,
                "MAE": error.mean(), "median error": error.median(),
                "coverage": np.nan if low is None else 100 * ((slip >= low) & (slip <= high)).mean()}
    result = {"train": {}, "test": {}, "test without ML": {}}
    for name, df in (("train", train[can_still_act(train)]), ("test", test[can_still_act(test)])):
        if len(df):
            p = predict(models, df, widen)
            result[name] = scores(df, p.p_late + p.p_very_late, p.p_late, p.slip_p50, p.slip_p10, p.slip_p90)
    if len(df):                                                      # df = the test rows
        rule = simple_rule(train, df, train.is_late)
        very_late = simple_rule(train, df, train.slip_vs_confirmed > VERY_LATE_DAYS)
        result["test without ML"] = scores(df, rule + very_late, rule, 0.0)
    table = pd.DataFrame(result, columns=list(result), dtype=float).reindex(list(MEASURES)).rename_axis("measure").reset_index()
    return table.assign(meaning=list(MEASURES.values()))


def precision_recall_at_top(y, score, frac=0.10):
    n = max(1, int(len(score) * frac))
    top = np.argsort(-np.asarray(score))[:n]
    y = np.asarray(y)
    return y[top].mean(), y[top].sum() / max(1, y.sum())


def evaluate(train, test, models, widen):
    p = predict(models, test, widen)
    y, slip = test.is_late.astype(int), test.slip_vs_confirmed
    sup_mean = train.groupby("supplier_id", observed=True).slip_vs_confirmed.mean()
    sup_late = train.groupby("supplier_id", observed=True).is_late.mean()
    b1_slip = test.supplier_id.map(sup_mean).fillna(train.slip_vs_confirmed.mean())
    b1_late = test.supplier_id.map(sup_late).fillna(train.is_late.mean())

    rows = []
    for name, pred_slip, score in [
        ("Baseline A: trust confirmed date (overdue = arrives today)", (-test.days_to_confirmed_due).clip(lower=0), None),
        ("Baseline B: supplier historical average", b1_slip, b1_late),
        ("ML model (LightGBM)", p.slip_p50, p.p_late),
    ]:
        r = {"approach": name, "MAE days": mean_absolute_error(slip, pred_slip)}
        if score is not None:
            prec, rec = precision_recall_at_top(y, score)
            r.update({"AUC late": roc_auc_score(y, score), "precision top10%": prec,
                      "recall top10%": rec, "Brier": brier_score_loss(y, score)})
        rows.append(r)
    metrics = pd.DataFrame(rows)
    coverage = ((slip >= p.slip_p10) & (slip <= p.slip_p90)).mean()

    imp = pd.Series(models["late"].booster_.feature_importance("gain"), index=FEATURES)
    imp = (imp / imp.sum()).sort_values(ascending=False).head(12)
    return metrics, coverage, imp


def evaluate_by_timing(train, test, models, widen):
    """The same test, split by how far away the due date was when the prediction was made.

    A line already more than LATE_THRESHOLD_DAYS overdue is late for certain, so it makes any score
    look good. "Not yet due" is the fair test: those are the lines a buyer can still act on.
    "MAE trust date" assumes an overdue line arrives today at the earliest."""
    p = predict(models, test, widen)
    sup_late = train.groupby("supplier_id", observed=True).is_late.mean()
    base = test.supplier_id.map(sup_late).astype(float).fillna(train.is_late.mean())
    due, y, slip = test.days_to_confirmed_due, test.is_late.astype(int), test.slip_vs_confirmed
    trust = (-due).clip(lower=0)
    groups = {"all lines": due.notna(), f"already > {LATE_THRESHOLD_DAYS} days overdue": due < -LATE_THRESHOLD_DAYS,
              "not yet due": due >= 0, "due in 0-30 days": due.between(0, 30),
              "due in 31-90 days": due.between(31, 90), "due in > 90 days": due > 90}
    if (test.shipped_stage > 0).any():                                   # SAP data with shipping notices
        groups["not yet due, not shipped in full yet"] = (due >= 0) & (test.shipped_stage < 2)
    transfer = own_plant(test)
    if transfer.any():
        groups["not yet due, outside suppliers only"] = (due >= 0) & ~transfer
    rows = []
    for name, g in groups.items():
        if not g.any():
            continue
        err = (slip[g] - p.slip_p50[g]).abs()
        r = {"group": name, "test rows": int(g.sum()), "share": g.mean(), "late rate": y[g].mean(),
             "MAE trust date": (slip[g] - trust[g]).abs().mean(), "MAE model": err.mean(),
             "median error model": err.median(), "AUC supplier avg": np.nan, "AUC model": np.nan,
             "precision top10%": np.nan,
             "P10-P90 coverage": ((slip[g] >= p.slip_p10[g]) & (slip[g] <= p.slip_p90[g])).mean()}
        if y[g].nunique() == 2:
            r.update({"AUC supplier avg": roc_auc_score(y[g], base[g]), "AUC model": roc_auc_score(y[g], p.p_late[g]),
                      "precision top10%": precision_recall_at_top(y[g], p.p_late[g])[0]})
        rows.append(r)
    return pd.DataFrame(rows)


def main():
    po, ch = load_erp()
    dates = pd.date_range("2023-04-03", TODAY, freq="W-MON")
    snaps = build_snapshots(po, ch, dates)
    snaps.to_pickle(DATA_DIR / "snapshots.pkl")
    print(f"[2] snapshots: {len(dates)} weeks, {len(snaps):,} rows")

    # --- honest time-based split ---
    train, test = time_split(snaps, TEST_START, TEST_END, TODAY)
    print(f"[3] train rows={len(train):,}  test rows={len(test):,}")

    models = fit_models(train)
    _, raw_cov, _ = evaluate(train, test, models, 0.0)
    widen, _ = heldout_errors(snaps, TEST_START, windows=1)
    metrics, coverage, imp = evaluate(train, test, models, widen)
    print(metrics.round(3).to_string(index=False))
    print(evaluate_by_timing(train, test, models, widen).round(3).to_string(index=False))
    print(f"    P10-P90 coverage: raw {raw_cov:.1%} -> conformal (+/-{widen:.1f}d) {coverage:.1%} (target 80%)")
    watch_test = evaluate_watch_list(train, test, models, ch)
    print(watch_test.round(3).to_string(index=False))
    chances = check_chances(models, test)
    print(chances.round(3).to_string(index=False))
    train_test = train_vs_test(train, test, models, widen)
    print(train_test.round(1).to_string(index=False))

    # --- final model: all labeled history, labels as known today ---
    final_train = mature(snaps, TODAY)
    final = fit_models(final_train)
    final_widen, resid = heldout_errors(snaps, TODAY)
    resid.to_csv(DATA_DIR / "calibration_residuals.csv", index=False)
    open_now = snaps[snaps.snapshot_date == TODAY].copy()
    scored = pd.concat([open_now, predict(final, open_now, final_widen)], axis=1)
    scored["predicted_arrival_p50"] = scored.confirmed_date_asof + pd.to_timedelta(
        scored.slip_p50.round(), unit="D")
    scored["top_reasons"] = top_reasons(final["late"], open_now)
    watch = watch_list(scored, scored.p_late + scored.p_very_late)
    keep = ["po_line_id", "build_id", "part_id", "supplier_id", "region", "commodity", "qty",
            "need_date", "confirmed_date_asof", "p_late", "p_very_late", "slip_p10", "slip_p50", "slip_p90",
            "predicted_arrival_p50", "top_reasons"]
    scored[keep].to_csv(DATA_DIR / "scored_open_po_lines.csv", index=False)
    watch[keep].to_csv(DATA_DIR / "watch_list.csv", index=False)
    print(f"    scored {len(scored):,} open PO lines as of {TODAY.date()}; {len(watch):,} supplier + part rows on the watch list")

    OUT_DIR.mkdir(exist_ok=True)
    rolling, rolling_watch = rolling_po_backtest(snaps, ch, TODAY)
    print(rolling.round(3).to_string(index=False))
    print(rolling_watch.round(3).to_string(index=False))
    return dict(metrics=metrics, rolling=rolling, watch_test=watch_test, rolling_watch=rolling_watch, coverage=coverage, raw_coverage=raw_cov, widen=widen, chances=chances, train_test=train_test, importance=imp,
                n_train=len(train), n_test=len(test), scored=scored[keep], watch=watch[keep])


if __name__ == "__main__":
    main()
