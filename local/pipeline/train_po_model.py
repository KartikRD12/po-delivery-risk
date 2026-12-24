"""Step 3 - Train and evaluate the PO delivery-risk models (use case 1).

Models (LightGBM):
  * classifier  -> P(part arrives > 7 days after the current confirmed date)
  * quantile regressors at P10 / P50 / P90 -> a range of likely slip, which use case 2 needs

Validation is strictly time-based: train on older snapshots whose labels were known at the
cutoff, test on later snapshots. Results are compared to two baselines a planner already has.
"""
import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, brier_score_loss, mean_absolute_error

from config import (TODAY, TEST_START, TEST_END, OUT_DIR, DATA_DIR, SEED,
                    LABEL_MATURITY_DAYS, LATE_THRESHOLD_DAYS)
from features import load_erp, build_snapshots, FEATURES, READABLE

QUANTILES = [0.1, 0.5, 0.9]
PARAMS = dict(n_estimators=400, learning_rate=0.05, num_leaves=31, min_child_samples=50,
              subsample=0.8, subsample_freq=1, colsample_bytree=0.8, random_state=SEED, verbose=-1)


def set_threads(n):
    """Threads per LightGBM fit; use 1 when several fits run in parallel processes."""
    PARAMS["n_jobs"] = n


def fit_models(train, quantiles=QUANTILES, classifier=True):
    X, y = train[FEATURES], train.slip_vs_confirmed
    models = {"late": lgb.LGBMClassifier(**PARAMS).fit(X, train.is_late.astype(int))} if classifier else {}
    for q in quantiles:
        models[q] = lgb.LGBMRegressor(objective="quantile", alpha=q, **PARAMS).fit(X, y)
    return models


def predict(models, df, widen=0.0):
    """widen = conformal adjustment (days) added on both sides of the P10-P90 interval."""
    out = pd.DataFrame(index=df.index)
    out["p_late"] = models["late"].predict_proba(df[FEATURES])[:, 1]
    qs = np.column_stack([models[q].predict(df[FEATURES]) for q in QUANTILES])
    qs.sort(axis=1)                         # guard against quantile crossing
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


def rolling_po_backtest(snaps, last_date, folds=4):
    """Repeat the out-of-time test on several earlier quarters: is the result stable?"""
    rows = []
    for k in range(folds):
        start, end = test_window(last_date, k)
        train, test = time_split(snaps, start, end, last_date)
        if len(test) < 500 or train.snapshot_date.nunique() < 26:
            break
        metrics = evaluate(train, test, fit_models(train), 0.0)[0]
        conf, sup, ml = (metrics.iloc[i] for i in range(3))
        rows.append({"test quarter": f"{start.date()} to {end.date()}", "test rows": len(test),
                     "late rate": test.is_late.mean(), "MAE confirmed": conf["MAE days"],
                     "MAE supplier avg": sup["MAE days"], "MAE model": ml["MAE days"],
                     "AUC supplier avg": sup["AUC late"], "AUC model": ml["AUC late"],
                     "precision top10%": ml["precision top10%"]})
    return pd.DataFrame(rows)


def top_reasons(model, df, k=3):
    """Per-row SHAP values from LightGBM -> the k features pushing risk up the most."""
    contrib = model.predict(df[FEATURES], pred_contrib=True)[:, :-1]
    reasons = []
    for i in range(len(df)):
        idx = np.argsort(-contrib[i])[:k]
        txt = []
        for j in idx:
            if contrib[i, j] <= 0:
                continue
            f = FEATURES[j]
            v = df[f].iloc[i]
            if isinstance(v, float):
                v = int(v) if v.is_integer() else round(v, 2)
            txt.append(f"{READABLE.get(f, f)} = {v}")
        reasons.append("; ".join(txt))
    return reasons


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

    calib = pd.DataFrame({"p": p.p_late, "y": y})
    calib["bucket"] = pd.cut(calib.p, [0, .1, .2, .3, .5, .7, 1.0], include_lowest=True)
    calib = calib.groupby("bucket", observed=True).agg(lines=("y", "size"),
                                                       predicted=("p", "mean"), actual=("y", "mean"))
    imp = pd.Series(models["late"].booster_.feature_importance("gain"), index=FEATURES)
    imp = (imp / imp.sum()).sort_values(ascending=False).head(12)
    return metrics, coverage, calib, imp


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
    transfer = test.supplier_id.astype(str).str.startswith("PLANT-")     # SAP stock transfers between own plants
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
    _, raw_cov, _, _ = evaluate(train, test, models, 0.0)
    widen, _ = heldout_errors(snaps, TEST_START, windows=1)
    metrics, coverage, calib, imp = evaluate(train, test, models, widen)
    print(metrics.round(3).to_string(index=False))
    print(evaluate_by_timing(train, test, models, widen).round(3).to_string(index=False))
    print(f"    P10-P90 coverage: raw {raw_cov:.1%} -> conformal (+/-{widen:.1f}d) {coverage:.1%} (target 80%)")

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
    keep = ["po_line_id", "build_id", "part_id", "supplier_id", "region", "commodity", "qty",
            "need_date", "confirmed_date_asof", "p_late", "slip_p10", "slip_p50", "slip_p90",
            "predicted_arrival_p50", "top_reasons"]
    scored[keep].to_csv(DATA_DIR / "scored_open_po_lines.csv", index=False)
    print(f"    scored {len(scored):,} open PO lines as of {TODAY.date()}")

    OUT_DIR.mkdir(exist_ok=True)
    rolling = rolling_po_backtest(snaps, TODAY)
    print(rolling.round(3).to_string(index=False))
    return dict(metrics=metrics, rolling=rolling, coverage=coverage, raw_coverage=raw_cov, widen=widen, calib=calib, importance=imp,
                n_train=len(train), n_test=len(test), scored=scored[keep])


if __name__ == "__main__":
    main()
