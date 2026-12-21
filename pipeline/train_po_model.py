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

from config import (TODAY, TRAIN_CUTOFF, TEST_START, TEST_END, OUT_DIR, DATA_DIR, SEED,
                    LABEL_MATURITY_DAYS)
from features import load_erp, build_snapshots, FEATURES, READABLE

QUANTILES = [0.1, 0.5, 0.9]
PARAMS = dict(n_estimators=400, learning_rate=0.05, num_leaves=31, min_child_samples=50,
              subsample=0.8, subsample_freq=1, colsample_bytree=0.8, random_state=SEED, verbose=-1)


def fit_models(train):
    X, y = train[FEATURES], train.slip_vs_confirmed
    models = {"late": lgb.LGBMClassifier(**PARAMS).fit(X, train.is_late.astype(int))}
    for q in QUANTILES:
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


def conformal_widening(train, coverage=0.80):
    """Split-conformal (CQR): fit on older training data, measure how far actuals fall outside
    the P10-P90 band on the most recent training slice, and widen by that amount."""
    cut = train.snapshot_date.max()
    core = train[train.snapshot_date <= cut - pd.Timedelta(days=182)]
    cal = train[(train.snapshot_date > cut - pd.Timedelta(days=182)) &
                (train.snapshot_date <= cut - pd.Timedelta(days=91))]
    p = predict(fit_models(core), cal)
    y = cal.slip_vs_confirmed
    err = np.maximum(p.slip_p10 - y, y - p.slip_p90)
    level = min(1.0, coverage * (1 + 1 / len(cal)))
    # Raw residuals by days-to-due keep the real (heavy, horizon-dependent) tail for step 4
    resid = pd.DataFrame({"supplier_id": cal.supplier_id.to_numpy(),
                          "snapshot_date": cal.snapshot_date.to_numpy(),
                          "days_to_confirmed_due": cal.days_to_confirmed_due.to_numpy(),
                          "residual": (y - p.slip_p50).to_numpy()})
    return float(np.quantile(err, level)), resid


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
        ("Baseline A: trust supplier confirmed date", np.zeros(len(test)), None),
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


def main():
    po, ch = load_erp()
    dates = pd.date_range("2023-04-03", TODAY, freq="W-MON")
    snaps = build_snapshots(po, ch, dates)
    snaps.to_pickle(DATA_DIR / "snapshots.pkl")
    labeled = snaps[snaps.slip_vs_confirmed.notna()]
    print(f"[2] snapshots: {len(dates)} weeks, {len(snaps):,} rows, labeled {len(labeled):,}")

    # --- honest time-based split ---
    maturity = pd.Timedelta(days=LABEL_MATURITY_DAYS)
    train = labeled[(labeled.snapshot_date <= TRAIN_CUTOFF - maturity) &
                    (labeled.received_date <= TRAIN_CUTOFF)]
    test_all = snaps[(snaps.snapshot_date >= TEST_START) & (snaps.snapshot_date <= TEST_END)]
    test = test_all[test_all.slip_vs_confirmed.notna()]
    print(f"[3] train rows={len(train):,}  test rows={len(test):,} "
          f"(dropped {1 - len(test) / len(test_all):.1%} test rows not yet received by TODAY)")

    models = fit_models(train)
    _, raw_cov, _, _ = evaluate(train, test, models, 0.0)
    widen, _ = conformal_widening(train)
    metrics, coverage, calib, imp = evaluate(train, test, models, widen)
    print(metrics.round(3).to_string(index=False))
    print(f"    P10-P90 coverage: raw {raw_cov:.1%} -> conformal (+/-{widen:.1f}d) {coverage:.1%} (target 80%)")

    # --- final model: all labeled history, minus recent snapshots whose labels are censored ---
    final_train = labeled[labeled.snapshot_date <= TODAY - maturity]
    final = fit_models(final_train)
    final_widen, resid = conformal_widening(final_train)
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
    return dict(metrics=metrics, coverage=coverage, raw_coverage=raw_cov, widen=widen, calib=calib, importance=imp,
                n_train=len(train), n_test=len(test), scored=scored[keep])


if __name__ == "__main__":
    main()
