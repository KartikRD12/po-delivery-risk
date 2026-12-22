"""Step 5 - Rolling-origin backtest of the full chain.

Pretend it is each of several past dates, retrain with only what was known then, simulate the
next 12 weeks and compare with what happened. One lucky quarter cannot carry the result.
"""
import pandas as pd
from joblib import Parallel, cpu_count, delayed

import clear_to_build as ctb
import train_po_model as tpm
from config import DATA_DIR
from features import FEATURES, build_snapshots, load_erp

ORIGINS = pd.to_datetime(["2024-07-01", "2024-10-07", "2025-01-06", "2025-04-07", "2025-07-07", "2025-09-29"])


def one_origin(today, po, snaps, builds, bom, parts):
    tpm.set_threads(1)                  # origins already run in parallel
    erp = po[po.created_date <= today].copy()
    erp["received_date"] = erp.received_date.where(erp.received_date <= today)
    now = snaps[snaps.snapshot_date == today]
    _, resid = tpm.heldout_errors(snaps, today)
    model = tpm.fit_models(tpm.mature(snaps, today), [0.5], classifier=False)[0.5]
    scored = now.assign(slip_p10=float("nan"), slip_p50=model.predict(now[FEATURES]), slip_p90=float("nan"))
    result, blockers, demand, supply, on_hand = ctb.simulate(builds, bom, parts, erp, scored, resid, today)
    h = ctb.backtest(result, blockers, demand, supply, on_hand, erp, po, today)
    return {"as-of": str(today.date()), **ctb.backtest_stats(h)}, h.assign(origin=today)


def main(origins=ORIGINS):
    po, ch = load_erp("truth")
    snaps = build_snapshots(po, ch, pd.date_range("2023-04-03", max(origins), freq="W-MON"))
    builds = pd.read_csv(DATA_DIR / "erp_builds.csv", parse_dates=["build_date", "kit_date"])
    bom, parts = pd.read_csv(DATA_DIR / "erp_bom.csv"), pd.read_csv(DATA_DIR / "erp_parts.csv")
    out = Parallel(n_jobs=min(len(origins), cpu_count()))(
        delayed(one_origin)(d, po, snaps[snaps.snapshot_date <= d], builds, bom, parts)
        for d in origins)
    stats, h = pd.DataFrame([r for r, _ in out]), pd.concat([b for _, b in out], ignore_index=True)
    p = 1 - h.p_clear_to_build
    calib = h.assign(p=p).groupby(pd.cut(p, [0, .2, .4, .6, .8, 1], include_lowest=True), observed=True).agg(
        builds=("p", "size"), predicted=("p", "mean"), actual=("slipped", "mean"))
    calib.index.name = "P(slip)"
    print("[5] rolling backtest\n" + stats.set_index("as-of").T.round(2).to_string())
    print(calib.round(2).to_string())
    return stats, calib


if __name__ == "__main__":
    main()
