"""Step 2 - Build point-in-time ("as-of") feature snapshots.

For every Monday we take each PO line that was OPEN on that day and compute features using
ONLY information available that day. The label is how many days after the confirmed date
(as known that day) the part actually arrived. This avoids the classic leakage bug where
the model is trained on promise dates that were overwritten after the fact.
"""
import numpy as np
import pandas as pd

from config import DATA_DIR, LATE_THRESHOLD_DAYS
# Lunar New Year dates (supplier shutdowns). Extend when your history or horizon goes beyond this.
LUNAR_NEW_YEAR = pd.to_datetime([
    "2015-02-19", "2016-02-08", "2017-01-28", "2018-02-16", "2019-02-05", "2020-01-25",
    "2021-02-12", "2022-02-01", "2023-01-22", "2024-02-10", "2025-01-29", "2026-02-17",
    "2027-02-06", "2028-01-26", "2029-02-13", "2030-02-03"])

DATE_COLS = ["need_date", "created_date", "original_promise", "ack_date", "received_date"]

NUMERIC_FEATURES = [
    "days_to_confirmed_due", "days_since_created", "pct_lead_time_elapsed", "quoted_lead_days",
    "is_acked", "days_to_ack", "days_open_unacked", "shipped_stage",
    "n_date_changes", "total_push_days", "last_push_days", "days_since_last_change",
    "sup_mean_slip_365d", "sup_late_rate_365d", "sup_p90_slip_365d", "sup_n_received_365d",
    "sup_mean_slip_90d", "sup_trend_90_vs_365", "sup_backlog_ratio", "sup_due_month_load",
    "network_backlog_ratio",
    "network_slip_90d",
    "sup_overdue_share", "sup_pushed_share_30d", "part_most_overdue_days",
    "part_mean_slip_hist", "part_n_received",
    "complexity", "is_new_part", "single_source", "log_unit_cost", "qty",
    "due_near_lunar_new_year", "due_near_golden_week", "due_quarter_end", "due_month",
]
CATEGORICAL_FEATURES = ["region", "commodity", "po_type"]
FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES

READABLE = {  # used to turn SHAP contributions into buyer-friendly reasons
    "days_to_confirmed_due": "days until confirmed due date",
    "days_since_created": "days since PO created",
    "pct_lead_time_elapsed": "share of lead time elapsed",
    "is_acked": "supplier acknowledged PO",
    "days_open_unacked": "days without supplier acknowledgement",
    "days_to_ack": "days supplier took to acknowledge",
    "shipped_stage": "shipped so far (0 nothing, 1 part, 2 all)",
    "n_date_changes": "number of date push-outs",
    "total_push_days": "days already pushed out",
    "last_push_days": "size of last push-out (days)",
    "days_since_last_change": "days since last date change",
    "sup_mean_slip_365d": "supplier avg slip last 12m (days)",
    "sup_late_rate_365d": "supplier late rate last 12m",
    "sup_p90_slip_365d": "supplier worst-case (P90) slip last 12m",
    "sup_mean_slip_90d": "supplier avg slip last 90d (days)",
    "sup_n_received_365d": "supplier deliveries in last 12m",
    "sup_trend_90_vs_365": "supplier getting worse (90d vs 12m)",
    "sup_backlog_ratio": "supplier open backlog vs normal",
    "sup_due_month_load": "supplier workload in the due month vs normal",
    "network_backlog_ratio": "total open POs (all suppliers) vs past year",
    "network_slip_90d": "avg slip across all suppliers last 90d",
    "sup_overdue_share": "share of this supplier's open lines that are overdue",
    "sup_pushed_share_30d": "share of this supplier's open lines pushed out in the last 30 days",
    "part_most_overdue_days": "days overdue of this part's oldest open line",
    "part_mean_slip_hist": "this part's historical slip (days)",
    "due_near_lunar_new_year": "due near Lunar New Year",
    "due_near_golden_week": "due near Golden Week",
    "complexity": "part complexity", "is_new_part": "new part number",
    "quoted_lead_days": "quoted lead time (days)", "region": "supplier region",
    "commodity": "commodity", "po_type": "PO type", "due_quarter_end": "due at quarter end",
}


def load_erp(prefix="erp"):
    """prefix='erp' = what the ERP knows today; 'truth' = full history (backtests only)."""
    po = pd.read_csv(DATA_DIR / f"{prefix}_po_lines.csv", parse_dates=DATE_COLS)
    ch = pd.read_csv(DATA_DIR / f"{prefix}_po_changes.csv", parse_dates=["change_date", "new_confirmed_date"])
    parts = pd.read_csv(DATA_DIR / "erp_parts.csv")
    sups = pd.read_csv(DATA_DIR / "erp_suppliers.csv")
    po = po.merge(parts.drop(columns=["supplier_id", "commodity"]), on="part_id") \
           .merge(sups, on="supplier_id")
    po["log_unit_cost"] = np.log1p(po.unit_cost)
    po["po_type"] = "NB"                 # SAP data has several PO types; the demo has one
    po["hist_slip"] = (po.received_date - po.original_promise).dt.days  # NaN while open
    return po, ch


def _supplier_history(po, asof, days):
    win = po[(po.received_date <= asof) & (po.received_date > asof - pd.Timedelta(days=days))]
    g = win.groupby("supplier_id")["hist_slip"]
    late = (win.hist_slip > LATE_THRESHOLD_DAYS).groupby(win.supplier_id).mean()
    return pd.DataFrame({"mean": g.mean(), "late": late,
                         "p90": g.quantile(0.9), "n": g.size()})


def snapshot(po, ch, asof, backlog_history):
    """Feature rows for all PO lines open on `asof`."""
    is_open = (po.created_date <= asof) & (po.received_date.isna() | (po.received_date > asof))
    s = po[is_open].copy()
    s["snapshot_date"] = asof

    # Date changes known on asof -> current confirmed date
    c = ch[(ch.change_date <= asof) & ch.po_line_id.isin(s.po_line_id)].sort_values("change_date")
    agg = c.groupby("po_line_id").agg(n_date_changes=("push_days", "size"),
                                      total_push_days=("push_days", "sum"),
                                      last_push_days=("push_days", "last"),
                                      last_change=("change_date", "last"))
    s = s.merge(agg, left_on="po_line_id", right_index=True, how="left")
    s[["n_date_changes", "total_push_days"]] = s[["n_date_changes", "total_push_days"]].fillna(0)
    s["confirmed_date_asof"] = s.original_promise + pd.to_timedelta(s.total_push_days, unit="D")
    s["days_since_last_change"] = (asof - s.last_change).dt.days

    s["days_to_confirmed_due"] = (s.confirmed_date_asof - asof).dt.days
    s["days_since_created"] = (asof - s.created_date).dt.days
    s["pct_lead_time_elapsed"] = s.days_since_created / s.quoted_lead_days
    acked = s.ack_date.notna() & (s.ack_date <= asof)
    s["is_acked"] = acked.astype(int)
    s["days_to_ack"] = np.where(acked, (s.ack_date - s.created_date).dt.days, np.nan)
    s["days_open_unacked"] = np.where(acked, 0, s.days_since_created)
    # Shipping notices known on asof (SAP data only, the demo has none): 0 = nothing shipped, 1 = part, 2 = all
    s["shipped_stage"] = sum((s[c] <= asof).astype(int) for c in ("first_ship_date", "full_ship_date") if c in s)

    # Supplier performance known on asof
    h365, h90 = _supplier_history(po, asof, 365), _supplier_history(po, asof, 90)
    s["sup_mean_slip_365d"] = s.supplier_id.map(h365["mean"])
    s["sup_late_rate_365d"] = s.supplier_id.map(h365["late"])
    s["sup_p90_slip_365d"] = s.supplier_id.map(h365["p90"])
    s["sup_n_received_365d"] = s.supplier_id.map(h365["n"]).fillna(0)
    s["sup_mean_slip_90d"] = s.supplier_id.map(h90["mean"])
    s["sup_trend_90_vs_365"] = s.sup_mean_slip_90d - s.sup_mean_slip_365d

    # Trouble right now, from the lines that are still open (received lines only show past trouble)
    pushed = c.po_line_id[(c.change_date > asof - pd.Timedelta(days=30)) & (c.push_days > 0)]
    s["sup_overdue_share"] = (s.days_to_confirmed_due < 0).groupby(s.supplier_id).transform("mean")
    s["sup_pushed_share_30d"] = s.po_line_id.isin(pushed).groupby(s.supplier_id).transform("mean")
    s["part_most_overdue_days"] = (-s.groupby("part_id").days_to_confirmed_due.transform("min")).clip(lower=0)

    # Backlog: open lines now vs the supplier's average over the previous 26 snapshots
    open_now = s.groupby("supplier_id").size()
    hist = pd.DataFrame(backlog_history[-26:]) if backlog_history else pd.DataFrame()
    normal = hist.mean() if len(hist) else open_now
    s["sup_backlog_ratio"] = s.supplier_id.map(open_now / normal.reindex(open_now.index).fillna(open_now))
    backlog_history.append(open_now)

    # Market-wide load: total open lines vs the past 52 weeks (captures industry up/down cycles)
    total_hist = [h.sum() for h in backlog_history[-53:-1]]
    s["network_backlog_ratio"] = open_now.sum() / (sum(total_hist) / len(total_hist)) if total_hist else 1.0
    recent = po[(po.received_date <= asof) & (po.received_date > asof - pd.Timedelta(days=90))]
    s["network_slip_90d"] = recent.hist_slip.mean()

    # Supplier workload in the month this line is due vs. its usual month (from POs placed so far)
    placed = po[po.created_date <= asof]
    month = placed.original_promise.dt.year * 12 + placed.original_promise.dt.month
    per_month = placed.groupby([placed.supplier_id, month]).size()
    this_month = asof.year * 12 + asof.month
    past = per_month[per_month.index.get_level_values(1) < this_month]
    usual = past.groupby(level=0).mean()
    due_m = s.confirmed_date_asof.dt.year * 12 + s.confirmed_date_asof.dt.month
    load = per_month.reindex(pd.MultiIndex.from_arrays([s.supplier_id, due_m])).to_numpy()
    s["sup_due_month_load"] = load / s.supplier_id.map(usual).to_numpy()

    # Part-level history
    hp = po[po.received_date <= asof].groupby("part_id")["hist_slip"].agg(["mean", "size"])
    s["part_mean_slip_hist"] = s.part_id.map(hp["mean"])
    s["part_n_received"] = s.part_id.map(hp["size"]).fillna(0)

    # Calendar around the confirmed due date
    due = s.confirmed_date_asof
    s["due_near_lunar_new_year"] = 0
    for d in LUNAR_NEW_YEAR:
        s.loc[(due >= d - pd.Timedelta(days=10)) & (due <= d + pd.Timedelta(days=25)),
              "due_near_lunar_new_year"] = 1
    md = due.dt.month * 100 + due.dt.day
    s["due_near_golden_week"] = ((md >= 422) & (md <= 515)).astype(int)
    s["due_quarter_end"] = (due.dt.month.isin([3, 6, 9, 12]) & (due.dt.day >= 15)).astype(int)
    s["due_month"] = due.dt.month

    # Label (NaN if the part has not arrived yet in the ERP)
    s["slip_vs_confirmed"] = (s.received_date - s.confirmed_date_asof).dt.days
    s["is_late"] = (s.slip_vs_confirmed > LATE_THRESHOLD_DAYS).astype(float).where(
        s.slip_vs_confirmed.notna())
    for col in ["is_new_part", "single_source"]:
        s[col] = s[col].astype(int)
    return s


# Limits for one delivery in the supplier, part and market averages (days early / late). Without them a single
# placeholder date in the ERP, such as 31 Dec 2030, would count as "years early" and distort the average.
HIST_SLIP_LIMITS = (-90, 365)

MODEL_COLUMNS = ["po_line_id", "build_id", "part_id", "supplier_id", "qty", "open_qty", "need_date", "received_date",
                 "snapshot_date", "confirmed_date_asof", "slip_vs_confirmed", "is_late"]


def build_snapshots(po, ch, dates, keep_share=1.0, compact=False):
    """One block of rows per date. For large data: keep_share < 1 keeps a fixed random share of the PO
    lines (features are still computed from all lines, and the last date stays complete), and compact
    drops columns the model does not need and stores numbers as 32-bit."""
    po = po.assign(hist_slip=po.hist_slip.clip(*HIST_SLIP_LIMITS))
    backlog_history, frames = [], []
    for d in dates:
        s = snapshot(po, ch, d, backlog_history)
        if keep_share < 1 and d != dates[-1]:
            s = s[pd.util.hash_pandas_object(s.po_line_id, index=False).to_numpy() % 10_000 < keep_share * 10_000]
        if compact:
            s = s[[c for c in s.columns if c in MODEL_COLUMNS or c in FEATURES]]
            s = s.astype({c: "float32" for c in NUMERIC_FEATURES})
        frames.append(s)
    snaps = pd.concat(frames, ignore_index=True)
    for c in CATEGORICAL_FEATURES:
        snaps[c] = snaps[c].astype("category")
    return snaps
