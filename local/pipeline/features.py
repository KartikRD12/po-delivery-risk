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
MONTHS = ["January", "February", "March", "April", "May", "June", "July", "August", "September", "October", "November",
          "December"]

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

NO_DELIVERY = "no delivery from this supplier in the last {} months"
# The "why" column in the words of a buyer. "a|b": b is shown if the value is missing; "a|b|c": c if it is 0.
# A list holds one text per value (0, 1, 2 ...). "-" or no text for a missing value: says nothing to a buyer, not shown.
READABLE = {
    "days_to_confirmed_due": "due in {:.0f} days",
    "days_since_created": "PO is {:.0f} days old",
    "pct_lead_time_elapsed": "{:.0%} of the lead time has passed",
    "quoted_lead_days": "planned lead time is {:.0f} days|planned lead time is unknown",
    "is_acked": ["no supplier confirmation recorded", "-"],
    "days_to_ack": "supplier took {:.0f} days to confirm the PO|no supplier confirmation recorded",
    "days_open_unacked": "no supplier confirmation recorded for {:.0f} days||-",
    "shipped_stage": ["nothing shipped yet", "only a part is shipped", "all shipped"],
    "n_date_changes": "date was changed {:.0f}x so far||still the original date",
    "total_push_days": "date was moved by {:+.0f} days in total||still the original date",
    "last_push_days": "last date change was {:+.0f} days|still the original date",
    "days_since_last_change": "last date change was {:.0f} days ago|still the original date",
    "sup_mean_slip_365d": "supplier is {:.0f} days late on average (12 months)|" + NO_DELIVERY.format(12),
    "sup_late_rate_365d": "supplier was late in {:.0%} of its deliveries (12 months)|" + NO_DELIVERY.format(12),
    "sup_p90_slip_365d": "1 of 10 deliveries of this supplier comes {:.0f} or more days late|" + NO_DELIVERY.format(12),
    "sup_n_received_365d": "supplier made {:.0f} deliveries in the last 12 months||" + NO_DELIVERY.format(12),
    "sup_mean_slip_90d": "supplier is {:.0f} days late on average (3 months)|" + NO_DELIVERY.format(3),
    "sup_trend_90_vs_365": "average delay of this supplier changed by {:+.0f} days lately|" + NO_DELIVERY.format(3),
    "sup_backlog_ratio": "supplier has {:.1f}x its usual number of open lines",
    "sup_due_month_load": "supplier has {:.1f}x its usual workload in the due month|supplier is new, no usual workload yet",
    "network_backlog_ratio": "all suppliers together have {:.1f}x the usual number of open lines",
    "network_slip_90d": "all suppliers together are {:.0f} days late on average (3 months)",
    "sup_overdue_share": "{:.0%} of this supplier's open lines are overdue",
    "sup_pushed_share_30d": "{:.0%} of this supplier's open lines were moved to a later date in the last 30 days",
    "part_most_overdue_days": "another PO of this part is {:.0f} days overdue||-",
    "part_mean_slip_hist": "this part came {:.0f} days late on average so far|this part was never received before",
    "part_n_received": "this part was received {:.0f}x so far||this part was never received before",
    "complexity": "part complexity is {:.0%}",
    "is_new_part": ["-", "new part number"],
    "single_source": ["-", "only one supplier for this part"],
    "log_unit_cost": "unit price is about ${:,.0f}|unit price is unknown",
    "qty": "quantity is {:,.0f}",
    "due_near_lunar_new_year": ["-", "due near Lunar New Year"],
    "due_near_golden_week": ["-", "due near Golden Week"],
    "due_quarter_end": ["-", "due at quarter end"],
    "due_month": ["-"] + [f"due in {month}" for month in MONTHS],
    "region": "supplier region {} (higher risk)", "commodity": "commodity {} (higher risk)",
    "po_type": "PO type {} (higher risk)",
}


def reason_text(name, value):
    """One model input as a buyer would say it, such as "supplier was late in 87% of its deliveries (12 months)".
    Empty if it says nothing to a buyer, such as "not due at quarter end"."""
    text = READABLE[name]
    if isinstance(value, str):
        return text.format(value)
    if isinstance(text, list):
        return text[int(value)].strip("-")
    text, missing, zero = (text.split("|") + ["", ""])[:3]
    if np.isnan(value):
        return missing
    if value == 0 and zero:
        return zero.strip("-")
    if name == "log_unit_cost":
        value = np.expm1(value)
    if value < 0 and "days late on average" in text:
        text, value = text.replace("days late", "days early"), -value
    return text.format(value)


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
