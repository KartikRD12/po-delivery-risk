# Databricks notebook source
# MAGIC %md
# MAGIC # PO delivery risk (+ optional clear-to-build) on SAP ECC (Databricks)
# MAGIC
# MAGIC This notebook runs the same method as `local/run_all.py`, but on **real SAP ECC tables** instead of
# MAGIC synthetic data. It reuses the code in `local/pipeline/` unchanged:
# MAGIC
# MAGIC | Step | What happens | Code |
# MAGIC |---|---|---|
# MAGIC | 1 | Read SAP tables from the `rd_ecc` schema with Spark | this notebook |
# MAGIC | 2 | Rebuild PO schedule lines, date-change history, receipts, builds, requirements, stock | this notebook |
# MAGIC | 3 | Weekly point-in-time snapshots | `local/pipeline/features.py` |
# MAGIC | 4 | Models for "more than 7 / 30 days late" and the delay range, tested on past quarters | `local/pipeline/train_po_model.py` |
# MAGIC | 5 | **Watch list for buyers** (use case 1) | `local/pipeline/train_po_model.py` |
# MAGIC | 6 | Optional: Monte Carlo clear-to-build + value at risk (use case 2) | `local/pipeline/clear_to_build.py` |
# MAGIC | 7 | Save results as Delta tables + MLflow run, one table with totals to share | this notebook |
# MAGIC
# MAGIC **SAP tables used** (ECC standard names): EKKO, EKPO, EKET, EKES, EKBE, CDHDR, CDPOS, LFA1, MARA,
# MAGIC MARC, EINA, EINE. Use case 2 also reads MARD, MBEW, EORD, AUFK, AFKO, AFPO, RESB. Optional: T024 (names of
# MAGIC the buyer groups), T001K, T001, TCURX (currency).
# MAGIC
# MAGIC **How to run:** put the whole repo in a Databricks Git folder, open `dbx/sap_ecc_databricks.py`,
# MAGIC attach serverless compute or a single-user cluster (Runtime ML 15.4 LTS or newer), check `MY_SCHEMA` and
# MAGIC `MY_PLANTS` below, then **Run all**.
# MAGIC
# MAGIC **Past as-of dates:** the PO model can be replayed for any past date, because SAP keeps dated
# MAGIC history for POs. The clear-to-build part cannot: stock, requirements and production orders only
# MAGIC show today's state. With `simulate_builds` = `auto` it is skipped for past dates; `yes` is only
# MAGIC right when the `rd_ecc` tables are themselves a copy from that date.

# COMMAND ----------

# Install only what this compute is missing (no restart needed, also works on serverless)
import importlib.util
import subprocess
import sys

NEEDED = {"lightgbm": "lightgbm>=4.7", "sklearn": "scikit-learn", "scipy": "scipy", "joblib": "joblib"}
missing = [pkg for module, pkg in NEEDED.items() if importlib.util.find_spec(module) is None]
if missing:
    print("installing", missing)
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", *missing])
    importlib.invalidate_caches()

# COMMAND ----------

# MAGIC %md
# MAGIC ## 0. Settings

# COMMAND ----------

# Your settings: change them here. (Leave the fields output_schema and plants in the notebook's panel empty: a value there wins)
MY_SCHEMA = "prd.ud_gsco"      # the result tables are saved here; "none" = only show the results
MY_PLANTS = "4070"             # several plants: separate them with commas; "all" = every plant

dbutils.widgets.text("catalog", "", "Unity Catalog catalog (blank = default)")
dbutils.widgets.text("sap_schema", "prd.rd_ecc", "SAP ECC schema (or catalog.schema)")
dbutils.widgets.text("output_schema", "", "Schema or catalog.schema for the result tables (blank = MY_SCHEMA)")
dbutils.widgets.text("sap_client", "", "SAP client MANDT (blank = no filter)")
dbutils.widgets.text("plants", "", "Plants WERKS, comma-separated (blank = MY_PLANTS)")
dbutils.widgets.text("as_of_date", "", "As-of date YYYY-MM-DD (blank = today)")
dbutils.widgets.text("lookback_years", "3", "Years of PO history to use")
dbutils.widgets.text("horizon_weeks", "12", "Clear-to-build horizon (weeks)")
dbutils.widgets.text("n_sims", "2000", "Monte Carlo runs")
dbutils.widgets.text("max_training_rows", "500000", "Snapshot rows to keep (lower = less memory)")
dbutils.widgets.text("simulate_builds", "no", "Use case 2, clear-to-build: no / auto (only if as-of is current) / yes")
dbutils.widgets.text("confirmation_types", "AB,LA", "Supplier confirmation types to use (EKES-EBTYP)")
dbutils.widgets.text("fx_to_usd", "", "Currency rates to USD, e.g. EUR:1.08,JPY:0.0067")
dbutils.widgets.text("dead_po_days", "180", "Ignore PO lines never received this many days after due")

# COMMAND ----------

import os
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from pyspark.sql import functions as F, types as T

CATALOG = dbutils.widgets.get("catalog").strip()
SAP_SCHEMA = dbutils.widgets.get("sap_schema").strip() or "prd.rd_ecc"
OUTPUT_SCHEMA = dbutils.widgets.get("output_schema").strip() or MY_SCHEMA
SAP_CLIENT = dbutils.widgets.get("sap_client").strip()
PLANTS = [p.strip() for p in (dbutils.widgets.get("plants").strip() or MY_PLANTS).split(",") if p.strip()]
LOOKBACK_YEARS = int(dbutils.widgets.get("lookback_years") or 3)
HORIZON_WEEKS = int(dbutils.widgets.get("horizon_weeks") or 12)
N_SIMS = int(dbutils.widgets.get("n_sims") or 2000)

as_of_text = dbutils.widgets.get("as_of_date").strip()
RUN_DAY = pd.Timestamp.today().normalize()
AS_OF = pd.Timestamp(as_of_text) if as_of_text else RUN_DAY   # weekly snapshots count back from here
if AS_OF > RUN_DAY:
    raise ValueError("as_of_date is in the future.")
SIM_MODE = dbutils.widgets.get("simulate_builds").strip().lower() or "no"
if SIM_MODE not in {"auto", "yes", "no"}:
    raise ValueError("simulate_builds must be auto, yes or no.")
SIMULATE = SIM_MODE == "yes" or (SIM_MODE == "auto" and (RUN_DAY - AS_OF).days <= 1)
FX = {"USD": 1.0, **{k.strip().upper(): float(v) for k, v in
                     (x.split(":") for x in dbutils.widgets.get("fx_to_usd").split(",") if x.strip())}}
CONF_TYPES = [t.strip().upper() for t in dbutils.widgets.get("confirmation_types").split(",") if t.strip()]
MAX_ROWS = int(dbutils.widgets.get("max_training_rows") or 500_000)
MAX_PO_LINES = 3_000_000                      # stop with a clear message instead of running out of memory
DEAD_PO_DAYS = int(dbutils.widgets.get("dead_po_days") or 180)
HIST_START = AS_OF - pd.DateOffset(years=LOOKBACK_YEARS)
OUTPUT_SCHEMA = "" if OUTPUT_SCHEMA.lower() == "none" else OUTPUT_SCHEMA
PLANTS = [] if [p.lower() for p in PLANTS] == ["all"] else PLANTS


def full_name(schema):     # "schema" -> "catalog.schema" when a catalog is set
    return f"{CATALOG}.{schema}" if CATALOG and schema and "." not in schema else schema


# The notebook creates these tables in MY_SCHEMA. po_watch_list, po_risk_scores and the last two hold suppliers, parts, PO
# numbers or values: keep them inside the company. To pass results on, use po_results_to_share (totals only).
RESULT_TABLES = ["po_watch_list", "po_risk_scores", "po_watch_list_test", "po_train_vs_test", "po_chance_check", "po_on_time",
                 "po_model_metrics", "po_model_backtest", "po_model_by_timing", "po_model_monitoring", "po_results_to_share",
                 "build_risk", "expedite_list"]                   # the last two only with use case 2
SRC, OUT = full_name(SAP_SCHEMA), full_name(OUTPUT_SCHEMA)
if OUT:      # find out now, not after half an hour, whether the results can be saved
    if OUT.split(".")[-1].lower() == SRC.split(".")[-1].lower():
        raise ValueError("MY_SCHEMA must be a schema of your own, never the SAP schema.")
    try:
        spark.range(1).write.format("delta").mode("overwrite").saveAsTable(f"{OUT}.po_risk_write_test")
        spark.sql(f"DROP TABLE {OUT}.po_risk_write_test")
    except Exception as exc:
        raise RuntimeError(f"Cannot save results in {OUT}: check that this schema exists and that you may create "
                           "tables there, or set MY_SCHEMA to \"none\" to only show the results.") from exc
    others = [t for t in RESULT_TABLES if spark.catalog.tableExists(f"{OUT}.{t}")
              and not {"as_of_date", "plants"} <= {c.lower() for c in spark.table(f"{OUT}.{t}").columns}]
    if others:
        raise ValueError(f"{OUT} already has a table named {', '.join(others)} that is not from this notebook. "
                         "Choose another schema in MY_SCHEMA, so that nothing is overwritten.")
    print(f"Results will be saved in {OUT} as {', '.join(RESULT_TABLES[:-2])}")
else:
    print("Results will only be shown, NOT saved. To save them, stop and fill in MY_SCHEMA first.")

# The code of the model: nothing to fill in here, your settings are above. (Generated from local/pipeline: edit it there.)
import types

PIPELINE = {}
PIPELINE['config'] = r'''"""Fixed settings, shared by the local demo and the Databricks notebook. On Databricks there is nothing to fill in here."""
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"          # local demo only: generated CSVs (gitignored, reproducible from SEED)
OUT_DIR = ROOT / "outputs"        # local demo only: reports committed to the repo

SEED = 42

# Calendar of the local demo. NOT used on Databricks: the notebook counts back from today (or as_of_date)
START = pd.Timestamp("2023-01-02")     # first build week
END = pd.Timestamp("2025-12-29")       # last build week (schedule is known in advance)
TODAY = pd.Timestamp("2025-07-07")     # "now": the ERP only knows what happened before this

# Test quarter of the local demo (time-based, never random). NOT used on Databricks: there it follows from today
TEST_START = pd.Timestamp("2025-01-06")     # training uses only what was known on this day
TEST_END = pd.Timestamp("2025-03-31")       # test labels must be known by TODAY

# Label maturity: learn from a PO snapshot once its due date (as known in that snapshot) is this
# far in the past. Parts still missing by then count as "at least this late". Choosing rows by due
# date, never by arrival, keeps very late parts in the data while using history that is still fresh.
LABEL_MATURITY_DAYS = 45

LATE_THRESHOLD_DAYS = 7      # "late" = arrives > 7 days after the current confirmed date
VERY_LATE_DAYS = 30          # "very late": a second alarm, for when most lines slip a week or more
WATCH_WINDOW = (15, 90)      # buyer watch list: due in 15 to 90 days, so there is still time to act
KITTING_LEAD_DAYS = 7        # parts must be on hand this many days before the build starts
PLANNING_BUFFER_DAYS = 28   # MRP asks suppliers to deliver this many days before the kit date
BUILD_TO_SHIP_DAYS = 21      # build + test time before a tool ships (revenue recognised at ship)

# Use case 2 simulation
HORIZON_WEEKS = 12
N_SIMS = 2000
'''

PIPELINE['features'] = r'''"""Step 2 - Build point-in-time ("as-of") feature snapshots.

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
'''

PIPELINE['train_po_model'] = r'''"""Step 3 - Train and evaluate the PO delivery-risk models (use case 1).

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
'''

PIPELINE['clear_to_build'] = r'''"""Step 4 - Use case 2: clear-to-build and revenue-at-risk simulation.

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
'''

for _name, _code in PIPELINE.items():
    _module = types.ModuleType(_name)
    _module.__file__ = f"/tmp/po_delivery_risk/pipeline/{_name}.py"
    sys.modules[_name] = _module
    exec(compile(_code, f"{_name}.py", "exec"), _module.__dict__)
import config                       # noqa: E402
import features                     # noqa: E402
import train_po_model as tpm        # noqa: E402
import clear_to_build as ctb        # noqa: E402

features.READABLE.update(commodity="material group {} (higher risk)", region="supplier country {} (higher risk)",
                         complexity="price is higher than for {:.0%} of its material group")
print(f"SAP source: {SRC} | as-of {AS_OF.date()} | history from {HIST_START.date()} | "
      f"plants: {PLANTS or 'all'} | output: {OUT or '(not written)'} | clear-to-build: {SIMULATE}")

# COMMAND ----------

# MAGIC %md
# MAGIC ## 1. Read SAP tables
# MAGIC
# MAGIC Helpers handle the usual replication differences: upper/lower-case column names, dates stored
# MAGIC as `YYYYMMDD` strings (with `00000000` for empty) or as real dates, and numbers stored as text.
# MAGIC Filters are pushed down in Spark before anything is converted to pandas.

# COMMAND ----------

def to_spark(pdf):
    """pandas -> Spark with Delta-safe column names. Dates travel as text, so the session time zone
    (some workspaces use names like 'PST' that Python does not know) and empty columns cannot break it."""
    pdf = pdf.copy()
    pdf.columns = [re.sub(r"[^0-9a-zA-Z_]+", "_", str(c)).strip("_").lower() for c in pdf.columns]
    fields, date_cols = [], []
    for c in pdf.columns:
        kind = pdf[c].dtype
        if pd.api.types.is_datetime64_any_dtype(kind):
            date_cols.append(c)
            pdf[c] = pdf[c].dt.strftime("%Y-%m-%d")
        if pd.api.types.is_bool_dtype(kind):
            fields.append(T.StructField(c, T.BooleanType()))
        elif pd.api.types.is_integer_dtype(kind):
            pdf[c] = pdf[c].astype("int64")
            fields.append(T.StructField(c, T.LongType()))
        elif pd.api.types.is_float_dtype(kind):
            pdf[c] = pdf[c].astype("float64")
            fields.append(T.StructField(c, T.DoubleType()))
        else:
            pdf[c] = [None if pd.isna(v) else str(v) for v in pdf[c]]
            fields.append(T.StructField(c, T.StringType()))
    # An empty number must be NULL. Depending on the compute it arrives as NaN, which "is not null" and averages do not skip
    return spark.createDataFrame(pdf, schema=T.StructType(fields)).select(*[
        F.to_date(f.name).alias(f.name) if f.name in date_cols
        else F.nanvl(f.name, F.lit(None).cast("double")).alias(f.name) if f.dataType == T.DoubleType()
        else F.col(f.name) for f in fields])


def show(pdf):
    display(to_spark(pdf.round(3)))


KEY_WIDTH = {"ebeln": 10, "ebelp": 5, "etenr": 4, "etens": 4, "vbeln": 10, "aufnr": 12}


def blank(c):
    return F.coalesce(F.trim(F.col(c)), F.lit("")) == ""


def sap(table, cols, dates=(), numbers=()):
    """Select columns from an SAP table. A column ending in '?' is optional (null if missing)."""
    df = spark.table(f"{SRC}.{table}")
    actual = {c.lower(): c for c in df.columns}
    client = actual.get("mandt") or actual.get("mandant")      # CDHDR/CDPOS call it MANDANT
    if SAP_CLIENT and client:
        df = df.filter(F.col(client) == SAP_CLIENT)
    out = []
    for c in cols:
        optional, name = c.endswith("?"), c.rstrip("?").lower()
        if name in actual:
            col = F.col(actual[name])
            if name not in dates and name not in numbers:
                col = F.trim(col.cast("string"))
            out.append(col.alias(name))
        elif optional:
            out.append(F.lit(None).cast("string").alias(name))
        else:
            raise ValueError(f"Column {table}.{name.upper()} not found in {SRC}.{table}")
    df = df.select(*out)
    for c, n in KEY_WIDTH.items():   # replicated keys sometimes lose leading zeros
        if c in df.columns:
            df = df.withColumn(c, F.when(blank(c), F.col(c)).otherwise(F.lpad(F.col(c), n, "0")))
    for c in dates:
        if isinstance(df.schema[c].dataType, (T.DateType, T.TimestampType)):
            df = df.withColumn(c, F.to_date(c))
        else:  # 'YYYYMMDD' or 'YYYY-MM-DD' text; '00000000' and any other text become null
            text = f"left(replace(left(trim(cast(`{c}` as string)), 10), '-', ''), 8)"
            df = df.withColumn(c, F.to_date(F.expr(
                f"if({text} rlike '^[0-9]{{8}}$', try_to_timestamp({text}, 'yyyyMMdd'), null)")))
        # pandas cannot hold 31.12.9999 ("valid forever"); very early dates are placeholders
        df = df.withColumn(c, F.when(F.col(c) > "2200-12-31", F.to_date(F.lit("2200-12-31")))
                           .when(F.col(c) >= "1900-01-02", F.col(c)))
    for c in numbers:
        df = df.withColumn(c, F.col(c).cast("double"))
    return df




def plant_filter(df, col="werks"):
    return df.filter(F.col(col).isin(PLANTS)) if PLANTS else df


hist_start = F.lit(HIST_START.date())

# --- Purchasing documents ---------------------------------------------------------------
ekko = (sap("EKKO", ["ebeln", "bstyp", "loekz", "lifnr", "reswk?", "ekorg", "aedat", "waers", "bsart?", "ekgrp?"],
            dates=["aedat"])
        .filter((F.col("bstyp") == "F") & blank("loekz"))
        # stock transfer orders have no vendor: use the supplying plant instead
        .withColumn("lifnr", F.when(blank("lifnr"), F.concat(F.lit("PLANT-"), F.col("reswk"))).otherwise(F.col("lifnr")))
        .drop("bstyp", "loekz", "reswk"))
ekpo = plant_filter(
    sap("EKPO", ["ebeln", "ebelp", "loekz", "matnr", "werks", "matkl", "netpr", "peinh",
                 "plifz?", "elikz", "retpo?", "umrez", "umren", "pstyp?", "txz01?"],
        numbers=["netpr", "peinh", "plifz", "umrez", "umren"])
    .filter(blank("loekz") & ~blank("matnr") & blank("retpo")).drop("loekz", "retpo"))   # no returns
eket = (sap("EKET", ["ebeln", "ebelp", "etenr", "eindt", "slfdt?", "menge", "wemng?"],
            dates=["eindt", "slfdt"], numbers=["menge", "wemng"])
        .filter(F.col("menge") > 0))
# Older POs matter only while they are still open: they are supply, even beyond the lookback
po_all_items = ekko.join(ekpo, "ebeln")
old_items = po_all_items.filter((F.col("aedat") < hist_start) & blank("elikz")).select("ebeln", "ebelp")
ekbe_gr = (sap("EKBE", ["ebeln", "ebelp", "vgabe", "budat", "menge", "shkzg"], dates=["budat"], numbers=["menge"])
           .filter(F.col("vgabe") == "1"))
net_gr = (ekbe_gr.join(old_items, ["ebeln", "ebelp"], "left_semi").groupBy("ebeln", "ebelp")
          .agg(F.sum(F.when(F.col("shkzg") == "H", -F.col("menge")).otherwise(F.col("menge"))).alias("net")))
old_open = (eket.join(old_items, ["ebeln", "ebelp"], "left_semi").groupBy("ebeln", "ebelp")
            .agg(F.sum("menge").alias("ordered"), F.max("eindt").alias("due"))
            .join(net_gr, ["ebeln", "ebelp"], "left")
            .filter((F.coalesce("net", F.lit(0.0)) < F.col("ordered") * 0.999)
                    & (F.col("due") >= F.lit((AS_OF - pd.Timedelta(days=DEAD_PO_DAYS + 365)).date())))
            .select("ebeln", "ebelp"))
po_items = (po_all_items.filter(F.col("aedat") >= hist_start)
            .unionByName(po_all_items.filter(F.col("aedat") < hist_start).join(old_open, ["ebeln", "ebelp"], "left_semi")))
lines_sp = po_items.join(eket, ["ebeln", "ebelp"])

conf_types_sp = (sap("EKES", ["ebeln", "ebelp", "ebtyp"]).join(po_items.select("ebeln", "ebelp"), ["ebeln", "ebelp"], "left_semi")
                 .groupBy("ebtyp").count())
# Deleted PO lines are not loaded, so the tests below do not know them. How many are there?
year_ago = AS_OF - pd.DateOffset(years=1)
created_sp = (sap("EKKO", ["ebeln", "bstyp", "loekz", "aedat"], dates=["aedat"])
              .filter((F.col("bstyp") == "F") & F.col("aedat").between(
                  F.lit((year_ago - pd.DateOffset(years=1)).date()), F.lit(year_ago.date())))
              .select("ebeln", blank("loekz").alias("po_ok"))
              .join(plant_filter(sap("EKPO", ["ebeln", "loekz", "matnr", "werks", "retpo?"]))
                    .filter(~blank("matnr") & blank("retpo")).select("ebeln", blank("loekz").alias("line_ok")), "ebeln"))
n_created, n_deleted = created_sp.agg(F.count("*"), F.sum(F.when(F.col("po_ok") & F.col("line_ok"), 0).otherwise(1))).first()
print(f"PO lines deleted or blocked after they were created: {(n_deleted or 0) / max(n_created, 1):.1%} of {n_created:,} "
      "lines created 1 to 2 years ago. They are not in the tests.")

# Supplier confirmations (AB = order acknowledgement, LA = shipping notification / inbound delivery)
ekes_sp = (sap("EKES", ["ebeln", "ebelp", "etens", "ebtyp", "eindt", "menge", "erdat", "vbeln?", "loekz?"],
               dates=["eindt", "erdat"], numbers=["menge"])
           .filter(F.col("ebtyp").isin(CONF_TYPES) & (F.col("menge") > 0) & blank("loekz")).drop("loekz")
           .join(po_items.select("ebeln", "ebelp"), ["ebeln", "ebelp"], "left_semi"))

# Goods receipts (PO history, transaction type 1 = goods receipt)
ekbe_sp = (ekbe_gr.join(po_items.select("ebeln", "ebelp"), ["ebeln", "ebelp"], "left_semi")
           .groupBy("ebeln", "ebelp", "budat", "shkzg").agg(F.sum("menge").alias("menge")))

# Change documents for delivery dates: EKET-EINDT (requested), EKES-EINDT (confirmed) and LIKP-LFDAT
# (the inbound delivery behind a shipping notice: its changes are logged there, not in the PO)
cdhdr = (sap("CDHDR", ["objectclas", "objectid", "changenr", "udate"], dates=["udate"])
         .filter(F.col("objectclas").isin("EINKBELEG", "LIEFERUNG") & (F.col("udate") >= hist_start)))
cdpos = (sap("CDPOS", ["objectclas", "objectid", "changenr", "tabname", "tabkey", "fname",
                       "value_new", "value_old"], dates=["value_new", "value_old"])
         .filter(((F.col("objectclas") == "EINKBELEG") & F.col("tabname").isin("EKET", "EKES") & (F.col("fname") == "EINDT"))
                 | ((F.col("objectclas") == "LIEFERUNG") & (F.col("tabname") == "LIKP") & (F.col("fname") == "LFDAT"))))
# TABKEY = MANDT(3) + EBELN(10) + EBELP(5) + ETENR/ETENS(4), or MANDT(3) + VBELN(10)
is_po = F.col("objectclas") == "EINKBELEG"
targets = (po_items.select(F.lit("EINKBELEG").alias("objectclas"), F.col("ebeln").alias("doc"), F.col("ebelp").alias("doc_item"),
                           "ebeln", "ebelp", F.lit("").alias("etens"))
           .unionByName(ekes_sp.filter(~blank("vbeln")).select(
               F.lit("LIEFERUNG").alias("objectclas"), F.col("vbeln").alias("doc"), F.lit("").alias("doc_item"),
               "ebeln", "ebelp", "etens")))
changes_sp = (cdpos.join(cdhdr, ["objectclas", "objectid", "changenr"])
              .withColumn("doc", F.substring("tabkey", 4, 10))
              .withColumn("doc_item", F.when(is_po, F.substring("tabkey", 14, 5)).otherwise(""))
              .withColumn("line_no", F.substring("tabkey", 19, 4))
              .join(targets, ["objectclas", "doc", "doc_item"])
              .select(F.concat_ws("-", "ebeln", "ebelp", F.when(is_po, F.col("line_no")).otherwise(F.col("etens"))).alias("key"),
                      F.when(F.col("tabname") == "EKET", 0).when(F.col("tabname") == "EKES", 1).otherwise(2).alias("source"),
                      "udate", F.expr("try_cast(changenr as bigint)").alias("changenr"), "value_new", "value_old"))

# --- Production orders (builds) and their open component requirements, planning window only ----------
# Not a build any more: deleted, technically completed (IDAT2 filled) or fully delivered orders
aufk = plant_filter(sap("AUFK", ["aufnr", "autyp", "werks", "loekz", "idat2?"], dates=["idat2"])
                    .filter((F.col("autyp") == "10") & blank("loekz")
                            & (F.col("idat2").isNull() | (F.col("idat2") > F.lit(AS_OF.date()))))).drop("idat2")
kit_lead = pd.Timedelta(days=config.KITTING_LEAD_DAYS)
afko = (sap("AFKO", ["aufnr", "gstrp"], dates=["gstrp"])
        .filter(F.col("gstrp").between(F.lit((AS_OF - pd.Timedelta(days=60) + kit_lead).date()),
                                       F.lit((AS_OF + pd.Timedelta(weeks=HORIZON_WEEKS) + kit_lead).date()))))
afpo = (sap("AFPO", ["aufnr", "matnr", "psmng", "elikz", "wemng?"], numbers=["psmng", "wemng"])
        .filter(blank("elikz") & (F.coalesce("wemng", F.lit(0.0)) < F.col("psmng"))))
orders_sp = (aufk.join(afko, "aufnr").join(afpo, "aufnr")
             .select("aufnr", "werks", "gstrp", F.col("matnr").alias("tool_matnr"), "psmng"))
# BDTER = the day SAP needs this part (parts used late in the build are needed later than the order start)
resb = (sap("RESB", ["aufnr", "matnr", "werks", "bdter?", "bdmng", "enmng", "xloek", "kzear",
                     "dumps?", "schgt?"], dates=["bdter"], numbers=["bdmng", "enmng"])
        .filter(blank("xloek") & blank("kzear") & blank("dumps") & blank("schgt") & ~blank("aufnr") & ~blank("matnr"))
        .withColumn("qty", F.col("bdmng") - F.coalesce("enmng", F.lit(0.0))).filter(F.col("qty") > 0)
        .join(orders_sp.select("aufnr"), "aufnr", "left_semi")
        .groupBy("aufnr", "matnr", "werks").agg(F.sum("qty").alias("qty"), F.min("bdter").alias("bdter")))

# --- Master data, only for materials and vendors that appear above ------------------------------
bought = po_items.select("matnr").distinct()
parts_used = (bought.unionByName(resb.select("matnr")).distinct()) if SIMULATE else bought
po_vendors = po_items.select("lifnr").distinct()
lfa1 = sap("LFA1", ["lifnr", "land1", "name1?"]).join(po_vendors, "lifnr", "left_semi")
mara = sap("MARA", ["matnr", "matkl", "ersda"], dates=["ersda"]).join(parts_used, "matnr", "left_semi")
marc = (plant_filter(sap("MARC", ["matnr", "werks", "plifz", "beskz"], numbers=["plifz"]))
        .join(parts_used, "matnr", "left_semi"))
eina = (sap("EINA", ["infnr", "matnr", "lifnr", "loekz"]).filter(blank("loekz")).drop("loekz")
        .join(bought, "matnr", "left_semi"))
pairs = po_items.select("matnr", "lifnr", "ekorg").distinct()
eine = sap("EINE", ["infnr", "ekorg", "werks", "aplfz"], numbers=["aplfz"])
if PLANTS:
    eine = eine.filter(blank("werks") | F.col("werks").isin(PLANTS))
# Only needed for the build simulation
mard = plant_filter(sap("MARD", ["matnr", "werks", "labst"], numbers=["labst"])).join(
    resb.select("matnr").distinct(), "matnr", "left_semi")
mbew = plant_filter(sap("MBEW", ["matnr", "bwkey", "vprsv", "verpr", "stprs", "peinh"],
                        numbers=["verpr", "stprs", "peinh"]), "bwkey").join(
    orders_sp.select(F.col("tool_matnr").alias("matnr")).distinct(), "matnr", "left_semi")
eord = plant_filter(sap("EORD", ["matnr", "werks", "lifnr", "flifn", "vdatu", "bdatu"], dates=["vdatu", "bdatu"])).join(
    resb.select("matnr").distinct(), "matnr", "left_semi")

# COMMAND ----------

# Bring the (filtered) data to the driver as pandas. Each table is reported, so a problem is easy to place.
import time


def to_pd(df):
    return df.toPandas()


def as_dates(days):            # day numbers (days since 1970, empty = no date) -> dates
    days = pd.to_numeric(days).to_numpy(dtype="float64")
    out, ok = np.full(len(days), np.datetime64("NaT"), dtype="datetime64[D]"), ~np.isnan(days)
    out[ok] = days[ok].astype("int64").astype("datetime64[D]")
    return out.astype("datetime64[ns]")


def load(name, df):
    print(f"loading {name:<22}", end=" ", flush=True)
    start = time.time()
    dates = [f.name for f in df.schema.fields if isinstance(f.dataType, T.DateType)]
    for c in dates:            # dates travel as numbers: less memory, and no time zone can shift them
        df = df.withColumn(c, F.expr(f"unix_date({c})"))
    pdf = to_pd(df)
    for c in dates:
        pdf[c] = as_dates(pdf[c])
    print(f"{len(pdf):>10,} rows {pdf.memory_usage(deep=True).sum() / 1e6:>7,.0f} MB {time.time() - start:>5.0f} s", flush=True)
    return pdf


def load_if_simulating(name, df):
    return load(name, df) if SIMULATE else pd.DataFrame(columns=df.columns)


n_lines = lines_sp.count()
print(f"PO schedule lines to load: {n_lines:,}")
if n_lines == 0:
    raise ValueError("No purchase orders found: check sap_schema, sap_client, plants and lookback_years.")
if n_lines > MAX_PO_LINES:
    raise ValueError(f"{n_lines:,} PO lines is too much for one notebook: choose fewer plants or lookback_years.")
deleted = [f"{t}.{c}" for t in ("EKKO", "EKES", "EKBE") for c in spark.table(f"{SRC}.{t}").columns
           if re.search(r"delet|operation|changemode|opflag", c, re.I)]
if deleted:
    print(f"NOTE: these columns may mark rows that were deleted in SAP, and they are not filtered: {deleted}")
lines = load("PO lines", lines_sp)
found = {str(t): n for t, n in to_pd(conf_types_sp).itertuples(index=False)}
print(f"confirmation types in EKES for these POs: {found or 'none'} | used: {CONF_TYPES}")
ekes = load("confirmations", ekes_sp.drop("vbeln"))
ekbe = load("goods receipts", ekbe_sp)
cd = load("date changes", changes_sp)
vendors = load("vendors", lfa1)
mat = load("materials", mara)
plant_mat = load("material/plant", marc)
info_sp = eina.join(eine, "infnr")
info = load("info records", info_sp.join(pairs, ["matnr", "lifnr", "ekorg"], "left_semi")
            .groupBy("matnr", "lifnr", "ekorg", "werks").agg(F.max("aplfz").alias("aplfz")))
vendor_count = load("vendors per material", info_sp.groupBy("matnr").agg(F.countDistinct("lifnr").alias("n")))
stock = load_if_simulating("stock", mard.groupBy("matnr", "werks").agg(F.sum("labst").alias("labst")))
source_list = load_if_simulating("source list", eord)
valuation = load_if_simulating("tool prices", mbew)
orders = load_if_simulating("production orders", orders_sp)
reqs = load_if_simulating("requirements", resb)

buyer_names, currency_of_plant = {}, {}
try:   # EKKO-EKGRP -> name of the buyer group
    buyer_names = dict(to_pd(sap("T024", ["ekgrp", "eknam"])).itertuples(index=False))
except Exception as exc:
    print(f"NOTE: T024 not readable ({type(exc).__name__}): buyer groups are shown without their name.")
try:   # valuation area -> company code -> currency (MBEW prices are in this currency)
    currency_of_plant = dict(to_pd(sap("T001K", ["bwkey", "bukrs"]).join(sap("T001", ["bukrs", "waers"]), "bukrs")
                                   .select("bwkey", "waers")).itertuples(index=False))
except Exception as exc:
    print(f"NOTE: T001K/T001 not readable ({type(exc).__name__}): plant valuation prices assumed to be in USD.")
try:   # SAP stores currencies without 2 decimals (e.g. JPY, KRW) shifted: TCURX holds the exception list
    decimals = dict(to_pd(sap("TCURX", ["currkey", "currdec"], numbers=["currdec"])).itertuples(index=False))
except Exception as exc:
    print(f"NOTE: TCURX not readable ({type(exc).__name__}): assuming 0 decimals for JPY and KRW.")
    decimals = {"JPY": 0, "KRW": 0}

copies = lines.duplicated(["ebeln", "ebelp", "etenr"]).sum(), ekes.duplicated(["ebeln", "ebelp", "etens"]).sum()
if any(copies):
    print(f"WARNING: {copies[0]:,} PO lines and {copies[1]:,} confirmations are in the SAP copy more than once. The extra "
          "rows are ignored here, but receipts may be counted twice: check sap_client and the replication.")
    lines, ekes = lines.drop_duplicates(["ebeln", "ebelp", "etenr"]), ekes.drop_duplicates(["ebeln", "ebelp", "etens"])
EKET, EKES, LIKP = 0, 1, 2      # where a date change was logged
found = cd.source.value_counts()
print(f"date changes: {found.get(EKET, 0):,} of requested dates (EKET), {found.get(EKES, 0):,} of confirmations (EKES), "
      f"{found.get(LIKP, 0):,} of inbound deliveries (LIKP)")
if (ekes.ebtyp == "LA").any() and not found.get(LIKP, 0):
    print("NOTE: no change log for inbound deliveries. The date of a shipping notice is then its latest value, also "
          "in the past, which makes the test scores look a little too good.")
# Is the SAP copy up to date? If it stopped weeks ago, every PO due since then would look late by mistake
last_entry = {name: days[days <= AS_OF].max() for name, days in
              {"goods receipt": ekbe.budat, "PO": lines.aedat, "date change": cd.udate}.items()}
copy_age = (AS_OF - last_entry["goods receipt"]).days
print("newest entries in the SAP copy: " + ", ".join(f"{name} {str(day)[:10]}" for name, day in last_entry.items()))
if not copy_age <= 7:
    print("WARNING: the SAP copy has no goods receipt in the last 7 days. If it stopped, every PO due since then looks late. "
          "Check the replication, or set as_of_date to the day of the newest receipt.")

# COMMAND ----------

# MAGIC %md
# MAGIC ## 2. Rebuild PO lines, date history and receipts
# MAGIC
# MAGIC * **Grain:** one row per PO schedule line (EBELN + EBELP + ETENR).
# MAGIC * **Original promise:** the first requested date (first EKET-EINDT in the change documents, or today's
# MAGIC   EKET-EINDT if it never changed). For POs older than the history window: EKET-SLFDT.
# MAGIC * **Expected date over time:** the day the **full** quantity should have arrived, as known on that day.
# MAGIC   Shipped in full: the latest date of the shipping notices (EKES) that cover the ordered quantity; when
# MAGIC   there are more notices than needed, the newest count. Shipped in part: the rest is still due on the
# MAGIC   acknowledged date, or else on the requested date (EKET-EINDT with its change history). Every change
# MAGIC   becomes a row in the change table the snapshots replay.
# MAGIC * **Receipt date:** goods receipts (EKBE) are matched to schedule lines by quantity, the earliest
# MAGIC   requested date first; a line counts as received when cumulative GR quantity covers it.
# MAGIC   Reversed receipts do not count. Items closed with "delivery completed" (ELIKZ) take their last
# MAGIC   GR date. What is still to come on a partly received line is kept as its open quantity.
# MAGIC * **Units:** order quantities are converted to the base unit (EKPO-UMREZ/UMREN), the unit of stock
# MAGIC   and requirements.
# MAGIC * **Dead lines:** never received `dead_po_days` after their due date = treated as cancelled.

# COMMAND ----------


lines["item"] = lines.ebeln + "-" + lines.ebelp
lines["po_line_id"] = lines.item + "-" + lines.etenr
to_base = (lines.umrez / lines.umren).where((lines.umrez > 0) & (lines.umren > 0), 1.0)
lines["to_base"] = to_base
lines = lines.sort_values(["item", "eindt", "etenr"]).reset_index(drop=True)      # earliest date is delivered first
lines["cum_end"] = lines.groupby("item").menge.cumsum()

cd = cd.sort_values(["udate", "changenr"], ignore_index=True)


def lookup(keys, values):
    """keys.map(values), but also safe when `values` is empty (newer pandas fails on empty dates)."""
    return pd.Series(values.reindex(keys).to_numpy(), index=keys.index)


# Below, `line` is the row number in `lines` and `conf_no` the row number in `conf`: numbers instead of long
# text keys keep millions of changes small and fast.
# Requested date over time: creation -> logged changes -> today's date in EKET
is_old = lines.aedat < HIST_START                       # its earlier changes are not in the log we read
eket_cd = cd[(cd.source == EKET) & cd.value_new.notna()]
eket_cd = eket_cd.assign(line=pd.Index(lines.po_line_id).get_indexer(eket_cd.key))[["line", "udate", "value_old", "value_new"]]
eket_cd = eket_cd[eket_cd.line >= 0]
by_line = eket_cd.groupby("line")
first_req = by_line.value_old.first().reindex(lines.index).fillna(lines.eindt)
last_req = by_line.value_new.last().reindex(lines.index).fillna(first_req)
last_log = by_line.udate.last().reindex(lines.index)
lines["date_changed"] = last_log.notna()
lines["original_promise"] = lines.slfdt.where(is_old).fillna(first_req)
gap = (last_req != lines.eindt) & lines.eindt.notna()   # the log misses a change: end at the date SAP shows today
print(f"requested dates rebuilt from the change log match EKET for {1 - gap.mean():.1%} of the lines (the rest is corrected)")
req_events = pd.concat([
    pd.DataFrame({"line": lines.index, "t": lines.aedat, "value": lines.original_promise}),
    pd.DataFrame({"line": lines.index, "t": HIST_START, "value": first_req})[is_old],
    eket_cd[["line", "udate", "value_new"]].rename(columns={"udate": "t", "value_new": "value"}),
    pd.DataFrame({"line": lines.index, "t": last_log, "value": lines.eindt})[gap],
], ignore_index=True).assign(kind=0, shipped=0, conf_no=-1, qty=0.0)

# Confirmations: initial date (first VALUE_OLD if the record was changed) + later changes
lines["item_no"], items = pd.factorize(lines.item)
conf = ekes.assign(item_no=pd.Index(items).get_indexer(ekes.ebeln + "-" + ekes.ebelp), shipped=(ekes.ebtyp == "LA").astype(int))
conf = conf[conf.item_no >= 0].sort_values(["item_no", "etens"], ignore_index=True)
conf_cd = cd[(cd.source != EKET) & cd.value_new.notna()]
conf_cd = conf_cd.assign(conf_no=pd.Index(conf.ebeln + "-" + conf.ebelp + "-" + conf.etens).get_indexer(conf_cd.key))
conf_cd = conf_cd.loc[conf_cd.conf_no >= 0, ["conf_no", "udate", "value_old", "value_new"]]
by_conf = conf_cd.groupby("conf_no")
conf["initial"] = by_conf.value_old.first().reindex(conf.index).fillna(conf.eindt)
last_value = by_conf.value_new.last().reindex(conf.index).fillna(conf.initial)
fix = (last_value != conf.eindt) & conf.eindt.notna()   # as above: always end at the date SAP shows today
conf_cd = pd.concat([conf_cd.drop(columns="value_old"), pd.DataFrame({
    "conf_no": conf.index, "udate": by_conf.udate.last().reindex(conf.index), "value_new": conf.eindt})[fix]], ignore_index=True)
del cd, ekes, by_line, by_conf
conf = conf[["item_no", "shipped", "menge", "erdat", "initial", "eindt"]]


def match_confirmations(c):
    """Which confirmation covers which schedule line, first-in-first-out by quantity. One notice can cover
    several lines, and a line shipped in parts has several notices. Returns line, confirmation, quantity."""
    c = pd.DataFrame({"item_no": c.item_no, "conf_no": c.index, "conf_qty": c.menge, "end": c.groupby("item_no").menge.cumsum().round(3)})
    r = lines[lines.item_no.isin(c.item_no)]
    r = pd.DataFrame({"item_no": r.item_no, "line": r.index, "line_qty": r.menge, "end": r.cum_end.round(3)})
    cuts = pd.concat([c[["item_no", "end"]], r[["item_no", "end"]]]).drop_duplicates().sort_values(["item_no", "end"])
    cuts["qty"] = cuts.end - cuts.groupby("item_no").end.shift().fillna(0)
    m = pd.merge_asof(cuts.sort_values("end"), c.sort_values("end"), on="end", by="item_no", direction="forward").dropna(subset=["conf_no"])
    m = pd.merge_asof(m, r.sort_values("end"), on="end", by="item_no", direction="forward")
    last = r.drop_duplicates("item_no", keep="last").set_index("item_no")       # shipped more than ordered: last line
    m["line"], m["line_qty"] = m.line.fillna(m.item_no.map(last.line)), m.line_qty.fillna(m.item_no.map(last.line_qty))
    m = m[m.qty >= 0.001 * np.minimum(m.line_qty, m.conf_qty)].astype({"line": "int64", "conf_no": "int64"})   # not rounding dust
    return m.groupby(["line", "conf_no"], as_index=False).qty.sum()


pairs = pd.concat([match_confirmations(conf[conf.shipped == k]).assign(shipped=k) for k in (0, 1)], ignore_index=True)
pairs = pairs.join(conf[["erdat", "initial", "eindt"]], on="conf_no")
moves = conf_cd.merge(pairs[["conf_no", "line", "shipped", "erdat"]], on="conf_no")
moves["t"] = moves.udate.where(moves.udate >= moves.erdat, moves.erdat)
conf_events = pd.concat([
    pairs.rename(columns={"erdat": "t", "initial": "value"})[["line", "t", "shipped", "conf_no", "qty", "value"]].assign(kind=1),
    moves.rename(columns={"value_new": "value"})[["line", "t", "shipped", "conf_no", "value"]].assign(kind=2, qty=0.0),
], ignore_index=True)

# Shipping status per line: day of the first notice, and day from which the notices cover the full quantity
notices = pairs[pairs.shipped == 1].sort_values(["line", "erdat"], kind="stable")
notices["so_far"] = notices.groupby("line").qty.cumsum()
needed = notices.line.map(lines.menge)
lines["first_ship_date"] = notices.groupby("line").erdat.min().reindex(lines.index)
lines["full_ship_date"] = notices[notices.so_far >= needed * 0.999].groupby("line").erdat.min().reindex(lines.index)
several = notices.groupby("line").eindt.nunique() > 1
lines["ships_in_parts"] = lines.index.isin(several.index[several])
too_many = notices.line[notices.so_far > needed * 1.001].nunique()
print(f"lines with a shipping notice: {len(several):,} | with notices for different dates: {several.sum() / max(len(several), 1):.1%} | "
      f"with notices for more than ordered: {too_many / max(len(several), 1):.1%} (the newest notices count)")
# Acknowledgement date = first order acknowledgement on the line (any confirmation that is not a shipping notice)
lines["ack_date"] = pairs[pairs.shipped == 0].groupby("line").erdat.min().reindex(lines.index)
del conf, conf_cd, eket_cd, pairs, notices, moves, needed

ev = pd.concat([req_events, conf_events], ignore_index=True).dropna(subset=["t", "value"])
del req_events, conf_events
created_on = ev.line.map(lines.aedat)
ev["t"] = ev.t.where(ev.t >= created_on, created_on)
ev = ev.sort_values(["line", "t", "kind"], kind="stable", ignore_index=True)      # requested date first


def expected_days(ev, need):
    """Day (number) on which the full quantity of the line is expected, after each event."""
    never, out, line = -10**9, np.empty(len(ev)), None

    def newest(parts, need):       # latest day of the newest confirmations that together cover the quantity
        total, latest = 0.0, never
        for day, qty in reversed(parts.values()):
            total, latest = total + qty, max(latest, day)
            if total >= need:
                break              # more was confirmed than ordered: the older confirmations were replaced
        return latest

    for start in range(0, len(ev), 500_000):            # in blocks, to keep memory low
        block = ev.iloc[start:start + 500_000]
        rows = zip(block.line.tolist(), block.kind.tolist(), block.shipped.tolist(), block.conf_no.tolist(),
                   block.qty.tolist(), block.day.tolist(), need[start:start + 500_000].tolist())
        for i, (this, kind, shipped, key, qty, day, needed) in enumerate(rows, start):
            if this != line:                            # index 0 = acknowledged, 1 = shipped
                line, requested, parts, total, latest = this, never, ({}, {}), [0.0, 0.0], [never, never]
            if kind == 0:
                requested = day
            elif kind == 1:
                parts[shipped][key] = (day, qty)
                total[shipped] += qty
                latest[shipped] = max(latest[shipped], day)
            elif key in parts[shipped]:                 # the date of a confirmation moved
                parts[shipped][key] = (day, parts[shipped][key][1])
                latest[shipped] = max(d for d, _ in parts[shipped].values())
            if total[1] >= needed:
                out[i] = newest(parts[1], needed)
            elif total[0] >= needed:
                out[i] = max(latest[1], newest(parts[0], needed))
            else:                                       # acknowledged pieces count only while not shipped
                out[i] = max(latest[1], latest[0] if total[0] > total[1] else never, requested)
    return out


DAY0 = pd.Timestamp("2000-01-01")
ev["day"] = (ev.value - DAY0).dt.days
ev["expected"] = DAY0 + pd.to_timedelta(expected_days(ev, ev.line.map(lines.menge).to_numpy() * 0.999), unit="D")
by_line = ev.groupby("line").expected
latest_due = by_line.last().reindex(lines.index).fillna(lines.original_promise)
lines["original_promise"] = by_line.first().reindex(lines.index).fillna(lines.original_promise)
ev["push_days"] = (ev.expected - by_line.shift()).dt.days                 # empty for the first date of a line
changes = ev[ev.push_days.notna() & (ev.push_days != 0)]
changes = pd.DataFrame({"po_line_id": lines.po_line_id.to_numpy()[changes.line], "change_date": changes.t.to_numpy(),
                        "push_days": changes.push_days.to_numpy().astype("int64"), "new_confirmed_date": changes.expected.to_numpy()})
del ev, by_line, created_on

# Receipts: FIFO by quantity, reversals (SHKZG = H) subtract. A line is received on the first day
# from which net receipts cover it for good, so a receipt that was later reversed does not count.
ekbe["item"] = ekbe.ebeln + "-" + ekbe.ebelp
gr = ekbe[ekbe.item.isin(lines.item) & (ekbe.budat <= AS_OF)].copy()
gr["signed"] = np.where(gr.shkzg == "H", -gr.menge, gr.menge)
gr = gr.groupby(["item", "budat"], as_index=False).signed.sum().sort_values(["item", "budat"])
gr["cum"] = gr.groupby("item").signed.cumsum()
gr["lasting"] = gr[::-1].groupby("item").cum.cummin()[::-1]
target = lines[["po_line_id", "item", "cum_end"]].assign(target=lambda d: d.cum_end * 0.999)
rec = pd.merge_asof(target.sort_values("target"), gr[["item", "lasting", "budat"]].sort_values(["lasting", "budat"]),
                    left_on="target", right_on="lasting", by="item", direction="forward")
# With equal quantities the earliest date counts
first_day = gr.groupby(["item", "lasting"]).budat.min()
rec["budat"] = first_day.reindex(pd.MultiIndex.from_frame(rec[["item", "lasting"]])).to_numpy()
lines["received_date"] = pd.to_datetime(lookup(lines.po_line_id, rec.set_index("po_line_id").budat))
net = gr.groupby("item").signed.sum()
lines["open_qty"] = (lines.cum_end - lines.item.map(net).fillna(0)).clip(lower=0).clip(upper=lines.menge)
if AS_OF == RUN_DAY and lines.wemng.notna().any():
    same = (lines.menge - lines.open_qty - lines[["wemng", "menge"]].min(axis=1)).abs() <= 0.001 * lines.menge
    print(f"check: the received quantity agrees with SAP's own figure (EKET-WEMNG) for {same.mean():.1%} of the lines")
closed = lines.elikz.fillna("").str.strip() != ""
if AS_OF < RUN_DAY:      # replay of a past date: a line that got a receipt after that day was not finished yet on that day
    closed &= ~lines.item.isin(ekbe.item[(ekbe.budat > AS_OF) & (ekbe.shkzg != "H")])
last_gr = gr[gr.signed > 0].groupby("item").budat.max()[lambda d: d.index.isin(net.index[net > 0])]
lines.loc[closed & lines.received_date.isna(), "received_date"] = lookup(lines.item, last_gr)
unreceived = lines.received_date.isna()
too_old = (lines.aedat < HIST_START) & ~unreceived                 # only read to find old open POs
cancelled = closed & unreceived
dead = unreceived & ~closed & (latest_due < AS_OF - pd.Timedelta(days=DEAD_PO_DAYS))
print(f"dropped: {cancelled.sum():,} closed without receipt, {dead.sum():,} dead (overdue > {DEAD_PO_DAYS} days)")
lines = lines[~(too_old | cancelled | dead)].copy()
if lines.empty:
    raise ValueError("No usable PO lines left after filtering: check the as-of date and the goods receipts.")
del ekbe, gr, rec, target, latest_due      # free memory

acknowledged = lines.ack_date.notna().mean()
print(f"lines kept: {len(lines):,} | received: {lines.received_date.notna().mean():.0%} | "
      f"date changes: {len(changes):,} | acknowledged: {acknowledged:.1%}")
if acknowledged < 0.01:
    print("NOTE: this plant hardly records order acknowledgements, so the model ignores them.")
    lines["ack_date"] = lines.aedat

# COMMAND ----------

# MAGIC %md
# MAGIC ## 3. Line attributes (the same columns the demo pipeline expects)

# COMMAND ----------

lines["part_id"] = lines.matnr + "|" + lines.werks
lines["supplier_id"] = lines.lifnr
lines["created_date"] = lines.aedat
lines["need_date"] = lines.original_promise
lines["qty"] = lines.menge * lines.to_base            # base unit, like stock and requirements
lines["open_qty"] = lines.open_qty * lines.to_base
lines["build_id"] = ""

# Quoted lead time: info record (EINE-APLFZ) > PO item (EKPO-PLIFZ) > plant (MARC-PLIFZ) > actual quote
info["werks"] = info.werks.fillna("")
info_lt = info[info.aplfz > 0].drop_duplicates(["matnr", "lifnr", "ekorg", "werks"]).set_index(
    ["matnr", "lifnr", "ekorg", "werks"]).aplfz


def info_lead(plants):     # record for this plant first, then the plant-independent one
    keys = pd.MultiIndex.from_arrays([lines.matnr, lines.lifnr, lines.ekorg, plants])
    return pd.Series(info_lt.reindex(keys).to_numpy(), index=lines.index)


lt = info_lead(lines.werks).fillna(info_lead(pd.Series("", index=lines.index)))
lt = lt.where(lt > 0, lines.plifz)
marc_lt = plant_mat.set_index(["matnr", "werks"]).plifz
lt = lt.where(lt > 0, pd.Series(marc_lt.reindex(list(zip(lines.matnr, lines.werks))).to_numpy(), index=lines.index))
lt = lt.where(lt > 0, (lines.original_promise - lines.created_date).dt.days)
lines["quoted_lead_days"] = lt.fillna(30).clip(lower=1)



def usd_factor(currency):
    """Amount as stored in SAP -> USD. Unknown currencies become NaN and are reported."""
    cur = currency.fillna("").str.strip().str.upper()
    missing = sorted(set(cur) - set(FX))
    if missing:
        print(f"WARNING: no rate in fx_to_usd for {missing}: those amounts are left out.")
    return cur.map(FX) * cur.map(lambda c: 10.0 ** (2 - decimals.get(c, 2)))


lines["unit_cost"] = (lines.netpr / lines.peinh.where(lines.peinh > 0, 1) / lines.to_base
                      * usd_factor(lines.waers))
lines["log_unit_cost"] = np.log1p(lines.unit_cost.clip(lower=0))
lines["commodity"] = lines.matkl.fillna("NONE")
top_groups = lines.commodity.value_counts().index[:60]
lines.loc[~lines.commodity.isin(top_groups), "commodity"] = "OTHER"
# PO document type + item category (subcontracting, consignment, ...). Both are fixed when the PO is created. The buyer
# group is not used as a signal: SAP only keeps today's group, so a PO that was handed over would give the answer away.
lines["po_type"] = lines.bsart.fillna("") + "/" + lines.pstyp.fillna("")
lines.loc[~lines.po_type.isin(lines.po_type.value_counts().index[:30]), "po_type"] = "OTHER"
lines["po_type"] = lines.po_type.astype("category")
# No SAP field for complexity: proxy = price rank within the material group (0-1)
lines["complexity"] = lines.groupby("commodity").unit_cost.rank(pct=True).fillna(0.5)
created = lines.matnr.map(mat.drop_duplicates("matnr").set_index("matnr").ersda)
lines["is_new_part"] = ((lines.created_date - created).dt.days < 365).astype(int)
n_vendors = vendor_count.set_index("matnr").n.reindex(lines.matnr).to_numpy(dtype=float)
n_vendors = np.where(np.isnan(n_vendors), lines.matnr.map(lines.groupby("matnr").lifnr.nunique()), n_vendors)
lines["single_source"] = (n_vendors <= 1).astype(int)
lines["region"] = lines.lifnr.map(vendors.drop_duplicates("lifnr").set_index("lifnr").land1).fillna("NA")
lines["hist_slip"] = (lines.received_date - lines.original_promise).dt.days
lines = lines.dropna(subset=["original_promise", "created_date"]).reset_index(drop=True)

# How late are deliveries really? Every PO line counts once here. (The model tables further down count a
# line once per week it is open, so late lines count many times there: do not read a late rate from them.)
known = AS_OF - pd.Timedelta(days=config.LABEL_MATURITY_DAYS)
due = lines[(lines.original_promise <= known) & (lines.original_promise > known - pd.Timedelta(days=365))]
arrival = due.received_date.where(due.received_date <= AS_OF, AS_OF)        # not here yet: late so far
vs_first, vs_last = (arrival - due.original_promise).dt.days, (arrival - due.eindt).dt.days
transfer = due.supplier_id.str.startswith("PLANT-")
rows = []
for name, g in {"all lines": due.index, "outside suppliers": due.index[~transfer], "transfers from own plants": due.index[transfer]}.items():
    if len(g):
        rows.append({"group": name, "po_lines": len(g),
                     "late_vs_first_date": (vs_first[g] > config.LATE_THRESHOLD_DAYS).mean(),
                     "late_vs_date_in_sap_now": (vs_last[g] > config.LATE_THRESHOLD_DAYS).mean(),
                     "median_days_vs_first_date": vs_first[g].median(),
                     "requested_date_was_changed": due.date_changed[g].mean(),
                     "came_on_several_dates": due.ships_in_parts[g].mean(),
                     "not_received_yet": due.received_date[g].isna().mean()})
on_time = pd.DataFrame(rows)
print(f"Delivery performance, each PO line counted once (due {(known - pd.Timedelta(days=364)).date()} to {known.date()}, "
      f"late = more than {config.LATE_THRESHOLD_DAYS} days). Compare this with your own on-time report:")
if len(on_time):
    show(on_time)

PO_COLS = ["po_line_id", "build_id", "part_id", "supplier_id", "qty", "need_date", "created_date",
           "original_promise", "ack_date", "first_ship_date", "full_ship_date", "received_date", "quoted_lead_days", "unit_cost",
           "log_unit_cost", "complexity", "is_new_part", "single_source", "region", "commodity", "po_type",
           "hist_slip", "open_qty"]
po_all = lines[PO_COLS].reset_index(drop=True)

# ERP view on AS_OF: hide anything that happened later (matters when AS_OF is in the past)
erp = po_all.copy()
erp.loc[erp.received_date > AS_OF, ["received_date", "hist_slip"]] = [pd.NaT, np.nan]
erp.loc[erp.ack_date > AS_OF, "ack_date"] = pd.NaT
erp = erp[erp.created_date <= AS_OF]
erp_changes = changes[(changes.change_date <= AS_OF) & changes.po_line_id.isin(erp.po_line_id)]
print(f"ERP view on {AS_OF.date()}: {len(erp):,} lines, {erp.received_date.isna().sum():,} open")
show(erp.head(20))

# COMMAND ----------

# MAGIC %md
# MAGIC ## 4. Snapshots and PO delivery model
# MAGIC
# MAGIC Time-based validation: the main test is the most recent quarter whose outcomes are known, and it is
# MAGIC repeated on up to 4 earlier quarters. Training only uses what was known when each test starts.

# COMMAND ----------

first_snapshot = max(HIST_START, erp.created_date.min()) + pd.Timedelta(days=90)
dates = pd.date_range(end=AS_OF, start=AS_OF - pd.Timedelta(weeks=(AS_OF - first_snapshot).days // 7), freq="7D")
open_weeks = ((erp.received_date.fillna(AS_OF) - erp.created_date.clip(lower=first_snapshot)).dt.days.clip(lower=0) / 7).sum()
keep = min(1.0, MAX_ROWS / max(open_weeks, 1))
print(f"about {open_weeks:,.0f} snapshot rows; keeping {keep:.0%} of the PO lines for training "
      "(features still use all lines; every open line is scored)")
snaps = features.build_snapshots(erp, erp_changes, dates, keep_share=keep, compact=True)

test_start, test_end = tpm.test_window(AS_OF)
train, test = tpm.time_split(snaps, test_start, test_end, AS_OF)
print(f"snapshots: {len(dates)} weeks, {len(snaps):,} rows | train {len(train):,} | "
      f"test {len(test):,} ({test_start.date()} to {test_end.date()})")
if train.empty or test.empty or test.is_late.nunique() < 2:
    raise ValueError("Not enough PO history before the as-of date: increase lookback_years or widen plants.")
if len(train) < 5_000 or len(test) < 1_000:
    print("WARNING: little data for a reliable test - widen lookback_years or the plant list.")

started = time.time()
print("training the test models ...", flush=True)
models = tpm.fit_models(train)
print(f"  done after {time.time() - started:.0f} s; now error calibration and earlier quarters", flush=True)
widen, _ = tpm.heldout_errors(snaps, test_start, windows=1)
metrics, coverage, importance = tpm.evaluate(train, test, models, widen)
timing = tpm.evaluate_by_timing(train, test, models, widen)
rolling, earlier = tpm.rolling_po_backtest(snaps, erp_changes, AS_OF, latest=(train, test, models))
watch_test = tpm.evaluate_watch_list(train, test, models, erp_changes)
watch_test.insert(0, "test quarter", f"{test_start.date()} to {test_end.date()}")
watch_test = pd.concat([watch_test, earlier.iloc[1:]], ignore_index=True)       # row 0 = the quarter tested above
chance_check = tpm.check_chances(models, test)
train_test = tpm.train_vs_test(train, test, models, widen)
print(f"  done after {time.time() - started:.0f} s", flush=True)

print(f"""
WATCH LIST TEST (the main result). If buyers had received the riskiest x% of this list every week, how many of those
lines really came late? late = more than {config.LATE_THRESHOLD_DAYS} days after the date SAP showed that day, very late = more than {config.VERY_LATE_DAYS} days.
The list only holds lines due in {config.WATCH_WINDOW[0]} to {config.WATCH_WINDOW[1]} days that are not shipped in full.
- simple rule = the past of the same supplier, without machine learning
- each PO once = a PO that is on the list for several weeks counts only once
- still not received = lines that have not arrived to this day (they count as late). If this is high, ask whether they are on hold
- days of warning = until the date was moved or passed in SAP (median of the lines that came late)
Tested on a random {keep:.0%} of the PO lines.""")
show(watch_test)
print(f"""
TRAIN vs TEST: all scores of the model in one table, for the lines that can be on the watch list.
- train = the weeks the model has learned from, test = the later quarter it has never seen ({test_start.date()} to {test_end.date()})
- test_without_ml = the same quarter with the simple rule (for dates: the date in SAP)
How to read it: judge the model by test only. It is good if test is clearly better than test_without_ml. If they are about equal,
the model has only memorised the past. Train usually looks better than test, because the model has seen those answers. To compare
train with test, use the row AUC: it does not depend on how many rows came late.""")
show(train_test.round(1))
print("""Are the chances on the watch list right? shown = the average chance the list showed, really = the share that came late.
All rows of the weekly lists of the latest test quarter. If the two differ, trust the order of the list, not the percentage.""")
show(chance_check)
print("Model test by due date. Judge the model on 'not yet due': overdue lines are late for certain.")
show(timing)
print(f"All lines, also overdue ones. P10-P90 coverage {coverage:.1%} (target 80%):")
show(metrics)
show(rolling)
print("What the model looks at most:")
show(importance.rename("share").reset_index().rename(columns={"index": "feature"}))

# COMMAND ----------

# Final model on all mature history, then score every line open on AS_OF
print(f"training the final models ... ({time.time() - started:.0f} s so far)", flush=True)
final = tpm.fit_models(tpm.mature(snaps, AS_OF))
final_widen, resid = tpm.heldout_errors(snaps, AS_OF, windows=4 if SIMULATE else 1)     # errors are reused by the simulation

open_now = snaps[snaps.snapshot_date == AS_OF].copy()
scored = pd.concat([open_now, tpm.predict(final, open_now, final_widen)], axis=1)
scored["predicted_arrival_p50"] = scored.confirmed_date_asof + pd.to_timedelta(scored.slip_p50.round(), unit="D")
listed = tpm.watch_list(scored, scored.p_late + scored.p_very_late)
# 0.05 = in the riskiest 5% of the watch list; empty = not on the list
scored["watch_list_position"] = pd.Series(np.arange(1, len(listed) + 1) / max(len(listed), 1), index=listed.index)
scored["top_reasons"] = pd.Series(tpm.top_reasons(final["late"], listed), index=listed.index, dtype=object)     # slow: list only
SCORE_COLS = ["po_line_id", "part_id", "supplier_id", "region", "commodity", "qty", "open_qty", "need_date",
              "confirmed_date_asof", "days_to_confirmed_due", "shipped_stage", "p_late", "p_very_late", "slip_p10", "slip_p50",
              "slip_p90", "predicted_arrival_p50", "watch_list_position", "top_reasons"]
scored = scored[SCORE_COLS].sort_values("p_late", ascending=False).reset_index(drop=True)
for c in ["region", "commodity"]:
    scored[c] = scored[c].astype(str)
print(f"scored {len(scored):,} open PO lines ({time.time() - started:.0f} s)")

# COMMAND ----------

# MAGIC %md
# MAGIC ## 5. Watch list for buyers
# MAGIC
# MAGIC The lines where a call can still help, riskiest first: due in 15 to 90 days (`WATCH_WINDOW` in `config.py`), not
# MAGIC shipped in full, from an outside supplier. One row per supplier and part (its riskiest line), because that is one
# MAGIC phone call; `open_lines` and `open_value_usd` add up all lines of that part in the same period. The watch list test
# MAGIC above shows how often such lists were right in the past.

# COMMAND ----------

listed = scored[scored.watch_list_position.notna()].sort_values("watch_list_position")
moved_later = erp_changes[erp_changes.push_days > 0].groupby("po_line_id").size()
detail = lines.set_index("po_line_id").loc[listed.po_line_id]
candidates = scored[tpm.can_still_act(scored)]
candidates = candidates.assign(value=candidates.open_qty * candidates.po_line_id.map(lines.set_index("po_line_id").unit_cost))
same_part = candidates.groupby(["supplier_id", "part_id"]).value
per_row = pd.MultiIndex.from_frame(listed[["supplier_id", "part_id"]])
supplier_names = vendors.drop_duplicates("lifnr").set_index("lifnr").name1
buyer = detail.ekgrp.fillna("")
watch = pd.DataFrame({
    "rank": np.arange(1, len(listed) + 1),
    "tier": pd.cut(listed.watch_list_position.to_numpy(), [0, .01, .05, .10, .25, 1], labels=[f"riskiest {x}" for x in ("1%", "5%", "10%", "25%")] + ["rest"]).astype(str),
    "buyer_group": (buyer + " " + buyer.map(buyer_names).fillna("")).str.strip().to_numpy(),
    "supplier": listed.supplier_id.to_numpy(), "supplier_name": listed.supplier_id.map(supplier_names).to_numpy(),
    "po": detail.ebeln.to_numpy(), "item": detail.ebelp.to_numpy(), "schedule_line": detail.etenr.to_numpy(),
    "part": detail.matnr.to_numpy(), "description": detail.txz01.to_numpy(),
    "first_date": listed.po_line_id.map(erp.set_index("po_line_id").original_promise).to_numpy(),
    "times_moved_later": moved_later.reindex(listed.po_line_id).fillna(0).to_numpy().astype("int64"),
    "date_in_sap": listed.confirmed_date_asof.to_numpy(), "days_to_due": listed.days_to_confirmed_due.to_numpy().astype("int64"),
    "chance_late": listed.p_late.to_numpy(), "chance_very_late": listed.p_very_late.to_numpy(),
    "open_lines": same_part.size().reindex(per_row).to_numpy(), "open_value_usd": same_part.sum(min_count=1).reindex(per_row).to_numpy(),
    "why": listed.top_reasons.to_numpy()})
print(f"WATCH LIST: {len(candidates):,} open PO lines are due in {config.WATCH_WINDOW[0]} to {config.WATCH_WINDOW[1]} days and not shipped in full = {len(watch):,} rows (one per supplier and part). "
      f"chance_late 0.80 = 80% chance to come more than {config.LATE_THRESHOLD_DAYS} days after date_in_sap, chance_very_late = more than "
      f"{config.VERY_LATE_DAYS} days. First 1,000 rows:")
show(watch.head(1000))
print("Rows per buyer group, to choose who tries it first:")
show(watch.assign(top5=watch["rank"] <= 0.05 * len(watch)).groupby("buyer_group").agg(
    rows=("rank", "size"), in_riskiest_5pct=("top5", "sum"), open_value_usd=("open_value_usd", "sum"))
    .sort_values("in_riskiest_5pct", ascending=False).reset_index().head(20))

# COMMAND ----------

# MAGIC %md
# MAGIC ## 6. Clear-to-build simulation (use case 2, only if `simulate_builds` is `auto` or `yes`)
# MAGIC
# MAGIC * **Builds:** open production orders (AUFK type 10; not deleted, technically completed or delivered).
# MAGIC   Kit date = basic start date (AFKO-GSTRP) minus the kitting lead time. Builds already past their kit
# MAGIC   date are kept (they compete for parts first) and flagged.
# MAGIC * **Demand:** open component requirements of those orders (RESB, required minus withdrawn),
# MAGIC   purchased parts only (MARC-BESKZ = F, or X = both when the part has been bought before). Each part is
# MAGIC   needed the kitting lead time before its own requirement date (RESB-BDTER), not all at the order start.
# MAGIC * **Supply:** unrestricted stock (MARD-LABST) first, then the open quantity of PO lines in expected-date order.
# MAGIC   Any shortfall becomes a "not yet ordered" line from the source-list vendor (EORD), arriving no
# MAGIC   earlier than as-of date + quoted lead time. A PO line counts as one delivery, on the day it is complete.
# MAGIC * **Value:** valuation price of the order's material (MBEW) x order quantity, in USD. This is **cost, not
# MAGIC   revenue**, and a sub-assembly counts in its own order and again in the order it goes into. For revenue
# MAGIC   at risk, use the sales order value (VBAP) of the finished tools.
# MAGIC * **Assumptions to confirm with planning** (`config.py`): 7 days kitting lead time, 28 days buffer for
# MAGIC   parts still to be ordered, 21 days from start of build to shipment.

# COMMAND ----------

build_risk = expedite = None
if not SIMULATE:
    print("Use case 2 (clear-to-build) skipped: " + ("simulate_builds is 'no'." if SIM_MODE == "no" else
          "stock and requirements in SAP only show today's state, so it needs today's date (or simulate_builds = 'yes')."))
else:
    KIT = pd.Timedelta(days=config.KITTING_LEAD_DAYS)
    BUFFER = pd.Timedelta(days=config.PLANNING_BUFFER_DAYS)

    val = valuation.drop_duplicates(["matnr", "bwkey"]).set_index(["matnr", "bwkey"])
    price = np.where(val.vprsv == "V", val.verpr, val.stprs) / val.peinh.where(val.peinh > 0, 1)
    val_currency = pd.Series(val.index.get_level_values("bwkey"), index=val.index).map(
        lambda k: currency_of_plant.get(k, "USD"))
    price = pd.Series(price, index=val.index) * usd_factor(val_currency)
    orders["tool_value_musd"] = (pd.Series(price.reindex(list(zip(orders.tool_matnr, orders.werks))).to_numpy())
                                 .fillna(0).to_numpy() * orders.psmng / 1e6)
    orders["build_date"] = orders.gstrp
    orders["kit_date"] = orders.gstrp - KIT
    builds = (orders.groupby("aufnr").agg(product=("tool_matnr", "first"), build_date=("build_date", "min"),
                                          kit_date=("kit_date", "min"), tool_value_musd=("tool_value_musd", "sum"))
              .reset_index().rename(columns={"aufnr": "build_id"}))
    horizon = builds[(builds.kit_date > AS_OF - pd.Timedelta(days=60)) &
                     (builds.kit_date <= AS_OF + pd.Timedelta(weeks=HORIZON_WEEKS))].copy()
    horizon["already_past_kit_date"] = horizon.kit_date <= AS_OF

    plant_mat["part_id"] = plant_mat.matnr + "|" + plant_mat.werks
    purchased = set(plant_mat.part_id[(plant_mat.beskz == "F") |
                                      ((plant_mat.beskz == "X") & plant_mat.part_id.isin(erp.part_id))])
    reqs["part_id"] = reqs.matnr + "|" + reqs.werks
    demand = (reqs[reqs.aufnr.isin(horizon.build_id) & (reqs.qty > 0) & reqs.part_id.isin(purchased)]
              .groupby(["aufnr", "part_id"], as_index=False).agg(qty=("qty", "sum"), bdter=("bdter", "min"))
              .rename(columns={"aufnr": "build_id"}))
    demand = demand.merge(horizon[["build_id", "build_date"]], on="build_id")
    later = (demand.bdter - demand.build_date).dt.days
    demand["kit_date"] = demand.bdter.fillna(demand.build_date) - KIT        # the day this part must be here
    demand = demand[["build_id", "part_id", "qty", "kit_date"]]
    horizon = horizon[horizon.build_id.isin(demand.build_id)].reset_index(drop=True)
    print(f"production orders loaded: {builds.build_id.nunique():,} | in the {HORIZON_WEEKS}-week window with purchased parts: "
          f"{len(horizon):,} | of those with a value above 0: {(horizon.tool_value_musd > 0).sum():,}")
    if later.notna().any():
        print(f"parts are needed {config.KITTING_LEAD_DAYS} days before their requirement date in SAP, which is {later.median():.0f} days "
              f"after the order start in the middle case (10% of the parts: {later.quantile(0.9):.0f} days or more)")
    else:
        print("NOTE: no requirement dates in SAP (RESB-BDTER), so every part is needed before the start of its order.")
    if len(horizon) and (horizon.tool_value_musd > 0).mean() < 0.5:
        print(f"NOTE: most builds have no value, so the value at risk is understated. Plant currency: "
              f"{sorted(set(val_currency.dropna()))}. If a warning above says its rate is missing, add it to "
              "fx_to_usd; otherwise these products have no price in MBEW.")
    on_hand = (stock.assign(part_id=stock.matnr + "|" + stock.werks).groupby("part_id").labst.sum())

    # Default vendor per part: fixed source (EORD-FLIFN) valid on AS_OF > most recent PO vendor
    src = source_list[(source_list.flifn.fillna("") != "") & (source_list.vdatu <= AS_OF) & (source_list.bdatu >= AS_OF)]
    default_vendor = (src.assign(part_id=src.matnr + "|" + src.werks).drop_duplicates("part_id")
                      .set_index("part_id").lifnr
                      .combine_first(lines.sort_values("created_date").groupby("part_id").supplier_id.last()))
    part_lead = lines.sort_values("created_date").groupby("part_id").quoted_lead_days.last()
    part_group = (mat.drop_duplicates("matnr").set_index("matnr").matkl)

    # FIFO pegging per part: stock, then open POs by expected date; shortfall -> "not yet ordered"
    open_po = scored[scored.open_qty > 0].assign(qty=lambda d: d.open_qty)
    po_by_part = {p: g for p, g in open_po.sort_values("confirmed_date_asof").groupby("part_id")}
    supply_rows, peg = [], {}
    for part, d in demand.sort_values(["kit_date", "build_id"]).groupby("part_id"):
        queue = [["STOCK", float(on_hand.get(part, 0))]]
        pos = po_by_part.get(part, open_po.iloc[:0])
        queue += [[r.po_line_id, float(r.qty)] for r in pos.itertuples()]
        for r in d.itertuples():
            need = r.qty
            while need > 1e-9 and queue:
                take = min(need, queue[0][1])
                if queue[0][0] != "STOCK":
                    peg.setdefault(queue[0][0], r.build_id)
                need -= take
                queue[0][1] -= take
                if queue[0][1] <= 1e-9:
                    queue.pop(0)
            if need > 1e-9:
                lead = part_lead.get(part, 60)
                earliest = max(r.kit_date - BUFFER, AS_OF + pd.Timedelta(days=float(lead)))
                supply_rows.append(dict(po_line_id=f"PLAN-{r.build_id}-{part}", build_id=r.build_id,
                                        part_id=part, supplier_id=default_vendor.get(part, "UNKNOWN"),
                                        qty=need, need_date=r.kit_date - BUFFER,
                                        confirmed_date_asof=earliest, kind="not yet ordered"))

    open_supply = open_po[open_po.part_id.isin(demand.part_id)].copy()
    open_supply["build_id"] = open_supply.po_line_id.map(peg).fillna("UNPEGGED")
    open_supply["kind"] = "open PO"
    supply = pd.concat([open_supply, pd.DataFrame(supply_rows)], ignore_index=True)
    supply["supplier_id"] = supply.supplier_id.fillna("UNKNOWN")
    print(f"horizon builds: {len(horizon)} | requirement rows: {len(demand):,} | supply lines: {len(supply):,} "
          f"({(supply.kind == 'open PO').sum():,} open POs, {(supply.kind != 'open PO').sum():,} not yet ordered)")
    far = (open_supply.confirmed_date_asof > AS_OF + pd.DateOffset(years=2)).sum()
    if far:
        print(f"NOTE: {far:,} of these open POs are due more than 2 years from now. If that is only a placeholder date in SAP, "
              "the builds that wait for them look blocked but may not be.")

    # Where do the parts for upcoming builds come from? Explains the result: many "not ordered" or
    # overdue parts mean the builds really look blocked in SAP (or stock is kept where MARD does not show it)
    d = demand.sort_values(["part_id", "kit_date", "build_id"], ignore_index=True)
    # Quantity needed up to this row (earlier needs take the parts first) that stock does not cover
    d["short"] = d.groupby("part_id").qty.cumsum() - d.part_id.map(on_hand).fillna(0) - 1e-6
    d["day"] = (d.kit_date - AS_OF).dt.days
    coming = open_po[["part_id", "qty"]].assign(day=(open_po.confirmed_date_asof - AS_OF).dt.days)
    not_due = coming[coming.day >= 0].sort_values("day")
    not_due["in_time"] = not_due.groupby("part_id").qty.cumsum()
    d = pd.merge_asof(d.sort_values("day"), not_due[["part_id", "day", "in_time"]], on="day", by="part_id")
    on_a_date = d.part_id.map(not_due.groupby("part_id").qty.sum()).fillna(0)
    any_po = d.part_id.map(coming.groupby("part_id").qty.sum()).fillna(0)
    d["source"] = np.select([d.short <= 0, d.short <= d.in_time.fillna(0), d.short <= on_a_date, d.short <= any_po],
                            ["1 in stock", "2 on a PO due in time", "3 on a PO due too late", "4 needs a PO that is overdue"],
                            "5 not ordered")
    source = d[d.build_id.isin(horizon.build_id[~horizon.already_past_kit_date])]
    where_from = source.groupby("source").agg(requirements=("qty", "size"), builds=("build_id", "nunique")).reset_index()
    where_from["share_of_requirements"] = where_from.requirements / max(len(source), 1)
    print("Where the parts of upcoming builds come from:")
    show(where_from)
    # How far is each upcoming build from complete? One missing part blocks a build just like twenty do
    short = source.assign(missing=source.source != "1 in stock", uncovered=source.source > "3").groupby("build_id")[["missing", "uncovered"]].sum()
    bands = pd.cut(short.missing, [-1, 0, 2, 5, 10, np.inf],
                   labels=["0 complete", "1-2 parts", "3-5 parts", "6-10 parts", "more than 10 parts"])
    missing_parts = short.groupby(bands.astype(str)).agg(builds=("missing", "size"), avg_parts_missing=("missing", "mean"),
                                                         avg_parts_without_a_timely_po=("uncovered", "mean")).reset_index()
    missing_parts = missing_parts.rename(columns={"missing": "parts_not_in_stock_today"}).sort_values("avg_parts_missing")
    print(f"Upcoming builds with every part in stock or on a PO due in time: {(short.uncovered == 0).sum():,} of {len(short):,}. "
          "By number of parts not in stock today:")
    show(missing_parts)

    rng = np.random.default_rng(config.SEED)
    cells = len(supply) + len(demand)
    sims = int(min(N_SIMS, max(200, 60_000_000 // max(cells, 1))))       # stay within driver memory
    if sims < N_SIMS:
        print(f"{cells:,} supply and requirement rows: using {sims} simulation runs instead of {N_SIMS}")
    arrivals = ctb.sample_arrivals(supply, erp, resid, AS_OF, rng, sims)
    on_hand_demand = on_hand.reindex(demand.part_id.unique()).fillna(0)
    demand_sorted, ready = ctb.allocate(demand, supply, on_hand_demand, arrivals)
    parts_info = pd.DataFrame({"part_id": demand.part_id.unique()})
    parts_info["commodity"] = parts_info.part_id.str.split("|").str[0].map(part_group).fillna("NONE")
    parts_info["supplier_id"] = parts_info.part_id.map(default_vendor).fillna("UNKNOWN")
    build_risk, _, blockers = ctb.summarise_builds(horizon, demand_sorted, ready, parts_info, AS_OF)

    # Expedite list: each blocking (build, part), the value that expediting it alone would protect,
    # and the open POs behind it
    po_list = (supply[supply.kind == "open PO"].sort_values("confirmed_date_asof")
               .groupby("part_id").po_line_id.apply(lambda s: ", ".join(s.head(5))).rename("open_po_lines"))
    expedite = (blockers.merge(parts_info, on="part_id").merge(po_list, on="part_id", how="left")
                .sort_values(["revenue_saved_if_expedited_musd", "p_blocks_build"], ascending=False).reset_index(drop=True))
    # The demo works with tool revenue. Here the amounts are cost (MBEW), so name them that way
    build_risk, expedite = [x.rename(columns=lambda c: c.replace("tool_value", "build_value").replace("revenue", "value"))
                            for x in (build_risk, expedite)]

    upcoming = build_risk[~build_risk.already_past_kit_date]
    print(f"upcoming builds at risk (P(clear) < 50%): {(upcoming.p_clear_to_build < 0.5).sum()} of {len(upcoming)} | "
          f"already past kit date: {len(build_risk) - len(upcoming)} | "
          f"value at risk of missing the quarter: ${build_risk.value_at_risk_musd.sum():,.1f}M (at cost, not revenue)")
    show(build_risk.sort_values("value_at_risk_musd", ascending=False).head(25))
    show(expedite.head(25))

# COMMAND ----------

# MAGIC %md
# MAGIC ## 7. Save results (Delta tables)

# COMMAND ----------


PLANTS = [PLANTS] if isinstance(PLANTS, str) else list(PLANTS)      # also accept PLANTS = "1000"
run_meta = dict(as_of_date=str(AS_OF.date()), sap_schema=SRC, plants=",".join(PLANTS) or "all")


def save(name, pdf):
    """Every run is kept; a re-run replaces only its own date + plants."""
    table, sdf = f"{OUT}.{name}", to_spark(pdf.assign(**run_meta))
    exists = spark.catalog.tableExists(table)
    if exists:      # same column types as in the earlier runs: a column that was empty or whole numbers then must not stop this run
        kinds = {f.name.lower(): f.dataType.simpleString() for f in spark.table(table).schema}
        sdf = sdf.selectExpr(*[f"try_cast(`{c}` AS {kinds[c]}) AS `{c}`" if c in kinds else f"`{c}`" for c in sdf.columns])
    writer = sdf.write.format("delta").option("mergeSchema", "true")
    if exists:
        writer = writer.mode("overwrite").option(
            "replaceWhere", f"as_of_date = '{run_meta['as_of_date']}' AND plants = '{run_meta['plants']}'")
    writer.saveAsTable(table)
    print(f"wrote {table} ({len(pdf):,} rows)")


outputs = {
    "po_watch_list": watch,
    "po_watch_list_test": watch_test,
    "po_train_vs_test": train_test.assign(nr=range(1, len(train_test) + 1)),
    "po_chance_check": chance_check,
    "po_risk_scores": scored,
    "build_risk": build_risk,
    "expedite_list": expedite,
    "po_model_metrics": metrics.assign(p10_p90_coverage=coverage),
    "po_model_backtest": rolling,
    "po_model_by_timing": timing,
    "po_on_time": on_time,
}
if OUT:
    for name, pdf in outputs.items():
        if pdf is not None and len(pdf):
            save(name, pdf)
else:
    print("Results not saved: MY_SCHEMA is \"none\" or empty.")

# COMMAND ----------

# MAGIC %md
# MAGIC ## 8. Monitoring: were earlier predictions right?
# MAGIC
# MAGIC Every run is kept by `as_of_date`. Whether a line is late is certain 8 days after its date. With weekly runs, the
# MAGIC first lines can be checked after 2 weeks, the first rows of the watch list (due in 15 days or more) after 4 weeks and
# MAGIC its very late rows after 7 weeks. The size of the error needs `LABEL_MATURITY_DAYS`. Lines that were already overdue on
# MAGIC the day of the run are left out. Retrain or investigate when the riskiest 5% are no longer clearly worse than the
# MAGIC whole list, when the model error approaches the error of simply trusting the date in SAP, or when coverage drifts
# MAGIC from 80%.

# COMMAND ----------

monitoring = None
if OUT:
    certain = AS_OF - pd.Timedelta(days=config.LATE_THRESHOLD_DAYS)
    past = to_pd(spark.table(f"{OUT}.po_risk_scores")
                 .filter((F.col("as_of_date") < str(AS_OF.date())) & (F.col("plants") == run_meta["plants"])
                         & (F.col("confirmed_date_asof") < F.lit(certain.date()))
                         & (F.col("confirmed_date_asof") >= F.col("as_of_date").cast("date")))
                 .select("as_of_date", "po_line_id", "confirmed_date_asof", "p_late", "slip_p10", "slip_p50", "slip_p90",
                         "watch_list_position"))
    # Lines of an earlier watch list that were deleted or closed without a delivery since then: no result, only counted
    cancelled = past[past.watch_list_position.notna() & ~past.po_line_id.isin(erp.po_line_id)].groupby("as_of_date").size()
    past = past.merge(erp[["po_line_id", "received_date"]], on="po_line_id")
    if past.empty:
        print("No earlier predictions to check yet. With weekly runs, the first lines can be checked after 2 weeks and the "
              "first rows of the watch list after 4 weeks.")
    else:
        date_shown = pd.to_datetime(past.confirmed_date_asof)
        slip, age = (past.received_date.fillna(AS_OF) - date_shown).dt.days, (AS_OF - date_shown).dt.days
        late = (slip > config.LATE_THRESHOLD_DAYS).astype(float)
        very_late = (slip > config.VERY_LATE_DAYS).astype(float).where(age > config.VERY_LATE_DAYS)
        on_list, top5, old = past.watch_list_position.notna(), past.watch_list_position <= 0.05, age >= config.LABEL_MATURITY_DAYS
        monitoring = past.assign(
            late=late, on_list=on_list, late_list=late.where(on_list), top5=top5, late_top5=late.where(top5),
            very_late_top5=very_late.where(top5), err_model=(slip - past.slip_p50).abs().where(old),
            err_sap=slip.abs().where(old),
            covered=((slip >= past.slip_p10) & (slip <= past.slip_p90)).astype(float).where(old),
        ).groupby("as_of_date").agg(
            lines=("po_line_id", "size"), predicted_late=("p_late", "mean"), actual_late=("late", "mean"),
            watch_list_rows=("on_list", "sum"), late_watch_list=("late_list", "mean"),
            riskiest_5pct_rows=("top5", "sum"), late_riskiest_5pct=("late_top5", "mean"),
            very_late_riskiest_5pct=("very_late_top5", "mean"), mae_model=("err_model", "mean"),
            mae_confirmed_date=("err_sap", "mean"), coverage=("covered", "mean")).reset_index()
        monitoring.insert(6, "cancelled_watch_list", monitoring.as_of_date.map(cancelled).fillna(0).astype("int64"))
        print("Earlier runs, only lines whose outcome is certain by now (empty = too early to say):")
        show(monitoring)
        (to_spark(monitoring.assign(checked_on=str(AS_OF.date()), plants=run_meta["plants"])).write.format("delta")
         .mode("overwrite").option("overwriteSchema", "true").saveAsTable(f"{OUT}.po_model_monitoring"))

# COMMAND ----------

# MAGIC %md
# MAGIC ## 9. Log the run and all models to MLflow

# COMMAND ----------

try:
    import mlflow
    with mlflow.start_run(run_name=f"po_delivery_risk_{AS_OF.date()}"):
        mlflow.log_params({**run_meta, "lookback_years": LOOKBACK_YEARS, "horizon_weeks": HORIZON_WEEKS,
                           "n_sims": N_SIMS, "train_rows": len(train), "test_rows": len(test)})
        ml = metrics.set_index("approach").loc["ML model (LightGBM)"]
        mlflow.log_metrics({"test_mae_days": float(ml["MAE days"]), "test_auc_late": float(ml["AUC late"]),
                            "test_precision_top10": float(ml["precision top10%"]),
                            "test_p10_p90_coverage": float(coverage),
                            "interval_widening_days": float(final_widen),
                            "test_watch_list_5pct_late": float(watch_test["late: model"][1])})
        if build_risk is not None:
            mlflow.log_metric("value_at_risk_musd", float(build_risk.value_at_risk_musd.sum()))
        for key, model in final.items():
            mlflow.lightgbm.log_model(model, f"{key}_risk_classifier" if isinstance(key, str) else f"slip_p{key * 100:.0f}")
    print("MLflow run logged.")
except Exception as exc:  # MLflow is optional
    print(f"MLflow logging skipped: {exc}")

# COMMAND ----------

# MAGIC %md
# MAGIC ## 10. One table to share
# MAGIC
# MAGIC All results of this run as plain numbers. **Totals only:** no suppliers, PO numbers, parts, buyers or prices. The download
# MAGIC button below the table saves it as a CSV file. `po_watch_list` and `po_risk_scores` hold suppliers and PO numbers: they
# MAGIC stay inside the company.

# COMMAND ----------


def as_rows(result, df, names):
    """A result table as one row per number: which result, which row of it, what was measured, the value."""
    numbers = df.drop(columns=names).select_dtypes("number")
    return pd.DataFrame([(result, ", ".join(str(n) for n in name), measure, float(value))
                         for name, values in zip(df[names].itertuples(index=False), numbers.itertuples(index=False))
                         for measure, value in zip(numbers.columns, values) if pd.notna(value)],
                        columns=["result", "row", "measure", "value"])


facts = pd.Series({
    "PO lines loaded": len(erp), "open PO lines": len(scored), "open lines the watch list is made from": len(candidates),
    "rows on the watch list": len(watch), "share of the PO lines used for training and tests": keep,
    "training rows": len(train), "test rows": len(test), "share of PO lines with a supplier confirmation": acknowledged,
    "share of PO lines deleted or blocked 1 to 2 years after they were created": (n_deleted or 0) / max(n_created, 1),
    "share of deliveries inside the predicted range (target 0.80)": coverage,
    "days between the newest goods receipt in the SAP copy and the as-of date": copy_age}, name="value").rename_axis("fact").reset_index()
by_tier = watch.groupby("tier", sort=False).agg(
    rows=("rank", "size"), suppliers=("supplier", "nunique"), buyer_groups=("buyer_group", "nunique"),
    chance_late=("chance_late", "mean"), chance_very_late=("chance_very_late", "mean"), days_to_due=("days_to_due", "median"),
    times_moved_later=("times_moved_later", "mean")).reset_index()
# Reasons of the riskiest 5% without their numbers and codes, for example "supplier was late in #% of its deliveries"
reasons = (watch.why[watch.tier.isin(["riskiest 1%", "riskiest 5%"])].astype(str).str.split("; ").explode()
           .str.replace(r"(material group|supplier country|PO type) .*", r"\1", regex=True)
           .str.replace(r"[-+$]*\d[\d.,]*", "#", regex=True).loc[lambda r: r != ""].value_counts().head(25))
to_share = pd.concat([
    as_rows("run", facts, ["fact"]),
    as_rows("watch list test", watch_test, ["test quarter", "list"]),
    as_rows("train vs test", train_test, ["measure"]),
    as_rows("are the chances right", chance_check, ["alarm", "chance"]),
    as_rows("test by due date", timing, ["group"]),
    as_rows("model against simple methods", metrics, ["approach"]),
    as_rows("earlier quarters", rolling, ["test quarter"]),
    as_rows("what the model looks at", importance.rename("share").rename_axis("input").reset_index(), ["input"]),
    as_rows("on time", on_time, ["group"]) if len(on_time) else None,
    as_rows("watch list today", by_tier, ["tier"]),
    as_rows("reasons in the riskiest 5%", reasons.rename("rows").rename_axis("reason").reset_index(), ["reason"]),
    as_rows("earlier runs", monitoring, ["as_of_date"]) if monitoring is not None else None], ignore_index=True)
to_share.insert(0, "nr", np.arange(1, len(to_share) + 1))
if OUT:
    save("po_results_to_share", to_share)
print("THE TABLE TO SHARE (totals only). Use the download button below the table to save it as a CSV file:")
show(to_share.assign(as_of_date=run_meta["as_of_date"]))
