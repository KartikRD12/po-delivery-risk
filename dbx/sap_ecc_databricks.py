# Databricks notebook source
# MAGIC %md
# MAGIC # PO delivery risk + clear-to-build on SAP ECC (Databricks)
# MAGIC
# MAGIC This notebook runs the same method as `run_all.py`, but on **real SAP ECC tables** instead of
# MAGIC synthetic data. It reuses the code in `local/pipeline/` unchanged:
# MAGIC
# MAGIC | Step | What happens | Code |
# MAGIC |---|---|---|
# MAGIC | 1 | Read SAP tables from the `rd_ecc` schema with Spark | this notebook |
# MAGIC | 2 | Rebuild PO schedule lines, date-change history, receipts, builds, requirements, stock | this notebook |
# MAGIC | 3 | Weekly point-in-time snapshots | `local/pipeline/features.py` |
# MAGIC | 4 | Late-risk + P10/P50/P90 models, time-based test, conformal calibration | `local/pipeline/train_po_model.py` |
# MAGIC | 5 | Monte Carlo clear-to-build + revenue at risk | `local/pipeline/clear_to_build.py` |
# MAGIC | 6 | Save results as Delta tables + MLflow run | this notebook |
# MAGIC
# MAGIC **SAP tables used** (ECC standard names): EKKO, EKPO, EKET, EKES, EKBE, CDHDR, CDPOS, LFA1, MARA,
# MAGIC MARC, MARD, MBEW, EINA, EINE, EORD, AUFK, AFKO, AFPO, RESB.
# MAGIC
# MAGIC **How to run:** put the whole repo in a Databricks Git folder, open `dbx/sap_ecc_databricks.py`,
# MAGIC attach a cluster (Databricks Runtime ML 14.3 LTS or newer recommended), set the widgets at
# MAGIC the top, then **Run all**.

# COMMAND ----------

# MAGIC %pip install -q lightgbm

# COMMAND ----------

dbutils.library.restartPython()

# COMMAND ----------

# MAGIC %md
# MAGIC ## 0. Settings

# COMMAND ----------

dbutils.widgets.text("catalog", "", "Unity Catalog catalog (blank = default)")
dbutils.widgets.text("sap_schema", "rd_ecc", "SAP ECC schema")
dbutils.widgets.text("output_schema", "", "Write results to schema (blank = don't write)")
dbutils.widgets.text("sap_client", "", "SAP client MANDT (blank = no filter)")
dbutils.widgets.text("plants", "", "Plants WERKS, comma-separated (blank = all)")
dbutils.widgets.text("as_of_date", "", "As-of date YYYY-MM-DD (blank = today)")
dbutils.widgets.text("lookback_years", "3", "Years of PO history to use")
dbutils.widgets.text("horizon_weeks", "12", "Clear-to-build horizon (weeks)")
dbutils.widgets.text("n_sims", "2000", "Monte Carlo runs")

# COMMAND ----------

import os
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from pyspark.sql import functions as F, types as T

CATALOG = dbutils.widgets.get("catalog").strip()
SAP_SCHEMA = dbutils.widgets.get("sap_schema").strip() or "rd_ecc"
OUTPUT_SCHEMA = dbutils.widgets.get("output_schema").strip()
SAP_CLIENT = dbutils.widgets.get("sap_client").strip()
PLANTS = [p.strip() for p in dbutils.widgets.get("plants").split(",") if p.strip()]
LOOKBACK_YEARS = int(dbutils.widgets.get("lookback_years") or 3)
HORIZON_WEEKS = int(dbutils.widgets.get("horizon_weeks") or 12)
N_SIMS = int(dbutils.widgets.get("n_sims") or 2000)

as_of_text = dbutils.widgets.get("as_of_date").strip()
AS_OF = pd.Timestamp(as_of_text) if as_of_text else pd.Timestamp.today().normalize()
AS_OF = AS_OF - pd.Timedelta(days=AS_OF.weekday())          # snap to Monday (snapshot day)
HIST_START = AS_OF - pd.DateOffset(years=LOOKBACK_YEARS)

SRC = f"{CATALOG}.{SAP_SCHEMA}" if CATALOG else SAP_SCHEMA
OUT = (f"{CATALOG}.{OUTPUT_SCHEMA}" if CATALOG else OUTPUT_SCHEMA) if OUTPUT_SCHEMA else ""
WORK_DIR = Path("/tmp/po_delivery_risk")                     # driver-local scratch files
WORK_DIR.mkdir(parents=True, exist_ok=True)
spark.conf.set("spark.sql.execution.arrow.pyspark.enabled", "true")

# Reuse the repo's pipeline code: this notebook is in dbx/, the code is in local/pipeline/
REPO_ROOT = Path(os.getcwd()).parent
sys.path.insert(0, str(REPO_ROOT / "local" / "pipeline"))
import config                       # noqa: E402
import features                     # noqa: E402
import train_po_model as tpm        # noqa: E402
import clear_to_build as ctb        # noqa: E402

# Lunar New Year dates for any history window (the synthetic demo only listed 2023-2026)
features.LUNAR_NEW_YEAR = pd.to_datetime([
    "2015-02-19", "2016-02-08", "2017-01-28", "2018-02-16", "2019-02-05", "2020-01-25",
    "2021-02-12", "2022-02-01", "2023-01-22", "2024-02-10", "2025-01-29", "2026-02-17",
    "2027-02-06", "2028-01-26", "2029-02-13", "2030-02-03"])
# Point the simulation module at real-data settings (module globals, no file edits)
ctb.TODAY, ctb.DATA_DIR, ctb.N_SIMS = AS_OF, WORK_DIR, N_SIMS

print(f"SAP source: {SRC} | as-of {AS_OF.date()} | history from {HIST_START.date()} | "
      f"plants: {PLANTS or 'all'} | output: {OUT or '(not written)'}")

# COMMAND ----------

# MAGIC %md
# MAGIC ## 1. Read SAP tables
# MAGIC
# MAGIC Helpers handle the usual replication differences: upper/lower-case column names, dates stored
# MAGIC as `YYYYMMDD` strings (with `00000000` for empty) or as real dates, and numbers stored as text.
# MAGIC Filters are pushed down in Spark before anything is converted to pandas.

# COMMAND ----------

KEY_WIDTH = {"ebeln": 10, "ebelp": 5, "etenr": 4, "etens": 4, "aufnr": 12}


def blank(c):
    return F.coalesce(F.trim(F.col(c)), F.lit("")) == ""


def sap(table, cols, dates=(), numbers=()):
    """Select columns from an SAP table. A column ending in '?' is optional (null if missing)."""
    df = spark.table(f"{SRC}.{table}")
    actual = {c.lower(): c for c in df.columns}
    if SAP_CLIENT and "mandt" in actual:
        df = df.filter(F.col(actual["mandt"]) == SAP_CLIENT)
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
        else:  # 'YYYYMMDD' text; '00000000' and junk become null
            df = df.withColumn(c, F.to_date(F.expr(
                f"try_to_timestamp(trim(cast(`{c}` as string)), 'yyyyMMdd')")))
    for c in numbers:
        df = df.withColumn(c, F.col(c).cast("double"))
    return df




def plant_filter(df, col="werks"):
    return df.filter(F.col(col).isin(PLANTS)) if PLANTS else df


hist_start = F.lit(HIST_START.date())

# --- Purchasing documents ---------------------------------------------------------------
ekko = (sap("EKKO", ["ebeln", "bstyp", "loekz", "lifnr", "ekorg", "aedat"], dates=["aedat"])
        .filter((F.col("bstyp") == "F") & blank("loekz") & (F.col("aedat") >= hist_start))
        .drop("bstyp", "loekz"))
ekpo = plant_filter(
    sap("EKPO", ["ebeln", "ebelp", "loekz", "matnr", "werks", "matkl", "netpr", "peinh",
                 "plifz?", "elikz"], numbers=["netpr", "peinh", "plifz"])
    .filter(blank("loekz") & ~blank("matnr")).drop("loekz"))
eket = (sap("EKET", ["ebeln", "ebelp", "etenr", "eindt", "slfdt?", "menge"],
            dates=["eindt", "slfdt"], numbers=["menge"])
        .filter(F.col("menge") > 0))
po_items = ekko.join(ekpo, "ebeln")
lines_sp = po_items.join(eket, ["ebeln", "ebelp"])

# Supplier confirmations (AB = order acknowledgement, LA = shipping notification / inbound delivery)
ekes_sp = (sap("EKES", ["ebeln", "ebelp", "etens", "ebtyp", "eindt", "menge", "erdat"],
               dates=["eindt", "erdat"], numbers=["menge"])
           .filter(F.col("ebtyp").isin("AB", "LA") & (F.col("menge") > 0))
           .join(po_items.select("ebeln", "ebelp"), ["ebeln", "ebelp"], "left_semi"))

# Goods receipts (PO history, transaction type 1 = goods receipt)
ekbe_sp = (sap("EKBE", ["ebeln", "ebelp", "vgabe", "budat", "menge", "shkzg"],
               dates=["budat"], numbers=["menge"])
           .filter(F.col("vgabe") == "1")
           .join(po_items.select("ebeln", "ebelp"), ["ebeln", "ebelp"], "left_semi"))

# Change documents for delivery dates (EKET-EINDT requested date, EKES-EINDT confirmed date)
cdhdr = (sap("CDHDR", ["objectclas", "objectid", "changenr", "udate"], dates=["udate"])
         .filter((F.col("objectclas") == "EINKBELEG") & (F.col("udate") >= hist_start)))
cdpos = (sap("CDPOS", ["objectclas", "objectid", "changenr", "tabname", "tabkey", "fname",
                       "value_new", "value_old"])
         .filter((F.col("objectclas") == "EINKBELEG") & F.col("tabname").isin("EKET", "EKES")
                 & (F.col("fname") == "EINDT")))
# TABKEY = MANDT(3) + EBELN(10) + EBELP(5) + ETENR/ETENS(4)
changes_sp = (cdpos.join(cdhdr, ["objectclas", "objectid", "changenr"])
              .select(F.substring("tabkey", 4, 10).alias("ebeln"),
                      F.substring("tabkey", 14, 5).alias("ebelp"),
                      F.substring("tabkey", 19, 4).alias("seq"),
                      "tabname", "udate", "changenr", "value_new", "value_old")
              .join(po_items.select("ebeln", "ebelp"), ["ebeln", "ebelp"], "left_semi"))

# --- Master data --------------------------------------------------------------------------
lfa1 = sap("LFA1", ["lifnr", "land1"])
mara = sap("MARA", ["matnr", "matkl", "ersda"], dates=["ersda"])
marc = plant_filter(sap("MARC", ["matnr", "werks", "plifz", "beskz"], numbers=["plifz"]))
mard = plant_filter(sap("MARD", ["matnr", "werks", "labst"], numbers=["labst"]))
mbew = sap("MBEW", ["matnr", "bwkey", "vprsv", "verpr", "stprs", "peinh"],
           numbers=["verpr", "stprs", "peinh"])
eina = sap("EINA", ["infnr", "matnr", "lifnr", "loekz"]).filter(blank("loekz")).drop("loekz")
eine = sap("EINE", ["infnr", "ekorg", "werks", "aplfz"], numbers=["aplfz"])
eord = plant_filter(sap("EORD", ["matnr", "werks", "lifnr", "flifn", "vdatu", "bdatu"],
                        dates=["vdatu", "bdatu"]))

# --- Production orders (builds) and their component requirements ------------------------------
aufk = plant_filter(sap("AUFK", ["aufnr", "autyp", "werks", "loekz"])
                    .filter((F.col("autyp") == "10") & blank("loekz")))
afko = sap("AFKO", ["aufnr", "gstrp"], dates=["gstrp"])
afpo = sap("AFPO", ["aufnr", "matnr", "psmng", "elikz"], numbers=["psmng"]).filter(blank("elikz"))
resb = (sap("RESB", ["aufnr", "matnr", "werks", "bdter", "bdmng", "enmng", "xloek", "kzear",
                     "dumps?", "schgt?"], dates=["bdter"], numbers=["bdmng", "enmng"])
        .filter(blank("xloek") & blank("kzear") & blank("dumps") & blank("schgt") & ~blank("aufnr")))

# COMMAND ----------

# Bring the (filtered) data to the driver as pandas
to_pd = lambda df: df.toPandas()  # noqa: E731
lines = to_pd(lines_sp)
ekes = to_pd(ekes_sp)
ekbe = to_pd(ekbe_sp)
cd = to_pd(changes_sp)
vendors = to_pd(lfa1)
mat = to_pd(mara)
plant_mat = to_pd(marc)
stock = to_pd(mard.groupBy("matnr", "werks").agg(F.sum("labst").alias("labst")))
info = to_pd(eina.join(eine, "infnr"))
source_list = to_pd(eord)
valuation = to_pd(mbew)
orders = to_pd(aufk.join(afko, "aufnr").join(afpo, "aufnr")
               .select("aufnr", "werks", "gstrp", F.col("matnr").alias("tool_matnr"), "psmng"))
reqs = to_pd(resb.join(aufk.select("aufnr"), "aufnr", "left_semi"))

for df in (lines, ekes, ekbe, cd, mat, orders, reqs, source_list):
    for c in df.columns:
        if c in {"aedat", "eindt", "slfdt", "erdat", "budat", "udate", "ersda", "gstrp", "bdter",
                 "vdatu", "bdatu"}:
            df[c] = pd.to_datetime(df[c])
print(f"PO schedule lines: {len(lines):,} | confirmations: {len(ekes):,} | GR rows: {len(ekbe):,} | "
      f"date changes: {len(cd):,} | production orders: {len(orders):,} | requirements: {len(reqs):,}")

# COMMAND ----------

# MAGIC %md
# MAGIC ## 2. Rebuild PO lines, date history and receipts
# MAGIC
# MAGIC * **Grain:** one row per PO schedule line (EBELN + EBELP + ETENR).
# MAGIC * **Original promise:** first EKET-EINDT from change documents, else EKET-SLFDT (statistical
# MAGIC   delivery date), else EKET-EINDT.
# MAGIC * **Expected date over time:** latest supplier confirmation (EKES, incl. its change history) if
# MAGIC   one exists, otherwise the current requested date (EKET-EINDT incl. change history).
# MAGIC   Every change becomes a row in the change table the snapshots replay.
# MAGIC * **Receipt date:** goods receipts (EKBE) are matched to schedule lines first-in-first-out by
# MAGIC   quantity; a line counts as received when cumulative GR quantity covers it.
# MAGIC   Items closed with "delivery completed" (ELIKZ) take their last GR date.

# COMMAND ----------


def sap_date_text(s):
    return pd.to_datetime(s.astype(str).str.strip(), format="%Y%m%d", errors="coerce")


lines["item"] = lines.ebeln + "-" + lines.ebelp
lines["po_line_id"] = lines.item + "-" + lines.etenr
lines = lines.sort_values(["item", "etenr"]).reset_index(drop=True)
lines["cum_end"] = lines.groupby("item").menge.cumsum()

cd["value_new"], cd["value_old"] = sap_date_text(cd.value_new), sap_date_text(cd.value_old)
cd["item"] = cd.ebeln + "-" + cd.ebelp
cd = cd.sort_values(["udate", "changenr"])

# Original promise
first_old = (cd[cd.tabname == "EKET"].assign(po_line_id=lambda d: d.item + "-" + d.seq)
             .groupby("po_line_id").value_old.first())
lines["original_promise"] = (lines.po_line_id.map(first_old)
                             .fillna(lines.slfdt).fillna(lines.eindt))


def fifo_map(events, qty_col, sort_cols):
    """Map item-level events (confirmations) to schedule lines by cumulative quantity."""
    ev = events.sort_values(["item"] + sort_cols).copy()
    ev["mid"] = ev.groupby(["item", "ebtyp"])[qty_col].cumsum() - ev[qty_col] / 2
    right = lines[["item", "po_line_id", "cum_end"]].sort_values("cum_end")
    m = pd.merge_asof(ev.sort_values("mid"), right, left_on="mid", right_on="cum_end",
                      by="item", direction="forward")
    last_line = lines.groupby("item").po_line_id.last()
    m["po_line_id"] = m.po_line_id.fillna(m.item.map(last_line))
    return m.dropna(subset=["po_line_id"])


ekes["item"] = ekes.ebeln + "-" + ekes.ebelp
conf = fifo_map(ekes[ekes.item.isin(lines.item)], "menge", ["ebtyp", "etens"])

# Confirmation history: initial value (first VALUE_OLD if the record was changed) + changes
ekes_cd = cd[cd.tabname == "EKES"].assign(key=lambda d: d.item + "-" + d.seq)
conf["key"] = conf.item + "-" + conf.etens
conf["initial"] = conf.key.map(ekes_cd.groupby("key").value_old.first()).fillna(conf.eindt)
conf_events = pd.concat([
    conf[["po_line_id", "erdat", "initial"]].rename(columns={"erdat": "t", "initial": "value"}),
    ekes_cd.merge(conf[["key", "po_line_id"]], on="key")[["po_line_id", "udate", "value_new"]]
    .rename(columns={"udate": "t", "value_new": "value"}),
]).assign(kind="conf")
req_events = pd.concat([
    lines[["po_line_id", "aedat", "original_promise"]].rename(columns={"aedat": "t", "original_promise": "value"}),
    cd[cd.tabname == "EKET"].assign(po_line_id=lambda d: d.item + "-" + d.seq)
    [["po_line_id", "udate", "value_new"]].rename(columns={"udate": "t", "value_new": "value"}),
]).assign(kind="req")

ev = pd.concat([req_events, conf_events]).dropna(subset=["t", "value"])
ev = ev[ev.po_line_id.isin(lines.po_line_id)]
created_on = ev.po_line_id.map(lines.set_index("po_line_id").aedat)
ev["t"] = ev.t.where(ev.t >= created_on, created_on)
ev = ev.sort_values(["po_line_id", "t", "kind"], ascending=[True, True, False])  # req before conf
ev["req"] = ev.value.where(ev.kind == "req")
ev["conf"] = ev.value.where(ev.kind == "conf")
ev[["req", "conf"]] = ev.groupby("po_line_id")[["req", "conf"]].ffill()
ev["expected"] = ev.conf.fillna(ev.req)
ev = ev.dropna(subset=["expected"])
ev["prev"] = ev.groupby("po_line_id").expected.shift()
first_expected = ev.groupby("po_line_id").expected.first()
changes = ev[ev.prev.notna() & (ev.expected != ev.prev)].copy()
changes["push_days"] = (changes.expected - changes.prev).dt.days
changes = changes.rename(columns={"t": "change_date", "expected": "new_confirmed_date"})
changes = changes[["po_line_id", "change_date", "push_days", "new_confirmed_date"]]
lines["original_promise"] = lines.po_line_id.map(first_expected).fillna(lines.original_promise)

# Acknowledgement date = first order acknowledgement (AB) on the line
lines["ack_date"] = lines.po_line_id.map(conf[conf.ebtyp == "AB"].groupby("po_line_id").erdat.min())

# Receipts: FIFO by quantity, reversals (SHKZG = H) subtract
ekbe["item"] = ekbe.ebeln + "-" + ekbe.ebelp
gr = ekbe[ekbe.item.isin(lines.item)].sort_values(["item", "budat"]).copy()
gr["signed"] = np.where(gr.shkzg == "H", -gr.menge, gr.menge)
gr["cum"] = gr.groupby("item").signed.cumsum()
gr["cum_max"] = gr.groupby("item").cum.cummax()
left = lines[["po_line_id", "item", "cum_end"]].assign(target=lambda d: d.cum_end * 0.999)
rec = pd.merge_asof(left.sort_values("target"), gr[["item", "cum_max", "budat"]].sort_values(["cum_max", "budat"]),
                    left_on="target", right_on="cum_max", by="item", direction="forward")
lines["received_date"] = lines.po_line_id.map(rec.set_index("po_line_id").budat)
closed = lines.elikz.fillna("").str.strip() != ""
last_gr = gr.groupby("item").budat.max()
lines.loc[closed & lines.received_date.isna(), "received_date"] = lines.item.map(last_gr)
lines = lines[~(closed & lines.received_date.isna())]          # closed without any receipt = cancelled

print(f"lines kept: {len(lines):,} | received: {lines.received_date.notna().mean():.0%} | "
      f"date changes: {len(changes):,} | acknowledged: {lines.ack_date.notna().mean():.0%}")

# COMMAND ----------

# MAGIC %md
# MAGIC ## 3. Line attributes (the same columns the demo pipeline expects)

# COMMAND ----------

lines["part_id"] = lines.matnr + "|" + lines.werks
lines["supplier_id"] = lines.lifnr
lines["created_date"] = lines.aedat
lines["need_date"] = lines.original_promise
lines["qty"] = lines.menge
lines["build_id"] = ""

# Quoted lead time: info record (EINE-APLFZ) > PO item (EKPO-PLIFZ) > plant (MARC-PLIFZ) > actual quote
info_lt = (info.assign(werks=info.werks.fillna(""))
           .sort_values("werks", ascending=False)             # plant-specific record first
           .drop_duplicates(["matnr", "lifnr", "ekorg"]).set_index(["matnr", "lifnr", "ekorg"]).aplfz)
lt = pd.Series(info_lt.reindex(list(zip(lines.matnr, lines.lifnr, lines.ekorg))).to_numpy(), index=lines.index)
lt = lt.where(lt > 0, lines.plifz)
marc_lt = plant_mat.set_index(["matnr", "werks"]).plifz
lt = lt.where(lt > 0, pd.Series(marc_lt.reindex(list(zip(lines.matnr, lines.werks))).to_numpy(), index=lines.index))
lt = lt.where(lt > 0, (lines.original_promise - lines.created_date).dt.days)
lines["quoted_lead_days"] = lt.fillna(30).clip(lower=1)

lines["unit_cost"] = lines.netpr / lines.peinh.where(lines.peinh > 0, 1)
lines["log_unit_cost"] = np.log1p(lines.unit_cost.clip(lower=0))
lines["commodity"] = lines.matkl.fillna("NONE")
top_groups = lines.commodity.value_counts().index[:60]
lines.loc[~lines.commodity.isin(top_groups), "commodity"] = "OTHER"
# No SAP field for complexity: proxy = price rank within the material group (0-1)
lines["complexity"] = lines.groupby("commodity").unit_cost.rank(pct=True).fillna(0.5)
created = lines.matnr.map(mat.drop_duplicates("matnr").set_index("matnr").ersda)
lines["is_new_part"] = ((lines.created_date - created).dt.days < 365).astype(int)
n_vendors = info.groupby("matnr").lifnr.nunique().reindex(lines.matnr).to_numpy()
n_vendors = np.where(np.isnan(n_vendors), lines.matnr.map(lines.groupby("matnr").lifnr.nunique()), n_vendors)
lines["single_source"] = (n_vendors <= 1).astype(int)
lines["region"] = lines.lifnr.map(vendors.drop_duplicates("lifnr").set_index("lifnr").land1).fillna("NA")
lines["hist_slip"] = (lines.received_date - lines.original_promise).dt.days
lines = lines.dropna(subset=["original_promise", "created_date"])

PO_COLS = ["po_line_id", "build_id", "part_id", "supplier_id", "qty", "need_date", "created_date",
           "original_promise", "ack_date", "received_date", "quoted_lead_days", "unit_cost",
           "log_unit_cost", "complexity", "is_new_part", "single_source", "region", "commodity",
           "hist_slip"]
po_all = lines[PO_COLS].reset_index(drop=True)

# ERP view on AS_OF: hide anything that happened later (matters when AS_OF is in the past)
erp = po_all.copy()
erp.loc[erp.received_date > AS_OF, ["received_date", "hist_slip"]] = [pd.NaT, np.nan]
erp.loc[erp.ack_date > AS_OF, "ack_date"] = pd.NaT
erp = erp[erp.created_date <= AS_OF]
erp_changes = changes[(changes.change_date <= AS_OF) & changes.po_line_id.isin(erp.po_line_id)]
print(f"ERP view on {AS_OF.date()}: {len(erp):,} lines, {erp.received_date.isna().sum():,} open")
display(erp.head(20))

# COMMAND ----------

# MAGIC %md
# MAGIC ## 4. Snapshots and PO delivery model
# MAGIC
# MAGIC Time-based validation: the test window is the 13 weeks that end `LABEL_MATURITY_DAYS` before
# MAGIC the as-of date (so test labels are known). Training uses only snapshots that are at least
# MAGIC `LABEL_MATURITY_DAYS` older than the test window.

# COMMAND ----------

maturity = pd.Timedelta(days=config.LABEL_MATURITY_DAYS)
first_snapshot = max(HIST_START + pd.Timedelta(days=90), erp.created_date.min() + pd.Timedelta(days=90))
dates = pd.date_range(first_snapshot, AS_OF, freq="W-MON")
snaps = features.build_snapshots(erp, erp_changes, dates)
labeled = snaps[snaps.slip_vs_confirmed.notna()]

test_end = AS_OF - maturity
test_start = test_end - pd.Timedelta(weeks=13)
train_cutoff = test_start - pd.Timedelta(days=1)
train = labeled[(labeled.snapshot_date <= train_cutoff - maturity) & (labeled.received_date <= train_cutoff)]
test = labeled[(labeled.snapshot_date >= test_start) & (labeled.snapshot_date <= test_end)]
print(f"snapshots: {len(dates)} weeks, {len(snaps):,} rows | train {len(train):,} | test {len(test):,}")
if len(train) < 5_000 or len(test) < 1_000:
    print("WARNING: little data for a reliable test - widen lookback_years or the plant list.")

models = tpm.fit_models(train)
widen, _ = tpm.conformal_widening(train)
metrics, coverage, calib, importance = tpm.evaluate(train, test, models, widen)
print(f"P10-P90 coverage on test: {coverage:.1%} (target 80%)")
display(metrics)
display(calib.reset_index().astype({"bucket": str}))
display(importance.rename("share").reset_index().rename(columns={"index": "feature"}))

# COMMAND ----------

# Final model on all mature history, then score every line open on AS_OF
final_train = labeled[labeled.snapshot_date <= AS_OF - maturity]
final = tpm.fit_models(final_train)
final_widen, resid = tpm.conformal_widening(final_train)
resid.to_csv(WORK_DIR / "calibration_residuals.csv", index=False)   # used by the simulation

open_now = snaps[snaps.snapshot_date == AS_OF].copy()
scored = pd.concat([open_now, tpm.predict(final, open_now, final_widen)], axis=1)
scored["predicted_arrival_p50"] = scored.confirmed_date_asof + pd.to_timedelta(scored.slip_p50.round(), unit="D")
scored["top_reasons"] = tpm.top_reasons(final["late"], open_now)
SCORE_COLS = ["po_line_id", "part_id", "supplier_id", "region", "commodity", "qty", "need_date",
              "confirmed_date_asof", "days_to_confirmed_due", "p_late", "slip_p10", "slip_p50",
              "slip_p90", "predicted_arrival_p50", "top_reasons"]
scored = scored[SCORE_COLS].sort_values("p_late", ascending=False).reset_index(drop=True)
for c in ["region", "commodity"]:
    scored[c] = scored[c].astype(str)
print(f"scored {len(scored):,} open PO lines")
display(scored.head(25))

# COMMAND ----------

# MAGIC %md
# MAGIC ## 5. Clear-to-build simulation
# MAGIC
# MAGIC * **Builds:** open production orders (AUFK type 10, AFPO not delivered). Kit date = basic start
# MAGIC   date (AFKO-GSTRP) minus the kitting lead time. Builds already past their kit date are kept
# MAGIC   (they compete for parts first) and flagged.
# MAGIC * **Demand:** open component requirements of those orders (RESB, required minus withdrawn),
# MAGIC   purchased parts only (MARC-BESKZ = F).
# MAGIC * **Supply:** unrestricted stock (MARD-LABST) first, then open PO lines in expected-date order.
# MAGIC   Any shortfall becomes a "not yet ordered" line from the source-list vendor (EORD), arriving no
# MAGIC   earlier than as-of date + quoted lead time.
# MAGIC * **Tool value:** valuation price of the order's material (MBEW) x order quantity.

# COMMAND ----------

KIT = pd.Timedelta(days=config.KITTING_LEAD_DAYS)
BUFFER = pd.Timedelta(days=config.PLANNING_BUFFER_DAYS)

val = valuation.drop_duplicates(["matnr", "bwkey"]).set_index(["matnr", "bwkey"])
price = np.where(val.vprsv == "V", val.verpr, val.stprs) / val.peinh.where(val.peinh > 0, 1)
price = pd.Series(price, index=val.index)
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

purchased = set(plant_mat.loc[plant_mat.beskz == "F", "matnr"] + "|" + plant_mat.loc[plant_mat.beskz == "F", "werks"])
reqs["part_id"] = reqs.matnr + "|" + reqs.werks
reqs["qty"] = (reqs.bdmng - reqs.enmng).clip(lower=0)
demand = (reqs[reqs.aufnr.isin(horizon.build_id) & (reqs.qty > 0) & reqs.part_id.isin(purchased)]
          .groupby(["aufnr", "part_id"], as_index=False).qty.sum().rename(columns={"aufnr": "build_id"}))
demand = demand.merge(horizon[["build_id", "kit_date"]], on="build_id")
horizon = horizon[horizon.build_id.isin(demand.build_id)].reset_index(drop=True)
on_hand = (stock.assign(part_id=stock.matnr + "|" + stock.werks).groupby("part_id").labst.sum())

# Default vendor per part: fixed source (EORD-FLIFN) valid on AS_OF > most recent PO vendor
src = source_list[(source_list.flifn.fillna("") != "") & (source_list.vdatu <= AS_OF) & (source_list.bdatu >= AS_OF)]
default_vendor = (src.assign(part_id=src.matnr + "|" + src.werks).drop_duplicates("part_id")
                  .set_index("part_id").lifnr
                  .combine_first(lines.sort_values("created_date").groupby("part_id").supplier_id.last()))
part_lead = lines.sort_values("created_date").groupby("part_id").quoted_lead_days.last()
part_group = (mat.drop_duplicates("matnr").set_index("matnr").matkl)

# FIFO pegging per part: stock, then open POs by expected date; shortfall -> "not yet ordered"
open_po = scored.merge(erp[["po_line_id"]], on="po_line_id")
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

# COMMAND ----------

rng = np.random.default_rng(config.SEED)
arrivals = ctb.sample_arrivals(supply, erp, rng)
on_hand_demand = on_hand.reindex(demand.part_id.unique()).fillna(0)
demand_sorted, ready = ctb.allocate(demand, supply, on_hand_demand, arrivals)
parts_info = pd.DataFrame({"part_id": demand.part_id.unique()})
parts_info["commodity"] = parts_info.part_id.str.split("|").str[0].map(part_group).fillna("NONE")
parts_info["supplier_id"] = parts_info.part_id.map(default_vendor).fillna("UNKNOWN")
build_risk, delay, shares = ctb.summarise_builds(horizon, demand_sorted, ready, parts_info)

# Expedite list: each blocking (build, part) with the revenue it drives and the open POs behind it
blk = shares.merge(build_risk[["build_id", "p_clear_to_build", "p_miss_quarter", "tool_value_musd"]], on="build_id")
blk["revenue_driven_musd"] = (blk.p_blocks_build / (1 - blk.p_clear_to_build).clip(lower=1e-9)
                              * blk.p_miss_quarter * blk.tool_value_musd)
po_list = (supply[supply.kind == "open PO"].sort_values("confirmed_date_asof")
           .groupby("part_id").po_line_id.apply(lambda s: ", ".join(s.head(5))).rename("open_po_lines"))
expedite = (blk.merge(parts_info, on="part_id").merge(po_list, on="part_id", how="left")
            .sort_values("revenue_driven_musd", ascending=False).reset_index(drop=True))

print(f"builds at risk (P(clear) < 50%): {(build_risk.p_clear_to_build < 0.5).sum()} of {len(build_risk)} | "
      f"revenue at risk: ${build_risk.revenue_at_risk_musd.sum():,.1f}M")
display(build_risk.sort_values("revenue_at_risk_musd", ascending=False).head(25))
display(expedite.head(25))

# COMMAND ----------

# MAGIC %md
# MAGIC ## 6. Save results (Delta tables) and log to MLflow

# COMMAND ----------


def to_spark(pdf):
    """pandas -> Spark with Delta-safe column names (no spaces or %)."""
    pdf = pdf.copy()
    pdf.columns = [re.sub(r"[^0-9a-zA-Z_]+", "_", str(c)).strip("_").lower() for c in pdf.columns]
    for c in pdf.columns:
        if pdf[c].dtype == object or str(pdf[c].dtype) == "category":
            pdf[c] = pdf[c].astype(str)
    return spark.createDataFrame(pdf)


run_meta = dict(as_of_date=str(AS_OF.date()), sap_schema=SRC, plants=",".join(PLANTS) or "all")
outputs = {
    "po_risk_scores": scored,
    "build_risk": build_risk,
    "expedite_list": expedite,
    "po_model_metrics": metrics.assign(p10_p90_coverage=coverage),
}
if OUT:
    for name, pdf in outputs.items():
        (to_spark(pdf.assign(**run_meta)).write.mode("overwrite").option("overwriteSchema", "true")
         .saveAsTable(f"{OUT}.{name}"))
        print(f"wrote {OUT}.{name} ({len(pdf):,} rows)")
else:
    print("output_schema is blank: results not written (set the widget to save Delta tables).")

try:
    import mlflow
    with mlflow.start_run(run_name=f"po_delivery_risk_{AS_OF.date()}"):
        mlflow.log_params({**run_meta, "lookback_years": LOOKBACK_YEARS, "horizon_weeks": HORIZON_WEEKS,
                           "n_sims": N_SIMS, "train_rows": len(train), "test_rows": len(test)})
        ml = metrics.set_index("approach").loc["ML model (LightGBM)"]
        mlflow.log_metrics({"test_mae_days": float(ml["MAE days"]), "test_auc_late": float(ml["AUC late"]),
                            "test_precision_top10": float(ml["precision top10%"]),
                            "test_p10_p90_coverage": float(coverage),
                            "revenue_at_risk_musd": float(build_risk.revenue_at_risk_musd.sum())})
        mlflow.lightgbm.log_model(final["late"], "late_risk_classifier")
    print("MLflow run logged.")
except Exception as exc:  # MLflow is optional
    print(f"MLflow logging skipped: {exc}")
