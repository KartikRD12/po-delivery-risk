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

# <pipeline-code>
# Reuse the repo's pipeline code: this notebook is in dbx/, the code is in local/pipeline/
PIPELINE = Path(os.getcwd()).parent / "local" / "pipeline"
if not PIPELINE.exists():
    raise FileNotFoundError("local/pipeline not found. Open this notebook inside the Git folder, or use "
                            "dbx/sap_ecc_databricks_standalone.py, which can be pasted on its own.")
sys.path.insert(0, str(PIPELINE))
# </pipeline-code>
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
