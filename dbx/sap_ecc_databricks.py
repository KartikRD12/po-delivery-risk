# Databricks notebook source
# MAGIC %md
# MAGIC # PO delivery risk + clear-to-build on SAP ECC (Databricks)
# MAGIC
# MAGIC This notebook runs the same method as `local/run_all.py`, but on **real SAP ECC tables** instead of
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
# MAGIC MARC, MARD, MBEW, EINA, EINE, EORD, AUFK, AFKO, AFPO, RESB. Optional: T001K, T001, TCURX (currency).
# MAGIC
# MAGIC **How to run:** put the whole repo in a Databricks Git folder, open `dbx/sap_ecc_databricks.py`,
# MAGIC attach serverless compute or a single-user cluster (Runtime ML 15.4 LTS or newer), set the widgets at
# MAGIC the top, then **Run all**.
# MAGIC
# MAGIC **Past as-of dates:** the PO model can be replayed for any past date, because SAP keeps dated
# MAGIC history for POs. The clear-to-build part cannot: stock, requirements and production orders only
# MAGIC show today's state. It is skipped for past dates unless `simulate_builds` = `yes`, which is only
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

dbutils.widgets.text("catalog", "", "Unity Catalog catalog (blank = default)")
dbutils.widgets.text("sap_schema", "prd.rd_ecc", "SAP ECC schema (or catalog.schema)")
dbutils.widgets.text("output_schema", "", "Write results to schema or catalog.schema (blank = don't write)")
dbutils.widgets.text("sap_client", "", "SAP client MANDT (blank = no filter)")
dbutils.widgets.text("plants", "", "Plants WERKS, comma-separated (blank = all)")
dbutils.widgets.text("as_of_date", "", "As-of date YYYY-MM-DD (blank = today)")
dbutils.widgets.text("lookback_years", "3", "Years of PO history to use")
dbutils.widgets.text("horizon_weeks", "12", "Clear-to-build horizon (weeks)")
dbutils.widgets.text("n_sims", "2000", "Monte Carlo runs")
dbutils.widgets.text("max_training_rows", "1500000", "Snapshot rows to keep (lower = less memory)")
dbutils.widgets.text("simulate_builds", "auto", "Clear-to-build: auto (only if as-of is current) / yes / no")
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
OUTPUT_SCHEMA = dbutils.widgets.get("output_schema").strip()
SAP_CLIENT = dbutils.widgets.get("sap_client").strip()
PLANTS = [p.strip() for p in dbutils.widgets.get("plants").split(",") if p.strip()]
LOOKBACK_YEARS = int(dbutils.widgets.get("lookback_years") or 3)
HORIZON_WEEKS = int(dbutils.widgets.get("horizon_weeks") or 12)
N_SIMS = int(dbutils.widgets.get("n_sims") or 2000)

as_of_text = dbutils.widgets.get("as_of_date").strip()
RUN_DAY = pd.Timestamp.today().normalize()
AS_OF = pd.Timestamp(as_of_text) if as_of_text else RUN_DAY   # weekly snapshots count back from here
if AS_OF > RUN_DAY:
    raise ValueError("as_of_date is in the future.")
SIM_MODE = dbutils.widgets.get("simulate_builds").strip().lower() or "auto"
if SIM_MODE not in {"auto", "yes", "no"}:
    raise ValueError("simulate_builds must be auto, yes or no.")
SIMULATE = SIM_MODE == "yes" or (SIM_MODE == "auto" and (RUN_DAY - AS_OF).days <= 1)
FX = {"USD": 1.0, **{k.strip().upper(): float(v) for k, v in
                     (x.split(":") for x in dbutils.widgets.get("fx_to_usd").split(",") if x.strip())}}
CONF_TYPES = [t.strip().upper() for t in dbutils.widgets.get("confirmation_types").split(",") if t.strip()]
MAX_ROWS = int(dbutils.widgets.get("max_training_rows") or 1_500_000)
MAX_PO_LINES = 3_000_000                      # stop with a clear message instead of running out of memory
DEAD_PO_DAYS = int(dbutils.widgets.get("dead_po_days") or 180)
HIST_START = AS_OF - pd.DateOffset(years=LOOKBACK_YEARS)



def full_name(schema):     # "schema" -> "catalog.schema" when a catalog is set
    return f"{CATALOG}.{schema}" if CATALOG and schema and "." not in schema else schema


SRC, OUT = full_name(SAP_SCHEMA), full_name(OUTPUT_SCHEMA)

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
    sdf = spark.createDataFrame(pdf, schema=T.StructType(fields))
    for c in date_cols:
        sdf = sdf.withColumn(c, F.to_date(c))
    return sdf


def show(pdf):
    display(to_spark(pdf))


KEY_WIDTH = {"ebeln": 10, "ebelp": 5, "etenr": 4, "etens": 4, "aufnr": 12}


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
        else:  # 'YYYYMMDD' text; '00000000' and junk become null
            df = df.withColumn(c, F.to_date(F.expr(
                f"try_to_timestamp(trim(cast(`{c}` as string)), 'yyyyMMdd')")))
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
ekko = (sap("EKKO", ["ebeln", "bstyp", "loekz", "lifnr", "reswk?", "ekorg", "aedat", "waers"],
            dates=["aedat"])
        .filter((F.col("bstyp") == "F") & blank("loekz"))
        # stock transfer orders have no vendor: use the supplying plant instead
        .withColumn("lifnr", F.when(blank("lifnr"), F.concat(F.lit("PLANT-"), F.col("reswk"))).otherwise(F.col("lifnr")))
        .drop("bstyp", "loekz", "reswk"))
ekpo = plant_filter(
    sap("EKPO", ["ebeln", "ebelp", "loekz", "matnr", "werks", "matkl", "netpr", "peinh",
                 "plifz?", "elikz", "retpo?", "umrez", "umren"],
        numbers=["netpr", "peinh", "plifz", "umrez", "umren"])
    .filter(blank("loekz") & ~blank("matnr") & blank("retpo")).drop("loekz", "retpo"))   # no returns
eket = (sap("EKET", ["ebeln", "ebelp", "etenr", "eindt", "slfdt?", "menge"],
            dates=["eindt", "slfdt"], numbers=["menge"])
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
# Supplier confirmations (AB = order acknowledgement, LA = shipping notification / inbound delivery)
ekes_sp = (sap("EKES", ["ebeln", "ebelp", "etens", "ebtyp", "eindt", "menge", "erdat"],
               dates=["eindt", "erdat"], numbers=["menge"])
           .filter(F.col("ebtyp").isin(CONF_TYPES) & (F.col("menge") > 0))
           .join(po_items.select("ebeln", "ebelp"), ["ebeln", "ebelp"], "left_semi"))

# Goods receipts (PO history, transaction type 1 = goods receipt)
ekbe_sp = (ekbe_gr.join(po_items.select("ebeln", "ebelp"), ["ebeln", "ebelp"], "left_semi")
           .groupBy("ebeln", "ebelp", "budat", "shkzg").agg(F.sum("menge").alias("menge")))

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
resb = (sap("RESB", ["aufnr", "matnr", "werks", "bdmng", "enmng", "xloek", "kzear",
                     "dumps?", "schgt?"], numbers=["bdmng", "enmng"])
        .filter(blank("xloek") & blank("kzear") & blank("dumps") & blank("schgt") & ~blank("aufnr") & ~blank("matnr"))
        .withColumn("qty", F.col("bdmng") - F.coalesce("enmng", F.lit(0.0))).filter(F.col("qty") > 0)
        .join(orders_sp.select("aufnr"), "aufnr", "left_semi")
        .groupBy("aufnr", "matnr", "werks").agg(F.sum("qty").alias("qty")))

# --- Master data, only for materials and vendors that appear above ------------------------------
bought = po_items.select("matnr").distinct()
parts_used = (bought.unionByName(resb.select("matnr")).distinct()) if SIMULATE else bought
po_vendors = po_items.select("lifnr").distinct()
lfa1 = sap("LFA1", ["lifnr", "land1"]).join(po_vendors, "lifnr", "left_semi")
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


def load(name, df):
    print(f"loading {name:<22}", end=" ", flush=True)
    start = time.time()
    pdf = to_pd(df)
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
lines = load("PO lines", lines_sp)
found = {str(t): n for t, n in to_pd(conf_types_sp).itertuples(index=False)}
print(f"confirmation types in EKES for these POs: {found or 'none'} | used: {CONF_TYPES}")
ekes = load("confirmations", ekes_sp)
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

currency_of_plant = {}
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

for df in (lines, ekes, ekbe, cd, mat, orders, source_list):
    for c in df.columns:
        if c in {"aedat", "eindt", "slfdt", "erdat", "budat", "udate", "ersda", "gstrp",
                 "vdatu", "bdatu"}:
            df[c] = pd.to_datetime(df[c])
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
# MAGIC   Reversed receipts do not count. Items closed with "delivery completed" (ELIKZ) take their last
# MAGIC   GR date. What is still to come on a partly received line is kept as its open quantity.
# MAGIC * **Units:** order quantities are converted to the base unit (EKPO-UMREZ/UMREN), the unit of stock
# MAGIC   and requirements.
# MAGIC * **Dead lines:** never received `dead_po_days` after their due date = treated as cancelled.

# COMMAND ----------


def sap_date_text(s):
    return pd.to_datetime(s.astype(str).str.strip(), format="%Y%m%d", errors="coerce")


lines["item"] = lines.ebeln + "-" + lines.ebelp
lines["po_line_id"] = lines.item + "-" + lines.etenr
to_base = (lines.umrez / lines.umren).where((lines.umrez > 0) & (lines.umren > 0), 1.0)
lines["to_base"] = to_base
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
lines["ack_date"] = lines.po_line_id.map(conf[conf.ebtyp != "LA"].groupby("po_line_id").erdat.min())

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
rec["budat"] = pd.MultiIndex.from_frame(rec[["item", "lasting"]]).map(gr.groupby(["item", "lasting"]).budat.min())
lines["received_date"] = pd.to_datetime(lines.po_line_id.map(rec.set_index("po_line_id").budat))
net = gr.groupby("item").signed.sum()
lines["open_qty"] = (lines.cum_end - lines.item.map(net).fillna(0)).clip(lower=0).clip(upper=lines.menge)
closed = lines.elikz.fillna("").str.strip() != ""
last_gr = gr[gr.signed > 0].groupby("item").budat.max()[lambda d: d.index.isin(net.index[net > 0])]
lines.loc[closed & lines.received_date.isna(), "received_date"] = lines.item.map(last_gr)
latest_due = lines.po_line_id.map(ev.groupby("po_line_id").expected.last()).fillna(lines.original_promise)
unreceived = lines.received_date.isna()
too_old = (lines.aedat < HIST_START) & ~unreceived                 # only read to find old open POs
cancelled = closed & unreceived
dead = unreceived & ~closed & (latest_due < AS_OF - pd.Timedelta(days=DEAD_PO_DAYS))
print(f"dropped: {cancelled.sum():,} closed without receipt, {dead.sum():,} dead (overdue > {DEAD_PO_DAYS} days)")
lines = lines[~(too_old | cancelled | dead)].copy()
if lines.empty:
    raise ValueError("No usable PO lines left after filtering: check the as-of date and the goods receipts.")
del ekbe, gr, rec, target, ekes, ekes_cd, cd, conf, conf_events, req_events, ev      # free memory

print(f"lines kept: {len(lines):,} | received: {lines.received_date.notna().mean():.0%} | "
      f"date changes: {len(changes):,} | acknowledged: {lines.ack_date.notna().mean():.1%}")
if lines.ack_date.notna().mean() < 0.01:
    print("NOTE: almost no order acknowledgements found. Expected dates then come from EKET, and the "
          "acknowledgement features add nothing. See the confirmation types printed above.")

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

PO_COLS = ["po_line_id", "build_id", "part_id", "supplier_id", "qty", "need_date", "created_date",
           "original_promise", "ack_date", "received_date", "quoted_lead_days", "unit_cost",
           "log_unit_cost", "complexity", "is_new_part", "single_source", "region", "commodity",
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
metrics, coverage, calib, importance = tpm.evaluate(train, test, models, widen)
print(f"P10-P90 coverage on test: {coverage:.1%} (target 80%)")
show(metrics)
timing = tpm.evaluate_by_timing(train, test, models, widen)
print("Same test split by due date. Judge the model on 'not yet due': overdue lines are late for certain.")
show(timing)
rolling = tpm.rolling_po_backtest(snaps, AS_OF)
show(rolling)
show(calib.reset_index().astype({"bucket": str}))
show(importance.rename("share").reset_index().rename(columns={"index": "feature"}))

# COMMAND ----------

# Final model on all mature history, then score every line open on AS_OF
print(f"training the final models ... ({time.time() - started:.0f} s so far)", flush=True)
final = tpm.fit_models(tpm.mature(snaps, AS_OF))
final_widen, resid = tpm.heldout_errors(snaps, AS_OF)          # errors are reused by the simulation

open_now = snaps[snaps.snapshot_date == AS_OF].copy()
scored = pd.concat([open_now, tpm.predict(final, open_now, final_widen)], axis=1)
scored["predicted_arrival_p50"] = scored.confirmed_date_asof + pd.to_timedelta(scored.slip_p50.round(), unit="D")
scored["top_reasons"] = tpm.top_reasons(final["late"], open_now)
SCORE_COLS = ["po_line_id", "part_id", "supplier_id", "region", "commodity", "qty", "open_qty", "need_date",
              "confirmed_date_asof", "days_to_confirmed_due", "p_late", "slip_p10", "slip_p50",
              "slip_p90", "predicted_arrival_p50", "top_reasons"]
scored = scored[SCORE_COLS].sort_values("p_late", ascending=False).reset_index(drop=True)
for c in ["region", "commodity"]:
    scored[c] = scored[c].astype(str)
print(f"scored {len(scored):,} open PO lines")
show(scored.head(25))

# COMMAND ----------

# MAGIC %md
# MAGIC ## 5. Clear-to-build simulation
# MAGIC
# MAGIC * **Builds:** open production orders (AUFK type 10, AFPO not delivered). Kit date = basic start
# MAGIC   date (AFKO-GSTRP) minus the kitting lead time. Builds already past their kit date are kept
# MAGIC   (they compete for parts first) and flagged.
# MAGIC * **Demand:** open component requirements of those orders (RESB, required minus withdrawn),
# MAGIC   purchased parts only (MARC-BESKZ = F, or X = both when the part has been bought before).
# MAGIC * **Supply:** unrestricted stock (MARD-LABST) first, then the open quantity of PO lines in expected-date order.
# MAGIC   Any shortfall becomes a "not yet ordered" line from the source-list vendor (EORD), arriving no
# MAGIC   earlier than as-of date + quoted lead time.
# MAGIC * **Tool value:** valuation price of the order's material (MBEW) x order quantity, in USD. This is
# MAGIC   **cost, not selling price**: replace it with the sales order value (VBAP) for true revenue at risk.

# COMMAND ----------

build_risk = expedite = None
if not SIMULATE:
    print("Clear-to-build skipped: stock and requirements in SAP only show today's state (see simulate_builds).")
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
              .groupby(["aufnr", "part_id"], as_index=False).qty.sum().rename(columns={"aufnr": "build_id"}))
    demand = demand.merge(horizon[["build_id", "kit_date"]], on="build_id")
    horizon = horizon[horizon.build_id.isin(demand.build_id)].reset_index(drop=True)
    print(f"production orders loaded: {builds.build_id.nunique():,} | in the {HORIZON_WEEKS}-week window with purchased parts: "
          f"{len(horizon):,} | of those with a tool value above 0: {(horizon.tool_value_musd > 0).sum():,}")
    if len(horizon) and (horizon.tool_value_musd > 0).mean() < 0.5:
        print(f"NOTE: most builds have no value, so revenue at risk is understated. Plant currency: "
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

    # Where do the parts for upcoming builds come from? Explains the result: many "not ordered" or
    # overdue parts mean the builds really look blocked in SAP (or stock is kept where MARD does not show it)
    soon = demand[demand.kit_date > AS_OF].sort_values(["part_id", "kit_date", "build_id"])
    earlier = demand[demand.kit_date <= AS_OF].groupby("part_id").qty.sum()
    need_by = soon.groupby("part_id").qty.cumsum() + soon.part_id.map(earlier).fillna(0)
    have = soon.part_id.map(on_hand).fillna(0)
    on_time = have + soon.part_id.map(open_po[open_po.confirmed_date_asof >= AS_OF].groupby("part_id").qty.sum()).fillna(0)
    any_po = have + soon.part_id.map(open_po.groupby("part_id").qty.sum()).fillna(0)
    source = np.select([need_by <= have + 1e-6, need_by <= on_time + 1e-6, need_by <= any_po + 1e-6],
                       ["1 in stock", "2 on a PO not yet due", "3 needs a PO that is overdue"], "4 not ordered")
    source = soon.assign(source=source)
    where_from = source.groupby("source").agg(requirements=("qty", "size"), builds=("build_id", "nunique")).reset_index()
    where_from["share_of_requirements"] = where_from.requirements / max(len(source), 1)
    print("Where the parts of upcoming builds come from:")
    show(where_from)
    # How far is each upcoming build from complete? One missing part blocks a build just like twenty do
    short = source.assign(missing=source.source != "1 in stock", not_ordered=source.source == "4 not ordered")
    short = short.groupby("build_id")[["missing", "not_ordered"]].sum()
    bands = pd.cut(short.missing, [-1, 0, 2, 5, 10, np.inf],
                   labels=["0 complete", "1-2 parts", "3-5 parts", "6-10 parts", "more than 10 parts"])
    missing_parts = short.groupby(bands.astype(str)).agg(builds=("missing", "size"), avg_parts_missing=("missing", "mean"),
                                                         avg_parts_not_ordered=("not_ordered", "mean")).reset_index()
    missing_parts = missing_parts.rename(columns={"missing": "parts_not_in_stock_today"}).sort_values("avg_parts_missing")
    print("Upcoming builds by number of parts not in stock today:")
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

    # Expedite list: each blocking (build, part), the revenue that expediting it alone would protect,
    # and the open POs behind it
    po_list = (supply[supply.kind == "open PO"].sort_values("confirmed_date_asof")
               .groupby("part_id").po_line_id.apply(lambda s: ", ".join(s.head(5))).rename("open_po_lines"))
    expedite = (blockers.merge(parts_info, on="part_id").merge(po_list, on="part_id", how="left")
                .sort_values(["revenue_saved_if_expedited_musd", "p_blocks_build"], ascending=False).reset_index(drop=True))

    upcoming = build_risk[~build_risk.already_past_kit_date]
    print(f"upcoming builds at risk (P(clear) < 50%): {(upcoming.p_clear_to_build < 0.5).sum()} of {len(upcoming)} | "
          f"already past kit date: {len(build_risk) - len(upcoming)} | "
          f"revenue at risk: ${build_risk.revenue_at_risk_musd.sum():,.1f}M")
    show(build_risk.sort_values("revenue_at_risk_musd", ascending=False).head(25))
    show(expedite.head(25))

# COMMAND ----------

# MAGIC %md
# MAGIC ## 6. Save results (Delta tables)

# COMMAND ----------


PLANTS = [PLANTS] if isinstance(PLANTS, str) else list(PLANTS)      # also accept PLANTS = "4070"
run_meta = dict(as_of_date=str(AS_OF.date()), sap_schema=SRC, plants=",".join(PLANTS) or "all")
outputs = {
    "po_risk_scores": scored,
    "build_risk": build_risk,
    "expedite_list": expedite,
    "po_model_metrics": metrics.assign(p10_p90_coverage=coverage),
    "po_model_backtest": rolling,
    "po_model_by_timing": timing,
}
if OUT:
    for name, pdf in outputs.items():
        if pdf is None or pdf.empty:
            continue
        table, sdf = f"{OUT}.{name}", to_spark(pdf.assign(**run_meta))
        writer = sdf.write.format("delta").option("mergeSchema", "true")
        if spark.catalog.tableExists(table):     # keep history; a re-run replaces only its own date + plants
            writer = writer.mode("overwrite").option(
                "replaceWhere", f"as_of_date = '{run_meta['as_of_date']}' AND plants = '{run_meta['plants']}'")
        writer.saveAsTable(table)
        print(f"wrote {table} ({len(pdf):,} rows)")
else:
    print("output_schema is blank: results not written (set the widget to save Delta tables).")

# COMMAND ----------

# MAGIC %md
# MAGIC ## 7. Monitoring: were earlier predictions right?
# MAGIC
# MAGIC Every run is kept by `as_of_date`. Once the lines of an earlier run have been due for
# MAGIC `LABEL_MATURITY_DAYS`, compare them with the goods receipts. Retrain or investigate when the model
# MAGIC error approaches the error of simply trusting the confirmed date, or coverage drifts from 80%.

# COMMAND ----------

if OUT:
    cutoff = AS_OF - pd.Timedelta(days=config.LABEL_MATURITY_DAYS)
    past = to_pd(spark.table(f"{OUT}.po_risk_scores")
                 .filter((F.col("as_of_date") < str(AS_OF.date())) & (F.col("plants") == run_meta["plants"])
                         & (F.col("confirmed_date_asof") <= F.lit(cutoff.date())))
                 .select("as_of_date", "po_line_id", "confirmed_date_asof", "p_late", "slip_p10", "slip_p50", "slip_p90"))
    past = past.merge(erp[["po_line_id", "received_date"]], on="po_line_id")
    if past.empty:
        print("No earlier predictions are old enough to check yet.")
    else:
        slip = (past.received_date.fillna(AS_OF) - pd.to_datetime(past.confirmed_date_asof)).dt.days
        monitoring = past.assign(
            err_model=(slip - past.slip_p50).abs(), err_confirmed=slip.abs(),
            late=(slip > config.LATE_THRESHOLD_DAYS).astype(float),
            covered=((slip >= past.slip_p10) & (slip <= past.slip_p90)).astype(float),
        ).groupby("as_of_date").agg(lines=("po_line_id", "size"), mae_model=("err_model", "mean"),
                                    mae_confirmed_date=("err_confirmed", "mean"), predicted_late=("p_late", "mean"),
                                    actual_late=("late", "mean"), coverage=("covered", "mean")).reset_index()
        show(monitoring)
        (to_spark(monitoring.assign(checked_on=str(AS_OF.date()), plants=run_meta["plants"])).write.format("delta")
         .mode("overwrite").option("overwriteSchema", "true").saveAsTable(f"{OUT}.po_model_monitoring"))

# COMMAND ----------

# MAGIC %md
# MAGIC ## 8. Log the run and all four models to MLflow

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
                            "interval_widening_days": float(final_widen)})
        if build_risk is not None:
            mlflow.log_metric("revenue_at_risk_musd", float(build_risk.revenue_at_risk_musd.sum()))
        for key, model in final.items():
            mlflow.lightgbm.log_model(model, "late_risk_classifier" if key == "late" else f"slip_p{key * 100:.0f}")
    print("MLflow run logged.")
except Exception as exc:  # MLflow is optional
    print(f"MLflow logging skipped: {exc}")
