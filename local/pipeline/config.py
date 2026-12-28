"""Fixed settings, shared by the local demo and the Databricks notebook. On Databricks there is nothing to fill in here."""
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
