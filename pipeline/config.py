"""Shared settings for the demo. Change these to resize the synthetic world."""
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"          # generated CSVs (gitignored, reproducible from SEED)
OUT_DIR = ROOT / "outputs"        # reports committed to the repo

SEED = 42

# Simulated calendar
START = pd.Timestamp("2023-01-02")     # first build week
END = pd.Timestamp("2025-12-29")       # last build week (schedule is known in advance)
TODAY = pd.Timestamp("2025-07-07")     # "now": the ERP only knows what happened before this

# Model validation split (time-based, never random)
TRAIN_CUTOFF = pd.Timestamp("2024-12-30")   # train on snapshots up to here, labels known by here
TEST_START = pd.Timestamp("2025-01-06")
TEST_END = pd.Timestamp("2025-03-31")       # test labels must be known by TODAY

# Label maturity: only train on snapshots at least this old, so nearly all their PO lines have
# arrived. Otherwise the very late lines are missing from training (censoring) and the model
# learns that lateness is rarer than it really is.
LABEL_MATURITY_DAYS = 120

LATE_THRESHOLD_DAYS = 7      # "late" = arrives > 7 days after the current confirmed date
KITTING_LEAD_DAYS = 7        # parts must be on hand this many days before the build starts
PLANNING_BUFFER_DAYS = 28   # MRP asks suppliers to deliver this many days before the kit date
BUILD_TO_SHIP_DAYS = 21      # build + test time before a tool ships (revenue recognised at ship)

# Use case 2 simulation
HORIZON_WEEKS = 12
N_SIMS = 2000
