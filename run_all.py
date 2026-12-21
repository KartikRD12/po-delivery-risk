"""Run the whole demo end to end:  python run_all.py   (about 2 minutes)"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent / "pipeline"))

import generate_data      # noqa: E402
import train_po_model     # noqa: E402
import clear_to_build     # noqa: E402
import report             # noqa: E402

if __name__ == "__main__":
    generate_data.main()                 # step 1: synthetic ERP + hidden truth
    m1 = train_po_model.main()           # steps 2-3: snapshots, PO delivery model, scoring
    m2 = clear_to_build.main()           # step 4: Monte Carlo clear-to-build + backtest
    path = report.write_report(m1, m2)   # step 5: markdown report
    print(f"[5] report written to {path}")
