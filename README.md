# PO Delivery Risk + Clear-to-Build Simulator

An end-to-end demo of two connected supply-chain ML use cases for a semiconductor equipment
maker (high-mix, low-volume tools, long-lead single-source parts):

1. **PO delivery prediction.** For every open purchase-order line: how likely is it to be late,
   and by how many days (a range, not one date)?
2. **Clear-to-build and revenue at risk.** Feed those ranges into a Monte Carlo simulation of
   the build schedule. For each tool build it gives the chance all parts are on hand, which
   parts will block it, and how much revenue could slip past quarter-end.

The `local/` version runs on **synthetic** data shaped like a real ERP. The `dbx/` version runs
the same method on **real SAP ECC tables** in Databricks. Dollar figures are illustrative.

## Repository layout

```
local/                      runs anywhere (laptop, Colab) on synthetic data
  run_all.py                entry point: runs steps 1-5
  requirements.txt
  pipeline/                 the method itself (also reused by the Databricks notebook)
    config.py               settings (dates, horizon, buffers, number of simulation runs)
    generate_data.py        step 1: synthetic ERP data + hidden ground truth
    features.py             step 2: point-in-time feature snapshots
    train_po_model.py       step 3: PO delivery models, baselines, calibration, scoring
    clear_to_build.py       step 4: Monte Carlo clear-to-build, expedite list, backtest
    report.py               step 5: writes outputs/results.md
  outputs/results.md        latest results
dbx/                        Databricks
  sap_ecc_databricks.py     notebook: SAP ECC (rd_ecc) -> model -> simulation -> Delta tables + MLflow
docs/
  PO_Delivery_Risk_Overview.pptx   9-slide overview deck
```

## Run locally (or in Colab)

```
cd local
python -m pip install -r requirements.txt
python run_all.py          # about 2 minutes; writes local/outputs/results.md
```

## Run on Databricks with SAP ECC data

1. Add this repo as a Databricks **Git folder** (keep the whole repo: the notebook imports `local/pipeline/`).
2. Open `dbx/sap_ecc_databricks.py`, attach a cluster (Databricks Runtime ML 14.3 LTS or newer).
3. Set the widgets (`sap_schema` = `rd_ecc`, `output_schema`, `plants`, ...) and **Run all**.

It reads EKKO, EKPO, EKET, EKES, EKBE, CDHDR, CDPOS, LFA1, MARA, MARC, MARD, MBEW, EINA, EINE,
EORD, AUFK, AFKO, AFPO and RESB, and writes `po_risk_scores`, `build_risk`, `expedite_list` and
`po_model_metrics` as Delta tables.

---

## Why this matters (business problem)

A tool worth several million dollars cannot ship if **one** of its roughly 47 purchased parts is
missing. Today, planners trust the supplier's confirmed date, and the problem shows up when the
part doesn't arrive. That leads to:

- **Expediting and air freight costs**, paid at the last minute.
- **Build slips that push revenue into the next quarter.**
- **Excess safety stock**, because nobody trusts the dates.

In the backtest below, the "trust the supplier" view flagged **1** build as short. **51 of 85**
actually slipped. The model ranks those builds with an AUC of **0.85**.

---

## Step 1: Generate a realistic supply chain (`generate_data.py`)

| Entity | Count | Notes |
|---|---|---|
| Suppliers | 60 | 7 regions, 8 commodities (RF power, vacuum, robotics, ceramics, quartz...) |
| Parts | 180 | Quoted lead time 4 to 16 weeks, 40% single-source, some with safety stock |
| Products / BOMs | 4 tool families | About 47 parts each, some shared across products |
| Builds | 1,049 over 3 years | Weekly rate follows an industry **up/down cycle** |
| PO lines | 49k | One per (build, part), due 28 days before kitting (planning buffer) |

Each PO line's **true slip** comes from hidden drivers:

- Supplier reliability, which gets worse over time for some suppliers
- Supplier backlog
- Commodity and part complexity
- New part numbers
- Lunar New Year and Golden Week
- Missing acknowledgements
- Random **supplier disruptions** that hit every line from that supplier for 3 to 8 weeks

Suppliers also **push out their confirmed date in steps**, revealing part of the slip over time,
just like in a real ERP.

The generator writes two views:
- `data/erp_*.csv`: only what the ERP knows on **TODAY (2025-07-07)**. No future receipts, date changes or POs.
- `data/truth_*.csv`: what actually happened. It is used **only** in the final backtest.

## Step 2: Point-in-time snapshots (`features.py`)

**This is the most important design decision.** Promise dates are overwritten in the ERP. If you
train on today's table, the model "knows" information that wasn't available when the
prediction would have been made (leakage). It looks great offline and fails in production.

So for **every Monday** we take every PO line that was open that day and compute features using
**only data known that day**:

| Group | Examples |
|---|---|
| PO line | days until confirmed due date, % of lead time elapsed, acknowledged?, days without acknowledgement |
| Change history | number of push-outs, total days pushed, size of last push, days since last change |
| Supplier (rolling) | 12-month avg slip, late rate, worst-case (P90) slip, 90-day trend, backlog vs normal |
| Market | total open POs vs past year, average slip across all suppliers (captures industry cycles) |
| Part | historical slip of this part, complexity, new part, single source, cost |
| Calendar | due near Lunar New Year or Golden Week, quarter-end, month |

**Label:** days the part arrived after the confirmed date as known on that day. "Late" means more than 7 days.
This gives 119 weekly snapshots and about 370k rows.

## Step 3: PO delivery model (`train_po_model.py`)

- **LightGBM classifier** gives P(late), which ranks the buyer's action list.
- **LightGBM quantile regression** at P10 / P50 / P90 gives a slip *range*, which step 4 needs.
- **Time-based split:** train on snapshots until late 2024, test on Q1 2025. Never split randomly.
- **Label maturity (120 days):** only train on snapshots old enough that nearly all their lines have arrived.
- **Conformal calibration:** widen the P10-P90 band using errors on a held-out slice, so it really covers about 80%.
- **SHAP explanations:** each line gets its top 3 reasons in plain words, for example
  "supplier late rate last 12m = 0.96; days without supplier acknowledgement = 26".

**Results on the out-of-time test (57k rows):**

| Approach | MAE days | AUC (late) | Precision in top 10% |
|---|---|---|---|
| A: trust supplier confirmed date | 8.66 | n/a | n/a |
| B: supplier historical average | 6.26 | 0.69 | 75% |
| **ML model** | **5.73** | **0.80** | **92%** |

The 10% of lines the model flags are late 92% of the time, so buyers spend their time on
the right POs. The model also gives **early warnings**: 356 lines due more than 2 weeks
out have P(late) ≥ 50% even though the supplier has not pushed the date yet.

## Step 4: Clear-to-build simulation (`clear_to_build.py`)

For the 85 builds in the next 12 weeks (3,643 supply lines), it runs 2,000 simulations:

1. **Sample an arrival date for every supply line.**
   `slip = model P50 + supplier-week shock + line-level noise`. Both error terms are drawn from the
   model's own held-out errors (a *hierarchical bootstrap*). POs not placed yet use the supplier's
   historical slip.
2. **Allocate supply to builds** first-come-first-served by kit date. On-hand stock and early
   arrivals are used first (simple MRP pegging).
3. **Build ready date** is the latest part-ready date. It is late if that is after the kit date.

**Outputs:**
- **Per build:** P(clear-to-build), expected delay, P(miss quarter-end), revenue at risk, and the top blocking parts.
- **Expedite list:** PO lines ranked by the revenue they put at risk. Use it to decide where to spend expedite money.

**Backtest against what actually happened after TODAY:**

| | Trust supplier dates | Simulation |
|---|---|---|
| Builds flagged | 1 | ranked by risk |
| Recall of the 51 builds that slipped | 2% | AUC 0.85, 94% precision at P ≥ 0.5 |
| The 3 builds that missed quarter-end ($20.8M) | 0 caught | **all 3 in the top-4 list** |

## Five problems found while building this (good interview material)

Each one is a real-world trap. The fix is in the code.

1. **Every build looked late.** With about 47 parts per build, one late part is almost certain if POs
   are due exactly on the kit date. Real planners order earlier (planning buffer) and keep safety
   stock. **Fix:** a 28-day buffer and safety stock on 45% of parts.
2. **Thin tails.** A normal distribution fitted to P10/P90 badly under-predicted rare 30+ day slips,
   which are the ones that stop builds. **Fix:** sample the model's real empirical errors.
3. **No tail dependence.** The data showed that when one of a supplier's lines is in the worst 5%,
   **45%** of its other lines that week are too. A Gaussian copula gives 13%, and a t-copula about 29%.
   **Fix:** a hierarchical bootstrap with one shared "supplier-week shock" per simulation. Build-level
   AUC went from **0.62 to 0.80**.
4. **Label censoring.** Snapshots near the training cutoff only contain lines that had *already*
   arrived, so very late lines are missing. **Fix:** a 120-day label maturity window.
5. **Drift in an upcycle.** The late rate rose from about 25% to 40% in Q1 2025 as demand ramped.
   Market-wide load features helped (build AUC 0.85), but probabilities are still under-confident.
   Ranking holds up. **In production:** retrain monthly, recalibrate on the most recent mature data,
   and add external signals (book-to-bill, supplier capacity surveys).

## Business case (illustrative, replace with real figures)

| Lever | Example assumption | Annual value |
|---|---|---|
| Less expediting and air freight | $40M spend × 20% avoided via earlier, targeted chasing | $8M |
| Buyer productivity | 200 buyers × 3 h/week no longer spent manually triaging | about $2M |
| Revenue timing protected | 10 tools/yr × $5M kept in quarter | $50M revenue timing |
| Safety stock right-sizing | 5% of $500M buffer stock × 20% carrying cost | $5M/yr + $25M cash |

**Prove it with a holdout:** give the risk list to some commodities or buyers and not others,
then compare expedite spend and build slips after 1–2 quarters.

## Mapping to a real ERP (SAP example)

| Demo table | SAP source |
|---|---|
| `erp_po_lines` | EKKO / EKPO / EKET (schedule lines), EKBE (goods receipts) |
| `erp_po_changes` | CDHDR / CDPOS change documents on EKET-EINDT, EKES confirmations |
| `erp_parts`, `erp_suppliers` | MARA / MARC, LFA1 |
| `erp_bom`, `erp_builds` | STPO / STKO, production or planned orders (AFKO / PLAF), MRP pegging |

**Production setup:** nightly snapshot job (Airflow/dbt) → scoring → risk list in Power BI or
Streamlit → weekly simulation → expedite list for planners. Track drift and accuracy weekly once
actual receipts come in, and retrain monthly.

## Limitations and next steps

- One backtest point in time (85 builds). A real project would run a **rolling-origin backtest** over many past quarters.
- One PO line per (build, part); no partial receipts, alternate parts or second sources.
- Allocation is simple first-come-first-served. Real MRP has priorities, reservations and buyer actions (expedites).
- Next steps: an optimization layer (which expedites give the most revenue per dollar), a GenAI
  parser for supplier confirmation emails (better acknowledgement data), and survival models for censored lines.
