# PO Delivery Risk + Clear-to-Build Simulator

An end-to-end demo of two connected supply-chain ML use cases for a semiconductor equipment
maker (high-mix, low-volume tools, long-lead single-source parts):

1. **PO delivery prediction.** For every open purchase-order line: how likely is it to come more than
   7 or more than 30 days late, and why? The result is a weekly **watch list for buyers**: lines that
   still look fine in the ERP, but will probably come late.
2. **Clear-to-build and revenue at risk.** Feed the likely delays into a Monte Carlo simulation of
   the build schedule. For each tool build it gives the chance all parts are on hand, which
   parts will block it, and how much revenue could slip past quarter-end.

The `local/` version runs on **synthetic** data shaped like a real ERP. The `dbx/` version runs
the same method on **real SAP ECC tables** in Databricks. Dollar figures are illustrative.

## Repository layout

```
local/                      runs anywhere (laptop, Colab) on synthetic data
  run_all.py                entry point: runs steps 1-6 (--quick skips step 5)
  requirements.txt
  pipeline/                 the method itself (also reused by the Databricks notebook)
    config.py               settings (dates, horizon, buffers, number of simulation runs)
    generate_data.py        step 1: synthetic ERP data + hidden ground truth
    features.py             step 2: point-in-time feature snapshots
    train_po_model.py       step 3: PO delivery models, baselines, calibration, scoring, buyer watch list
    clear_to_build.py       step 4: Monte Carlo clear-to-build, expedite list, backtest vs simple rules
    rolling_backtest.py     step 5: repeats the whole backtest from 6 different dates
    report.py               step 6: writes outputs/results.md
  tests/                    fast checks: no future leakage, watch list, allocation, need dates, revenue attribution
  outputs/results.md        latest results
dbx/                        Databricks
  sap_ecc_databricks.py     notebook: SAP ECC (rd_ecc) -> model -> watch list (-> simulation) -> Delta tables + MLflow
  sap_ecc_databricks_standalone.py   same notebook in ONE file: paste it into any notebook (generated)
  build_standalone.py       rebuilds the standalone file after a code change
  sap_ecc_extract.sql       SQL only: the same SAP data as clean views, without the model
  run_this.sql, run_this_2.sql   two short read-only checks: who delivers the parts, and why builds look blocked
  run_this_3.sql, run_this_4.sql two more: who moves the PO dates and when, and why parts for upcoming builds have no PO
  read_results.py           one cell that explains the saved results in plain words, for the whole plant
  past_warnings.py          one cell below the notebook: what the list warned about in the past, and what really happened
  check_sap_copy.sql        query for the SQL Editor: how up to date is the SAP copy? An old copy makes POs look late
  compare_train_test.sql    query for the SQL Editor: scores on train, on test and without ML
  watch_list_top.sql        query for the SQL Editor: only the riskiest 5% of the watch list, with a first idea what to do
  watch_list_totals.sql     query for the SQL Editor: the whole watch list as one small table (rows, value, what to do)
  results/README.md         which result may be shared, and how
docs/
  PO_Delivery_Risk_Overview.pptx   9-slide overview deck
```

## Run locally (or in Colab)

```
cd local
python -m pip install -r requirements.txt
python run_all.py          # about 5 minutes on 4 cores; writes local/outputs/results.md
python -m pytest tests -q  # a few seconds
```

## Run on Databricks with SAP ECC data

1. Add this repo as a Databricks **Git folder** (keep the whole repo: the notebook imports `local/pipeline/`).
2. Open `dbx/sap_ecc_databricks.py`, attach a cluster (serverless, or single user with Databricks Runtime ML 15.4 LTS or newer).
3. Check `MY_SCHEMA` and `MY_PLANTS` at the top of the settings, then **Run all**.

Without a Git folder: paste all of `dbx/sap_ecc_databricks_standalone.py` into one notebook cell and run it.

| Setting | Meaning |
|---|---|
| `sap_schema`, `sap_client` | where the SAP copy is (`prd.rd_ecc`), and the client if there is more than one |
| `plants` | plants to read; blank = `MY_PLANTS` at the top of the settings; `all` = every plant (start with one) |
| `output_schema` | your own `catalog.schema` for the results; blank = `MY_SCHEMA` at the top of the settings; `none` = only show them. The notebook creates the tables itself and checks at the start that it can write there |
| `fx_to_usd` | rates such as `EUR:1.08,SGD:0.74`; amounts without a rate are left out |
| `simulate_builds` | use case 2 (clear-to-build): `no` (default), `auto` (only if the as-of date is today) or `yes` |
| `max_training_rows` | 500,000 is enough for one plant; lower it if the notebook runs out of memory |
| `confirmation_types` | EKES types to use: `AB` order acknowledgement, `LA` shipping notice |
| `lookback_years`, `horizon_weeks`, `n_sims`, `dead_po_days`, `as_of_date` | see the label of each widget |

It reads EKKO, EKPO, EKET, EKES, EKBE, CDHDR, CDPOS, LFA1, MARA, MARC, EINA and EINE; use case 2 adds MARD, MBEW,
EORD, AUFK, AFKO, AFPO and RESB. If available, it also reads T024 (names of the buyer groups) and T001K, T001 and TCURX
(currencies). It writes Delta tables and keeps every run by `as_of_date` (a re-run replaces only its own date):

| Table | Content |
|---|---|
| `po_watch_list` | **for buyers:** lines due in 15 to 90 days and not shipped in full, riskiest first, one row per supplier and part, with the reasons in plain words and how often the date was moved |
| `po_watch_list_test` | how often such a list was right in the last 4 quarters, compared with a simple rule without ML, and how many of its lines have still not arrived |
| `po_train_vs_test` | all scores in one table: on the data the model has learned from, on new data, and without ML |
| `po_chance_check` | does "80% chance" on the watch list mean 80%? Shown chance against what really happened |
| `po_on_time` | how late deliveries really are, every PO line counted once |
| `po_risk_scores` | every open PO line: chance of > 7 and > 30 days late, delay range (reasons only for the watch list) |
| `build_risk`, `expedite_list` | use case 2: clear-to-build result per order, blocking parts, value **at cost** |
| `po_model_metrics`, `po_model_backtest` | test scores, latest quarter and earlier quarters |
| `po_model_by_timing` | the same test split by due date: judge the model on "not yet due" |
| `po_model_monitoring` | earlier runs compared with what really happened. With weekly runs, the first lines appear after 2 weeks, the first rows of the watch list after 4 weeks |
| `po_results_to_share` | **the only table to share:** all test results as totals, without suppliers, PO numbers, parts, buyers or prices |

**To read the results,** paste `dbx/read_results.py` into a new cell and run it (line 5 = the same schema). It adds up all buyers and all
outside suppliers: how good the list is, how many deliveries will probably come late by month, which suppliers they come
from, and the 50 riskiest POs. It takes about a minute and trains nothing.

**To show people real past warnings,** paste `dbx/past_warnings.py` into a second cell below the standalone notebook and run
both together (it uses what the run has in memory, so on a job cluster run the whole notebook again). It replays every week of
the latest test quarter and saves `po_past_warnings`: the PO, the date SAP showed then, when it arrived. It names suppliers and
POs, so keep it inside the company.

**The watch list can have thousands of rows.** Work with the riskiest 5% only: `dbx/watch_list_top.sql` shows them and separates
POs whose date was moved again and again (still needed?) from the others (call the supplier).

`po_watch_list`, `po_risk_scores` and the tables of use case 2 hold suppliers, parts, PO numbers or values. With real data,
keep them inside the company and pass on only `po_results_to_share`, the last table of the notebook (see
[dbx/results](dbx/results/README.md)).

All models are logged to MLflow. Things to know before trusting the numbers:

- **Late = more than 7 days after the date SAP showed on the day of the forecast.** Buyers move dates by hand. The change
  log says when, not why: if they mostly move them because the part is needed later, the model learns that too. Ask them.
- **Use the list to decide whom to call, not to promise a date.** Which POs come late can be predicted much better than the
  exact day (`predicted_arrival_p50`), which can be weeks off. Judge the two separately: `po_watch_list_test` for the list,
  `po_model_by_timing` for the days.
- **Past as-of dates work for the PO model only.** SAP overwrites stock (MARD), requirements (RESB) and
  orders, so clear-to-build is skipped for past dates. To backtest it, start keeping daily copies now.
- **Set `fx_to_usd`** if you buy or value stock in other currencies. Amounts without a rate are left out.
- **Values are cost (MBEW), not revenue**, and sub-assemblies count again in the order they go into. Join the
  sales order of the finished tool for real revenue at risk.
- **A PO line is done when its full quantity is here.** Shipped in part: the rest is still due on the acknowledged
  or requested date. More shipping notices than ordered: the newest ones count.
- **Placeholder dates** (a PO "due" in 2030) cannot distort the supplier averages: one delivery counts as at most 90 days
  early or 365 days late there. Builds that wait for such an open PO look blocked; the notebook prints how many there are.
- **An old SAP copy makes POs look late.** The notebook prints the newest goods receipt, PO and date change it finds, and warns
  if the last receipt is more than 7 days old. `check_sap_copy.sql` shows the same without a run.
- **Deleted PO lines are not in the tests**, because nobody knows when they would have come. The notebook prints how many
  there are. If there are many, some rows of a watch list will be cancelled later instead of coming late;
  `po_model_monitoring` counts them in `cancelled_watch_list`.
- **"Still not received" in the watch-list test** can mean POs on hold, whose date is moved again and again. If the number is
  high, ask the buyers whether such POs belong on the list.
- **Do not read a late rate from the model tables.** They count a line once per week it is open, so late lines count
  many times. `po_on_time` counts each line once; compare it with your own on-time report.
- **Planning assumptions** in `config.py` need a check by your planners: late = more than 7 days, parts needed 7 days
  before their requirement date, 28 days buffer for parts still to be ordered, 21 days from build start to shipment.
- **Status:** tested on Spark 3.5 and 4 with SAP-shaped synthetic tables (part shipments, replaced and deleted notices,
  reversals, returns, order units, yen prices, stock transfers) and against an independent calculation on random
  orders. It also runs on real SAP data: judge it there by `po_watch_list_test` from your own run.

---

## Why this matters (business problem)

A tool worth several million dollars cannot ship if **one** of its roughly 47 purchased parts is
missing. Today, planners trust the supplier's confirmed date, and the problem shows up when the
part doesn't arrive. That leads to:

- **Expediting and air freight costs**, paid at the last minute.
- **Build slips that push revenue into the next quarter.**
- **Excess safety stock**, because nobody trusts the dates.

In the backtests below, confirmed dates almost never flag a build as short in advance (0 or 1 per
date), while on average 58 to 76% of builds then slip.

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
| Trouble right now | share of the supplier's open lines that are overdue or were pushed out in the last 30 days, overdue lines of the same part |
| Market | total open POs vs past year, average slip across all suppliers (captures industry cycles) |
| Part | historical slip of this part, complexity, new part, single source, cost |
| Calendar | due near Lunar New Year or Golden Week, quarter-end, month |

**Label:** days the part arrived after the confirmed date as known on that day. "Late" means more than 7 days,
"very late" more than 30 days.
This gives 119 weekly snapshots and about 370k rows.

## Step 3: PO delivery model (`train_po_model.py`)

- **Two LightGBM classifiers** give P(late) and P(very late). Their sum ranks the buyer's watch list.
- **Watch list:** lines due in 15 to 90 days and not shipped yet, one row per supplier and part. Overdue lines are left
  out: buyers know those already.
- **LightGBM quantile regression** at P10 / P50 / P90 gives a slip *range*, which step 4 needs.
- **Time-based split:** train on what was known on 6 January 2025, test on Q1 2025. Never split randomly. Repeated on 4 quarters.
- **Labels as known at the cutoff:** train on lines whose due date is at least 45 days past. Parts still
  missing count as late with the delay so far, so the worst lines are not dropped.
- **Conformal calibration:** widen the P10-P90 band using errors on the most recent held-out quarter, from a
  model that never saw those outcomes. It covers 78.6% of the test lines (target 80%).
- **SHAP explanations:** each line gets its top 3 reasons in plain words, for example
  "supplier was late in 96% of its deliveries (12 months); no supplier confirmation recorded for 26 days".

**Results on the out-of-time test (54k rows):**

| Approach | MAE days | AUC (late) | Precision in top 10% |
|---|---|---|---|
| A: trust supplier confirmed date (overdue = arrives today) | 8.52 | n/a | n/a |
| B: supplier historical average | 6.31 | 0.71 | 74% |
| **ML model** | **5.02** | **0.85** | **96%** |

The model beats both baselines in all 4 test quarters (MAE 4.5 to 5.2 days, AUC 0.81 to 0.86).

**The watch list is what a buyer sees, so it gets its own test.** If buyers had received the riskiest lines of the watch list
every week of the test quarter, how many of them really came more than 7 days late?

| List | ML model | Simple rule (past of the same supplier) | All lines it could contain |
|---|---|---|---|
| riskiest 5% | **95%** | 84% | 43% |
| riskiest 10% | **94%** | 74% | 43% |
| riskiest 25% | **92%** | 62% | 43% |

The riskiest 5% in the 4 quarters: 82 to 98% with the model, 58 to 88% with the simple rule. A PO can be on the list for several
weeks; counted only once, it is 80 to 96% with the model and 59 to 90% with the simple rule. The warning came about 18 to 29 days
before the date was moved or passed. Very late lines (more than 30 days) are rare in this synthetic data and hard to
predict there; real data usually has more of them.

**Train vs test.** `train_vs_test` puts all scores side by side: on the weeks the model has learned from (train), on the later
quarter it has never seen (test), and for that quarter without ML. The model is good if test is clearly better than "without ML";
if both are about equal, it has only memorised the past. Train usually looks better than test, because the model has seen those
answers. To compare train with test, use AUC: the other scores also move with the share of late rows.

| Measure | In plain words | Train | Test | Test without ML | Good is |
|---|---|---|---|---|---|
| Top of the list | of 100 rows in the riskiest 5% of the watch list, how many came late | 99.6 | **95.2** | 83.7 | test clearly above "without ML" |
| Precision | of 100 rows called late (chance above 50%), how many came late | 84.1 | **84.0** | 80.6 | clearly above the late rate (42.9) |
| Recall | of 100 late rows, how many were called late | 68.0 | **52.8** | 19.1 | test clearly above "without ML" |
| Accuracy | of 100 rows, how many were called right, late or on time | 88.2 | **75.5** | 63.3 | test clearly above "without ML" |
| AUC | of 100 pairs (one late, one on time), how often the late one has the higher chance | 93.6 | **83.9** | 72.6 | 100 = perfect, 50 = coin toss |
| MAE | average error of the date, in days | 3.4 | **5.4** | 9.2 | lower than the date in the ERP |
| Coverage | of 100 rows, how many came inside the predicted range | 83.2 | **77.6** | | close to 80 |

Why is train better than test? In 4 quarters, the AUC is 95 on PO lines the model has learned from, 90 on other PO lines from the
same weeks and 83 on the later quarter. So 5 points are memorising, and 7 points come from later weeks being different. Stricter
model settings (15 instead of 31 leaves, at least 1,000 rows per leaf) make the gap smaller, but not the test better (AUC 83 with both).

**Are the chances right?** In the test quarter, rows shown with a chance of 90 to 100% came late in 95% of the cases, rows with
80 to 90% in 84% and rows with 60 to 80% in 75%. In the three earlier quarters the top was still about right (87 to 94%), but
chances of 60 to 90% were about 10 to 30 points too high. So trust the order of the list more than the percentage.

## Step 4: Clear-to-build simulation (`clear_to_build.py`)

For the 85 builds in the next 12 weeks (3,643 supply lines), it runs 2,000 simulations:

1. **Sample an arrival date for every supply line.**
   `slip = model P50 + supplier shock (shared by lines due in the same 4 weeks) + line-level noise`. Both error terms are drawn from the
   model's own held-out errors over the last 4 quarters (a *hierarchical bootstrap*). POs not placed yet use the supplier's
   historical slip.
2. **Allocate supply to builds** first-come-first-served by kit date. On-hand stock and early
   arrivals are used first (simple MRP pegging).
3. **Build ready date** is the latest part-ready date. It is late if that is after the kit date.

**Outputs:**
- **Per build:** P(clear-to-build), expected delay, P(miss quarter-end), revenue at risk, and the top blocking parts.
- **Expedite list:** blocking parts ranked by the revenue that expediting that part alone would protect.

**Backtest: what it can and cannot do.** The whole chain was replayed from 6 dates in this data set and
from 4 dates in each of 3 other randomly generated data sets that were not used for design (18 dates,
about 1,600 builds). Averages per date:

| Question | Simulation | Best simple rule | Verdict |
|---|---|---|---|
| Which builds will slip? (AUC), 6 dates here | 0.69 | 0.56 (confirmed dates) | better |
| Which builds will slip? (AUC), 12 fresh dates | 0.82 | 0.71 (days until kit date) | better |
| Is the part that really blocked the build in the top 3? | 48% | 47% (confirmed dates) | **no better** |
| Quarter-end misses caught in the top 10, 12 fresh dates | 74 of 78 | 77 of 78 (least days to quarter-end) | **no better** |

- **Probabilities are too optimistic.** Builds given a 0-20% chance of slipping slipped 45% of the time, and
  revenue at risk is usually too low. Use the ranking, not the absolute numbers.
- Results vary a lot by date: AUC from 0.56 to 0.95.
- An earlier version of this README reported an AUC of 0.85 and "all 3 quarter misses in the top 4". That was
  one date, the design had been tuned on it, and the list length depended on the answer. On that same date the
  corrected version scores **0.59**.

## Five problems found while building this (good interview material)

Each one is a real-world trap. The fix is in the code.

1. **Every build looked late.** With about 47 parts per build, one late part is almost certain if POs
   are due exactly on the kit date. Real planners order earlier (planning buffer) and keep safety
   stock. **Fix:** a 28-day buffer and safety stock on 45% of parts.
2. **Thin tails.** A normal distribution fitted to P10/P90 badly under-predicted rare 30+ day slips,
   which are the ones that stop builds. **Fix:** sample the model's real empirical errors.
3. **No tail dependence.** The data showed that when one of a supplier's lines is in the worst 5%,
   **45%** of its other lines that week are too. A Gaussian copula gives 13%, and a t-copula about 29%.
   **Fix:** a hierarchical bootstrap with a shared supplier shock.
4. **Label censoring.** Snapshots near the training cutoff only contain lines that had *already*
   arrived, so very late lines are missing. **Fix:** choose rows by due date, never by arrival,
   and count missing parts as late.
5. **Drift in an upcycle.** The late rate rose from about 25% to 40% in Q1 2025 as demand ramped.
   Market-wide load features help, but build probabilities are still too optimistic. **In production:** retrain monthly, recalibrate on the most recent mature data,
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
| `erp_po_changes` | CDHDR / CDPOS change documents on EKET-EINDT and LIKP-LFDAT, EKES confirmations and shipping notices |
| `erp_parts`, `erp_suppliers` | MARA / MARC, LFA1 |
| `erp_bom`, `erp_builds` | STPO / STKO, production or planned orders (AFKO / PLAF), MRP pegging |

**Production setup:** nightly snapshot job (Airflow/dbt) → scoring → risk list in Power BI or
Streamlit → weekly simulation → expedite list for planners. Track drift and accuracy weekly once
actual receipts come in, and retrain monthly.

## Limitations and next steps

- Build probabilities need recalibration once real outcomes exist (the Databricks tables now keep that history).
- Naming the blocking part needs work: today it adds nothing over simple rules.
- No alternate parts or second sources. Parts in quality inspection are not counted as stock.
- Allocation is simple first-come-first-served. Real MRP has priorities, reservations and buyer actions (expedites).
- Next steps: an optimization layer (which expedites give the most revenue per dollar), a GenAI
  parser for supplier confirmation emails (better acknowledgement data), and survival models for censored lines.
