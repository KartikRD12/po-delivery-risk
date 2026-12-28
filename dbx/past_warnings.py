# Proof to show people: what the list warned about in the past, next to what really happened.
# Paste into a new cell BELOW sap_ecc_databricks_standalone.py and run both together: it uses what that run has in memory.
# Every week of the latest test quarter is replayed with a model that only knew what was known before the quarter started.
# It saves the table po_past_warnings in your schema. It holds suppliers and PO numbers: keep it inside the company.
import numpy as np
import pandas as pd

if any(name not in globals() for name in ("test", "models", "tpm", "erp", "lines", "vendors", "show", "save", "OUT", "AS_OF")):
    raise ValueError("Run sap_ecc_databricks_standalone.py in a cell above this one, in the same run: this cell uses its results.")

chance = tpm.predict(models, test)
score = chance.p_late + chance.p_very_late
weeks = []
for day, week in test.groupby("snapshot_date"):
    listed = tpm.watch_list(week, score)
    if len(listed):
        top = listed.index[:max(1, round(0.05 * len(listed)))]          # the riskiest 5% of that week's list
        weeks.append(test.loc[top].assign(rank=np.arange(1, len(top) + 1), chance_late=chance.p_late[top].to_numpy()))
first = pd.concat(weeks).sort_values(["snapshot_date", "rank"], kind="stable").drop_duplicates("po_line_id")   # first warning per PO

line = lines.set_index("po_line_id").loc[first.po_line_id]
names = vendors.drop_duplicates("lifnr").set_index("lifnr").name1
days = (first.received_date.fillna(AS_OF) - first.confirmed_date_asof).dt.days
past = pd.DataFrame({
    "warned_on": first.snapshot_date.to_numpy(), "rank": first["rank"].to_numpy(),
    "supplier": first.supplier_id.astype(str).to_numpy(), "supplier_name": first.supplier_id.astype(str).map(names).to_numpy(),
    "po": line.ebeln.to_numpy(), "item": line.ebelp.to_numpy(), "schedule_line": line.etenr.to_numpy(),
    "part": line.matnr.to_numpy(), "description": line.txz01.to_numpy(),
    "date_in_sap_then": first.confirmed_date_asof.to_numpy(), "chance_late_shown": first.chance_late.to_numpy(),
    "arrived_on": first.received_date.to_numpy(), "days_after_that_date": days.to_numpy(),
    "what_happened": np.select([first.received_date.isna(), days > 30, days > 7],
                               ["1. still not here", "2. came more than 30 days late", "3. came 8 to 30 days late"], "4. came on time")})

late = past.days_after_that_date > 7
print(f"""PAST WARNINGS: the riskiest 5% of every weekly list from {past.warned_on.min():%d %b %Y} to {past.warned_on.max():%d %b %Y}
(of the PO lines used for the test). {len(past):,} PO lines were warned, {late.sum():,} of them were late = {late.mean():.0%}.""")
result = past.what_happened.value_counts().sort_index().rename_axis("what_happened").reset_index(name="po_lines")
show(result.assign(of_100=(100 * result.po_lines / len(past)).round()))
print("Example: the 20 riskiest of the first week, and what really happened:")
show(past[past.warned_on == past.warned_on.min()].head(20))
if OUT:
    save("po_past_warnings", past)
