# Explains the saved results in plain words, for the whole plant: all buyers and all outside suppliers together.
# First run sap_ecc_databricks_standalone.py with OUTPUT_SCHEMA filled in. Then paste this file into a new cell, fill in the
# same schema in the next line and run it. It takes about a minute, trains nothing and changes nothing.
# Tables 3 and 4 show suppliers and PO numbers: keep them inside the company.
SCHEMA = "your_catalog.your_schema"

try:
    found = spark.catalog.tableExists(f"{SCHEMA}.po_chance_check")
except Exception:                                                   # no such catalog or schema
    found = False
if not found:
    raise ValueError(f"No results found in {SCHEMA}. Fill in the schema in line 5 (the same as OUTPUT_SCHEMA), or run the "
                     "newest sap_ecc_databricks_standalone.py first.")
day, plants = spark.sql(f"SELECT as_of_date, plants FROM {SCHEMA}.po_watch_list_test ORDER BY as_of_date DESC, plants LIMIT 1").first()
RUN = f"as_of_date = '{day}' AND plants = '{plants}'"

# Every row of the watch list of this run. late = of 100 such rows, how many really came late in the test (as a share)
WHOLE_LIST = f"""
WITH test AS (SELECT chance, really FROM {SCHEMA}.po_chance_check WHERE {RUN} AND alarm = 'late' AND `rows` >= 30),
today AS (SELECT *, CASE WHEN chance_late <= 0.2 THEN '0-20%' WHEN chance_late <= 0.4 THEN '20-40%' WHEN chance_late <= 0.6 THEN '40-60%'
                         WHEN chance_late <= 0.8 THEN '60-80%' WHEN chance_late <= 0.9 THEN '80-90%' ELSE '90-100%' END AS chance
          FROM {SCHEMA}.po_watch_list WHERE {RUN}),
whole AS (SELECT today.*, coalesce(test.really, chance_late) AS late, CASE WHEN tier IN ('riskiest 1%', 'riskiest 5%') THEN 1 ELSE 0 END AS top5
          FROM today LEFT JOIN test ON test.chance = today.chance)
"""
TOTALS = """count(*) AS rows_on_the_list, bigint(round(sum(late))) AS probably_late, bigint(round(100 * avg(late))) AS probably_late_of_100,
sum(top5) AS in_riskiest_5pct, bigint(round(sum(open_value_usd))) AS open_value_usd"""


def ask(query):
    return spark.sql(query).first()


print(f"RESULTS OF {day}, plant {plants}: all buyers and all outside suppliers together. Late = more than 7 days after the date in SAP.")

t = ask(f"""SELECT count(*) AS quarters, sum(CASE WHEN late_model > late_simple_rule THEN 1 ELSE 0 END) AS better,
            min(late_model) AS m1, max(late_model) AS m2, min(late_simple_rule) AS s1, max(late_simple_rule) AS s2,
            min(late_all_lines) AS a1, max(late_all_lines) AS a2, min(days_of_warning) AS d1, max(days_of_warning) AS d2
            FROM {SCHEMA}.po_watch_list_test WHERE {RUN} AND `list` = 'riskiest 5%'""")
print(f"""
1. CAN I TRUST THE LIST?
   Of 100 rows at the top of the list (riskiest 5%), {100 * t.m1:.0f} to {100 * t.m2:.0f} really came late (last {t.quarters} quarters).
   If you choose by a simple rule (how late was this supplier before?): {100 * t.s1:.0f} to {100 * t.s2:.0f}. If you choose at random: {100 * t.a1:.0f} to {100 * t.a2:.0f}.
   The model was better than the simple rule in {t.better} of {t.quarters} quarters. Warning time: {t.d1 or 0:.0f} to {t.d2 or 0:.0f} days.""")
if spark.catalog.tableExists(f"{SCHEMA}.po_train_vs_test"):
    print("""
   Train vs test: train = the weeks the model has learned from, test = the later quarter it has never seen, test_without_ml = the same
   quarter with the simple rule (for dates: the date in SAP). Judge the model by test: it is good if test is clearly better than
   test_without_ml. Train usually looks better, because the model has seen those answers. To compare train with test, use the row
   AUC: it does not depend on how many rows came late.""")
    display(spark.sql(f"""SELECT measure, round(train, 1) AS train, round(test, 1) AS test, round(test_without_ml, 1) AS test_without_ml, meaning
                          FROM {SCHEMA}.po_train_vs_test WHERE {RUN} ORDER BY nr"""))

w = ask(f"{WHOLE_LIST} SELECT count(*) AS n, sum(open_lines) AS lines, sum(late) AS late, count(DISTINCT supplier) AS suppliers FROM whole")
if w.n:
    print(f"""
2. WHAT IS COMING?
   {w.lines:,} open PO lines are due in the next 15 to 90 days and not shipped in full. That is {w.n:,} rows on the list
   (one row = one supplier and part). About {w.late:,.0f} of them ({w.late / w.n:.0%}) will probably come late. By month in which they are due:""")
    display(spark.sql(f"{WHOLE_LIST} SELECT left(string(date_in_sap), 7) AS due_month, {TOTALS} FROM whole GROUP BY 1 ORDER BY 1"))

    top10 = ask(f"{WHOLE_LIST} SELECT sum(late) AS late FROM (SELECT sum(late) AS late FROM whole GROUP BY supplier ORDER BY late DESC LIMIT 10)")
    print(f"""
3. WHICH SUPPLIERS?
   Ten of {w.suppliers:,} suppliers stand for {top10.late / w.late:.0%} of the rows that will probably come late.
   probably_late = how many rows, probably_late_of_100 = how bad this supplier is:""")
    display(spark.sql(f"{WHOLE_LIST} SELECT supplier, max(supplier_name) AS supplier_name, {TOTALS} FROM whole "
                      "GROUP BY supplier ORDER BY sum(late) DESC, supplier LIMIT 20"))

    print("""
4. WHICH POs FIRST?
   The 50 riskiest rows, rank 1 = riskiest. chance_late 0.85 = 85% chance to come more than 7 days after date_in_sap,
   chance_very_late = more than 30 days. why = what the model saw:""")
    display(spark.sql(f"""SELECT `rank`, supplier_name, po, item, part, description, date_in_sap, round(chance_late, 2) AS chance_late,
                          round(chance_very_late, 2) AS chance_very_late, bigint(round(open_value_usd)) AS open_value_usd, why
                          FROM {SCHEMA}.po_watch_list WHERE {RUN} ORDER BY `rank` LIMIT 50"""))
else:
    print("\n2. to 4. The watch list of this run is empty: no open PO line is due in the next 15 to 90 days.")

for o in spark.sql(f"SELECT * FROM {SCHEMA}.po_on_time WHERE {RUN} AND `group` = 'outside suppliers'").collect():
    print(f"""
5. HOW LATE ARE DELIVERIES TODAY?
   Of 100 PO lines of outside suppliers (due in the last year), {100 * o.late_vs_first_date:.0f} came more than 7 days after the first date, but only
   {100 * o.late_vs_date_in_sap_now:.0f} after the date that is in SAP now. In between, the date was moved: that happened to {100 * o.requested_date_was_changed:.0f} of 100 lines.""")

for m in spark.sql(f"SELECT * FROM {SCHEMA}.po_model_by_timing WHERE {RUN} AND `group` = 'not yet due'").collect():
    print(f"""
6. WHAT NOT TO USE
   Do not promise a predicted date: it is wrong by {m.mae_model:.0f} days on average (the date in SAP: {m.mae_trust_date:.0f} days).
   Use the list to decide where to look first.""")
