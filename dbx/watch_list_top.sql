-- The part of the watch list to work with: the riskiest 5% of the newest run. The other rows can wait.
-- Read only. Run sap_ecc_databricks_standalone.py first, then paste this into the Databricks SQL Editor and run it.
-- One row = one supplier and part, rank 1 = riskiest. For one buyer, filter buyer_group.
-- what_to_do is a first rule: a PO whose date was already moved 5 times or more is often stuck, so first check if it is still needed.
SELECT `rank`,
       CASE WHEN times_moved_later >= 5 THEN 'Still needed? If not, cancel it. If yes, set a real date'
            ELSE 'Call the supplier: ask for a firm date' END AS what_to_do,
       buyer_group, supplier_name, po, item, part, description, date_in_sap, times_moved_later,
       bigint(round(100 * chance_late))      AS chance_late_pct,
       bigint(round(100 * chance_very_late)) AS chance_over_30_days_pct,
       open_lines, bigint(round(open_value_usd)) AS open_value_usd, why
FROM prd.ud_gsco.po_watch_list
WHERE as_of_date = (SELECT max(as_of_date) FROM prd.ud_gsco.po_watch_list)
  AND tier IN ('riskiest 1%', 'riskiest 5%')
ORDER BY `rank`;
