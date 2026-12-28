-- The whole watch list on one small table: how many rows, how much open value, what to do. Totals only, no supplier names or PO numbers.
-- Read only. Run sap_ecc_databricks_standalone.py first, then paste this into the Databricks SQL Editor and run it.
SELECT CASE WHEN tier IN ('riskiest 1%', 'riskiest 5%') THEN '1. riskiest 5%' WHEN tier IN ('riskiest 10%', 'riskiest 25%') THEN '2. next 20%'
            ELSE '3. rest' END AS part_of_the_list,
       CASE WHEN times_moved_later >= 5 THEN 'moved 5+ times: still needed?' ELSE 'other: call the supplier' END AS what_to_do,
       count(*)                                                 AS list_rows,
       sum(open_lines)                                          AS po_lines,
       round(sum(open_value_usd) / 1e6, 1)                      AS open_value_musd,
       bigint(round(100 * avg(chance_late)))                    AS chance_late_pct,
       count(DISTINCT buyer_group)                              AS buyer_groups,
       bigint(round(median(datediff(date_in_sap, first_date)))) AS days_moved_so_far
FROM prd.ud_gsco.po_watch_list
WHERE as_of_date = (SELECT max(as_of_date) FROM prd.ud_gsco.po_watch_list)
GROUP BY 1, 2
ORDER BY 1, 2;
