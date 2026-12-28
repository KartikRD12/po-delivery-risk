-- Why do so many builds of one plant look blocked? Counts orders and parts by situation.
-- Put your plant number in place of your_plant.
-- Read only. Paste into the Databricks SQL Editor and run.
WITH orders AS (
  SELECT a.aufnr,
         max(CASE WHEN replace(trim(coalesce(cast(a.idat2 AS string), '')), '-', '') NOT IN ('', '00000000')
                  THEN 1 ELSE 0 END)                                               AS closed,
         min(CASE WHEN coalesce(i.wemng, 0) >= i.psmng THEN 1 ELSE 0 END)          AS delivered,
         min(substr(replace(cast(f.gstrp AS string), '-', ''), 1, 8))              AS start_day
  FROM prd.rd_ecc.aufk a
  JOIN prd.rd_ecc.afko f ON f.aufnr = a.aufnr
  JOIN prd.rd_ecc.afpo i ON i.aufnr = a.aufnr
  WHERE a.autyp = '10' AND a.werks = 'your_plant'
    AND trim(coalesce(a.loekz, '')) = '' AND trim(coalesce(i.elikz, '')) = ''
    AND substr(replace(cast(f.gstrp AS string), '-', ''), 1, 8)
        BETWEEN date_format(date_sub(current_date(), 53), 'yyyyMMdd')
            AND date_format(date_add(current_date(), 91), 'yyyyMMdd')
  GROUP BY a.aufnr
),
stock AS (
  SELECT matnr, sum(labst) AS free_stock, sum(insme + speme) AS inspection_or_blocked
  FROM prd.rd_ecc.mard WHERE werks = 'your_plant' GROUP BY matnr
),
parts AS (
  SELECT r.sobkz, r.rgekz, coalesce(s.free_stock, 0) AS free_stock,
         coalesce(s.inspection_or_blocked, 0) AS inspection_or_blocked
  FROM prd.rd_ecc.resb r
  JOIN orders o ON o.aufnr = r.aufnr AND o.closed = 0 AND o.delivered = 0
  LEFT JOIN stock s ON s.matnr = r.matnr
  WHERE r.werks = 'your_plant' AND trim(coalesce(r.xloek, '')) = '' AND trim(coalesce(r.kzear, '')) = ''
    AND trim(coalesce(r.dumps, '')) = '' AND trim(coalesce(r.schgt, '')) = ''      -- no phantom or bulk items
    AND trim(coalesce(r.matnr, '')) <> '' AND r.bdmng > coalesce(r.enmng, 0)
)
SELECT '01 Orders in the window' AS check_name, count(*) AS how_many FROM orders
UNION ALL SELECT '02   already closed (technically complete)', count_if(closed = 1) FROM orders
UNION ALL SELECT '03   already fully delivered', count_if(closed = 0 AND delivered = 1) FROM orders
UNION ALL SELECT '04   really open, start date passed',
                 count_if(closed = 0 AND delivered = 0 AND start_day <  date_format(current_date(), 'yyyyMMdd')) FROM orders
UNION ALL SELECT '05   really open, still to start',
                 count_if(closed = 0 AND delivered = 0 AND start_day >= date_format(current_date(), 'yyyyMMdd')) FROM orders
UNION ALL SELECT '06 Parts still needed for open orders', count(*) FROM parts
UNION ALL SELECT '07   no free stock at all', count_if(free_stock <= 0) FROM parts
UNION ALL SELECT '08   no free stock, but some in inspection or blocked',
                 count_if(free_stock <= 0 AND inspection_or_blocked > 0) FROM parts
UNION ALL SELECT '09   from special stock (project, customer, consignment)',
                 count_if(trim(coalesce(sobkz, '')) <> '') FROM parts
UNION ALL SELECT '10   booked out automatically later (backflush)', count_if(trim(coalesce(rgekz, '')) <> '') FROM parts
ORDER BY check_name
