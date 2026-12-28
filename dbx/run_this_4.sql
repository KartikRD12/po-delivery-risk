-- Why do so many parts for upcoming builds of one plant have no PO? Counts the possible reasons.
-- Put your plant number in place of your_plant.
-- Read only. Paste into the Databricks SQL Editor and run.
WITH orders AS (                -- open production orders: not deleted, not closed, not fully delivered
  SELECT a.aufnr, min(substr(replace(cast(f.gstrp AS string), '-', ''), 1, 8)) AS start_day
  FROM prd.rd_ecc.aufk a
  JOIN prd.rd_ecc.afko f ON f.aufnr = a.aufnr
  JOIN prd.rd_ecc.afpo i ON i.aufnr = a.aufnr
  WHERE a.autyp = '10' AND a.werks = 'your_plant'
    AND trim(coalesce(a.loekz, '')) = '' AND trim(coalesce(i.elikz, '')) = '' AND coalesce(i.wemng, 0) < i.psmng
    AND replace(trim(coalesce(cast(a.idat2 AS string), '')), '-', '') IN ('', '00000000')
  GROUP BY a.aufnr
),
bought AS (                     -- parts bought before, and the quantity still on order (in stock units)
  SELECT p.matnr,
         sum(CASE WHEN trim(coalesce(p.elikz, '')) = ''
                   AND substr(replace(cast(e.eindt AS string), '-', ''), 1, 8) >= date_format(date_sub(current_date(), 180), 'yyyyMMdd')
                  THEN greatest(e.menge - coalesce(e.wemng, 0), 0) * coalesce(nullif(p.umrez, 0) / nullif(p.umren, 0), 1)
                  ELSE 0 END) AS on_order
  FROM prd.rd_ecc.ekko k
  JOIN prd.rd_ecc.ekpo p ON p.ebeln = k.ebeln
  JOIN prd.rd_ecc.eket e ON e.ebeln = p.ebeln AND e.ebelp = p.ebelp
  WHERE k.bstyp = 'F' AND p.werks = 'your_plant' AND e.menge > 0
    AND trim(coalesce(k.loekz, '')) = '' AND trim(coalesce(p.loekz, '')) = ''
    AND trim(coalesce(p.retpo, '')) = '' AND trim(coalesce(p.matnr, '')) <> ''
  GROUP BY p.matnr
),
stock AS (
  SELECT matnr, sum(labst) AS free_stock FROM prd.rd_ecc.mard WHERE werks = 'your_plant' GROUP BY matnr
),
need AS (                       -- purchased parts still needed, orders that start 53 days ago to 91 days ahead
  SELECT o.aufnr, r.matnr, o.start_day > date_format(date_add(current_date(), 7), 'yyyyMMdd') AS upcoming,
         sum(r.bdmng - coalesce(r.enmng, 0)) AS qty,
         coalesce(min(nullif(nullif(substr(replace(cast(r.bdter AS string), '-', ''), 1, 8), '00000000'), '')), o.start_day) AS need_day,
         max(trim(coalesce(r.rgekz, ''))) <> '' AS backflush,
         max(trim(coalesce(m.dismm, ''))) AS mrp_type, max(trim(coalesce(m.sobsl, ''))) AS special_source
  FROM prd.rd_ecc.resb r
  JOIN orders o ON o.aufnr = r.aufnr
   AND o.start_day BETWEEN date_format(date_sub(current_date(), 52), 'yyyyMMdd') AND date_format(date_add(current_date(), 91), 'yyyyMMdd')
  JOIN prd.rd_ecc.marc m ON m.matnr = r.matnr AND m.werks = r.werks
  LEFT JOIN bought b ON b.matnr = r.matnr
  WHERE r.werks = 'your_plant' AND trim(coalesce(r.xloek, '')) = '' AND trim(coalesce(r.kzear, '')) = ''
    AND trim(coalesce(r.dumps, '')) = '' AND trim(coalesce(r.schgt, '')) = '' AND trim(coalesce(r.matnr, '')) <> ''
    AND r.bdmng > coalesce(r.enmng, 0) AND (m.beskz = 'F' OR (m.beskz = 'X' AND b.matnr IS NOT NULL))
  GROUP BY o.aufnr, r.matnr, o.start_day
),
running AS (                    -- quantity needed up to this order: earlier orders take the parts first
  SELECT n.*, coalesce(s.free_stock, 0) AS free_stock, coalesce(b.on_order, 0) AS on_order,
         sum(n.qty) OVER w - 0.000001 AS needed_all, sum(CASE WHEN n.upcoming THEN n.qty ELSE 0 END) OVER w - 0.000001 AS needed_upcoming
  FROM need n
  LEFT JOIN stock s ON s.matnr = n.matnr
  LEFT JOIN bought b ON b.matnr = n.matnr
  WINDOW w AS (PARTITION BY n.matnr ORDER BY n.need_day, n.aufnr ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW)
),
parts AS (                      -- one row per order and part, with yes/no answers
  SELECT aufnr, matnr, upcoming, backflush, mrp_type, special_source,
         needed_all <= free_stock AS in_stock, needed_upcoming <= free_stock AS in_stock_alone,
         needed_all > free_stock + on_order AS no_po, needed_upcoming > free_stock + on_order AS no_po_alone
  FROM running
),
flags AS (
  SELECT *, row_number() OVER (PARTITION BY aufnr ORDER BY matnr) = 1 AS first_row,
         max(no_po) OVER (PARTITION BY aufnr) AS order_no_po, max(no_po_alone) OVER (PARTITION BY aufnr) AS order_no_po_alone
  FROM parts
),
by_part AS (
  SELECT matnr, max(mrp_type) AS mrp_type,
         count_if(first_row AND upcoming) AS new_orders, count_if(first_row AND NOT upcoming) AS older_orders,
         count_if(upcoming) AS needs, count_if(upcoming AND in_stock) AS in_stock, count_if(upcoming AND in_stock_alone) AS in_stock_alone,
         count_if(upcoming AND no_po) AS no_po, count_if(upcoming AND no_po_alone) AS no_po_alone,
         count_if(first_row AND upcoming AND NOT order_no_po) AS covered, count_if(first_row AND upcoming AND NOT order_no_po_alone) AS covered_alone,
         count_if(upcoming AND no_po AND mrp_type IN ('', 'ND')) AS not_planned, count_if(upcoming AND no_po AND mrp_type LIKE 'V%') AS reorder_point,
         count_if(upcoming AND no_po AND special_source <> '') AS special, count_if(upcoming AND no_po AND backflush) AS backflush
  FROM flags GROUP BY matnr
),
total AS (
  SELECT sum(new_orders) AS new_orders, sum(older_orders) AS older_orders, sum(needs) AS needs, sum(in_stock) AS in_stock,
         sum(in_stock_alone) AS in_stock_alone, sum(no_po) AS no_po, sum(no_po_alone) AS no_po_alone, sum(covered) AS covered,
         sum(covered_alone) AS covered_alone, sum(not_planned) AS not_planned, sum(reorder_point) AS reorder_point,
         sum(special) AS special, sum(backflush) AS backflush, count_if(no_po > 0) AS part_numbers,
         sort_array(collect_list(struct(no_po, matnr, mrp_type)) FILTER (WHERE no_po > 0), false) AS top
  FROM by_part
)
SELECT check_name, how_many, round(100.0 * how_many / nullif(out_of, 0), 1) AS percent
FROM (
  SELECT stack(20,
    '01 Upcoming orders (start in 1 to 13 weeks)', new_orders, new_orders,
    '02 Older orders, still open (started in the last 7 weeks or start this week)', older_orders, older_orders,
    '04 Purchased parts needed by the upcoming orders', needs, needs,
    '05   in stock, if the older orders take parts first', in_stock, needs,
    '06   in stock, if the older orders are ignored', in_stock_alone, needs,
    '07   no PO at all, if the older orders take parts first', no_po, needs,
    '08   no PO at all, if the older orders are ignored', no_po_alone, needs,
    '09 Upcoming orders with a stock or PO for every part, older orders first', covered, new_orders,
    '10 Upcoming orders with a stock or PO for every part, older orders ignored', covered_alone, new_orders,
    '11 Different part numbers behind the missing POs (07)', part_numbers, part_numbers,
    '12   of 07: part is not planned by MRP', not_planned, no_po,
    '13   of 07: part is reordered from a minimum stock', reorder_point, no_po,
    '14   of 07: part has a special source, such as another plant', special, no_po,
    '15   of 07: part is booked out automatically (backflush)', backflush, no_po,
    concat('17 No PO most often: ', get(top, 0).matnr, ' (MRP type ', get(top, 0).mrp_type, ')'), get(top, 0).no_po, no_po,
    concat('18 No PO most often: ', get(top, 1).matnr, ' (MRP type ', get(top, 1).mrp_type, ')'), get(top, 1).no_po, no_po,
    concat('19 No PO most often: ', get(top, 2).matnr, ' (MRP type ', get(top, 2).mrp_type, ')'), get(top, 2).no_po, no_po,
    concat('20 No PO most often: ', get(top, 3).matnr, ' (MRP type ', get(top, 3).mrp_type, ')'), get(top, 3).no_po, no_po,
    concat('21 No PO most often: ', get(top, 4).matnr, ' (MRP type ', get(top, 4).mrp_type, ')'), get(top, 4).no_po, no_po,
    concat('22 No PO most often: ', get(top, 5).matnr, ' (MRP type ', get(top, 5).mrp_type, ')'), get(top, 5).no_po, no_po
  ) AS (check_name, how_many, out_of) FROM total
  UNION ALL
  SELECT '03 Orders older than that, still open in SAP', count(*), count(*) FROM orders
  WHERE start_day < date_format(date_sub(current_date(), 52), 'yyyyMMdd')
  -- If you get an error about the table EBAN, delete the next 4 lines and run again
  UNION ALL
  SELECT '16   of 07: a purchase requisition exists, but no PO yet', count(r.matnr), count(*) FROM parts p LEFT JOIN
    (SELECT DISTINCT matnr FROM prd.rd_ecc.eban WHERE werks = 'your_plant' AND trim(coalesce(loekz, '')) = '' AND trim(coalesce(ebakz, '')) = ''
      AND menge > coalesce(bsmng, 0)) r ON r.matnr = p.matnr WHERE p.upcoming AND p.no_po
)
WHERE check_name IS NOT NULL
ORDER BY check_name
