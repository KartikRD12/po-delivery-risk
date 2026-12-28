-- How many PO lines of one plant are outside supplier orders, and how many are transfers between our own plants?
-- Put your plant number in place of your_plant.
-- Read only. Paste into the Databricks SQL Editor and run.
WITH po AS (
  SELECT CASE WHEN trim(coalesce(k.lifnr, '')) = '' THEN 'Transfer from our own plant'
              ELSE 'Outside supplier' END                                 AS order_type,
         k.lifnr, k.reswk,
         substr(replace(cast(k.aedat AS string), '-', ''), 1, 8)          AS created,
         substr(replace(cast(e.eindt AS string), '-', ''), 1, 8)          AS due
  FROM prd.rd_ecc.ekko k
  JOIN prd.rd_ecc.ekpo p ON p.ebeln = k.ebeln
  JOIN prd.rd_ecc.eket e ON e.ebeln = p.ebeln AND e.ebelp = p.ebelp
  WHERE k.bstyp = 'F' AND p.werks = 'your_plant' AND e.menge > 0
    AND trim(coalesce(k.loekz, '')) = '' AND trim(coalesce(p.loekz, '')) = ''
    AND trim(coalesce(p.retpo, '')) = '' AND trim(coalesce(p.matnr, '')) <> ''
)
SELECT order_type,
       count(*)                                                           AS po_lines,
       round(100.0 * count(*) / sum(count(*)) OVER (), 1)                 AS percent_of_lines,
       count(DISTINCT coalesce(nullif(trim(lifnr), ''), reswk))           AS suppliers_or_plants,
       sum(CASE WHEN try_cast(substr(due, 1, 4) AS int)
                     - try_cast(substr(created, 1, 4) AS int) >= 3 THEN 1 ELSE 0 END) AS due_3_or_more_years_out
FROM po
WHERE created >= '20231224'
GROUP BY order_type
