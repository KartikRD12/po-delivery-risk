-- Databricks notebook source
-- =============================================================================================
-- SAP ECC EXTRACT (schema prd.rd_ecc) FOR PO DELIVERY RISK + CLEAR-TO-BUILD        read-only
-- =============================================================================================
-- Needs Databricks Runtime 15.4+ or a SQL warehouse. Change section 0, then Run all.
-- Builds TEMPORARY views only: nothing is written to SAP or to any schema. To keep the data,
-- see section 11. Other source schema? Find/replace "prd.rd_ecc." with "<catalog>.<schema>.".
--
--   View                        One row per                    SAP tables
--   x_po_lines                  PO schedule line               EKKO EKPO EKET EKES EKBE CDHDR CDPOS LFA1
--   x_confirmations             supplier confirmation          EKES
--   x_goods_receipts            goods receipt posting          EKBE
--   x_date_changes              change of a delivery date      CDHDR CDPOS EKES
--   x_vendors                   vendor                         LFA1
--   x_materials                 material + plant               MARA MARC MARD MBEW
--   x_vendor_lead_times         material + vendor + plant      EINA EINE
--   x_source_list               approved source                EORD
--   x_production_orders         open production order          AUFK AFKO AFPO MBEW
--   x_component_requirements    open component of an order     RESB
--
-- Quantities ending in _base are in the material's base unit, like stock and requirements.

-- COMMAND ----------

-- 0. SETTINGS -----------------------------------------------------------------------------------
DECLARE OR REPLACE VARIABLE sap_client STRING DEFAULT '';      -- e.g. '100'; blank = no filter (one client only!)
DECLARE OR REPLACE VARIABLE plant_list STRING DEFAULT '';      -- e.g. '1000,2000'; blank = all plants
DECLARE OR REPLACE VARIABLE hist_start DATE DEFAULT add_months(current_date(), -36);  -- PO history to read

-- COMMAND ----------

-- More than one row here? Then set sap_client above, otherwise rows get duplicated.
SELECT mandt AS client, count(*) AS purchase_orders FROM prd.rd_ecc.ekko GROUP BY mandt;

-- COMMAND ----------

-- SAP dates arrive as 'YYYYMMDD' text or as real dates; '00000000' becomes NULL
CREATE OR REPLACE TEMPORARY FUNCTION sap_date(d STRING) RETURNS DATE
RETURN CAST(CASE WHEN left(replace(left(trim(d), 10), '-', ''), 8) RLIKE '^[0-9]{8}$'
            THEN try_to_timestamp(left(replace(left(trim(d), 10), '-', ''), 8), 'yyyyMMdd') END AS DATE);

-- COMMAND ----------

CREATE OR REPLACE TEMPORARY FUNCTION is_blank(s STRING) RETURNS BOOLEAN
RETURN coalesce(trim(s), '') = '';

-- COMMAND ----------

CREATE OR REPLACE TEMPORARY FUNCTION in_scope(plant STRING) RETURNS BOOLEAN
RETURN plant_list = '' OR array_contains(split(replace(plant_list, ' ', ''), ','), trim(plant));

-- COMMAND ----------

-- 1. PURCHASE ORDER ITEMS (helper) --------------------------------------------------------------
-- Not deleted, with a material, no returns. POs older than hist_start only if not yet completed.
CREATE OR REPLACE TEMPORARY VIEW h_po_items AS
SELECT lpad(trim(k.ebeln), 10, '0')                        AS po_number,
       lpad(trim(p.ebelp), 5, '0')                         AS po_item,
       CASE WHEN is_blank(k.lifnr) THEN concat('PLANT-', trim(k.reswk)) ELSE trim(k.lifnr) END AS vendor_id,
       trim(k.ekorg)                                       AS purchasing_org,
       trim(k.ekgrp)                                       AS buyer_group,
       trim(k.bsart)                                       AS po_type,
       trim(p.pstyp)                                       AS item_category,   -- 0 = standard, 3 = subcontracting, ...
       trim(p.txz01)                                       AS description,
       sap_date(k.aedat)                                   AS po_created_date,
       trim(k.waers)                                       AS currency,
       trim(p.matnr)                                       AS material,
       trim(p.werks)                                       AS plant,
       trim(p.matkl)                                       AS material_group,
       try_cast(p.netpr AS DOUBLE)                         AS net_price,
       coalesce(nullif(try_cast(p.peinh AS DOUBLE), 0), 1) AS price_unit,
       try_cast(p.plifz AS DOUBLE)                         AS po_lead_time_days,
       NOT is_blank(p.elikz)                               AS delivery_completed,
       -- order unit -> base unit
       CASE WHEN try_cast(p.umrez AS DOUBLE) > 0 AND try_cast(p.umren AS DOUBLE) > 0
            THEN try_cast(p.umrez AS DOUBLE) / try_cast(p.umren AS DOUBLE) ELSE 1 END AS to_base
FROM prd.rd_ecc.ekko k
JOIN prd.rd_ecc.ekpo p ON p.ebeln = k.ebeln
WHERE k.bstyp = 'F' AND is_blank(k.loekz) AND is_blank(p.loekz) AND is_blank(p.retpo)
  AND NOT is_blank(p.matnr) AND in_scope(p.werks)
  AND (sap_client = '' OR (k.mandt = sap_client AND p.mandt = sap_client))
  AND (sap_date(k.aedat) >= hist_start OR is_blank(p.elikz));

-- COMMAND ----------

-- 2. SCHEDULE LINES (helper): running quantity, used to match receipts and confirmations ---------
CREATE OR REPLACE TEMPORARY VIEW h_schedule AS
SELECT s.*,
       sum(order_qty) OVER (PARTITION BY po_number, po_item ORDER BY requested_date, schedule_line) AS cum_end,
       row_number() OVER (PARTITION BY po_number, po_item ORDER BY requested_date DESC, schedule_line DESC) = 1 AS is_last
FROM (SELECT i.*, lpad(trim(e.etenr), 4, '0') AS schedule_line,
             sap_date(e.eindt) AS requested_date, sap_date(e.slfdt) AS statistical_date,
             try_cast(e.menge AS DOUBLE) AS order_qty
      FROM h_po_items i
      JOIN prd.rd_ecc.eket e ON lpad(trim(e.ebeln), 10, '0') = i.po_number AND lpad(trim(e.ebelp), 5, '0') = i.po_item
      WHERE try_cast(e.menge AS DOUBLE) > 0 AND (sap_client = '' OR e.mandt = sap_client)) s;

-- COMMAND ----------

-- 3. SUPPLIER CONFIRMATIONS (AB = order acknowledgement, LA = shipping notification) ------------
-- If your EKES has the column LOEKZ (deleted), add: AND is_blank(c.loekz)
CREATE OR REPLACE TEMPORARY VIEW x_confirmations AS
SELECT i.po_number, i.po_item, lpad(trim(c.etens), 4, '0') AS confirmation_no, c.ebtyp AS confirmation_type,
       CASE WHEN NOT is_blank(c.vbeln) THEN lpad(trim(c.vbeln), 10, '0') END AS inbound_delivery,
       sap_date(c.eindt) AS confirmed_date, sap_date(c.erdat) AS confirmation_created_date,
       try_cast(c.menge AS DOUBLE) AS confirmed_qty, try_cast(c.menge AS DOUBLE) * i.to_base AS confirmed_qty_base
FROM prd.rd_ecc.ekes c
JOIN h_po_items i ON lpad(trim(c.ebeln), 10, '0') = i.po_number AND lpad(trim(c.ebelp), 5, '0') = i.po_item
WHERE c.ebtyp IN ('AB', 'LA') AND try_cast(c.menge AS DOUBLE) > 0 AND (sap_client = '' OR c.mandt = sap_client);

-- COMMAND ----------

-- 4. GOODS RECEIPTS (reversals are negative) ----------------------------------------------------
CREATE OR REPLACE TEMPORARY VIEW x_goods_receipts AS
SELECT i.po_number, i.po_item, sap_date(g.budat) AS posting_date, g.shkzg = 'H' AS is_reversal,
       CASE WHEN g.shkzg = 'H' THEN -1 ELSE 1 END * try_cast(g.menge AS DOUBLE) AS received_qty,
       CASE WHEN g.shkzg = 'H' THEN -1 ELSE 1 END * try_cast(g.menge AS DOUBLE) * i.to_base AS received_qty_base
FROM prd.rd_ecc.ekbe g
JOIN h_po_items i ON lpad(trim(g.ebeln), 10, '0') = i.po_number AND lpad(trim(g.ebelp), 5, '0') = i.po_item
WHERE g.vgabe = '1' AND (sap_client = '' OR g.mandt = sap_client);

-- COMMAND ----------

-- 5. DELIVERY DATE CHANGES -----------------------------------------------------------------------
-- EKET = requested date, EKES = supplier-confirmed date, LIKP = date of the inbound delivery behind a
-- shipping notification. TABKEY = client(3) + PO(10) + item(5) + schedule line or confirmation number(4),
-- or client(3) + delivery(10). The client column is called MANDANT in these two tables.
CREATE OR REPLACE TEMPORARY VIEW x_date_changes AS
WITH log AS (
  SELECT p.tabname, p.tabkey, h.changenr, sap_date(h.udate) AS change_date,
         sap_date(p.value_old) AS old_date, sap_date(p.value_new) AS new_date
  FROM prd.rd_ecc.cdpos p
  JOIN prd.rd_ecc.cdhdr h ON h.objectclas = p.objectclas AND h.objectid = p.objectid AND h.changenr = p.changenr
                     AND h.mandant = p.mandant
  WHERE ((p.objectclas = 'EINKBELEG' AND p.tabname IN ('EKET', 'EKES') AND p.fname = 'EINDT')
      OR (p.objectclas = 'LIEFERUNG' AND p.tabname = 'LIKP' AND p.fname = 'LFDAT'))
    AND sap_date(h.udate) >= hist_start AND (sap_client = '' OR p.mandant = sap_client)
)
SELECT i.po_number, i.po_item, substring(g.tabkey, 19, 4) AS line_or_confirmation_no,
       g.tabname AS changed_table, g.change_date, g.changenr AS change_no, g.old_date, g.new_date,
       datediff(g.new_date, g.old_date) AS days_pushed
FROM log g
JOIN h_po_items i ON i.po_number = substring(g.tabkey, 4, 10) AND i.po_item = substring(g.tabkey, 14, 5)
WHERE g.tabname <> 'LIKP'
UNION ALL
SELECT c.po_number, c.po_item, c.confirmation_no, g.tabname, g.change_date, g.changenr, g.old_date, g.new_date,
       datediff(g.new_date, g.old_date)
FROM log g
JOIN x_confirmations c ON c.inbound_delivery = substring(g.tabkey, 4, 10)
WHERE g.tabname = 'LIKP';

-- COMMAND ----------

-- 6. PO LINES: the main table --------------------------------------------------------------------
-- Receipts are matched to schedule lines by quantity, earliest requested date first. received_date is the first
-- day from which net receipts cover the line for good (a receipt reversed later does not count).
-- expected_date = the day the FULL quantity should be here. Shipped in part: the rest is still due on the
-- acknowledged date, or else on the requested date.
CREATE OR REPLACE TEMPORARY VIEW x_po_lines AS
WITH gr_day AS (
  SELECT po_number, po_item, posting_date, sum(received_qty) AS qty
  FROM x_goods_receipts GROUP BY po_number, po_item, posting_date
), gr_cum AS (
  SELECT *, sum(qty) OVER (PARTITION BY po_number, po_item ORDER BY posting_date) AS cum FROM gr_day
), gr_lasting AS (
  SELECT *, min(cum) OVER (PARTITION BY po_number, po_item ORDER BY posting_date
                           ROWS BETWEEN CURRENT ROW AND UNBOUNDED FOLLOWING) AS lasting FROM gr_cum
), gr_item AS (
  SELECT po_number, po_item, sum(qty) AS net_received, max(CASE WHEN qty > 0 THEN posting_date END) AS last_receipt
  FROM gr_day GROUP BY po_number, po_item
), covered AS (
  SELECT s.po_number, s.po_item, s.schedule_line, min(g.posting_date) AS covered_date
  FROM h_schedule s
  JOIN gr_lasting g ON g.po_number = s.po_number AND g.po_item = s.po_item AND g.lasting >= s.cum_end * 0.999
  GROUP BY s.po_number, s.po_item, s.schedule_line
), conf AS (
  SELECT *, sum(confirmed_qty) OVER (PARTITION BY po_number, po_item, confirmation_type ORDER BY confirmation_no) AS c_end
  FROM x_confirmations
), conf_part AS (   -- quantity of each confirmation that belongs to each schedule line; any surplus goes to the last line
  SELECT s.po_number, s.po_item, s.schedule_line, s.order_qty, c.confirmation_type, c.confirmation_no, c.confirmed_qty,
         c.confirmed_date, c.confirmation_created_date,
         CASE WHEN s.is_last THEN c.c_end ELSE least(c.c_end, s.cum_end) END
           - greatest(c.c_end - c.confirmed_qty, s.cum_end - s.order_qty) AS qty
  FROM h_schedule s
  JOIN conf c ON c.po_number = s.po_number AND c.po_item = s.po_item AND c.c_end > s.cum_end - s.order_qty
             AND (s.is_last OR c.c_end - c.confirmed_qty < s.cum_end)
), conf_ranked AS ( -- newest first: more confirmed than ordered means that older confirmations were replaced
  SELECT *, sum(qty) OVER (PARTITION BY po_number, po_item, schedule_line, confirmation_type
                           ORDER BY confirmation_created_date DESC, confirmation_no DESC) - qty AS newer_qty
  FROM conf_part WHERE qty >= 0.001 * least(order_qty, confirmed_qty)
), conf_line AS (
  SELECT po_number, po_item, schedule_line,
         sum(CASE WHEN confirmation_type = 'LA' THEN qty ELSE 0 END) AS shipped_qty,
         sum(CASE WHEN confirmation_type = 'AB' THEN qty ELSE 0 END) AS promised_qty,
         max(CASE WHEN confirmation_type = 'LA' AND newer_qty < order_qty * 0.999 THEN confirmed_date END) AS shipped_date,
         max(CASE WHEN confirmation_type = 'AB' AND newer_qty < order_qty * 0.999 THEN confirmed_date END) AS promised_date,
         min(CASE WHEN confirmation_type = 'AB' THEN confirmation_created_date END) AS acknowledged_date
  FROM conf_ranked GROUP BY po_number, po_item, schedule_line
), chg AS (
  SELECT po_number, po_item, line_or_confirmation_no AS schedule_line,
         min_by(old_date, struct(change_date, change_no)) AS first_date
  FROM x_date_changes WHERE changed_table = 'EKET' GROUP BY po_number, po_item, line_or_confirmation_no
)
SELECT concat_ws('-', s.po_number, s.po_item, s.schedule_line) AS po_line_id,
       s.po_number, s.po_item, s.schedule_line, s.vendor_id, trim(v.name1) AS vendor_name, trim(v.land1) AS vendor_country,
       s.purchasing_org, s.buyer_group, s.po_type, s.item_category, s.material, s.description, s.plant, s.material_group,
       s.po_created_date,
       CASE WHEN s.po_created_date < hist_start THEN coalesce(s.statistical_date, chg.first_date, s.requested_date)
            ELSE coalesce(chg.first_date, s.requested_date) END AS original_promise_date,   -- older changes are not read
       s.requested_date, c.acknowledged_date, c.promised_date AS acknowledged_delivery_date,
       c.shipped_date AS shipping_notice_date, coalesce(c.shipped_qty, 0) * s.to_base AS shipped_qty_base,
       CASE WHEN c.shipped_qty >= s.order_qty * 0.999 THEN c.shipped_date
            WHEN c.promised_qty >= s.order_qty * 0.999 THEN greatest(c.shipped_date, c.promised_date)
            ELSE greatest(c.shipped_date, CASE WHEN c.promised_qty > c.shipped_qty THEN c.promised_date END, s.requested_date)
       END AS expected_date,                          -- greatest() ignores missing dates
       CASE WHEN cv.covered_date IS NOT NULL THEN cv.covered_date
            WHEN s.delivery_completed AND g.net_received > 0 THEN g.last_receipt END AS received_date,
       CASE WHEN cv.covered_date IS NOT NULL THEN 'RECEIVED'
            WHEN s.delivery_completed AND g.net_received > 0 THEN 'RECEIVED SHORT'
            WHEN s.delivery_completed THEN 'CLOSED WITHOUT RECEIPT'
            WHEN g.net_received > s.cum_end - s.order_qty THEN 'PARTLY RECEIVED'
            ELSE 'OPEN' END AS line_status,
       s.order_qty * s.to_base AS order_qty_base,
       CASE WHEN s.delivery_completed OR cv.covered_date IS NOT NULL THEN 0
            ELSE least(greatest(s.cum_end - coalesce(g.net_received, 0), 0), s.order_qty) * s.to_base END AS open_qty_base,
       s.net_price / s.price_unit / s.to_base AS unit_price_base,   -- as stored: JPY/KRW are shifted by 100
       s.currency, s.po_lead_time_days
FROM h_schedule s
LEFT JOIN covered cv ON cv.po_number = s.po_number AND cv.po_item = s.po_item AND cv.schedule_line = s.schedule_line
LEFT JOIN gr_item g ON g.po_number = s.po_number AND g.po_item = s.po_item
LEFT JOIN conf_line c ON c.po_number = s.po_number AND c.po_item = s.po_item AND c.schedule_line = s.schedule_line
LEFT JOIN chg ON chg.po_number = s.po_number AND chg.po_item = s.po_item AND chg.schedule_line = s.schedule_line
LEFT JOIN prd.rd_ecc.lfa1 v ON trim(v.lifnr) = s.vendor_id AND (sap_client = '' OR v.mandt = sap_client);

-- COMMAND ----------

-- 7. MASTER DATA ----------------------------------------------------------------------------------
CREATE OR REPLACE TEMPORARY VIEW x_vendors AS
SELECT trim(lifnr) AS vendor_id, trim(name1) AS vendor_name, trim(land1) AS country
FROM prd.rd_ecc.lfa1 WHERE sap_client = '' OR mandt = sap_client;

-- COMMAND ----------

-- Price is in the plant's local currency. Join assumes valuation at plant level (BWKEY = WERKS).
CREATE OR REPLACE TEMPORARY VIEW x_materials AS
WITH stock AS (
  SELECT trim(matnr) AS material, trim(werks) AS plant, sum(try_cast(labst AS DOUBLE)) AS unrestricted_stock
  FROM prd.rd_ecc.mard WHERE sap_client = '' OR mandt = sap_client GROUP BY trim(matnr), trim(werks)
), price AS (
  SELECT trim(matnr) AS material, trim(bwkey) AS plant,
         max(CASE WHEN vprsv = 'V' THEN try_cast(verpr AS DOUBLE) ELSE try_cast(stprs AS DOUBLE) END
             / coalesce(nullif(try_cast(peinh AS DOUBLE), 0), 1)) AS valuation_price
  FROM prd.rd_ecc.mbew WHERE sap_client = '' OR mandt = sap_client GROUP BY trim(matnr), trim(bwkey)
)
SELECT trim(c.matnr) AS material, trim(c.werks) AS plant, trim(m.matkl) AS material_group,
       sap_date(m.ersda) AS material_created_date,
       trim(c.beskz) AS procurement_type,                  -- F = purchased, E = made in-house, X = both
       try_cast(c.plifz AS DOUBLE) AS planned_delivery_days,
       coalesce(s.unrestricted_stock, 0) AS unrestricted_stock, p.valuation_price
FROM prd.rd_ecc.marc c
JOIN prd.rd_ecc.mara m ON m.matnr = c.matnr AND (sap_client = '' OR m.mandt = sap_client)
LEFT JOIN stock s ON s.material = trim(c.matnr) AND s.plant = trim(c.werks)
LEFT JOIN price p ON p.material = trim(c.matnr) AND p.plant = trim(c.werks)
WHERE in_scope(c.werks) AND (sap_client = '' OR c.mandt = sap_client);

-- COMMAND ----------

CREATE OR REPLACE TEMPORARY VIEW x_vendor_lead_times AS
SELECT trim(a.matnr) AS material, trim(a.lifnr) AS vendor_id, trim(e.ekorg) AS purchasing_org,
       nullif(trim(e.werks), '') AS plant,                 -- NULL = valid for all plants
       try_cast(e.aplfz AS DOUBLE) AS lead_time_days
FROM prd.rd_ecc.eina a
JOIN prd.rd_ecc.eine e ON e.infnr = a.infnr AND (sap_client = '' OR e.mandt = sap_client)
WHERE is_blank(a.loekz) AND (is_blank(e.werks) OR in_scope(e.werks)) AND (sap_client = '' OR a.mandt = sap_client);

-- COMMAND ----------

CREATE OR REPLACE TEMPORARY VIEW x_source_list AS
SELECT trim(matnr) AS material, trim(werks) AS plant, trim(lifnr) AS vendor_id,
       NOT is_blank(flifn) AS is_fixed_vendor, sap_date(vdatu) AS valid_from, sap_date(bdatu) AS valid_to
FROM prd.rd_ecc.eord WHERE in_scope(werks) AND (sap_client = '' OR mandt = sap_client);

-- COMMAND ----------

-- 8. OPEN PRODUCTION ORDERS (tool builds): not deleted, not technically completed, not delivered ----
CREATE OR REPLACE TEMPORARY VIEW x_production_orders AS
SELECT lpad(trim(o.aufnr), 12, '0') AS order_number, trim(o.werks) AS plant, trim(p.matnr) AS material,
       sap_date(k.gstrp) AS basic_start_date, try_cast(p.psmng AS DOUBLE) AS order_qty,
       try_cast(p.psmng AS DOUBLE) * m.valuation_price AS order_value   -- cost in local currency, not selling price
FROM prd.rd_ecc.aufk o
JOIN prd.rd_ecc.afko k ON k.aufnr = o.aufnr AND (sap_client = '' OR k.mandt = sap_client)
JOIN prd.rd_ecc.afpo p ON p.aufnr = o.aufnr AND (sap_client = '' OR p.mandt = sap_client)
LEFT JOIN (SELECT trim(matnr) AS material, trim(bwkey) AS plant,
                  max(CASE WHEN vprsv = 'V' THEN try_cast(verpr AS DOUBLE) ELSE try_cast(stprs AS DOUBLE) END
                      / coalesce(nullif(try_cast(peinh AS DOUBLE), 0), 1)) AS valuation_price
           FROM prd.rd_ecc.mbew WHERE sap_client = '' OR mandt = sap_client GROUP BY trim(matnr), trim(bwkey)) m
       ON m.material = trim(p.matnr) AND m.plant = trim(o.werks)
WHERE o.autyp = '10' AND is_blank(o.loekz) AND is_blank(p.elikz) AND in_scope(o.werks)
  AND (sap_date(o.idat2) IS NULL OR sap_date(o.idat2) > current_date())
  AND coalesce(try_cast(p.wemng AS DOUBLE), 0) < try_cast(p.psmng AS DOUBLE)
  AND (sap_client = '' OR o.mandt = sap_client);

-- COMMAND ----------

-- 9. OPEN COMPONENT REQUIREMENTS of those orders (no phantom or bulk parts) ------------------------
CREATE OR REPLACE TEMPORARY VIEW x_component_requirements AS
SELECT lpad(trim(r.aufnr), 12, '0') AS order_number, trim(r.matnr) AS material, trim(r.werks) AS plant,
       sap_date(r.bdter) AS requirement_date, try_cast(r.bdmng AS DOUBLE) AS required_qty,
       try_cast(r.enmng AS DOUBLE) AS withdrawn_qty,
       greatest(try_cast(r.bdmng AS DOUBLE) - coalesce(try_cast(r.enmng AS DOUBLE), 0), 0) AS open_qty
FROM prd.rd_ecc.resb r
WHERE is_blank(r.xloek) AND is_blank(r.kzear) AND is_blank(r.dumps) AND is_blank(r.schgt)
  AND NOT is_blank(r.matnr) AND (sap_client = '' OR r.mandt = sap_client)
  AND lpad(trim(r.aufnr), 12, '0') IN (SELECT order_number FROM x_production_orders);

-- COMMAND ----------

-- 10. CHECK: rows per extract. duplicate_keys must be 0. -------------------------------------------
SELECT 'x_po_lines' AS extract, count(*) AS row_count, count(*) - count(DISTINCT po_line_id) AS duplicate_keys FROM x_po_lines
UNION ALL SELECT 'x_confirmations', count(*), count(*) - count(DISTINCT po_number, po_item, confirmation_no) FROM x_confirmations
UNION ALL SELECT 'x_goods_receipts', count(*), 0 FROM x_goods_receipts
UNION ALL SELECT 'x_date_changes', count(*), 0 FROM x_date_changes
UNION ALL SELECT 'x_vendors', count(*), count(*) - count(DISTINCT vendor_id) FROM x_vendors
UNION ALL SELECT 'x_materials', count(*), count(*) - count(DISTINCT material, plant) FROM x_materials
UNION ALL SELECT 'x_vendor_lead_times', count(*), 0 FROM x_vendor_lead_times
UNION ALL SELECT 'x_source_list', count(*), 0 FROM x_source_list
UNION ALL SELECT 'x_production_orders', count(*), 0 FROM x_production_orders
UNION ALL SELECT 'x_component_requirements', count(*), 0 FROM x_component_requirements;

-- COMMAND ----------

SELECT * FROM x_po_lines ORDER BY po_created_date DESC LIMIT 1000;

-- COMMAND ----------

-- 11. OPTIONAL: save an extract as a table (use your own schema, never prd.rd_ecc). Repeat per view.
-- CREATE OR REPLACE TABLE my_schema.po_lines AS SELECT *, current_date() AS extracted_on FROM x_po_lines;
