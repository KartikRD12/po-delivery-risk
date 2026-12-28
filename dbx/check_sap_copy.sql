-- How up to date is the SAP copy? If it stopped some weeks ago, every PO due since then looks late by mistake.
-- Read only. Paste into the Databricks SQL Editor and run. It takes a minute or two.
-- Good: every newest_entry is a few days old at most, and last_7_days is not close to 0.
WITH entries AS (
  SELECT 1 AS nr, 'goods receipts (EKBE)' AS what, cast(budat AS string) AS d
  FROM prd.rd_ecc.ekbe
  WHERE trim(cast(vgabe AS string)) = '1' AND ebeln IN (SELECT ebeln FROM prd.rd_ecc.ekpo WHERE werks = '4070')
  UNION ALL
  SELECT 2, 'new POs (EKKO)', cast(aedat AS string)
  FROM prd.rd_ecc.ekko
  WHERE bstyp = 'F' AND ebeln IN (SELECT ebeln FROM prd.rd_ecc.ekpo WHERE werks = '4070')
  UNION ALL
  SELECT 3, 'shipping notices and confirmations (EKES)', cast(erdat AS string)
  FROM prd.rd_ecc.ekes
  WHERE ebeln IN (SELECT ebeln FROM prd.rd_ecc.ekpo WHERE werks = '4070')
  UNION ALL
  SELECT 4, 'changes of POs, all plants (CDHDR)', cast(udate AS string)
  FROM prd.rd_ecc.cdhdr
  WHERE objectclas = 'EINKBELEG'
),
days AS (
  SELECT nr, what, try_cast(concat_ws('-', substr(replace(d, '-', ''), 1, 4), substr(replace(d, '-', ''), 5, 2),
                                           substr(replace(d, '-', ''), 7, 2)) AS date) AS day
  FROM entries
)
SELECT what,
       max(day) AS newest_entry,
       datediff(current_date(), max(day)) AS days_old,
       count_if(day > date_sub(current_date(), 7)) AS last_7_days,
       round(count_if(day <= date_sub(current_date(), 7) AND day > date_sub(current_date(), 63)) / 8) AS normal_week
FROM days
WHERE day <= current_date()
GROUP BY nr, what
ORDER BY nr;
