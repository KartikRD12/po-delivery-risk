-- Who moves the delivery dates of purchase orders in one plant, and when? Outside suppliers only.
-- Put your plant number in place of your_plant.
-- Read only. Paste into the Databricks SQL Editor and run. It reads SAP's change log, so give it a few minutes.
-- It counts how many users made the changes, it does not show their names.
WITH po AS (                    -- PO lines, same filters as the notebook
  SELECT ebeln, ebelp, etenr, days[0] AS created, days[1] AS due_now, days[2] AS statistical_date
  FROM (SELECT e.ebeln, e.ebelp, e.etenr,
               transform(array(cast(k.aedat AS string), cast(e.eindt AS string), cast(e.slfdt AS string)), d ->
                 try_cast(concat_ws('-', substr(replace(d, '-', ''), 1, 4), substr(replace(d, '-', ''), 5, 2),
                                         substr(replace(d, '-', ''), 7, 2)) AS date)) AS days
        FROM prd.rd_ecc.ekko k
        JOIN prd.rd_ecc.ekpo p ON p.ebeln = k.ebeln
        JOIN prd.rd_ecc.eket e ON e.ebeln = p.ebeln AND e.ebelp = p.ebelp
        WHERE k.bstyp = 'F' AND p.werks = 'your_plant' AND e.menge > 0 AND trim(coalesce(k.lifnr, '')) <> ''
          AND trim(coalesce(k.loekz, '')) = '' AND trim(coalesce(p.loekz, '')) = ''
          AND trim(coalesce(p.retpo, '')) = '' AND trim(coalesce(p.matnr, '')) <> '')
  WHERE days[0] >= add_months(current_date(), -36)
),
date_log AS (                   -- every change of a requested delivery date
  SELECT substr(tabkey, 4, 10) AS ebeln, substr(tabkey, 14, 5) AS ebelp, substr(tabkey, 19, 4) AS etenr,
         changenr, username, tcode, days[0] AS changed_on, days[1] AS old_date, days[2] AS new_date
  FROM (SELECT c.tabkey, c.changenr, h.username, trim(coalesce(h.tcode, '')) AS tcode,
               transform(array(cast(h.udate AS string), cast(c.value_old AS string), cast(c.value_new AS string)), d ->
                 try_cast(concat_ws('-', substr(replace(d, '-', ''), 1, 4), substr(replace(d, '-', ''), 5, 2),
                                         substr(replace(d, '-', ''), 7, 2)) AS date)) AS days
        FROM prd.rd_ecc.cdpos c
        JOIN prd.rd_ecc.cdhdr h ON h.objectclas = c.objectclas AND h.objectid = c.objectid AND h.changenr = c.changenr
        WHERE c.objectclas = 'EINKBELEG' AND c.tabname = 'EKET' AND c.fname = 'EINDT')
  WHERE days[1] IS NOT NULL AND days[2] IS NOT NULL
),
history AS (                    -- one row per change; a line without changes has one row
  SELECT p.created, p.due_now, p.statistical_date, c.username, c.tcode, c.changed_on, c.old_date, c.new_date,
         coalesce(first_value(c.old_date) OVER w, p.due_now) AS first_date, row_number() OVER w AS n
  FROM po p
  LEFT JOIN date_log c ON c.ebeln = p.ebeln AND c.ebelp = p.ebelp AND c.etenr = p.etenr
  WINDOW w AS (PARTITION BY p.ebeln, p.ebelp, p.etenr ORDER BY c.changed_on, c.changenr)
),
by_user AS (                    -- lines first due in the 12 months that ended 45 days ago
  SELECT tcode, username, count(changed_on) AS changes, count_if(n = 1) AS lines,
         count_if(n = 1 AND changed_on IS NULL) AS unchanged,
         count_if(n = 1 AND datediff(due_now, first_date) > 7) AS now_later,
         count_if(n = 1 AND datediff(due_now, first_date) < -7) AS now_earlier,
         count_if(n = 1 AND datediff(due_now, first_date) > 7 AND statistical_date = due_now) AS statistical_moved,
         count_if(n = 1 AND datediff(due_now, first_date) > 7 AND statistical_date = first_date) AS statistical_kept,
         count_if(new_date > old_date) AS later,
         count_if(new_date > old_date AND datediff(old_date, changed_on) > 30) AS later_early,
         count_if(new_date > old_date AND datediff(old_date, changed_on) BETWEEN 0 AND 30) AS later_near,
         count_if(new_date > old_date AND datediff(old_date, changed_on) < 0) AS later_missed,
         count_if(new_date < old_date) AS earlier,
         count_if(datediff(changed_on, created) <= 14) AS new_po
  FROM history
  WHERE first_date > date_sub(current_date(), 45 + 365) AND first_date <= date_sub(current_date(), 45)
  GROUP BY tcode, username
),
by_screen AS (
  SELECT CASE WHEN tcode = '' THEN 'a program or interface (no SAP screen)'
              WHEN tcode IN ('ME21N', 'ME22', 'ME22N', 'ME23N') THEN concat(tcode, ' (by hand in the PO)')
              WHEN tcode IN ('MASS', 'MEMASSPO') THEN concat(tcode, ' (mass change)')
              WHEN tcode LIKE 'MD%' THEN concat(tcode, ' (from the MRP list)')
              ELSE tcode END AS screen,
         count(username) AS users, sum(changes) AS changes, sum(lines) AS lines, sum(unchanged) AS unchanged,
         sum(now_later) AS now_later, sum(now_earlier) AS now_earlier, sum(statistical_moved) AS statistical_moved,
         sum(statistical_kept) AS statistical_kept, sum(later) AS later, sum(later_early) AS later_early,
         sum(later_near) AS later_near, sum(later_missed) AS later_missed, sum(earlier) AS earlier, sum(new_po) AS new_po
  FROM by_user GROUP BY tcode
),
total AS (
  SELECT sum(changes) AS changes, sum(lines) AS lines, sum(unchanged) AS unchanged, sum(now_later) AS now_later,
         sum(now_earlier) AS now_earlier, sum(statistical_moved) AS statistical_moved,
         sum(statistical_kept) AS statistical_kept, sum(later) AS later, sum(later_early) AS later_early,
         sum(later_near) AS later_near, sum(later_missed) AS later_missed, sum(earlier) AS earlier, sum(new_po) AS new_po,
         sort_array(collect_list(struct(changes, screen, users)) FILTER (WHERE changes > 0), false) AS top
  FROM by_screen
)
SELECT check_name, how_many, round(100.0 * how_many / nullif(out_of, 0), 1) AS percent
FROM (SELECT stack(19,
    '01 PO lines first due in the last 12 months', lines, lines,
    '02   date never changed', unchanged, lines,
    '03   date is now more than 7 days LATER than the first date', now_later, lines,
    '04   date is now more than 7 days EARLIER than the first date', now_earlier, lines,
    '05 Lines now later (03): SAP statistical date was moved too', statistical_moved, now_later,
    '06 Lines now later (03): SAP statistical date is still the first date', statistical_kept, now_later,
    '07 All date changes on these lines', changes, changes,
    '08   to a LATER date', later, changes,
    '09     changed more than 30 days before the old date', later_early, later,
    '10     changed 0 to 30 days before the old date', later_near, later,
    '11     changed after the old date had passed', later_missed, later,
    '12   to an EARLIER date', earlier, changes,
    '13   changed within 14 days after the PO was created', new_po, changes,
    concat('14   with ', get(top, 0).screen, ', users: ', get(top, 0).users), get(top, 0).changes, changes,
    concat('15   with ', get(top, 1).screen, ', users: ', get(top, 1).users), get(top, 1).changes, changes,
    concat('16   with ', get(top, 2).screen, ', users: ', get(top, 2).users), get(top, 2).changes, changes,
    concat('17   with ', get(top, 3).screen, ', users: ', get(top, 3).users), get(top, 3).changes, changes,
    concat('18   with ', get(top, 4).screen, ', users: ', get(top, 4).users), get(top, 4).changes, changes,
    concat('19   with ', get(top, 5).screen, ', users: ', get(top, 5).users), get(top, 5).changes, changes
  ) AS (check_name, how_many, out_of) FROM total)
WHERE check_name IS NOT NULL
ORDER BY check_name
