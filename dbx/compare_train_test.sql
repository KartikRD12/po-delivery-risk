-- Train vs test: has the model learned something, or only memorised the past?
-- Read only. Run sap_ecc_databricks_standalone.py first, then paste this into the Databricks SQL Editor and run it.
-- The model is good if test is clearly better than test_without_ml (MAE and median error: lower is better).
SELECT measure,
       round(train, 1)           AS train,
       round(test, 1)            AS test,
       round(test_without_ml, 1) AS test_without_ml,
       meaning
FROM prd.ud_gsco.po_train_vs_test
WHERE as_of_date = (SELECT max(as_of_date) FROM prd.ud_gsco.po_train_vs_test)
ORDER BY nr;
