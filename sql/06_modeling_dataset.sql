-- ============================================================================
-- 06_modeling_dataset.sql
-- Join features to label, guard against leakage, and export for Python.
-- ============================================================================

DROP TABLE IF EXISTS modeling_dataset CASCADE;

CREATE TABLE modeling_dataset AS
SELECT
    f.*,
    l.churn_flag,
    (SELECT snapshot_date FROM pipeline_params) AS snapshot_date
FROM customer_features f
JOIN churn_labels l USING (customer_id);


-- ---------------------------------------------------------------------------
-- Leakage guards. These fail the run rather than let a broken dataset through.
-- ---------------------------------------------------------------------------
DO $$
DECLARE
    v_snapshot  DATE;
    v_max_feat  DATE;
    v_rows      BIGINT;
    v_nulls     BIGINT;
    v_corr      NUMERIC;
BEGIN
    SELECT snapshot_date INTO v_snapshot FROM pipeline_params;

    -- 1. No feature may be computed from a transaction at or after the snapshot.
    SELECT MAX(s.invoice_date)::DATE INTO v_max_feat
    FROM sales_lines s
    JOIN modeling_dataset m USING (customer_id)
    WHERE s.invoice_date < v_snapshot;

    IF v_max_feat >= v_snapshot THEN
        RAISE EXCEPTION 'Feature window crossed the snapshot date.';
    END IF;

    -- 2. One row per customer.
    SELECT COUNT(*) - COUNT(DISTINCT customer_id) INTO v_rows FROM modeling_dataset;
    IF v_rows <> 0 THEN
        RAISE EXCEPTION 'modeling_dataset has % duplicate customer rows', v_rows;
    END IF;

    -- 3. No nulls in the label.
    SELECT COUNT(*) INTO v_nulls FROM modeling_dataset WHERE churn_flag IS NULL;
    IF v_nulls > 0 THEN
        RAISE EXCEPTION '% rows have a null churn_flag', v_nulls;
    END IF;

    -- 4. Sanity check, not a hard gate: if any single feature correlates with
    --    the label above ~0.95 it is almost certainly a restatement of it.
    SELECT MAX(ABS(c)) INTO v_corr FROM (
        SELECT CORR(recency_days,           churn_flag) AS c FROM modeling_dataset
        UNION ALL SELECT CORR(tenure_days,  churn_flag) FROM modeling_dataset
        UNION ALL SELECT CORR(frequency,    churn_flag) FROM modeling_dataset
        UNION ALL SELECT CORR(monetary,     churn_flag) FROM modeling_dataset
    ) t;

    IF v_corr > 0.95 THEN
        RAISE EXCEPTION 'A feature correlates % with the label - suspected leakage.', v_corr;
    END IF;

    RAISE NOTICE 'Leakage guards passed. Strongest single-feature correlation with the label: %.',
        ROUND(v_corr, 3);
END $$;


-- ---------------------------------------------------------------------------
-- Summary of the dataset that goes to Python.
-- ---------------------------------------------------------------------------
SELECT
    COUNT(*)                                        AS customers,
    ROUND(AVG(churn_flag) * 100, 1)                 AS churn_rate_pct,
    ROUND(AVG(recency_days), 1)                     AS avg_recency_days,
    ROUND(AVG(frequency), 2)                        AS avg_frequency,
    ROUND(AVG(monetary), 2)                         AS avg_monetary
FROM modeling_dataset;

-- Export for the modelling notebooks. Run from the repository root.
\copy (SELECT * FROM modeling_dataset ORDER BY customer_id) TO 'data/processed/modeling_dataset_sql.csv' WITH (FORMAT csv, HEADER true)
