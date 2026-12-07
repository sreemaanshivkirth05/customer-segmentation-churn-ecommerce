-- ============================================================================
-- 05_churn_label.sql
-- The target variable.
--
--   churn_flag = 1  no purchase in the churn_horizon_days AFTER the snapshot
--   churn_flag = 0  at least one purchase in that window
--
-- ----------------------------------------------------------------------------
-- Why this file exists in this form
-- ----------------------------------------------------------------------------
-- The first version of this project defined churn as:
--
--     churn_flag = CASE WHEN recency >= PERCENTILE_CONT(0.70)
--                            WITHIN GROUP (ORDER BY recency)
--                       THEN 1 ELSE 0 END
--
-- computed over the same table that fed the model. That makes the target a
-- deterministic function of an input column. The models were not predicting
-- churn - they were re-deriving a threshold on `recency` from the columns
-- correlated with it. Because `recency` and `tenure_days` were both measured
-- from one fixed date, `tenure_days` alone almost reconstructed the label,
-- which is why it ranked as the top "churn driver" and why the reported
-- ROC-AUC was 0.975.
--
-- A label built from transactions AFTER the snapshot cannot leak, because
-- those transactions are never visible to 04_customer_features.sql.
-- ============================================================================

DROP TABLE IF EXISTS churn_labels CASCADE;

CREATE TABLE churn_labels AS
WITH params AS (
    SELECT snapshot_date, churn_horizon_days FROM pipeline_params
),
-- Customers with at least one purchase in the outcome window.
retained AS (
    SELECT DISTINCT s.customer_id
    FROM sales_lines s
    CROSS JOIN params p
    WHERE s.invoice_date >= p.snapshot_date
      AND s.invoice_date <  p.snapshot_date + p.churn_horizon_days
)
SELECT
    f.customer_id,
    CASE WHEN r.customer_id IS NULL THEN 1 ELSE 0 END AS churn_flag
FROM customer_features f
LEFT JOIN retained r USING (customer_id);

CREATE INDEX idx_churn_labels ON churn_labels (customer_id);

-- Class balance. Expect roughly 43% churn at the default parameters.
SELECT
    churn_flag,
    COUNT(*)                                               AS customers,
    ROUND(100.0 * COUNT(*) / SUM(COUNT(*)) OVER (), 1)     AS pct
FROM churn_labels
GROUP BY churn_flag
ORDER BY churn_flag;
