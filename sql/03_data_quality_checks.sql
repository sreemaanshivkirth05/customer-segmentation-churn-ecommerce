-- ============================================================================
-- 03_data_quality_checks.sql
-- Profile the raw table before trusting anything downstream, and assert the
-- invariants the pipeline depends on.
-- ============================================================================

-- ---------------------------------------------------------------------------
-- 1. Issue counts, as a single tidy result rather than ten separate queries.
-- ---------------------------------------------------------------------------
WITH checks AS (
    SELECT 'total_rows'            AS check_name, COUNT(*) AS n FROM raw_transactions
    UNION ALL SELECT 'missing_customer_id',      COUNT(*) FROM raw_transactions WHERE customer_id IS NULL
    UNION ALL SELECT 'cancellation_rows',        COUNT(*) FROM raw_transactions WHERE invoice LIKE 'C%'
    UNION ALL SELECT 'non_positive_quantity',    COUNT(*) FROM raw_transactions WHERE quantity <= 0
    UNION ALL SELECT 'non_positive_price',       COUNT(*) FROM raw_transactions WHERE price    <= 0
    UNION ALL SELECT 'missing_description',      COUNT(*) FROM raw_transactions WHERE description IS NULL
    UNION ALL SELECT 'distinct_customers',       COUNT(DISTINCT customer_id) FROM raw_transactions
    UNION ALL SELECT 'distinct_invoices',        COUNT(DISTINCT invoice) FROM raw_transactions
)
SELECT
    check_name,
    n,
    ROUND(100.0 * n / (SELECT n FROM checks WHERE check_name = 'total_rows'), 2) AS pct_of_rows
FROM checks
ORDER BY n DESC;


-- ---------------------------------------------------------------------------
-- 2. Non-product stock codes. These are postage, manual adjustments, bank
--    charges and the like. They inflate "product diversity" if left in, so
--    it is worth knowing how large they are before deciding to keep them.
-- ---------------------------------------------------------------------------
SELECT
    stock_code,
    MIN(description)       AS example_description,
    COUNT(*)               AS line_count,
    ROUND(SUM(quantity * price)::NUMERIC, 2) AS total_value
FROM raw_transactions
WHERE stock_code !~ '^[0-9]{5}'          -- product codes are 5 digits (+ optional letter)
GROUP BY stock_code
ORDER BY line_count DESC
LIMIT 15;


-- ---------------------------------------------------------------------------
-- 3. Monthly volume, to confirm the series is continuous and to see the
--    Q4 seasonality that makes snapshot choice matter.
-- ---------------------------------------------------------------------------
SELECT
    DATE_TRUNC('month', invoice_date)::DATE AS month,
    COUNT(DISTINCT invoice)                 AS orders,
    COUNT(DISTINCT customer_id)             AS active_customers,
    ROUND(SUM(quantity * price)::NUMERIC, 0) AS revenue
FROM sales_lines
GROUP BY 1
ORDER BY 1;


-- ---------------------------------------------------------------------------
-- 4. Assertions. These raise an exception instead of returning rows, so a
--    broken load fails the run rather than quietly producing a wrong model.
-- ---------------------------------------------------------------------------
DO $$
DECLARE
    v_snapshot    DATE;
    v_horizon     INTEGER;
    v_data_end    DATE;
    v_bad_rows    BIGINT;
BEGIN
    SELECT snapshot_date, churn_horizon_days INTO v_snapshot, v_horizon
    FROM pipeline_params;

    SELECT MAX(invoice_date)::DATE INTO v_data_end FROM sales_lines;

    IF v_snapshot + v_horizon > v_data_end THEN
        RAISE EXCEPTION
            'Outcome window ends % but data ends %. Customers would be labelled churned only because the data stops.',
            v_snapshot + v_horizon, v_data_end;
    END IF;

    SELECT COUNT(*) INTO v_bad_rows FROM sales_lines WHERE quantity <= 0 OR price <= 0;
    IF v_bad_rows > 0 THEN
        RAISE EXCEPTION 'sales_lines contains % non-positive quantity/price rows', v_bad_rows;
    END IF;

    RAISE NOTICE 'Data quality assertions passed. Snapshot %, outcome window ends %, data ends %.',
        v_snapshot, v_snapshot + v_horizon, v_data_end;
END $$;
