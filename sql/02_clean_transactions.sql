-- ============================================================================
-- 02_clean_transactions.sql
-- Two cleaned views of the same data, because they answer different questions.
--
--   sales_lines  completed purchases only - the basis for every spend,
--                frequency and recency feature. Cancellations and returns are
--                excluded so a refunded order is not counted as revenue.
--
--   all_lines    purchases AND cancellations/returns - needed for the return
--                behaviour features. Computing a "return rate" from
--                sales_lines would be impossible: the numerator has already
--                been filtered out. (This was a bug in the first version of
--                this project, where return_rate was derived from a table
--                that excluded cancellations.)
--
-- Rows without a customer_id are dropped from both: an anonymous guest
-- checkout cannot be followed over time, so it cannot be churn-labelled.
-- ============================================================================

DROP TABLE IF EXISTS all_lines CASCADE;

CREATE TABLE all_lines AS
SELECT DISTINCT
    invoice,
    stock_code,
    description,
    quantity,
    invoice_date,
    price,
    customer_id::BIGINT                      AS customer_id,
    country,
    (invoice LIKE 'C%')                      AS is_cancellation,
    (quantity * price)                       AS line_revenue
FROM raw_transactions
WHERE customer_id IS NOT NULL;

CREATE INDEX idx_all_lines_customer ON all_lines (customer_id);
CREATE INDEX idx_all_lines_date     ON all_lines (invoice_date);


DROP TABLE IF EXISTS sales_lines CASCADE;

CREATE TABLE sales_lines AS
SELECT *
FROM all_lines
WHERE NOT is_cancellation
  AND quantity > 0
  AND price    > 0;

CREATE INDEX idx_sales_lines_customer ON sales_lines (customer_id);
CREATE INDEX idx_sales_lines_date     ON sales_lines (invoice_date);

-- Expect ~805k sales lines and ~5,878 identifiable customers.
SELECT
    (SELECT COUNT(*) FROM all_lines)   AS identified_lines,
    (SELECT COUNT(*) FROM sales_lines) AS sales_lines,
    (SELECT COUNT(DISTINCT customer_id) FROM sales_lines) AS customers;
