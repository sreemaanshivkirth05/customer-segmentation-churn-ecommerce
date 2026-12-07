-- ============================================================================
-- 07_analysis_queries.sql
-- Business questions answered directly in SQL. These are not part of the
-- model pipeline - they are the analysis that frames it.
-- ============================================================================

-- ---------------------------------------------------------------------------
-- Q1. How concentrated is revenue? (Is churn risk worth money, or spread thin?)
--     Decile 1 = highest-spending 10% of customers.
-- ---------------------------------------------------------------------------
WITH ranked AS (
    SELECT
        customer_id,
        monetary,
        NTILE(10) OVER (ORDER BY monetary DESC) AS spend_decile
    FROM customer_features
)
SELECT
    spend_decile,
    COUNT(*)                                                      AS customers,
    ROUND(SUM(monetary), 0)                                       AS revenue,
    ROUND(100.0 * SUM(monetary) / SUM(SUM(monetary)) OVER (), 1)  AS pct_of_revenue,
    ROUND(100.0 * SUM(SUM(monetary)) OVER (ORDER BY spend_decile)
          / SUM(SUM(monetary)) OVER (), 1)                        AS cumulative_pct
FROM ranked
GROUP BY spend_decile
ORDER BY spend_decile;


-- ---------------------------------------------------------------------------
-- Q2. Churn rate by RFM segment.
--     Scores are 1-5 within the cohort; recency is reversed so 5 is always
--     the better outcome. This is the segmentation half of the project.
-- ---------------------------------------------------------------------------
WITH scored AS (
    SELECT
        f.customer_id,
        f.monetary,
        l.churn_flag,
        6 - NTILE(5) OVER (ORDER BY f.recency_days)  AS r_score,  -- low recency = good
        NTILE(5) OVER (ORDER BY f.frequency)         AS f_score,
        NTILE(5) OVER (ORDER BY f.monetary)          AS m_score
    FROM customer_features f
    JOIN churn_labels l USING (customer_id)
),
segmented AS (
    SELECT
        *,
        CASE
            WHEN r_score >= 4 AND f_score >= 4 THEN 'Champions'
            WHEN r_score >= 3 AND f_score >= 3 THEN 'Loyal'
            WHEN r_score >= 4 AND f_score <= 2 THEN 'New / promising'
            WHEN r_score <= 2 AND f_score >= 4 THEN 'At risk - high value'
            WHEN r_score <= 2 AND f_score <= 2 THEN 'Hibernating'
            ELSE 'Needs attention'
        END AS segment
    FROM scored
)
SELECT
    segment,
    COUNT(*)                                   AS customers,
    ROUND(100.0 * AVG(churn_flag), 1)          AS churn_rate_pct,
    ROUND(AVG(monetary), 0)                    AS avg_lifetime_spend,
    ROUND(SUM(monetary) FILTER (WHERE churn_flag = 1), 0) AS spend_at_risk
FROM segmented
GROUP BY segment
ORDER BY spend_at_risk DESC;


-- ---------------------------------------------------------------------------
-- Q3. Does being "overdue" relative to a customer's own rhythm predict churn
--     better than raw recency? This is the hypothesis behind the
--     recency_vs_typical_gap feature - check it before trusting the model.
-- ---------------------------------------------------------------------------
WITH buckets AS (
    SELECT
        l.churn_flag,
        WIDTH_BUCKET(f.recency_vs_typical_gap, 0, 5, 5) AS overdue_bucket
    FROM customer_features f
    JOIN churn_labels l USING (customer_id)
)
SELECT
    CASE overdue_bucket
        WHEN 1 THEN '0-1x typical gap (on schedule)'
        WHEN 2 THEN '1-2x'
        WHEN 3 THEN '2-3x'
        WHEN 4 THEN '3-4x'
        WHEN 5 THEN '4-5x'
        ELSE '5x+ (long overdue)'
    END                                AS overdue_band,
    COUNT(*)                           AS customers,
    ROUND(100.0 * AVG(churn_flag), 1)  AS churn_rate_pct
FROM buckets
GROUP BY overdue_bucket
ORDER BY overdue_bucket;


-- ---------------------------------------------------------------------------
-- Q4. Monthly cohort retention triangle: of the customers acquired in month M,
--     what share ordered again N months later?
-- ---------------------------------------------------------------------------
WITH first_order AS (
    SELECT
        customer_id,
        DATE_TRUNC('month', MIN(invoice_date))::DATE AS cohort_month
    FROM sales_lines
    GROUP BY customer_id
),
activity AS (
    SELECT DISTINCT
        s.customer_id,
        f.cohort_month,
        (DATE_PART('year',  s.invoice_date) - DATE_PART('year',  f.cohort_month)) * 12
      + (DATE_PART('month', s.invoice_date) - DATE_PART('month', f.cohort_month)) AS months_since_first
    FROM sales_lines s
    JOIN first_order f USING (customer_id)
),
sizes AS (
    SELECT cohort_month, COUNT(*) AS cohort_size
    FROM first_order
    GROUP BY cohort_month
)
SELECT
    a.cohort_month,
    s.cohort_size,
    a.months_since_first::INT                                     AS month_offset,
    COUNT(DISTINCT a.customer_id)                                 AS active,
    ROUND(100.0 * COUNT(DISTINCT a.customer_id) / s.cohort_size, 1) AS retention_pct
FROM activity a
JOIN sizes s USING (cohort_month)
WHERE a.months_since_first <= 12
GROUP BY a.cohort_month, s.cohort_size, a.months_since_first
ORDER BY a.cohort_month, month_offset;


-- ---------------------------------------------------------------------------
-- Q5. Which products do customers who later churned buy, compared with
--     customers who stayed? A product skewing hard toward churners is worth
--     a merchandising conversation.
-- ---------------------------------------------------------------------------
WITH product_mix AS (
    SELECT
        s.stock_code,
        MIN(s.description)                                    AS description,
        COUNT(DISTINCT s.customer_id)                         AS buyers,
        COUNT(DISTINCT s.customer_id) FILTER (WHERE l.churn_flag = 1) AS churned_buyers
    FROM sales_lines s
    JOIN churn_labels l USING (customer_id)
    CROSS JOIN pipeline_params p
    WHERE s.invoice_date < p.snapshot_date
    GROUP BY s.stock_code
    HAVING COUNT(DISTINCT s.customer_id) >= 100
)
SELECT
    stock_code,
    description,
    buyers,
    ROUND(100.0 * churned_buyers / buyers, 1) AS pct_of_buyers_who_churned
FROM product_mix
ORDER BY pct_of_buyers_who_churned DESC
LIMIT 10;
