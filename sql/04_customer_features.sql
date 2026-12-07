-- ============================================================================
-- 04_customer_features.sql
-- One row per customer, built ONLY from transactions before the snapshot.
--
-- Nothing in this file may read a transaction dated on or after
-- pipeline_params.snapshot_date. 06_modeling_dataset.sql asserts that.
-- ============================================================================

DROP TABLE IF EXISTS customer_features CASCADE;

CREATE TABLE customer_features AS
WITH params AS (
    SELECT snapshot_date, cohort_lookback_days FROM pipeline_params
),

-- Everything the model is allowed to see.
observed AS (
    SELECT s.*
    FROM sales_lines s
    CROSS JOIN params p
    WHERE s.invoice_date < p.snapshot_date
),

-- The cohort: customers active in the year before the snapshot. Scoring
-- customers who already went silent long ago is trivially easy and is not
-- a decision a retention team can act on.
cohort AS (
    SELECT DISTINCT o.customer_id
    FROM observed o
    CROSS JOIN params p
    WHERE o.invoice_date >= p.snapshot_date - p.cohort_lookback_days
),

-- --------------------------------------------------------------------------
-- Classic RFM plus basic shape of the relationship.
-- --------------------------------------------------------------------------
rfm AS (
    SELECT
        o.customer_id,
        MIN(o.invoice_date)                                  AS first_purchase,
        MAX(o.invoice_date)                                  AS last_purchase,
        COUNT(DISTINCT o.invoice)                            AS frequency,
        SUM(o.line_revenue)                                  AS monetary,
        COUNT(DISTINCT o.stock_code)                         AS product_diversity,
        SUM(o.quantity)                                      AS total_items,
        COUNT(DISTINCT DATE_TRUNC('month', o.invoice_date))  AS active_months
    FROM observed o
    JOIN cohort c USING (customer_id)
    GROUP BY o.customer_id
),

-- --------------------------------------------------------------------------
-- Purchase rhythm: the gap between consecutive ORDER DATES.
--
-- The gap is taken between distinct dates, not between transaction lines.
-- A 40-line invoice would otherwise contribute 39 gaps of zero days and drag
-- every customer's average gap toward zero - which is exactly what the first
-- version of this query did.
-- --------------------------------------------------------------------------
order_days AS (
    SELECT DISTINCT
        o.customer_id,
        o.invoice_date::DATE AS order_date
    FROM observed o
    JOIN cohort c USING (customer_id)
),
gaps AS (
    SELECT
        customer_id,
        order_date - LAG(order_date) OVER (
            PARTITION BY customer_id ORDER BY order_date
        ) AS gap_days
    FROM order_days
),
rhythm AS (
    SELECT
        customer_id,
        AVG(gap_days)        AS avg_days_between_purchases,
        STDDEV_SAMP(gap_days) AS std_days_between_purchases
    FROM gaps
    WHERE gap_days IS NOT NULL
    GROUP BY customer_id
),

-- --------------------------------------------------------------------------
-- Short-term momentum: the 90 days before the snapshot against the 90 before
-- that. A customer who has just stopped ordering looks very different from
-- one who has always ordered rarely, even at identical lifetime frequency.
-- --------------------------------------------------------------------------
momentum AS (
    SELECT
        c.customer_id,
        COUNT(DISTINCT o.invoice) FILTER (
            WHERE o.invoice_date >= p.snapshot_date - 90
        ) AS orders_last_90d,
        COUNT(DISTINCT o.invoice) FILTER (
            WHERE o.invoice_date >= p.snapshot_date - 180
              AND o.invoice_date <  p.snapshot_date - 90
        ) AS orders_prev_90d,
        COALESCE(SUM(o.line_revenue) FILTER (
            WHERE o.invoice_date >= p.snapshot_date - 90
        ), 0) AS spend_last_90d
    FROM cohort c
    CROSS JOIN params p
    LEFT JOIN observed o USING (customer_id)
    GROUP BY c.customer_id
),

-- --------------------------------------------------------------------------
-- Return behaviour, measured at invoice level over purchases AND
-- cancellations. An invoice counts as a return if any of its lines is a
-- cancellation or has non-positive quantity.
-- --------------------------------------------------------------------------
return_invoices AS (
    SELECT
        a.customer_id,
        a.invoice,
        MAX(CASE WHEN a.is_cancellation OR a.quantity <= 0 THEN 1 ELSE 0 END) AS is_return
    FROM all_lines a
    CROSS JOIN params p
    JOIN cohort c ON c.customer_id = a.customer_id
    WHERE a.invoice_date < p.snapshot_date
    GROUP BY a.customer_id, a.invoice
),
returns AS (
    SELECT
        customer_id,
        SUM(is_return)                                   AS return_count,
        COUNT(*)                                         AS total_invoices,
        SUM(is_return)::NUMERIC / NULLIF(COUNT(*), 0)    AS return_rate,
        CASE WHEN SUM(is_return) > 0 THEN 1 ELSE 0 END   AS has_returned
    FROM return_invoices
    GROUP BY customer_id
),

-- Most recent country on file.
geography AS (
    SELECT DISTINCT ON (o.customer_id)
        o.customer_id,
        o.country
    FROM observed o
    JOIN cohort c USING (customer_id)
    ORDER BY o.customer_id, o.invoice_date DESC
)

SELECT
    r.customer_id,

    -- ----- recency / frequency / monetary -----------------------------------
    (p.snapshot_date - r.last_purchase::DATE)          AS recency_days,
    r.frequency,
    ROUND(r.monetary::NUMERIC, 2)                      AS monetary,
    (p.snapshot_date - r.first_purchase::DATE)         AS tenure_days,
    ROUND((r.monetary / NULLIF(r.frequency, 0))::NUMERIC, 2) AS avg_order_value,
    r.product_diversity,
    ROUND((r.total_items::NUMERIC / NULLIF(r.frequency, 0)), 2) AS avg_basket_size,
    r.active_months,

    -- ----- purchase rhythm --------------------------------------------------
    -- A customer with a single order has no observable gap. Rather than
    -- impute a median (which invents a rhythm they never had), fall back to
    -- their tenure: how long they have been a customer without ordering again.
    ROUND(COALESCE(
        rh.avg_days_between_purchases,
        (p.snapshot_date - r.first_purchase::DATE)
    )::NUMERIC, 2)                                     AS avg_days_between_purchases,
    ROUND(COALESCE(rh.std_days_between_purchases, 0)::NUMERIC, 2)
                                                       AS std_days_between_purchases,

    -- "How overdue is this customer against their own normal rhythm?"
    -- 60 days of silence means nothing for an annual buyer and is alarming
    -- for a weekly one. Normalising recency by the customer's own cadence is
    -- what makes it comparable across very different customers.
    ROUND((
        (p.snapshot_date - r.last_purchase::DATE)::NUMERIC
        / GREATEST(COALESCE(
            rh.avg_days_between_purchases,
            (p.snapshot_date - r.first_purchase::DATE)
          ), 1)
    )::NUMERIC, 4)                                     AS recency_vs_typical_gap,

    -- ----- momentum ---------------------------------------------------------
    m.orders_last_90d,
    m.orders_prev_90d,
    (m.orders_last_90d - m.orders_prev_90d)            AS order_trend_90d,
    ROUND(m.spend_last_90d::NUMERIC, 2)                AS spend_last_90d,
    ROUND((m.spend_last_90d / GREATEST(r.monetary, 0.01))::NUMERIC, 4)
                                                       AS spend_share_last_90d,

    -- ----- returns ----------------------------------------------------------
    COALESCE(ret.return_count, 0)                      AS return_count,
    ROUND(COALESCE(ret.return_rate, 0), 4)             AS return_rate,
    COALESCE(ret.has_returned, 0)                      AS has_returned,

    -- ----- geography --------------------------------------------------------
    g.country,
    CASE WHEN g.country = 'United Kingdom' THEN 1 ELSE 0 END AS is_uk,

    -- ----- value proxy (for campaign ROI, NOT a model feature) --------------
    -- Expected revenue over the next 182 days if the customer keeps buying at
    -- their historical rate. Recent spend cannot be used as a value proxy:
    -- a customer about to churn has near-zero recent spend by definition,
    -- which would price every at-risk customer at nothing.
    ROUND(LEAST(
        r.monetary / GREATEST((p.snapshot_date - r.first_purchase::DATE), 30) * 182,
        r.monetary
    )::NUMERIC, 2)                                     AS expected_6m_revenue

FROM rfm r
CROSS JOIN params p
LEFT JOIN rhythm    rh  USING (customer_id)
LEFT JOIN momentum  m   USING (customer_id)
LEFT JOIN returns   ret USING (customer_id)
LEFT JOIN geography g   USING (customer_id);

CREATE INDEX idx_customer_features ON customer_features (customer_id);

SELECT COUNT(*) AS cohort_customers FROM customer_features;
