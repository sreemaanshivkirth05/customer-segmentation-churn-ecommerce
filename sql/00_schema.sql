-- ============================================================================
-- 00_schema.sql
-- Raw landing table + the single source of truth for the project's dates.
--
-- Run order: 00 -> 01 -> 02 -> 03 -> 04 -> 05 -> 06  (07 is ad-hoc analysis)
-- Tested on PostgreSQL 16.
-- ============================================================================

DROP TABLE IF EXISTS raw_transactions CASCADE;

CREATE TABLE raw_transactions (
    invoice       VARCHAR(20),
    stock_code    VARCHAR(50),
    description   TEXT,
    quantity      INTEGER,
    invoice_date  TIMESTAMP,
    price         NUMERIC(12, 4),
    customer_id   NUMERIC,
    country       VARCHAR(100)
);

-- ----------------------------------------------------------------------------
-- Every date-dependent decision in the pipeline reads from this one table.
-- Changing the snapshot here re-runs the whole project at a different point in
-- time without editing a literal in seven places.
--
--   snapshot_date         features may only use transactions BEFORE this
--   churn_horizon_days    how long after the snapshot we wait before calling
--                         a customer churned
--   cohort_lookback_days  a customer must have bought within this many days
--                         before the snapshot to enter the cohort
--
-- Why 2011-06-09 + 182 days: the data ends 2011-12-09, so this is the longest
-- outcome window that does not run off the end of the dataset. A longer
-- horizon would label customers as churned simply because the data stops.
-- ----------------------------------------------------------------------------
DROP TABLE IF EXISTS pipeline_params CASCADE;

CREATE TABLE pipeline_params (
    snapshot_date        DATE    NOT NULL,
    churn_horizon_days   INTEGER NOT NULL,
    cohort_lookback_days INTEGER NOT NULL
);

INSERT INTO pipeline_params VALUES (DATE '2011-06-09', 182, 365);
