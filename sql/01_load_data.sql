-- ============================================================================
-- 01_load_data.sql
-- Load the raw Online Retail II extract into the landing table.
--
-- The source is distributed as a two-sheet .xlsx. Convert it once:
--     python scripts/prepare_raw_csv.py
-- which writes data/raw/online_retail_II.csv with the column names below.
-- ============================================================================

TRUNCATE raw_transactions;

-- Server-side copy: the file must be readable by the PostgreSQL server
-- process. Use an absolute path.
-- COPY raw_transactions (invoice, stock_code, description, quantity,
--                        invoice_date, price, customer_id, country)
-- FROM '/absolute/path/to/data/raw/online_retail_II.csv'
-- WITH (FORMAT csv, HEADER true);

-- Client-side copy: works without server filesystem access, and is the one
-- to use with a managed/cloud PostgreSQL instance. Run from psql with the
-- repository root as the working directory.
\copy raw_transactions (invoice, stock_code, description, quantity, invoice_date, price, customer_id, country) FROM 'data/raw/online_retail_II.csv' WITH (FORMAT csv, HEADER true)

-- Load check: expect 1,067,371 rows spanning 2009-12-01 to 2011-12-09.
SELECT
    COUNT(*)                AS rows_loaded,
    MIN(invoice_date)::DATE AS first_transaction,
    MAX(invoice_date)::DATE AS last_transaction,
    COUNT(DISTINCT customer_id) AS distinct_customers
FROM raw_transactions;
