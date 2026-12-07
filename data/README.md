# Data

The dataset is **not committed to this repository** — the source workbook is ~45 MB and the derived CSV ~97 MB. Both are reproducible in one command.

## Getting the data

1. Download **Online Retail II** from the UCI Machine Learning Repository:
   https://archive.ics.uci.edu/dataset/502/online+retail+ii

2. Place `online_retail_II.xlsx` in `data/raw/`.

3. Convert it:

   ```bash
   python scripts/prepare_raw_csv.py
   ```

   This concatenates both worksheets (2009–2010 and 2010–2011), normalises the
   column names and writes `data/raw/online_retail_II.csv`.

### Expected after conversion

```
rows            : 1,067,371
date range      : 2009-12-01 07:45:00 .. 2011-12-09 12:50:00
customers       : 5,942
```

If these do not match, only one worksheet was read. The earlier version of this
project used the 2009–2010 sheet alone (525,461 rows) while the README described
a 2010–2011 timeframe — a mismatch worth checking for before anything else.

## Layout

| Path | Contents | Produced by |
|---|---|---|
| `raw/online_retail_II.xlsx` | source workbook | downloaded manually |
| `raw/online_retail_II.csv` | both sheets, normalised columns | `scripts/prepare_raw_csv.py` |
| `processed/modeling_dataset_<snapshot>.csv` | one row per customer: features + label | `python -m src.run_pipeline` |
| `processed/modeling_dataset_sql.csv` | the same table built in SQL | `sql/06_modeling_dataset.sql` |
| `processed/churn_scored_customers.csv` | risk probability, decile and band per customer | `python -m src.run_pipeline` |

The two `modeling_dataset` files are built by independent implementations and
must agree; `tests/test_pipeline.py::test_matches_sql_output_if_present`
asserts it.

## Schema (raw)

| Column | Type | Notes |
|---|---|---|
| `invoice` | text | A leading `C` marks a cancellation |
| `stock_code` | text | Usually 5 digits; `POST`, `M`, `ADJUST` etc. are not products |
| `description` | text | Nullable |
| `quantity` | integer | Negative on returns |
| `invoice_date` | timestamp | |
| `price` | numeric | Unit price in GBP; non-positive on adjustments |
| `customer_id` | integer | **Null for 22.8% of rows** (guest checkouts) |
| `country` | text | |

## Licence

Online Retail II, UCI Machine Learning Repository (Chen, D., 2019),
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/legalcode).
https://doi.org/10.24432/C5CG6D
