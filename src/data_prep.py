"""
Load and clean the raw Online Retail II transaction file.

Two cleaned views are produced, because they answer different questions:

  sales_lines   - completed purchases only. Used for every spend/frequency
                  feature. Cancellations and returns are removed so that a
                  refunded order does not count as revenue.

  all_lines     - purchases AND cancellations/returns, with a customer id.
                  Used only for the return-behaviour features, which would
                  be impossible to compute from the purchases-only view.

Dropping the return rows before computing "return rate" was a bug in the
first version of this project: the numerator was being filtered out.
"""

from __future__ import annotations

import pandas as pd

from . import config

RAW_COLUMN_MAP = {
    "Invoice": "invoice",
    "StockCode": "stock_code",
    "Description": "description",
    "Quantity": "quantity",
    "InvoiceDate": "invoice_date",
    "Price": "price",
    "Customer ID": "customer_id",
    "CustomerID": "customer_id",
    "Country": "country",
}


def load_raw(path=None) -> pd.DataFrame:
    """Read the raw transaction file and normalise column names/types."""
    path = path or config.RAW_FILE
    path = str(path)

    if path.endswith((".xlsx", ".xls")):
        # The UCI distribution ships two worksheets, one per year.
        sheets = pd.read_excel(path, sheet_name=None)
        df = pd.concat(sheets.values(), ignore_index=True)
    else:
        df = pd.read_csv(path)

    df = df.rename(columns=RAW_COLUMN_MAP)

    df["invoice"] = df["invoice"].astype(str).str.strip()
    df["stock_code"] = df["stock_code"].astype(str).str.strip()
    df["invoice_date"] = pd.to_datetime(df["invoice_date"])
    df["quantity"] = pd.to_numeric(df["quantity"], errors="coerce")
    df["price"] = pd.to_numeric(df["price"], errors="coerce")
    df["customer_id"] = pd.to_numeric(df["customer_id"], errors="coerce")
    df["country"] = df["country"].astype(str).str.strip()

    return df


def data_quality_report(df: pd.DataFrame) -> pd.DataFrame:
    """Row counts for each data-quality issue, as a tidy table."""
    invoice = df["invoice"].astype(str)
    checks = {
        "total_rows": len(df),
        "missing_customer_id": int(df["customer_id"].isna().sum()),
        "cancellation_rows": int(invoice.str.startswith("C").sum()),
        "non_positive_quantity": int((df["quantity"] <= 0).sum()),
        "non_positive_price": int((df["price"] <= 0).sum()),
        "duplicate_rows": int(df.duplicated().sum()),
        "distinct_customers": int(df["customer_id"].nunique()),
        "distinct_invoices": int(invoice.nunique()),
    }
    out = pd.DataFrame(
        {"check": list(checks), "value": list(checks.values())}
    )
    out["pct_of_rows"] = (out["value"] / len(df) * 100).round(2)
    # A share-of-rows figure is meaningless for distinct-entity counts.
    out.loc[out["check"].str.startswith("distinct_"), "pct_of_rows"] = None
    return out


def clean(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Return (sales_lines, all_lines).

    A row is kept at all only if it has a customer id - anonymous guest
    checkouts cannot be tracked over time, so they cannot be churn-labelled.
    """
    df = df.drop_duplicates()
    identified = df[df["customer_id"].notna()].copy()
    identified["customer_id"] = identified["customer_id"].astype(int)
    identified["is_cancellation"] = (
        identified["invoice"].str.upper().str.startswith("C")
    )
    identified["line_revenue"] = identified["quantity"] * identified["price"]

    sales_lines = identified[
        (~identified["is_cancellation"])
        & (identified["quantity"] > 0)
        & (identified["price"] > 0)
    ].copy()

    return sales_lines, identified


def build_clean_dataset(path=None):
    """Convenience wrapper: load -> clean."""
    raw = load_raw(path)
    return clean(raw)
