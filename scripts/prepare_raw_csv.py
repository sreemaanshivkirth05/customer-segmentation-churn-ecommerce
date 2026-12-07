"""
Convert the Online Retail II workbook into the single CSV the SQL loader and
the Python pipeline both read.

    python scripts/prepare_raw_csv.py

Reads  : data/raw/online_retail_II.xlsx   (both worksheets, concatenated)
Writes : data/raw/online_retail_II.csv

Download the workbook first - see data/README.md.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "data" / "raw" / "online_retail_II.xlsx"
TARGET = ROOT / "data" / "raw" / "online_retail_II.csv"

COLUMNS = [
    "invoice",
    "stock_code",
    "description",
    "quantity",
    "invoice_date",
    "price",
    "customer_id",
    "country",
]


def main() -> int:
    if not SOURCE.exists():
        print(f"Source workbook not found: {SOURCE}\nSee data/README.md.", file=sys.stderr)
        return 1

    sheets = pd.read_excel(SOURCE, sheet_name=None)
    df = pd.concat(sheets.values(), ignore_index=True)
    df.columns = COLUMNS

    df["invoice"] = df["invoice"].astype(str).str.strip()
    df["stock_code"] = df["stock_code"].astype(str).str.strip()
    df["invoice_date"] = pd.to_datetime(df["invoice_date"])
    # Written as integers so the PostgreSQL INTEGER column accepts them.
    df["quantity"] = pd.to_numeric(df["quantity"], errors="coerce").astype("Int64")
    df["price"] = pd.to_numeric(df["price"], errors="coerce")
    df["customer_id"] = pd.to_numeric(df["customer_id"], errors="coerce").astype("Int64")
    df["country"] = df["country"].astype(str).str.strip()

    TARGET.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(TARGET, index=False, date_format="%Y-%m-%d %H:%M:%S")

    print(f"rows            : {len(df):,}")
    print(f"date range      : {df['invoice_date'].min()} .. {df['invoice_date'].max()}")
    print(f"customers       : {df['customer_id'].nunique():,}")
    print(f"written to      : {TARGET}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
