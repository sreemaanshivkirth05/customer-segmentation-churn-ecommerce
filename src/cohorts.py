"""
Monthly acquisition-cohort retention.

Customers are grouped by the month of their first-ever purchase, then tracked
forward: of the customers acquired in month M, what share bought again N
months later?

This is the view that shows whether the business has a retention problem or an
acquisition problem - a question the churn model cannot answer, because the
model only ever sees one snapshot.
"""

from __future__ import annotations

import pandas as pd


def cohort_table(sales_lines: pd.DataFrame, max_offset: int = 12) -> pd.DataFrame:
    """
    Retention triangle: rows are acquisition months, columns are months since
    acquisition, values are the percentage of the cohort active that month.

    Month 0 is 100% by construction (a customer is acquired by purchasing),
    so it is kept as a reference row but is not a retention figure.
    """
    first_purchase = (
        sales_lines.groupby("customer_id")["invoice_date"].min().dt.to_period("M")
    )
    frame = sales_lines[["customer_id", "invoice_date"]].copy()
    frame["cohort"] = frame["customer_id"].map(first_purchase)
    frame["period"] = frame["invoice_date"].dt.to_period("M")
    frame["offset"] = (frame["period"] - frame["cohort"]).apply(lambda x: x.n)

    sizes = first_purchase.value_counts().sort_index()
    active = (
        frame[frame["offset"].between(0, max_offset)]
        .groupby(["cohort", "offset"])["customer_id"]
        .nunique()
        .unstack(fill_value=0)
    )
    retention = active.div(sizes, axis=0) * 100

    # Mask cells the data cannot speak to. The November 2011 cohort has no
    # observable month 3, because the dataset ends in December 2011 - leaving
    # those cells at 0% would report "nobody came back" where the truth is
    # "nobody has been given the chance to". Every unobservable cell becomes
    # NaN so it is blank on the heatmap and excluded from every average.
    last_period = frame["period"].max()
    for cohort in retention.index:
        for offset in retention.columns:
            if cohort + offset > last_period:
                retention.loc[cohort, offset] = pd.NA

    retention = retention.astype(float)
    retention.index = retention.index.astype(str)
    return retention


def cohort_sizes(sales_lines: pd.DataFrame) -> pd.Series:
    first_purchase = (
        sales_lines.groupby("customer_id")["invoice_date"].min().dt.to_period("M")
    )
    sizes = first_purchase.value_counts().sort_index()
    sizes.index = sizes.index.astype(str)
    return sizes


def retention_summary(retention: pd.DataFrame) -> pd.DataFrame:
    """
    Average retention at the offsets a business actually reports on.

    Later cohorts have fewer observed months, so each offset is averaged only
    over the cohorts old enough to have reached it. Averaging across all
    cohorts regardless would understate recent months.
    """
    rows = []
    for offset in [1, 3, 6, 12]:
        if offset not in retention.columns:
            continue
        observed = retention[offset].dropna()
        rows.append(
            {
                "months_after_first_purchase": offset,
                "cohorts_observed": len(observed),
                "avg_retention_pct": round(float(observed.mean()), 1),
                "best_cohort": str(observed.idxmax()),
                "best_cohort_pct": round(float(observed.max()), 1),
            }
        )
    return pd.DataFrame(rows)
