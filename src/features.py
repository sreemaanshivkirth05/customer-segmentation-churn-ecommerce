"""
Customer-level feature engineering.

Hard rule enforced here: every feature is computed from transactions
strictly BEFORE the snapshot date. Nothing in this module may read a
transaction dated on or after the snapshot. The assertion in
`build_feature_table` is there to make a future mistake fail loudly.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def _window(df: pd.DataFrame, snapshot: pd.Timestamp) -> pd.DataFrame:
    return df[df["invoice_date"] < snapshot]


def select_cohort(
    sales_lines: pd.DataFrame,
    snapshot: pd.Timestamp,
    lookback_days: int,
) -> np.ndarray:
    """
    Customers who bought at least once in the `lookback_days` before the
    snapshot. These are the customers a retention team could plausibly act on.
    """
    obs = _window(sales_lines, snapshot)
    recent = obs[obs["invoice_date"] >= snapshot - pd.Timedelta(days=lookback_days)]
    return np.sort(recent["customer_id"].unique())


def _rfm(obs: pd.DataFrame, snapshot: pd.Timestamp) -> pd.DataFrame:
    g = obs.groupby("customer_id")
    out = pd.DataFrame(
        {
            "first_purchase": g["invoice_date"].min(),
            "last_purchase": g["invoice_date"].max(),
            "frequency": g["invoice"].nunique(),
            "monetary": g["line_revenue"].sum(),
            "product_diversity": g["stock_code"].nunique(),
            "total_items": g["quantity"].sum(),
        }
    )
    # Whole calendar days, matching the SQL implementation
    # (snapshot_date - invoice_date::DATE). Subtracting raw timestamps would
    # floor a purchase made at 14:30 the previous day to 0 days of recency.
    out["recency_days"] = (
        snapshot.normalize() - out["last_purchase"].dt.normalize()
    ).dt.days
    out["tenure_days"] = (
        snapshot.normalize() - out["first_purchase"].dt.normalize()
    ).dt.days
    out["avg_order_value"] = out["monetary"] / out["frequency"]
    out["avg_basket_size"] = out["total_items"] / out["frequency"]
    out["active_months"] = (
        obs.assign(ym=obs["invoice_date"].dt.to_period("M"))
        .groupby("customer_id")["ym"]
        .nunique()
    )
    return out.drop(columns=["total_items"])


def _purchase_rhythm(obs: pd.DataFrame) -> pd.DataFrame:
    """
    Mean and standard deviation of the gap between consecutive orders.

    Gaps are computed between distinct ORDER DATES, not between transaction
    lines. The original SQL used lines, so a 40-line invoice contributed 39
    gaps of zero days and dragged every customer's average gap toward 0.
    """
    order_days = (
        obs.assign(order_date=obs["invoice_date"].dt.normalize())
        .loc[:, ["customer_id", "order_date"]]
        .drop_duplicates()
        .sort_values(["customer_id", "order_date"])
    )
    order_days["gap"] = (
        order_days.groupby("customer_id")["order_date"].diff().dt.days
    )
    g = order_days.dropna(subset=["gap"]).groupby("customer_id")["gap"]
    return pd.DataFrame(
        {
            "avg_days_between_purchases": g.mean(),
            "std_days_between_purchases": g.std(),
        }
    )


def _momentum(obs: pd.DataFrame, snapshot: pd.Timestamp) -> pd.DataFrame:
    """
    Short-term trend: activity in the 90 days before the snapshot versus the
    90 days before that. A customer whose ordering has just stopped looks
    very different from one who has always ordered rarely, even though both
    can show the same lifetime frequency.
    """
    last_start = snapshot - pd.Timedelta(days=90)
    prev_start = snapshot - pd.Timedelta(days=180)

    last = obs[obs["invoice_date"] >= last_start]
    prev = obs[
        (obs["invoice_date"] >= prev_start) & (obs["invoice_date"] < last_start)
    ]

    out = pd.DataFrame(index=obs["customer_id"].unique())
    out.index.name = "customer_id"
    out["orders_last_90d"] = last.groupby("customer_id")["invoice"].nunique()
    out["orders_prev_90d"] = prev.groupby("customer_id")["invoice"].nunique()
    out["spend_last_90d"] = last.groupby("customer_id")["line_revenue"].sum()
    out = out.fillna(0.0)
    out["order_trend_90d"] = out["orders_last_90d"] - out["orders_prev_90d"]
    return out


def _returns(all_lines: pd.DataFrame, snapshot: pd.Timestamp) -> pd.DataFrame:
    """
    Return behaviour, measured at invoice level over purchases + cancellations.
    """
    obs = _window(all_lines, snapshot)
    is_return = obs["is_cancellation"] | (obs["quantity"] <= 0)
    obs = obs.assign(is_return=is_return)

    invoices = (
        obs.groupby(["customer_id", "invoice"])["is_return"].max().reset_index()
    )
    g = invoices.groupby("customer_id")["is_return"]
    out = pd.DataFrame({"return_count": g.sum(), "total_invoices": g.count()})
    out["return_rate"] = out["return_count"] / out["total_invoices"]
    out["has_returned"] = (out["return_count"] > 0).astype(int)
    return out.drop(columns=["total_invoices"])


def _geography(obs: pd.DataFrame) -> pd.DataFrame:
    primary = (
        obs.sort_values("invoice_date")
        .groupby("customer_id")["country"]
        .last()
        .rename("country")
    )
    out = primary.to_frame()
    out["is_uk"] = (out["country"] == "United Kingdom").astype(int)
    return out


def build_feature_table(
    sales_lines: pd.DataFrame,
    all_lines: pd.DataFrame,
    snapshot: pd.Timestamp,
    lookback_days: int,
) -> pd.DataFrame:
    """
    One row per cohort customer, features only from before `snapshot`.
    """
    cohort = select_cohort(sales_lines, snapshot, lookback_days)
    obs = _window(sales_lines, snapshot)
    obs = obs[obs["customer_id"].isin(cohort)]

    # Fail loudly if anything from the outcome window ever leaks in here.
    assert obs["invoice_date"].max() < snapshot, "feature window crossed the snapshot"

    table = (
        _rfm(obs, snapshot)
        .join(_purchase_rhythm(obs))
        .join(_momentum(obs, snapshot))
        .join(_returns(all_lines[all_lines["customer_id"].isin(cohort)], snapshot))
        .join(_geography(obs))
    )

    # A single-order customer has no observable gap between orders. Rather
    # than impute a median (which invents a rhythm they never had), fall
    # back to their tenure: the time they have been a customer without
    # placing a second order.
    table["avg_days_between_purchases"] = table[
        "avg_days_between_purchases"
    ].fillna(table["tenure_days"])
    table["std_days_between_purchases"] = table[
        "std_days_between_purchases"
    ].fillna(0.0)

    # "How overdue is this customer, relative to their own normal rhythm?"
    # A 60-day silence means nothing for a once-a-year buyer and is alarming
    # for a weekly one. This ratio is the single strongest feature in the
    # final model.
    table["recency_vs_typical_gap"] = table["recency_days"] / table[
        "avg_days_between_purchases"
    ].clip(lower=1)

    table["spend_share_last_90d"] = table["spend_last_90d"] / table[
        "monetary"
    ].clip(lower=0.01)

    # Value proxy for the campaign ROI calculation, NOT a model feature.
    # Expected revenue over the next 182 days if the customer keeps buying at
    # their historical rate. Recent spend is unusable as a value proxy here:
    # a customer about to churn has near-zero recent spend by definition, so
    # it would price every at-risk customer at nothing.
    daily_rate = table["monetary"] / table["tenure_days"].clip(lower=30)
    table["expected_6m_revenue"] = (daily_rate * 182).clip(upper=table["monetary"])

    table[["return_count", "return_rate", "has_returned"]] = table[
        ["return_count", "return_rate", "has_returned"]
    ].fillna(0)

    table = table.replace([np.inf, -np.inf], np.nan)
    return table.reset_index()
