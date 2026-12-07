"""
Churn label construction.

The label answers a question about the FUTURE relative to the snapshot:

    "Did this customer place any order in the `horizon_days` after the
     snapshot date?"

  churn_flag = 1  -> no order in the outcome window
  churn_flag = 0  -> at least one order in the outcome window

Why this matters
----------------
The first version of this project labelled churn as
`recency >= 70th percentile of recency`, computed over the same table that
fed the model. That makes the target a deterministic function of an input
feature, so the models were not predicting churn at all - they were
re-deriving a threshold on `recency` from columns correlated with it
(`tenure_days` was arithmetically tied to `recency` because both were
measured from one fixed date). That is why the reported ROC-AUC was 0.975
and why `tenure_days` ranked as the top "churn driver".

A forward-looking label cannot leak, because the transactions that create
it are never visible to the feature builder.
"""

from __future__ import annotations

import pandas as pd


def build_churn_labels(
    sales_lines: pd.DataFrame,
    cohort,
    snapshot: pd.Timestamp,
    horizon_days: int,
) -> pd.DataFrame:
    """Return a customer_id / churn_flag frame for the given cohort."""
    window_end = snapshot + pd.Timedelta(days=horizon_days)

    data_end = sales_lines["invoice_date"].max()
    if window_end > data_end:
        raise ValueError(
            f"Outcome window ends {window_end.date()} but the data ends "
            f"{data_end.date()}. Customers would be labelled churned purely "
            "because the dataset stops. Shorten horizon_days or move the "
            "snapshot earlier."
        )

    future = sales_lines[
        (sales_lines["invoice_date"] >= snapshot)
        & (sales_lines["invoice_date"] < window_end)
    ]
    retained = set(future["customer_id"].unique())

    labels = pd.DataFrame({"customer_id": list(cohort)})
    labels["churn_flag"] = (
        ~labels["customer_id"].isin(retained)
    ).astype(int)
    return labels


def leaky_label_for_comparison(
    feature_table: pd.DataFrame, percentile: float = 0.70
) -> pd.Series:
    """
    Reproduce the original circular label, purely so the notebook can
    demonstrate side by side what it does to the reported metrics.
    Never used to train the delivered model.
    """
    cutoff = feature_table["recency_days"].quantile(percentile)
    return (feature_table["recency_days"] >= cutoff).astype(int)
