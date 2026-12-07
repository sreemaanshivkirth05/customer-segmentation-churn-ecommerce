"""
Tests for the properties that actually matter in this project.

The headline test is `test_no_feature_reconstructs_the_label`: it is the
regression test for the bug that made the first version of this project
report a meaningless ROC-AUC of 0.975.

    pytest -q
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src import build_dataset, config, data_prep, features, labels


@pytest.fixture(scope="module")
def cleaned():
    if not config.RAW_FILE.exists():
        pytest.skip(f"raw data not present at {config.RAW_FILE}")
    return data_prep.build_clean_dataset()


@pytest.fixture(scope="module")
def dataset(cleaned):
    sales_lines, all_lines = cleaned
    feature_table = features.build_feature_table(
        sales_lines, all_lines, config.SNAPSHOT_DATE, config.COHORT_LOOKBACK_DAYS
    )
    label_table = labels.build_churn_labels(
        sales_lines,
        feature_table["customer_id"],
        config.SNAPSHOT_DATE,
        config.CHURN_HORIZON_DAYS,
    )
    return feature_table.merge(label_table, on="customer_id")


# ---------------------------------------------------------------------------
# Cleaning
# ---------------------------------------------------------------------------
def test_sales_lines_exclude_cancellations_and_bad_rows(cleaned):
    sales_lines, _ = cleaned
    assert not sales_lines["is_cancellation"].any()
    assert (sales_lines["quantity"] > 0).all()
    assert (sales_lines["price"] > 0).all()
    assert sales_lines["customer_id"].notna().all()


def test_all_lines_retains_returns_for_return_features(cleaned):
    _, all_lines = cleaned
    # If this is ever zero, return_rate silently becomes 0 for everyone.
    assert all_lines["is_cancellation"].sum() > 0


# ---------------------------------------------------------------------------
# Temporal separation - the core correctness property
# ---------------------------------------------------------------------------
def test_features_never_see_the_outcome_window(cleaned):
    sales_lines, all_lines = cleaned
    snapshot = config.SNAPSHOT_DATE

    full = features.build_feature_table(
        sales_lines, all_lines, snapshot, config.COHORT_LOOKBACK_DAYS
    )
    # Deleting every transaction from the outcome window must not change a
    # single feature value. If it does, something is reading the future.
    truncated_sales = sales_lines[sales_lines["invoice_date"] < snapshot]
    truncated_all = all_lines[all_lines["invoice_date"] < snapshot]
    truncated = features.build_feature_table(
        truncated_sales, truncated_all, snapshot, config.COHORT_LOOKBACK_DAYS
    )

    pd.testing.assert_frame_equal(
        full.sort_values("customer_id").reset_index(drop=True),
        truncated.sort_values("customer_id").reset_index(drop=True),
    )


def test_outcome_window_fits_inside_the_data(cleaned):
    sales_lines, _ = cleaned
    end = config.SNAPSHOT_DATE + pd.Timedelta(days=config.CHURN_HORIZON_DAYS)
    assert end <= sales_lines["invoice_date"].max(), (
        "Outcome window runs past the end of the data; customers would be "
        "labelled churned only because the dataset stops."
    )


def test_horizon_past_data_end_is_rejected(cleaned):
    sales_lines, _ = cleaned
    with pytest.raises(ValueError, match="Outcome window ends"):
        labels.build_churn_labels(
            sales_lines, [12345], config.SNAPSHOT_DATE, horizon_days=2000
        )


# ---------------------------------------------------------------------------
# Leakage regression test
# ---------------------------------------------------------------------------
def test_no_feature_reconstructs_the_label(dataset):
    """
    Regression test for the original bug.

    The old label was `recency >= 70th percentile of recency`, so `recency`
    correlated with the target at effectively 1.0 and the model was scoring
    its own input. With a forward-looking label no single feature should come
    anywhere near that.
    """
    numeric = dataset[config.FEATURE_COLUMNS].select_dtypes("number")
    correlations = numeric.corrwith(dataset[config.TARGET_COLUMN]).abs()
    worst = correlations.idxmax()
    assert correlations.max() < 0.80, (
        f"'{worst}' correlates {correlations.max():.3f} with the label - "
        "suspected leakage."
    )


def test_leaky_label_is_detectably_circular(dataset):
    """The demonstration label should trip the guard above - that is the point."""
    leaky = labels.leaky_label_for_comparison(dataset)
    assert abs(np.corrcoef(dataset["recency_days"], leaky)[0, 1]) > 0.80


# ---------------------------------------------------------------------------
# Dataset shape and feature sanity
# ---------------------------------------------------------------------------
def test_one_row_per_customer(dataset):
    assert dataset["customer_id"].is_unique


def test_label_is_binary_and_not_degenerate(dataset):
    assert set(dataset[config.TARGET_COLUMN].unique()) == {0, 1}
    assert 0.1 < dataset[config.TARGET_COLUMN].mean() < 0.9


def test_all_declared_features_exist_and_are_finite(dataset):
    missing = set(config.FEATURE_COLUMNS) - set(dataset.columns)
    assert not missing, f"missing features: {missing}"
    block = dataset[config.FEATURE_COLUMNS].select_dtypes("number")
    assert np.isfinite(block.to_numpy(dtype=float)).all()


def test_feature_ranges_are_plausible(dataset):
    assert (dataset["recency_days"] >= 0).all()
    assert (dataset["tenure_days"] >= dataset["recency_days"]).all()
    assert (dataset["frequency"] >= 1).all()
    assert (dataset["monetary"] > 0).all()
    assert dataset["return_rate"].between(0, 1).all()


def test_gaps_are_measured_between_order_dates_not_lines(dataset):
    """
    The original SQL computed gaps between transaction LINES, so a multi-line
    invoice produced gaps of zero and most customers showed a near-zero
    average gap. A median near zero is the signature of that bug.
    """
    assert dataset["avg_days_between_purchases"].median() > 1.0


# ---------------------------------------------------------------------------
# Parity with the SQL implementation
# ---------------------------------------------------------------------------
def test_matches_sql_output_if_present(dataset):
    """
    The SQL and Python feature pipelines are written independently. When the
    SQL export exists, the two must agree - otherwise one of them is wrong.
    """
    sql_path = config.DATA_PROCESSED / "modeling_dataset_sql.csv"
    if not sql_path.exists():
        pytest.skip("run sql/06_modeling_dataset.sql to generate the SQL export")

    sql = pd.read_csv(sql_path).set_index("customer_id").sort_index()
    py = dataset.set_index("customer_id").sort_index()
    assert sql.index.equals(py.index)

    shared = [
        c for c in config.FEATURE_COLUMNS + [config.TARGET_COLUMN]
        if c in sql.columns and pd.api.types.is_numeric_dtype(py[c])
    ]
    for column in shared:
        delta = (sql[column].astype(float) - py[column].astype(float)).abs().max()
        assert delta <= 0.011, f"{column} differs between SQL and Python by {delta}"


# ---------------------------------------------------------------------------
# Reproducibility
# ---------------------------------------------------------------------------
def test_build_is_deterministic():
    if not config.RAW_FILE.exists():
        pytest.skip("raw data not present")
    first = build_dataset.build(
        config.SNAPSHOT_DATE, config.CHURN_HORIZON_DAYS, config.COHORT_LOOKBACK_DAYS
    )
    second = build_dataset.build(
        config.SNAPSHOT_DATE, config.CHURN_HORIZON_DAYS, config.COHORT_LOOKBACK_DAYS
    )
    pd.testing.assert_frame_equal(first, second)
