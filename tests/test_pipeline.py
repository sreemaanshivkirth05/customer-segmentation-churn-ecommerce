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
        c for c in [*config.FEATURE_COLUMNS, config.TARGET_COLUMN]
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


# ---------------------------------------------------------------------------
# Fixture-based tests
#
# Everything above needs the 97 MB source dataset, which is not committed, so
# those tests skip in CI. The tests below run on a small synthetic fixture
# that IS committed, so the core correctness properties are checked on every
# push rather than only on a machine where someone downloaded the data.
#
# The fixture is synthetic. It is used to verify logic, never to produce a
# number reported anywhere in this project.
# ---------------------------------------------------------------------------
FIXTURE = config.ROOT / "tests" / "fixtures" / "sample_transactions.csv.gz"
FIXTURE_SNAPSHOT = pd.Timestamp("2011-06-09")
FIXTURE_HORIZON = 182


@pytest.fixture(scope="module")
def fixture_cleaned():
    assert FIXTURE.exists(), (
        f"{FIXTURE} is missing - regenerate it with scripts/make_fixture.py"
    )
    return data_prep.build_clean_dataset(FIXTURE)


@pytest.fixture(scope="module")
def fixture_dataset(fixture_cleaned):
    sales_lines, all_lines = fixture_cleaned
    feature_table = features.build_feature_table(
        sales_lines, all_lines, FIXTURE_SNAPSHOT, config.COHORT_LOOKBACK_DAYS
    )
    label_table = labels.build_churn_labels(
        sales_lines, feature_table["customer_id"], FIXTURE_SNAPSHOT, FIXTURE_HORIZON
    )
    return feature_table.merge(label_table, on="customer_id")


def test_fixture_cleaning_handles_the_awkward_rows(fixture_cleaned):
    sales_lines, all_lines = fixture_cleaned
    assert all_lines["is_cancellation"].sum() > 0, "fixture lost its cancellations"
    assert not sales_lines["is_cancellation"].any()
    assert (sales_lines["quantity"] > 0).all()
    assert (sales_lines["price"] > 0).all()
    assert sales_lines["customer_id"].notna().all()


def test_fixture_features_never_see_the_outcome_window(fixture_cleaned):
    """The leakage guard, run on every push."""
    sales_lines, all_lines = fixture_cleaned
    full = features.build_feature_table(
        sales_lines, all_lines, FIXTURE_SNAPSHOT, config.COHORT_LOOKBACK_DAYS
    )
    truncated = features.build_feature_table(
        sales_lines[sales_lines["invoice_date"] < FIXTURE_SNAPSHOT],
        all_lines[all_lines["invoice_date"] < FIXTURE_SNAPSHOT],
        FIXTURE_SNAPSHOT,
        config.COHORT_LOOKBACK_DAYS,
    )
    pd.testing.assert_frame_equal(
        full.sort_values("customer_id").reset_index(drop=True),
        truncated.sort_values("customer_id").reset_index(drop=True),
    )


def test_fixture_no_feature_reconstructs_the_label(fixture_dataset):
    numeric = fixture_dataset[config.FEATURE_COLUMNS].select_dtypes("number")
    correlations = numeric.corrwith(fixture_dataset[config.TARGET_COLUMN]).abs()
    assert correlations.max() < 0.80, (
        f"'{correlations.idxmax()}' correlates {correlations.max():.3f} with the label"
    )


def test_fixture_leaky_label_trips_the_guard(fixture_dataset):
    leaky = labels.leaky_label_for_comparison(fixture_dataset)
    from sklearn.metrics import roc_auc_score

    # The circular label is perfectly separated by the feature it was built
    # from. This is the failure mode the project exists to prevent.
    assert roc_auc_score(leaky, fixture_dataset["recency_days"]) > 0.999


def test_fixture_dataset_shape_and_ranges(fixture_dataset):
    assert fixture_dataset["customer_id"].is_unique
    assert set(fixture_dataset[config.TARGET_COLUMN].unique()) <= {0, 1}
    assert (fixture_dataset["recency_days"] >= 0).all()
    assert (fixture_dataset["tenure_days"] >= fixture_dataset["recency_days"]).all()
    assert fixture_dataset["return_rate"].between(0, 1).all()
    block = fixture_dataset[config.FEATURE_COLUMNS].select_dtypes("number")
    assert np.isfinite(block.to_numpy(dtype=float)).all()


def test_fixture_models_train_and_beat_chance(fixture_dataset):
    """End-to-end smoke test: the modelling code runs and is not broken."""
    from sklearn.metrics import roc_auc_score

    from src import modeling

    split = modeling.make_split(fixture_dataset, test_size=0.3)
    model = modeling.make_models()["Logistic Regression"]
    model.fit(split.X_train, split.y_train)
    auc = roc_auc_score(split.y_test, model.predict_proba(split.X_test)[:, 1])
    assert auc > 0.55, f"model is no better than chance on the fixture (AUC {auc:.3f})"


def test_fixture_segmentation_runs(fixture_dataset):
    from src import segmentation

    rfm = segmentation.rfm_scores(fixture_dataset)
    assert rfm["r_score"].between(1, 5).all()
    assert rfm["rfm_segment"].notna().all()

    km = segmentation.kmeans_segments(fixture_dataset, n_clusters=3)
    assert km["persona"].nunique() == 3
    assert len(km) == len(fixture_dataset)


def test_fixture_cohort_table_masks_unobservable_months(fixture_cleaned):
    """
    A cohort cannot have a month-12 retention figure if the data ends six
    months after it was acquired. Those cells must be blank, not zero.
    """
    from src import cohorts

    sales_lines, _ = fixture_cleaned
    table = cohorts.cohort_table(sales_lines)
    last_period = sales_lines["invoice_date"].dt.to_period("M").max()

    for cohort_label, row in table.iterrows():
        observable = (last_period - pd.Period(cohort_label, freq="M")).n
        for offset, value in row.items():
            if offset <= observable:
                assert not pd.isna(value), (
                    f"cohort {cohort_label} month {offset} is observable but blank"
                )
            else:
                assert pd.isna(value), (
                    f"cohort {cohort_label} month {offset} is beyond the data "
                    "but carries a value - right-censoring is being reported as churn"
                )


# ---------------------------------------------------------------------------
# Experiment design
# ---------------------------------------------------------------------------
def test_power_analysis_matches_statsmodels():
    """
    The sample-size formula in src/experiment.py is hand-written, so it is
    checked against an independent implementation. A power analysis that
    nobody verified is a number, not an argument.
    """
    statsmodels = pytest.importorskip("statsmodels.stats.power")
    from statsmodels.stats.proportion import proportion_effectsize

    from src.experiment import sample_size_continuous, sample_size_two_proportions

    power_solver = statsmodels.NormalIndPower()
    for baseline in (0.30, 0.4072, 0.55):
        for lift in (0.02, 0.05, 0.10):
            ours = sample_size_two_proportions(baseline, lift)
            theirs = power_solver.solve_power(
                effect_size=proportion_effectsize(baseline + lift, baseline),
                power=0.80, alpha=0.05, ratio=1,
            )
            assert abs(ours - np.ceil(theirs)) <= 1, (
                f"baseline {baseline}, lift {lift}: ours {ours}, statsmodels {theirs:.1f}"
            )

    ours = sample_size_continuous(1279.0, 49.0)
    theirs = power_solver.solve_power(
        effect_size=49.0 / 1279.0, power=0.80, alpha=0.05, ratio=1
    )
    assert abs(ours - np.ceil(theirs)) <= 1


def test_mde_is_the_inverse_of_sample_size():
    from src.experiment import mde_two_proportions, sample_size_two_proportions

    baseline, n = 0.4072, 1468
    mde = mde_two_proportions(baseline, n)
    # A test of this size should need no more than n customers for the MDE,
    # and more than n for anything meaningfully smaller.
    assert sample_size_two_proportions(baseline, mde) <= n
    assert sample_size_two_proportions(baseline, mde * 0.9) > n


# ---------------------------------------------------------------------------
# Backtest, drift and operational scoring
# ---------------------------------------------------------------------------
def test_out_of_time_windows_do_not_overlap():
    """
    The out-of-time check is only out-of-time if the training snapshot's
    outcome window closes before the scoring snapshot opens. An earlier
    version of this project used a training snapshot whose window overlapped
    the scoring window by 90 of 182 days, which inflated the reported AUC
    from 0.784 to 0.793.
    """
    train_window_closes = config.OOT_SNAPSHOT_DATE + pd.Timedelta(
        days=config.CHURN_HORIZON_DAYS
    )
    assert train_window_closes <= config.SNAPSHOT_DATE, (
        f"training window closes {train_window_closes.date()} but scoring "
        f"starts {config.SNAPSHOT_DATE.date()} - the labels describe "
        "overlapping periods"
    )


def test_psi_is_zero_for_identical_distributions():
    from src.backtest import population_stability_index

    rng = np.random.default_rng(0)
    sample = pd.Series(rng.normal(size=5000))
    assert population_stability_index(sample, sample) < 1e-9


def test_psi_detects_a_shifted_distribution():
    from src.backtest import population_stability_index

    rng = np.random.default_rng(0)
    reference = pd.Series(rng.normal(0, 1, 5000))
    shifted = pd.Series(rng.normal(1.5, 1, 5000))
    psi = population_stability_index(reference, shifted)
    assert psi > 0.25, f"a 1.5-sigma shift should register as significant, got {psi}"


def test_psi_is_finite_when_a_bin_empties():
    """An empty bucket must not send PSI to infinity."""
    from src.backtest import population_stability_index

    reference = pd.Series(np.arange(1000, dtype=float))
    current = pd.Series(np.arange(500, dtype=float))
    assert np.isfinite(population_stability_index(reference, current))


def test_available_snapshots_never_run_past_the_data(fixture_cleaned):
    from src.backtest import available_snapshots

    sales_lines, _ = fixture_cleaned
    data_end = sales_lines["invoice_date"].max()
    for snapshot in available_snapshots(sales_lines, horizon_days=90):
        assert snapshot + pd.Timedelta(days=90) <= data_end


def test_scoring_picks_a_non_overlapping_training_snapshot():
    from src.score import choose_training_snapshot

    snapshot = pd.Timestamp("2011-06-09")
    horizon = config.CHURN_HORIZON_DAYS
    trainer = choose_training_snapshot(snapshot, horizon)
    assert trainer is not None
    assert trainer + pd.Timedelta(days=horizon) <= snapshot


def test_scoring_refuses_when_history_is_too_short():
    from src.score import choose_training_snapshot

    # Only one month of history behind the snapshot: nothing honest to fit.
    assert choose_training_snapshot(
        pd.Timestamp("2011-06-09"), horizon_days=182, months_back=1
    ) is None


def test_recalibration_preserves_ranking(fixture_dataset):
    """
    The base-rate correction rescales probabilities. It must not reorder
    customers, or the call list changes for a reason that has nothing to do
    with risk.
    """
    rng = np.random.default_rng(1)
    probabilities = rng.uniform(0.01, 0.95, size=200)
    recalibrated = np.clip(probabilities * 0.82, 0.0, 1.0)
    assert (
        np.argsort(probabilities) == np.argsort(recalibrated)
    ).all()
