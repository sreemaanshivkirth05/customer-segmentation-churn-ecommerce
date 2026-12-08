"""
Rolling-origin backtest and drift monitoring.

    python -m src.backtest

A single snapshot answers "does this model work?". It does not answer the
question anyone operating it actually has: **does it still work next month?**

This module rebuilds the whole pipeline at every monthly snapshot the data
supports and evaluates it two ways:

  refit      retrain at each snapshot, score that snapshot out-of-fold.
             Measures whether the *approach* is stable period to period.

  walkforward  train at snapshot t, score snapshot t+1 with no refitting.
             This is the deployment case: the model you have today applied
             to customers you have not seen yet. It is always the weaker
             number, and it is the honest one.

It also reports Population Stability Index per feature between the first
snapshot and each later one, which is how you find out a model has gone
stale before its performance does.
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score

from . import config, data_prep, features, labels, modeling

# Monthly snapshots. The earliest is chosen so a full cohort lookback exists
# behind it; the latest so a full outcome window exists in front of it.
FIRST_SNAPSHOT = pd.Timestamp("2010-12-01")
MODEL_NAME = "Random Forest"


def available_snapshots(
    sales_lines: pd.DataFrame,
    horizon_days: int = config.CHURN_HORIZON_DAYS,
    first: pd.Timestamp = FIRST_SNAPSHOT,
) -> list[pd.Timestamp]:
    """
    Every monthly snapshot whose outcome window fits inside the data.

    The constraint is the same one that governs the headline snapshot: a
    customer must not be labelled churned merely because the dataset stops.
    """
    data_end = sales_lines["invoice_date"].max()
    snapshots, current = [], first
    while current + pd.Timedelta(days=horizon_days) <= data_end:
        snapshots.append(current)
        current += pd.DateOffset(months=1)
    return snapshots


def build_period(
    sales_lines: pd.DataFrame,
    all_lines: pd.DataFrame,
    snapshot: pd.Timestamp,
    horizon_days: int = config.CHURN_HORIZON_DAYS,
    lookback_days: int = config.COHORT_LOOKBACK_DAYS,
) -> pd.DataFrame:
    """Feature table joined to the forward label, for one snapshot."""
    feature_table = features.build_feature_table(
        sales_lines, all_lines, snapshot, lookback_days
    )
    label_table = labels.build_churn_labels(
        sales_lines, feature_table["customer_id"], snapshot, horizon_days
    )
    return feature_table.merge(label_table, on="customer_id", how="inner")


# ---------------------------------------------------------------------------
# Drift
# ---------------------------------------------------------------------------
def population_stability_index(
    reference: pd.Series, current: pd.Series, bins: int = 10
) -> float:
    """
    PSI between two distributions of the same feature.

    Bin edges come from the reference period's quantiles, so the reference
    is uniform by construction and any movement shows up in `current`.

    Conventional reading:
        < 0.10  no meaningful shift
        0.10-0.25  moderate, worth watching
        > 0.25  significant, investigate before trusting the model
    """
    reference = pd.to_numeric(reference, errors="coerce").dropna()
    current = pd.to_numeric(current, errors="coerce").dropna()
    if reference.empty or current.empty:
        return float("nan")

    edges = np.unique(np.quantile(reference, np.linspace(0, 1, bins + 1)))
    if len(edges) < 3:
        return 0.0
    edges[0], edges[-1] = -np.inf, np.inf

    ref_pct = np.histogram(reference, bins=edges)[0] / len(reference)
    cur_pct = np.histogram(current, bins=edges)[0] / len(current)

    # Floor the bins so an empty bucket does not send PSI to infinity.
    floor = 1e-4
    ref_pct = np.clip(ref_pct, floor, None)
    cur_pct = np.clip(cur_pct, floor, None)
    return float(np.sum((cur_pct - ref_pct) * np.log(cur_pct / ref_pct)))


def drift_table(periods: dict[pd.Timestamp, pd.DataFrame]) -> pd.DataFrame:
    """PSI per feature, each snapshot against the first."""
    snapshots = sorted(periods)
    reference = periods[snapshots[0]]
    rows = []
    for snapshot in snapshots[1:]:
        current = periods[snapshot]
        for column in config.FEATURE_COLUMNS:
            rows.append(
                {
                    "snapshot": snapshot.date().isoformat(),
                    "feature": column,
                    "psi": round(
                        population_stability_index(reference[column], current[column]), 4
                    ),
                }
            )
    frame = pd.DataFrame(rows)
    frame["severity"] = pd.cut(
        frame["psi"],
        [-np.inf, 0.10, 0.25, np.inf],
        labels=["stable", "moderate", "significant"],
    )
    return frame


# ---------------------------------------------------------------------------
# Backtest
# ---------------------------------------------------------------------------
def run(
    horizon_days: int = config.CHURN_HORIZON_DAYS,
    lookback_days: int = config.COHORT_LOOKBACK_DAYS,
    model_name: str = MODEL_NAME,
) -> dict:
    sales_lines, all_lines = data_prep.build_clean_dataset()
    snapshots = available_snapshots(sales_lines, horizon_days)
    print(f"{len(snapshots)} monthly snapshots from {snapshots[0].date()} "
          f"to {snapshots[-1].date()}")

    periods: dict[pd.Timestamp, pd.DataFrame] = {}
    for snapshot in snapshots:
        periods[snapshot] = build_period(
            sales_lines, all_lines, snapshot, horizon_days, lookback_days
        )
        print(f"  {snapshot.date()}  {len(periods[snapshot]):>5,} customers  "
              f"churn {periods[snapshot][config.TARGET_COLUMN].mean():.1%}")

    rows = []
    for index, snapshot in enumerate(snapshots):
        dataset = periods[snapshot]
        y = dataset[config.TARGET_COLUMN]

        # Refit: this period's own out-of-fold performance. Valid on its own
        # terms - features and label are separated by the snapshot, and no
        # customer is scored by a model that trained on them.
        oof = modeling.out_of_fold_predictions(dataset, model_name)
        lift = modeling.decile_lift(y, oof)
        record = {
            "snapshot": snapshot.date().isoformat(),
            "customers": len(dataset),
            "churn_rate": round(float(y.mean()), 4),
            "refit_roc_auc": round(float(roc_auc_score(y, oof)), 4),
            "refit_pr_auc": round(float(average_precision_score(y, oof)), 4),
            "refit_brier": round(float(brier_score_loss(y, oof)), 4),
            "refit_top_decile_lift": round(float(lift.iloc[0]["lift_vs_average"]), 3),
            "baseline_recency_auc": round(
                float(roc_auc_score(y, dataset["recency_days"])), 4
            ),
        }

        # Walk-forward, two ways.
        #
        # clean  the training snapshot's outcome window closes before this
        #        snapshot opens, so the two labels describe disjoint stretches
        #        of calendar time. This is the deployment case.
        #
        # naive  simply the previous month. Its outcome window still has ~83%
        #        of its days in common with this one, so the model was trained
        #        on labels that largely describe the period it is now being
        #        tested on. Reported only to show how much that flatters the
        #        result - never as a headline.
        clean_trainer = next(
            (s_ for s_ in reversed(snapshots[:index])
             if s_ + pd.Timedelta(days=horizon_days) <= snapshot),
            None,
        )
        for kind, trainer in (("clean", clean_trainer),
                              ("naive", snapshots[index - 1] if index else None)):
            if trainer is None:
                continue
            train = periods[trainer]
            model = modeling.make_models()[model_name]
            model.fit(train[config.FEATURE_COLUMNS], train[config.TARGET_COLUMN])
            scores = model.predict_proba(dataset[config.FEATURE_COLUMNS])[:, 1]
            overlap = max(
                0, (trainer + pd.Timedelta(days=horizon_days) - snapshot).days
            )
            record[f"{kind}_trained_on"] = trainer.date().isoformat()
            record[f"{kind}_overlap_days"] = overlap
            record[f"{kind}_roc_auc"] = round(float(roc_auc_score(y, scores)), 4)
            record[f"{kind}_top_decile_lift"] = round(
                float(modeling.decile_lift(y, scores).iloc[0]["lift_vs_average"]), 3
            )
            # Discrimination and calibration fail independently. A model can
            # keep ranking customers correctly while its absolute
            # probabilities drift with the base rate - which silently breaks
            # any expected-value arithmetic built on those probabilities.
            record[f"{kind}_mean_predicted"] = round(float(scores.mean()), 4)
            record[f"{kind}_calibration_gap_pp"] = round(
                float((scores.mean() - y.mean()) * 100), 2
            )
            record[f"{kind}_brier"] = round(float(brier_score_loss(y, scores)), 4)

        rows.append(record)
        clean_txt = (f"clean walk-forward {record['clean_roc_auc']:.3f} "
                     f"(from {record['clean_trained_on']})"
                     if "clean_roc_auc" in record else "no clean trainer yet")
        print(f"  {snapshot.date()}  refit {record['refit_roc_auc']:.3f}  |  {clean_txt}")

    results = pd.DataFrame(rows)
    drift = drift_table(periods)
    return {"results": results, "drift": drift, "periods": periods}


def summarise(results: pd.DataFrame, drift: pd.DataFrame) -> dict:
    walk = results.get("clean_roc_auc", pd.Series(dtype=float)).dropna()
    naive = results.get("naive_roc_auc", pd.Series(dtype=float)).dropna()
    worst_drift = (
        drift.sort_values("psi", ascending=False)
        .groupby("feature", observed=True)
        .first()
        .sort_values("psi", ascending=False)
        .reset_index()
    )
    return {
        "snapshots": len(results),
        "first_snapshot": results.iloc[0]["snapshot"],
        "last_snapshot": results.iloc[-1]["snapshot"],
        "churn_rate": {
            "min": float(results["churn_rate"].min()),
            "median": float(results["churn_rate"].median()),
            "max": float(results["churn_rate"].max()),
            "spread_pp": round(
                float((results["churn_rate"].max() - results["churn_rate"].min()) * 100), 1
            ),
        },
        "refit_roc_auc": {
            "min": float(results["refit_roc_auc"].min()),
            "median": float(results["refit_roc_auc"].median()),
            "max": float(results["refit_roc_auc"].max()),
        },
        "walkforward_clean": {
            "pairs": len(walk),
            "min": float(walk.min()) if len(walk) else None,
            "median": float(walk.median()) if len(walk) else None,
            "max": float(walk.max()) if len(walk) else None,
        },
        "walkforward_naive_overlapping": {
            "pairs": len(naive),
            "median": float(naive.median()) if len(naive) else None,
            "inflation_vs_clean": (
                round(float(naive.median() - walk.median()), 4)
                if len(walk) and len(naive) else None
            ),
            "note": "outcome windows overlap; reported only as a caution",
        },
        "baseline_recency_auc": {
            "median": float(results["baseline_recency_auc"].median()),
        },
        "top_decile_lift": {
            "min": float(results["refit_top_decile_lift"].min()),
            "median": float(results["refit_top_decile_lift"].median()),
        },
        "calibration": {
            "clean_gap_pp": (
                float(results["clean_calibration_gap_pp"].dropna().iloc[-1])
                if "clean_calibration_gap_pp" in results
                and results["clean_calibration_gap_pp"].notna().any() else None
            ),
        },
        "seasonality": {
            "note": "Each snapshot's outcome window covers a different part of "
                    "the year; the measured churn rate tracks how much of the "
                    "window falls in the Sep-Nov peak.",
        },
        "drift": {
            "features_significant": int((drift["psi"] > 0.25).sum()),
            "features_moderate": int(
                ((drift["psi"] > 0.10) & (drift["psi"] <= 0.25)).sum()
            ),
            "max_psi_feature": str(worst_drift.iloc[0]["feature"]),
            "max_psi": float(worst_drift.iloc[0]["psi"]),
        },
    }


def main() -> None:
    import argparse

    from . import plotting

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--horizon", type=int, default=config.CHURN_HORIZON_DAYS,
        help="Churn horizon in days. The default matches the shipped model. "
             "A shorter horizon yields more snapshots and, crucially, more "
             "non-overlapping walk-forward pairs.",
    )
    parser.add_argument("--suffix", default="", help="Appended to output filenames.")
    args = parser.parse_args()

    config.REPORTS.mkdir(parents=True, exist_ok=True)
    config.FIGURES.mkdir(parents=True, exist_ok=True)

    output = run(horizon_days=args.horizon)
    results, drift = output["results"], output["drift"]

    sfx = args.suffix
    results.to_csv(config.REPORTS / f"backtest{sfx}.csv", index=False)
    drift.to_csv(config.REPORTS / f"feature_drift{sfx}.csv", index=False)

    summary = summarise(results, drift)
    summary["horizon_days"] = args.horizon
    (config.REPORTS / f"backtest_summary{sfx}.json").write_text(
        json.dumps(summary, indent=2)
    )

    plotting.backtest_chart(results, config.FIGURES / f"backtest_stability{sfx}.png")
    plotting.churn_rate_chart(results, config.FIGURES / f"churn_rate_by_snapshot{sfx}.png")
    plotting.drift_chart(drift, config.FIGURES / f"feature_drift{sfx}.png")

    print("\n" + results.to_string(index=False))
    print(f"\nchurn rate across snapshots : "
          f"{summary['churn_rate']['min']:.1%} - {summary['churn_rate']['max']:.1%} "
          f"(median {summary['churn_rate']['median']:.1%})")
    print(f"refit ROC-AUC               : "
          f"{summary['refit_roc_auc']['min']:.3f} - {summary['refit_roc_auc']['max']:.3f} "
          f"(median {summary['refit_roc_auc']['median']:.3f})")
    wf = summary["walkforward_clean"]
    if wf["pairs"]:
        print(f"walk-forward (clean, {wf['pairs']} pair(s))   : "
              f"median {wf['median']:.3f}")
    nv = summary["walkforward_naive_overlapping"]
    if nv["pairs"] and nv["inflation_vs_clean"] is not None:
        print(f"  same test with overlapping windows: median {nv['median']:.3f} "
              f"({nv['inflation_vs_clean']:+.3f} inflated)")
    print(f"features with significant drift (PSI > 0.25): "
          f"{summary['drift']['features_significant']}")
    print(f"\nwritten to {config.REPORTS / f'backtest{sfx}.csv'}")


if __name__ == "__main__":
    main()
