"""
End-to-end run: clean -> features -> labels -> models -> metrics -> figures.

    python -m src.run_pipeline

Writes:
    data/processed/modeling_dataset_<snapshot>.csv
    data/processed/churn_scored_customers.csv
    reports/metrics.json
    reports/*.csv
    reports/figures/*.png
"""

from __future__ import annotations

import json

import pandas as pd
from sklearn.metrics import roc_auc_score

from . import build_dataset, cohorts, config, data_prep, labels, modeling, plotting, segmentation


def _write(frame: pd.DataFrame, name: str) -> None:
    frame.to_csv(config.REPORTS / name, index=False)


def main() -> None:
    config.DATA_PROCESSED.mkdir(parents=True, exist_ok=True)
    config.FIGURES.mkdir(parents=True, exist_ok=True)

    snapshot = config.SNAPSHOT_DATE
    print(f"[1/6] building dataset at snapshot {snapshot.date()} ...")
    dataset = build_dataset.build(
        snapshot, config.CHURN_HORIZON_DAYS, config.COHORT_LOOKBACK_DAYS
    )
    dataset.to_csv(
        config.DATA_PROCESSED / f"modeling_dataset_{snapshot.date()}.csv", index=False
    )
    base_rate = dataset[config.TARGET_COLUMN].mean()
    print(f"      {len(dataset):,} customers, churn rate {base_rate:.1%}")

    print("[2/6] training models ...")
    split = modeling.make_split(dataset)
    metrics, fitted, probabilities = modeling.evaluate_models(split)
    print(metrics.to_string(index=False))

    baselines = modeling.baseline_scores(split.X_test, split.y_test)

    best_name = metrics.iloc[0]["model"]
    best_model = fitted[best_name]
    best_proba = probabilities[best_name]
    print(f"      best model: {best_name}")

    print("[3/6] leakage comparison ...")
    leaky_y = labels.leaky_label_for_comparison(dataset)
    leaky_dataset = dataset.assign(**{config.TARGET_COLUMN: leaky_y})
    # The original project dropped `recency` and kept everything else.
    leaky_features = [c for c in config.FEATURE_COLUMNS
                      if c not in ("recency_days", "recency_vs_typical_gap")]
    leaky_split = modeling.make_split(leaky_dataset, leaky_features)
    leaky_metrics, _, _ = modeling.evaluate_models(leaky_split, cv_folds=3)
    leaky_auc = float(leaky_metrics["test_roc_auc"].max())
    honest_auc = float(metrics["test_roc_auc"].max())
    print(f"      circular label AUC {leaky_auc:.3f} vs honest AUC {honest_auc:.3f}")

    print("[4/6] out-of-time validation ...")
    oot = build_dataset.build(
        config.OOT_SNAPSHOT_DATE,
        config.CHURN_HORIZON_DAYS,
        config.COHORT_LOOKBACK_DAYS,
    )
    oot_model = modeling.make_models()[best_name]
    oot_model.fit(oot[config.FEATURE_COLUMNS], oot[config.TARGET_COLUMN])
    oot_proba = oot_model.predict_proba(dataset[config.FEATURE_COLUMNS])[:, 1]
    oot_auc = float(roc_auc_score(dataset[config.TARGET_COLUMN], oot_proba))
    print(f"      trained {config.OOT_SNAPSHOT_DATE.date()} -> scored "
          f"{snapshot.date()}: AUC {oot_auc:.3f}")

    print("[5/6] business evaluation ...")
    # Lift and campaign economics use out-of-fold scores so that every
    # customer contributes, instead of only the 25% test split.
    oof_proba = modeling.out_of_fold_predictions(dataset, best_name)
    oof_auc = float(roc_auc_score(dataset[config.TARGET_COLUMN], oof_proba))
    print(f"      out-of-fold AUC over all {len(dataset):,} customers: {oof_auc:.3f}")

    lift = modeling.decile_lift(dataset[config.TARGET_COLUMN], oof_proba)
    thresholds = modeling.threshold_table(dataset[config.TARGET_COLUMN], oof_proba)
    value = modeling.campaign_value(
        dataset[config.TARGET_COLUMN], oof_proba, dataset["expected_6m_revenue"]
    )
    sensitivity = modeling.cost_sensitivity(
        dataset[config.TARGET_COLUMN], oof_proba, dataset["expected_6m_revenue"]
    )
    perm = modeling.permutation_importance_table(best_model, split.X_test, split.y_test)
    logit_coefs = modeling.feature_importance(
        "Logistic Regression", fitted["Logistic Regression"], split.feature_names
    )

    _write(metrics, "model_metrics.csv")
    _write(lift, "decile_lift.csv")
    _write(thresholds, "threshold_tradeoff.csv")
    _write(value, "campaign_value.csv")
    _write(perm, "permutation_importance.csv")
    _write(sensitivity, "cost_sensitivity.csv")

    risk_value = modeling.risk_vs_value(oof_proba, dataset["expected_6m_revenue"])
    strategies = modeling.targeting_strategies(
        dataset[config.TARGET_COLUMN], oof_proba, dataset["expected_6m_revenue"]
    )
    _write(risk_value, "risk_vs_value.csv")
    _write(strategies, "targeting_strategies.csv")
    print("      targeting strategies (contacting top 20%):")
    print(strategies[["strategy", "churners_reached", "expected_revenue_retained"]]
          .round(0).to_string(index=False))
    _write(logit_coefs, "logistic_coefficients.csv")

    scored = dataset[["customer_id", "recency_days", "frequency", "monetary",
                      "spend_last_90d", "expected_6m_revenue", config.TARGET_COLUMN]].copy()
    scored["churn_probability"] = best_model.predict_proba(
        dataset[config.FEATURE_COLUMNS]
    )[:, 1]
    scored["risk_decile"] = pd.qcut(
        scored["churn_probability"].rank(method="first", ascending=False),
        10, labels=range(1, 11),
    ).astype(int)
    scored["expected_revenue_at_risk"] = (
        scored["churn_probability"] * scored["expected_6m_revenue"]
    ).round(2)
    scored["priority_rank"] = (
        scored["expected_revenue_at_risk"].rank(ascending=False, method="first").astype(int)
    )
    scored["risk_band"] = pd.cut(
        scored["churn_probability"], [-0.01, 0.35, 0.65, 1.01],
        labels=["Low", "Medium", "High"],
    )
    scored.sort_values("priority_rank").to_csv(
        config.DATA_PROCESSED / "churn_scored_customers.csv", index=False
    )

    print("[6/7] segmentation and cohorts ...")
    rfm = segmentation.rfm_scores(dataset)
    km = segmentation.kmeans_segments(dataset)
    segmented = dataset.merge(rfm[["customer_id", "rfm_segment", "rfm_score"]],
                              on="customer_id").merge(
                              km[["customer_id", "persona"]], on="customer_id")

    rfm_profile = segmentation.profile_segments(segmented, "rfm_segment", oof_proba)
    persona_profile = segmentation.profile_segments(segmented, "persona", oof_proba)
    k_sweep = segmentation.choose_k(dataset)
    rfm_sep = segmentation.segment_separation(segmented, "rfm_segment")
    persona_sep = segmentation.segment_separation(segmented, "persona")

    _write(rfm_profile, "segment_profile_rfm.csv")
    _write(persona_profile, "segment_profile_kmeans.csv")
    _write(k_sweep, "kmeans_k_selection.csv")
    _write(segmentation.recommended_actions(), "segment_actions.csv")
    segmented[["customer_id", "rfm_segment", "rfm_score", "persona"]].to_csv(
        config.DATA_PROCESSED / "customer_segments.csv", index=False)
    print(f"      RFM segments churn spread: {rfm_sep['spread_pct_points']:.1f}pp "
          f"| k-means personas: {persona_sep['spread_pct_points']:.1f}pp")

    sales_lines, _ = data_prep.build_clean_dataset()
    retention = cohorts.cohort_table(sales_lines)
    retention_summary = cohorts.retention_summary(retention)
    retention.to_csv(config.REPORTS / "cohort_retention.csv")
    _write(retention_summary, "cohort_retention_summary.csv")
    print(f"      month-1 retention across {int(retention_summary.iloc[0]['cohorts_observed'])} "
          f"cohorts: {retention_summary.iloc[0]['avg_retention_pct']:.1f}%")

    print("[7/7] figures ...")
    plotting.roc_comparison(split.y_test, probabilities, config.FIGURES / "roc_curves.png")
    plotting.lift_chart(lift, base_rate, config.FIGURES / "decile_lift.png")
    plotting.cumulative_gains(
        dataset[config.TARGET_COLUMN], oof_proba, config.FIGURES / "cumulative_gains.png"
    )
    plotting.confusion(split.y_test, best_proba, config.FIGURES / "confusion_matrix.png")
    plotting.importance_chart(perm, "auc_drop", config.FIGURES / "feature_importance.png",
                              f"Permutation importance - {best_name} (drop in test ROC-AUC)")
    plotting.leakage_comparison(leaky_auc, honest_auc, config.FIGURES / "leakage_comparison.png")
    plotting.calibration_plot(split.y_test, probabilities, config.FIGURES / "calibration.png")
    plotting.risk_value_chart(risk_value, config.FIGURES / "risk_vs_value.png")
    plotting.cohort_heatmap(retention, config.FIGURES / "cohort_retention.png")
    plotting.k_selection_chart(k_sweep, segmentation.N_CLUSTERS,
                               config.FIGURES / "kmeans_k_selection.png")
    plotting.segment_bubble(rfm_profile, "rfm_segment",
                            config.FIGURES / "segment_bubble.png",
                            "RFM segments - churn rate against share of revenue")
    plotting.segment_revenue_at_risk(persona_profile, "persona",
                                     config.FIGURES / "segment_revenue_at_risk.png")

    top_decile = lift.iloc[0]
    summary = {
        "snapshot_date": str(snapshot.date()),
        "outcome_window_end": str(
            (snapshot + pd.Timedelta(days=config.CHURN_HORIZON_DAYS)).date()
        ),
        "churn_horizon_days": config.CHURN_HORIZON_DAYS,
        "customers": len(dataset),
        "churn_rate": round(float(base_rate), 4),
        "best_model": best_name,
        "models": metrics.round(4).to_dict(orient="records"),
        "baselines": {
            k: {kk: round(float(vv), 4) for kk, vv in v.items()}
            for k, v in baselines.items()
        },
        "out_of_time": {
            "train_snapshot": str(config.OOT_SNAPSHOT_DATE.date()),
            "score_snapshot": str(snapshot.date()),
            "roc_auc": round(oot_auc, 4),
        },
        "leakage_demo": {
            "circular_label_roc_auc": round(leaky_auc, 4),
            "forward_label_roc_auc": round(honest_auc, 4),
        },
        "out_of_fold_roc_auc": round(oof_auc, 4),
        "top_decile_churn_rate": round(float(top_decile["actual_churn_rate"]), 4),
        "top_decile_lift": round(float(top_decile["lift_vs_average"]), 3),
        "top_3_features": perm.head(3)["feature"].tolist(),
        "risk_value_spearman": round(
            float(pd.Series(oof_proba).corr(
                dataset["expected_6m_revenue"], method="spearman")), 3
        ),
        "riskiest_decile_pct_of_revenue": round(
            float(risk_value.loc[risk_value["decile"] == 1, "pct_of_total_revenue"].iloc[0]), 1
        ),
        "safest_decile_pct_of_revenue": round(
            float(risk_value.loc[risk_value["decile"] == 10, "pct_of_total_revenue"].iloc[0]), 1
        ),
        "targeting_strategies": strategies.round(2).to_dict(orient="records"),
        "segmentation": {
            "kmeans_k": segmentation.N_CLUSTERS,
            "rfm": {k: (round(v, 4) if isinstance(v, float) else v)
                    for k, v in rfm_sep.items()},
            "kmeans": {k: (round(v, 4) if isinstance(v, float) else v)
                       for k, v in persona_sep.items()},
            "personas": persona_profile[["persona", "customers", "churn_rate",
                                         "pct_of_revenue", "revenue_at_risk"]]
                        .round(3).to_dict(orient="records"),
        },
        "cohort_retention": retention_summary.to_dict(orient="records"),
        "churners_reached_at_30pct": round(
            float(value.loc[value["targeted_pct"] == 0.30, "churners_reached_pct"].iloc[0]), 1
        ),
        "campaign_best_roi_depth": value.loc[value["roi"].idxmax()].round(2).to_dict(),
        "campaign_best_value_depth": value.loc[value["net_value"].idxmax()].round(2).to_dict(),
    }
    with open(config.REPORTS / "metrics.json", "w") as handle:
        json.dump(summary, handle, indent=2)

    print(f"\ndone. metrics -> {config.REPORTS / 'metrics.json'}")


if __name__ == "__main__":
    main()
