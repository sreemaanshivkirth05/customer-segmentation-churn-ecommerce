"""
Operational scoring: produce the retention team's call list for a given date.

    python -m src.score --snapshot 2011-06-09 --top 200

This is the entrypoint a scheduled job calls. Everything else in the project
exists to justify what this produces.

It differs from `run_pipeline` in three ways that matter in operation:

1. It trains on a PAST snapshot and scores the current one, which is what
   deployment actually looks like. `run_pipeline` reports out-of-fold
   performance for evaluation, which is not available at scoring time.

2. The training snapshot is chosen so its outcome window closes before the
   scoring snapshot opens. Otherwise the model is fitted on labels that
   describe the period it is about to predict.

3. It recalibrates the base rate by default. The backtest showed
   discrimination survives a seasonal boundary while calibration does not -
   a model trained in December over-predicts June churn by about 7
   percentage points. Ranking is unaffected, but the campaign arithmetic
   multiplies these probabilities by money, so the drift matters.
"""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone

import numpy as np
import pandas as pd

from . import backtest, config, data_prep, modeling

OUTPUT_COLUMNS = [
    "priority_rank",
    "customer_id",
    "churn_probability",
    "expected_6m_revenue",
    "expected_revenue_at_risk",
    "risk_band",
    "rfm_segment",
    "segment_playbook",
    "recency_days",
    "frequency",
    "monetary",
]


def choose_training_snapshot(
    snapshot: pd.Timestamp, horizon_days: int, months_back: int = 12
) -> pd.Timestamp | None:
    """
    The most recent monthly snapshot whose outcome window closes on or before
    `snapshot`. Returns None when the history is too short - in which case
    there is nothing honest to train on and the caller must say so.
    """
    candidate = snapshot - pd.Timedelta(days=horizon_days)
    candidate = pd.Timestamp(candidate.year, candidate.month, 1)
    earliest = snapshot - pd.DateOffset(months=months_back)
    return candidate if candidate >= earliest else None


def score(
    snapshot: pd.Timestamp,
    horizon_days: int = config.CHURN_HORIZON_DAYS,
    lookback_days: int = config.COHORT_LOOKBACK_DAYS,
    model_name: str = "Random Forest",
    recalibrate: bool = True,
    raw_path=None,
) -> tuple[pd.DataFrame, dict]:
    """Return (call_list, run_metadata)."""
    from . import segmentation

    sales_lines, all_lines = data_prep.build_clean_dataset(raw_path)
    data_end = sales_lines["invoice_date"].max()

    train_snapshot = choose_training_snapshot(snapshot, horizon_days)
    if train_snapshot is None:
        raise ValueError(
            f"No training snapshot is available for {snapshot.date()} whose "
            f"outcome window closes before it. Need at least {horizon_days} "
            "days of labelled history behind the scoring date."
        )

    train = backtest.build_period(
        sales_lines, all_lines, train_snapshot, horizon_days, lookback_days
    )

    # The population being scored. Its label is unknown - and in live use
    # would not exist yet - so only features are built here.
    from . import features as feature_module

    current = feature_module.build_feature_table(
        sales_lines, all_lines, snapshot, lookback_days
    )

    model = modeling.make_models()[model_name]
    model.fit(train[config.FEATURE_COLUMNS], train[config.TARGET_COLUMN])
    probabilities = model.predict_proba(current[config.FEATURE_COLUMNS])[:, 1]

    calibration = {"applied": False, "factor": 1.0}
    if recalibrate:
        # Scale the mean predicted probability onto the training period's
        # observed base rate. A deliberately blunt correction: it fixes the
        # level without touching the ordering, and it is auditable, which a
        # refitted isotonic curve on unlabelled data would not be.
        target_rate = float(train[config.TARGET_COLUMN].mean())
        factor = target_rate / float(probabilities.mean())
        probabilities = np.clip(probabilities * factor, 0.0, 1.0)
        calibration = {
            "applied": True,
            "factor": round(float(factor), 4),
            "anchored_to_base_rate": round(target_rate, 4),
        }

    rfm = segmentation.rfm_scores(current)
    actions = segmentation.recommended_actions().set_index("segment")["action"]

    call_list = current[
        ["customer_id", "expected_6m_revenue", "recency_days", "frequency", "monetary"]
    ].copy()
    call_list["churn_probability"] = probabilities.round(4)
    call_list["expected_revenue_at_risk"] = (
        call_list["churn_probability"] * call_list["expected_6m_revenue"]
    ).round(2)
    call_list["risk_band"] = pd.cut(
        call_list["churn_probability"],
        [-0.01, 0.35, 0.65, 1.01],
        labels=["Low", "Medium", "High"],
    )
    call_list = call_list.merge(
        rfm[["customer_id", "rfm_segment"]], on="customer_id", how="left"
    )
    # Deliberately named "playbook", not "action". The segment rule says HOW
    # to approach a customer; `priority_rank` says WHETHER to call them at
    # all. The two can disagree - a Hibernating customer whose segment rule
    # reads "deprioritise" can still carry enough revenue to rank sixth on
    # the list - and when they disagree, the ranking wins. Calling the column
    # "recommended_action" invited someone to filter the list by it and
    # silently drop the exceptions.
    call_list["segment_playbook"] = call_list["rfm_segment"].map(actions)
    call_list = call_list.sort_values("expected_revenue_at_risk", ascending=False)
    call_list.insert(0, "priority_rank", range(1, len(call_list) + 1))

    metadata = {
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "scoring_snapshot": snapshot.date().isoformat(),
        "training_snapshot": train_snapshot.date().isoformat(),
        "training_window_closes": (
            train_snapshot + pd.Timedelta(days=horizon_days)
        ).date().isoformat(),
        "outcome_window_overlap_days": max(
            0, (train_snapshot + pd.Timedelta(days=horizon_days) - snapshot).days
        ),
        "horizon_days": horizon_days,
        "model": model_name,
        "training_customers": len(train),
        "training_churn_rate": round(float(train[config.TARGET_COLUMN].mean()), 4),
        "scored_customers": len(call_list),
        "mean_predicted_risk": round(float(call_list["churn_probability"].mean()), 4),
        "calibration": calibration,
        "total_revenue_at_risk": round(
            float(call_list["expected_revenue_at_risk"].sum()), 2
        ),
        "data_end": data_end.date().isoformat(),
        "label_observable": bool(snapshot + pd.Timedelta(days=horizon_days) <= data_end),
    }
    return call_list[OUTPUT_COLUMNS], metadata


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--snapshot", default=str(config.SNAPSHOT_DATE.date()),
                        help="Date to score customers as at (YYYY-MM-DD).")
    parser.add_argument("--horizon", type=int, default=config.CHURN_HORIZON_DAYS)
    parser.add_argument("--top", type=int, default=0,
                        help="Write only the top N by revenue at risk. 0 = all.")
    parser.add_argument("--no-recalibrate", action="store_true",
                        help="Skip the base-rate correction. Ranking is unchanged; "
                             "absolute probabilities will drift with the season.")
    parser.add_argument("--out", default=None)
    args = parser.parse_args()

    snapshot = pd.Timestamp(args.snapshot)
    call_list, metadata = score(
        snapshot, args.horizon, recalibrate=not args.no_recalibrate
    )
    if args.top:
        call_list = call_list.head(args.top)

    config.DATA_PROCESSED.mkdir(parents=True, exist_ok=True)
    out = args.out or config.DATA_PROCESSED / f"call_list_{snapshot.date()}.csv"
    call_list.to_csv(out, index=False)
    (config.REPORTS / "last_scoring_run.json").write_text(json.dumps(metadata, indent=2))

    print(f"scoring snapshot   : {metadata['scoring_snapshot']}")
    print(f"trained on         : {metadata['training_snapshot']} "
          f"(window closes {metadata['training_window_closes']}, "
          f"overlap {metadata['outcome_window_overlap_days']}d)")
    print(f"customers scored   : {metadata['scored_customers']:,}")
    print(f"mean predicted risk: {metadata['mean_predicted_risk']:.1%}"
          + (f"  (recalibrated x{metadata['calibration']['factor']})"
             if metadata["calibration"]["applied"] else "  (uncalibrated)"))
    print(f"revenue at risk    : GBP {metadata['total_revenue_at_risk']:,.0f}")
    if not metadata["label_observable"]:
        print("note               : the outcome window extends past the end of "
              "the data, so this run cannot be scored for accuracy later.")
    print(f"written to         : {out}")
    print()
    print(call_list.head(10).to_string(index=False))


if __name__ == "__main__":
    main()
