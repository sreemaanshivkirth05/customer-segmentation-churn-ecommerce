"""
Build the modelling dataset: features (pre-snapshot) joined to the
forward-looking churn label (post-snapshot).

    python -m src.build_dataset
"""

from __future__ import annotations

import argparse

import pandas as pd

from . import config, data_prep, features, labels


def build(
    snapshot: pd.Timestamp,
    horizon_days: int,
    lookback_days: int,
    raw_path=None,
) -> pd.DataFrame:
    sales_lines, all_lines = data_prep.build_clean_dataset(raw_path)

    feature_table = features.build_feature_table(
        sales_lines, all_lines, snapshot, lookback_days
    )
    label_table = labels.build_churn_labels(
        sales_lines, feature_table["customer_id"], snapshot, horizon_days
    )

    dataset = feature_table.merge(label_table, on="customer_id", how="inner")
    dataset["snapshot_date"] = snapshot.date().isoformat()
    return dataset


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--snapshot", default=str(config.SNAPSHOT_DATE.date()))
    parser.add_argument("--horizon", type=int, default=config.CHURN_HORIZON_DAYS)
    parser.add_argument("--lookback", type=int, default=config.COHORT_LOOKBACK_DAYS)
    parser.add_argument("--out", default=None)
    args = parser.parse_args()

    snapshot = pd.Timestamp(args.snapshot)
    dataset = build(snapshot, args.horizon, args.lookback)

    config.DATA_PROCESSED.mkdir(parents=True, exist_ok=True)
    out = args.out or config.DATA_PROCESSED / f"modeling_dataset_{snapshot.date()}.csv"
    dataset.to_csv(out, index=False)

    rate = dataset["churn_flag"].mean()
    print(f"snapshot        : {snapshot.date()}")
    print(f"outcome window  : {snapshot.date()} -> "
          f"{(snapshot + pd.Timedelta(days=args.horizon)).date()}")
    print(f"customers       : {len(dataset):,}")
    print(f"churn rate      : {rate:.1%}")
    print(f"written to      : {out}")


if __name__ == "__main__":
    main()
