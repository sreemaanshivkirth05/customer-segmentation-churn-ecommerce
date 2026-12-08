"""
Central configuration for the churn pipeline.

Every date-dependent decision in this project is defined here so that the
observation window and the outcome window can never silently overlap.
See docs/METHODOLOGY.md for why these specific values were chosen.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

# --------------------------------------------------------------------------
# Paths
# --------------------------------------------------------------------------
ROOT = Path(__file__).resolve().parents[1]

DATA_RAW = ROOT / "data" / "raw"
DATA_PROCESSED = ROOT / "data" / "processed"
REPORTS = ROOT / "reports"
FIGURES = REPORTS / "figures"

RAW_FILE = DATA_RAW / "online_retail_II.csv"

# --------------------------------------------------------------------------
# Temporal design
# --------------------------------------------------------------------------
# The dataset spans 2009-12-01 .. 2011-12-09.
#
# SNAPSHOT_DATE splits history in two:
#   * features  are built ONLY from transactions strictly before the snapshot
#   * the label is built ONLY from transactions on/after the snapshot
#
# This separation is the whole point. The original version of this project
# derived the churn label from the `recency` feature itself, which made the
# label a deterministic function of an input column (target leakage).
SNAPSHOT_DATE = pd.Timestamp("2011-06-09")

# How long after the snapshot we wait before declaring a customer churned.
# 182 days (~6 months) is the longest horizon that still fits inside the
# dataset: 2011-06-09 + 182d = 2011-12-08, one day before the data ends.
# A longer horizon would right-censor the outcome and inflate the churn rate.
CHURN_HORIZON_DAYS = 182

# Only customers who bought at least once in this many days before the
# snapshot enter the modelling cohort. Scoring customers who already went
# silent years ago is trivially easy and is not a useful business question.
COHORT_LOOKBACK_DAYS = 365

# Earlier snapshot used for out-of-time validation: train on the past,
# score the future, rather than a purely random train/test split.
#
# The requirement is stricter than "earlier". The training snapshot's OUTCOME
# window must close before the scoring snapshot opens, or the two labels
# describe overlapping stretches of calendar time and the model has partly
# seen the answer. 2010-12-01 + 182 days = 2011-06-01, which closes before
# the 2011-06-09 scoring snapshot: zero overlap.
#
# An earlier version of this project used 2011-03-09, whose window ran to
# 2011-09-07 and overlapped the scoring window by 90 of 182 days. That
# inflated the reported out-of-time AUC from 0.784 to 0.793.
OOT_SNAPSHOT_DATE = pd.Timestamp("2010-12-01")

# --------------------------------------------------------------------------
# Modelling
# --------------------------------------------------------------------------
RANDOM_STATE = 42
TEST_SIZE = 0.25
CV_FOLDS = 5

# Feature columns fed to the models (order is stable for reporting).
FEATURE_COLUMNS = [
    "recency_days",
    "frequency",
    "monetary",
    "tenure_days",
    "avg_order_value",
    "product_diversity",
    "avg_basket_size",
    "active_months",
    "avg_days_between_purchases",
    "std_days_between_purchases",
    "recency_vs_typical_gap",
    "orders_last_90d",
    "orders_prev_90d",
    "order_trend_90d",
    "spend_last_90d",
    "spend_share_last_90d",
    "return_count",
    "return_rate",
    "has_returned",
    "is_uk",
]

TARGET_COLUMN = "churn_flag"

# --------------------------------------------------------------------------
# Business assumptions used to translate model output into money.
# These are explicit, editable assumptions - not findings.
# --------------------------------------------------------------------------
RETENTION_OFFER_COST = 5.00  # cost of one retention contact / voucher
OFFER_SUCCESS_RATE = 0.10  # share of contacted churners actually saved
