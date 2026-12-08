# Methodology

Why the project is built the way it is. Each section records a decision, the alternatives, and what the decision costs.

---

## 1. Defining churn

There is no cancellation event in this dataset — nobody closes an account. Churn has to be inferred from silence, which means choosing three things.

### Snapshot date: 2011-06-09

Features come from before this date, the label from after it. One date, declared once (`pipeline_params` in SQL, `config.SNAPSHOT_DATE` in Python).

### Horizon: 182 days

A customer is churned if they place no order in the 182 days after the snapshot.

The constraint is arithmetic, not preference. The data ends 2011-12-09:

| Snapshot | Horizon | Window ends | Usable |
|---|---|---|---|
| 2011-06-09 | 90d | 2011-09-07 | yes |
| **2011-06-09** | **182d** | **2011-12-08** | **yes — by one day** |
| 2011-09-09 | 182d | 2012-03-09 | no — right-censored |

182 days from 2011-06-09 is the longest honest horizon available. Anything beyond it labels customers as churned because the dataset stops, not because they left. `labels.build_churn_labels` raises rather than allowing it; `sql/03_data_quality_checks.sql` raises the equivalent exception.

A shorter horizon (90 days) was considered. It produces a 64% churn rate, because ordering gaps of 90+ days are common for this retailer. Six months separates genuine lapse from a normal gap more cleanly.

### Cohort: active within 365 days before the snapshot

4,335 of 5,878 identifiable customers. Excluded customers last ordered over a year before the snapshot — they are already gone, predicting it is trivial, and no retention campaign would target them. Including them would inflate ROC-AUC while making the model less useful.

---

## 2. Why the original label was wrong

The first version defined:

```sql
churn_flag = CASE WHEN recency >= PERCENTILE_CONT(0.70) WITHIN GROUP (ORDER BY recency)
                  THEN 1 ELSE 0 END
```

Three separate problems:

**It is circular.** The target is a threshold on `recency`, a model input. `recency_days` alone achieves ROC-AUC **1.000** against this label.

**Removing `recency` does not help.** Both `recency` and `tenure_days` were measured from one fixed date, so `tenure ≈ recency + active span`. With `recency` dropped, the models still reached 0.990. This is why `tenure_days` emerged as the top "churn driver" at 0.43 importance — a result with no business meaning that should have prompted a second look.

**It fixes the churn rate by construction.** A 70th-percentile cut guarantees exactly 30% churn whatever the data says. The actual rate is 42.9%.

**How it is prevented now:**

| Guard | Location |
|---|---|
| No feature may correlate >0.80 with the target | `tests/test_pipeline.py` |
| Deleting post-snapshot transactions must not change any feature | `tests/test_pipeline.py` |
| Feature window asserted below the snapshot | `src/features.py` |
| PostgreSQL exception on high feature–label correlation | `sql/06_modeling_dataset.sql` |
| Horizon past the data end raises | `src/labels.py`, `sql/03_data_quality_checks.sql` |

---

## 3. Cleaning

Two cleaned tables, because one cannot serve both purposes.

| Table | Contents | Used for |
|---|---|---|
| `sales_lines` | completed purchases only | every spend, frequency, recency feature |
| `all_lines` | purchases **and** cancellations/returns | return-behaviour features only |

The original pipeline computed `return_rate` from a table that had already excluded cancellations — the numerator was filtered out before being counted.

**Rows without `customer_id` are dropped** (22.8%). They cannot be tracked over time. This is a coverage limitation, not a cleaning win, and it is stated in the README rather than buried.

**Non-product stock codes** (`POST`, `M`, `ADJUST`, `BANK CHARGES`) are left in. They are ~0.3% of lines. Profiled in notebook 01 so the decision is visible.

---

## 4. Features

20 features, all strictly pre-snapshot.

| Group | Features |
|---|---|
| RFM | `recency_days`, `frequency`, `monetary` |
| Relationship shape | `tenure_days`, `avg_order_value`, `product_diversity`, `avg_basket_size`, `active_months` |
| Rhythm | `avg_days_between_purchases`, `std_days_between_purchases`, `recency_vs_typical_gap` |
| Momentum | `orders_last_90d`, `orders_prev_90d`, `order_trend_90d`, `spend_last_90d`, `spend_share_last_90d` |
| Returns | `return_count`, `return_rate`, `has_returned` |
| Geography | `is_uk` |

### Three decisions worth recording

**Gaps are measured between distinct order *dates*, not transaction lines.** The original SQL used `LAG` over transaction lines, so a 40-line invoice contributed 39 gaps of zero days and dragged nearly every customer's average gap toward zero. `test_gaps_are_measured_between_order_dates_not_lines` asserts the median stays above 1 day.

**`recency_vs_typical_gap` normalises recency by the customer's own cadence.** Sixty days of silence means nothing for an annual buyer and is alarming for a weekly one. Raw recency cannot express that. Validated independently in `sql/07_analysis_queries.sql`: customers on schedule churn at 25.5%, those overdue at 55%+.

**Single-order customers get `tenure_days` as their gap, not an imputed median.** They have no observable rhythm. Median imputation would invent one; tenure states the truth — this is how long they have been a customer without ordering again.

### A feature that is not a feature

`expected_6m_revenue` exists only for the campaign ROI calculation and is excluded from `FEATURE_COLUMNS`. Recent spend cannot serve as the value proxy: a customer about to churn has near-zero recent spend *by definition*, which prices every at-risk customer at nothing. Historical daily spend rate projected forward is used instead.

---

## 5. Modelling

Logistic Regression (interpretable baseline), Random Forest, Gradient Boosting. All within 0.01 AUC — the signal is in the features, not the algorithm.

**Imputation and scaling live inside the pipeline**, so they are fitted within each CV fold. Fitting a scaler on the full dataset before splitting is a quieter version of the same leakage problem this project exists to fix.

**`class_weight="balanced"`** rather than resampling. At 42.9% the imbalance is mild.

### Validation, in increasing order of strictness

| Method | Result |
|---|---|
| Single 75/25 split | 0.803 |
| 5-fold cross-validation | 0.784 ± 0.026 |
| Out-of-fold over all 4,335 customers | 0.791 |
| **Out-of-time: train Mar snapshot, score Jun** | **0.793** |

Out-of-time is the one that matters. A leaking model collapses under it, because the leak is specific to the period it was fitted on.

### Baselines

Reported alongside, because a model that does not beat the no-model rule is not worth deploying:

| Approach | ROC-AUC |
|---|---|
| Rank by recency (one SQL query) | 0.743 |
| **Random Forest** | **0.803** |

Six points of AUC. Real, modest, and defensible — unlike 0.975.

---

## 6. Evaluation

**Permutation importance, not impurity importance.** Impurity importance is biased toward high-cardinality continuous features and would overstate `monetary` and `product_diversity`.

Individual drops are small (largest ≈ 0.011) because the features are correlated. Permutation importance measures *unique* contribution; shuffling `recency_days` alone barely hurts while four related features remain. The ordering is informative, the magnitudes are not additive, and the README says so.

**Calibration is checked** because the campaign arithmetic multiplies predicted probabilities by money. Scores that rank correctly but are miscalibrated would invalidate it. Brier 0.180 against an uninformative 0.245.

**Lift and campaign tables use out-of-fold predictions** over all 4,335 customers. A 25% test split gives ~108 customers per decile, where observed rates move several points on sample size alone.

**Cost sensitivity is reported in full.** At £5 per contact, contacting everyone is also profitable — the model improves efficiency rather than creating the business case. That is an uncomfortable finding and it is in the README rather than replaced by the most flattering cell.

---

## 7. SQL and Python parity

Both implementations are written independently and produce identical output: 4,335 rows, every feature agreeing to within rounding. `test_matches_sql_output_if_present` enforces it.

This caught a real bug. Python computed recency from raw timestamps (`snapshot - last_purchase`), which floored a purchase made at 14:30 the previous day to **0 days** of recency. SQL used date arithmetic and returned 1. Every row was off by one, and the error propagated into `tenure_days`, `avg_days_between_purchases` and `expected_6m_revenue`. Both now use whole calendar days.

---

## 8. Segmentation

Two segmentations are produced because they answer to different audiences.

**RFM quintiles** are rule-based and reproducible in a single SQL query. A marketing manager can be told exactly why a customer sits in a segment. Recency is reversed so 5 is the better outcome on every axis - otherwise "R5" means the opposite of "M5" and every reader has to remember which.

**K-means** runs over log1p-transformed, standardised behavioural features. The log matters: monetary and frequency are heavily right-skewed in retail, and K-means minimises squared Euclidean distance, so without it a handful of wholesale accounts dominate every centroid and the result is one cluster of whales plus three of noise.

### Choosing k

Silhouette peaks at **k=3 (0.357)**, against **k=4 (0.312)**. k=4 was chosen anyway.

The difference is small, and k=4 separates *lapsing high value* from *dormant low value* - two groups with different budgets and different actions. A statistical criterion narrows the choice; business utility decides it. The sweep is plotted rather than hidden so the trade-off is auditable.

Cluster names are **derived from centroid positions**, not hard-coded to cluster numbers. K-means label ordering is arbitrary, so a hard-coded mapping would silently reattach the wrong name if the seed or the data changed.

### Validating a segmentation

Both are scored against the forward-looking churn label, which neither ever sees. A segmentation that does not separate customers on future behaviour is decoration.

| | Churn spread (best vs worst segment) | chi-square |
|---|---|---|
| RFM | 59.2pp | 895.3, p < 0.001 |
| K-means (k=4) | 58.7pp | 753.0, p < 0.001 |

---

## 9. Cohort retention

The retention triangle answers a question the churn model cannot: is this a retention problem or an acquisition problem? The model sees one snapshot; cohorts see the whole history.

Two censoring problems are handled explicitly.

**Right-censoring.** A cohort acquired in November 2011 has no observable month 3, because the data ends in December 2011. `unstack(fill_value=0)` would fill those cells with 0% - reporting "nobody came back" where the truth is "nobody has been given the chance to". Every unobservable cell is masked to NaN, excluded from averages, and left blank on the heatmap. `test_fixture_cohort_table_masks_unobservable_months` asserts this cell by cell.

Each offset is therefore averaged over a different number of cohorts (24 at month 1, 13 at month 12), so **columns are not strictly comparable to each other**.

**Left-truncation.** The December 2009 cohort retains far better than any later one (35.3% at month 1 against a 21.2% average). It is not a better cohort - it absorbs every customer already active when the dataset begins, so it is a survivor pool rather than an acquisition cohort. Flagged wherever the chart appears rather than quietly driving a conclusion.

---

## 10. From prediction to experiment

The model is predictive. The campaign claim is causal, and no amount of held-out accuracy establishes it: the £52,213 figure rests on an assumed 10% save rate, which is doing more work than the model.

`docs/EXPERIMENT_DESIGN.md` specifies the RCT that would replace the assumption, and `src/experiment.py` sizes it from the actual customer base. The result is uncomfortable and worth stating: the eligible population of 2,937 supports a minimum detectable effect of **5.1pp**, while real retention campaigns typically move retention by 2-5pp. A single test would be underpowered for the effect it is looking for.

Sample-size formulas are hand-written and verified against `statsmodels.stats.power` in the test suite, because a power analysis nobody checked is a number rather than an argument.

---

## 11. Backtesting and drift

A single snapshot answers "does this model work?". It does not answer the question anyone operating it has: *does it still work next month?* `src/backtest.py` rebuilds the entire pipeline at every monthly snapshot the data supports and evaluates two ways.

**Refit** retrains at each snapshot and scores it out-of-fold. Measures whether the approach is stable period to period. Result: ROC-AUC 0.780-0.796 across 7 snapshots - remarkably flat.

**Walk-forward** trains at one snapshot and scores a later one with no refitting. This is the deployment case, and it has a trap.

### The overlapping-window trap

"Train on an earlier snapshot" is not sufficient to make a test out-of-time. The training snapshot's *outcome window* must close before the scoring snapshot opens, or the two labels describe overlapping stretches of calendar time and the model has partly seen the answer.

Consecutive monthly snapshots at a 182-day horizon overlap by **151 of 182 days (83%)**. Measured effect:

| | Median ROC-AUC |
|---|---|
| Walk-forward, non-overlapping windows | 0.786 |
| Walk-forward, overlapping windows | 0.809 |
| **Inflation** | **+0.024** |

This project made that mistake. The out-of-time figure was originally produced by training at 2011-03-09 (window closing 2011-09-07) and scoring 2011-06-09 - a 90-day overlap - and reported 0.793. The clean pair trains at 2010-12-01, whose window closes 2011-06-01, and gives **0.784**. `test_out_of_time_windows_do_not_overlap` fails the build if the configured pair ever overlaps again.

The 182-day horizon admits only one clean pair, so the backtest is also run at a 90-day horizon, which yields seven. Both agree: median 0.785-0.786.

### What moves and what does not

**The churn rate is not a stable quantity.** Across 7 snapshots it ranges 43.2% to 52.3%, and that movement correlates **-0.99** with how much of each outcome window falls in the September-November peak. The headline 42.9% comes from the most favourable window available. It is a property of the measurement, not of the business, and it should never be tracked as a month-over-month KPI without seasonal adjustment.

**Discrimination and calibration fail independently.** A model trained in December and applied in June still ranks customers correctly (AUC 0.784) while over-predicting churn by **7.1 percentage points**. Ranking is unaffected. The campaign arithmetic is not, because it multiplies predicted probabilities by money - a 7pp over-prediction inflates expected revenue at risk by roughly a sixth. `src/score.py` applies a base-rate correction on every run: deliberately blunt, because it fixes the level without touching the ordering and is auditable, which a refitted calibration curve on unlabelled data would not be.

**Feature drift** is reported as Population Stability Index against the first snapshot, with the conventional 0.10 / 0.25 thresholds. Bin edges come from the reference period's quantiles and empty bins are floored, so PSI cannot run to infinity on a sparse bucket.

---

## 12. Operating it

`src/score.py` is the entrypoint a scheduled job calls. It differs from `run_pipeline` in three ways that only matter in operation:

1. It trains on a past snapshot and scores the current one. Out-of-fold performance is an evaluation device and is not available at scoring time.
2. It selects the training snapshot by the non-overlap rule above, and refuses to run when the history behind the scoring date is too short to satisfy it.
3. It recalibrates the base rate by default, for the reason in §11.

The output column is named `segment_playbook`, not `recommended_action`. The segment rule says *how* to approach a customer; `priority_rank` says *whether* to call them. The two disagree - a Hibernating customer whose segment rule reads "deprioritise" can still carry enough revenue to rank sixth - and when they do, the ranking wins. The original name invited someone to filter the list by it and silently drop the exceptions.

The `refresh-scores` workflow runs the job and **fails** if the training and scoring windows overlap. With a fixed historical extract a scheduled run produces the same output every month; the schedule demonstrates the operating pattern, and the manual input scores a different date.

---

## 13. Known limitations

| Limitation | Effect |
|---|---|
| 22.8% of transactions are anonymous | A fifth of the business is invisible to the model |
| Single snapshot | One season only; multiple snapshots would generalise better |
| Inactivity-based churn | A customer returning on day 183 is mislabelled |
| Predicts churn, not persuadability | Some high-risk customers leave regardless; offers are wasted on them — an uplift problem |
| Campaign figures rest on stated assumptions | Contact cost, 10% save rate and value proxy are editable in `config.py`; sensitivity table shows how conclusions move |
| 2010–2011 UK gift retailer | Behaviour will not transfer unchanged to other categories |
