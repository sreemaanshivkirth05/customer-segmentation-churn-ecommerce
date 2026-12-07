# Customer Churn Prediction for E-commerce

Predicting which customers will stop buying, using 1.07M transactions from a UK online retailer — and turning that prediction into a targeting decision a retention team can actually run.

**Stack:** PostgreSQL 16 · Python (pandas, scikit-learn) · Power BI
**Data:** [UCI Online Retail II](https://archive.ics.uci.edu/dataset/502/online+retail+ii) — 1,067,371 transaction lines, Dec 2009 – Dec 2011

---

## Results

| | |
|---|---|
| Cohort | 4,335 customers active in the year before the snapshot |
| Churn rate | **42.9%** had not ordered again 182 days later |
| Baseline — rank by recency, no model | ROC-AUC 0.743 |
| **Random Forest** | **ROC-AUC 0.803** · PR-AUC 0.723 · Brier 0.180 |
| Cross-validated (5-fold) | 0.784 ± 0.026 |
| **Out-of-time** (train Mar, score Jun) | **0.793** |
| Top-decile churn rate | **77.7%** vs 42.9% base — **1.8× lift** |
| Churners reached by contacting top 30% | **49.9%** |
| Revenue retained, targeting by risk × value vs risk alone | **4.9×** |

Contacting the riskiest 30% of customers reaches half of everyone who will actually leave — but the riskiest customers turn out to be the least valuable ones, which changes how the campaign should be targeted.

![Executive summary](reports/figures/executive_summary.png)

---

## The finding that matters most

**The first version of this analysis scored ROC-AUC 0.975. It was wrong, and working out why is the most useful thing in this repository.**

The churn label had been defined as:

```sql
churn_flag = CASE WHEN recency >= PERCENTILE_CONT(0.70) WITHIN GROUP (ORDER BY recency)
                  THEN 1 ELSE 0 END
```

computed over the same table that fed the model. The target was a threshold on `recency` — an input column. The model was not predicting churn; it was recovering its own input.

Dropping `recency` from the feature list did not fix it. `recency` and `tenure_days` were both measured from one fixed date, so `tenure ≈ recency + active span` and tenure alone nearly reconstructed the label. That is exactly why tenure ranked as the top "churn driver" at 0.43 importance — an answer that makes no business sense and should have been the clue.

Rebuilt with a label measured from transactions **after** the snapshot, the same pipeline scores **0.803**.

![Leakage comparison](reports/figures/leakage_comparison.png)

| | Circular label | Forward-looking label |
|---|---|---|
| ROC-AUC | 0.990 | **0.803** |
| `recency_days` alone, as sole predictor | **AUC 1.000** | AUC 0.730 |
| Strongest single-feature correlation with target | 0.822 | 0.394 |
| Survives out-of-time validation | — | **yes, 0.793** |

An AUC of 1.000 from one raw feature is the signature of a target that contains no information the feature did not already have.

The leak is now caught automatically rather than by inspection:
- `tests/test_pipeline.py::test_no_feature_reconstructs_the_label` fails the build if any feature correlates above 0.80 with the target
- `tests/test_pipeline.py::test_features_never_see_the_outcome_window` deletes every post-snapshot transaction and asserts that **no feature value changes**
- `sql/06_modeling_dataset.sql` raises a PostgreSQL exception if any feature correlates above 0.95 with the target
- `src/features.py` asserts the feature window never crosses the snapshot, and `src/labels.py` refuses a horizon that runs past the end of the data

---

## How the problem is framed

The whole design rests on splitting the timeline so features and label never touch.

```
|<--------- observation window --------->|<---- outcome window ---->|
 2009-12-01                     2011-06-09                  2011-12-08
         features computed here      ^            label computed here
                                 snapshot
```

- **Features** use only transactions *before* 2011-06-09.
- **Label**: `churn = 1` if the customer placed no order in the **182 days after** the snapshot.
- **Cohort**: customers who bought at least once in the year before the snapshot. Customers who went silent long ago are trivially predictable and are not an audience a retention team can act on.

**Why 182 days is the maximum honest horizon:** the data ends 2011-12-09. `2011-06-09 + 182d = 2011-12-08` — one day inside the data. A longer horizon, or a later snapshot, right-censors the outcome and manufactures churn out of the dataset simply ending. `labels.build_churn_labels` raises an exception rather than allowing it, and notebook 01 shows the arithmetic.

Every date lives in one place: `pipeline_params` in SQL, `src/config.py` in Python.

---

## What predicts churn

![Feature importance](reports/figures/feature_importance.png)

Permutation importance on held-out data, not impurity importance — the latter is biased toward high-cardinality continuous features.

| Signal | Finding |
|---|---|
| `recency_days` | Dominant, as expected |
| `std_days_between_purchases` | **Irregularity predicts churn independently of slowness.** A customer whose rhythm has become erratic is at risk even when their average gap still looks healthy |
| `monetary`, `active_months` | Depth of relationship lowers risk |
| `recency_vs_typical_gap` | Recency normalised by the customer's own cadence — 60 days of silence is nothing for an annual buyer and alarming for a weekly one |
| `return_count`, `return_rate` | **No predictive value.** A reasonable hypothesis the data did not support |

That last row is reported because it was wrong. The earlier README asserted that return behaviour "provides early warning signals of dissatisfaction". In this dataset it does not.

The individual importance values are small (largest ≈ 0.011 AUC) because the features are heavily correlated — permutation importance measures *unique* contribution, so shuffling `recency_days` alone barely hurts when four related features remain. Notebook 02 covers this, including a logistic coefficient on `frequency` that flips sign through suppression.

---

## From prediction to decision

A retention team does not apply a 0.5 cutoff. It has a budget, ranks customers, and works down the list.

![Decile lift](reports/figures/decile_lift.png)

Top decile: 77.7% churn. Bottom decile: 3.2%. The model identifies who is *safe* as confidently as who is at risk — which is what makes it possible to stop spending on them.

### The finding that changes the campaign

**The customers most likely to leave are the ones worth least.** Risk and value correlate at **ρ = −0.82**.

![Risk versus value](reports/figures/risk_vs_value.png)

The riskiest decile — the customers a churn model tells you to rescue first — carries **1.0% of expected future revenue**. The safest decile carries **45%**. Ranking by churn probability alone sends the retention budget at the cheapest customers to lose.

Ranking by **expected revenue at risk** (`churn_probability × expected_6m_revenue`) instead, with the same budget of 867 contacts:

| Strategy | Churners reached | Expected revenue retained |
|---|---|---|
| Risk only | 633 (34.0%) | £10,589 |
| Value only | 120 (6.4%) | £37,596 |
| **Risk × value** | 362 (19.5%) | **£52,213** |

**4.9× more revenue retained for the same spend**, while reaching *fewer* churners. The model that catches the most churners is not the model that saves the most money — which is why `churn_scored_customers.csv` is sorted by `priority_rank`, not by probability.

### Campaign economics

Stated assumptions, not findings: £5 per contact, 10% of contacted churners retained, a retained customer worth their projected next-6-months revenue.

| Contact cost | Optimal depth | Gain from ranking vs contacting everyone |
|---|---|---|
| £2 – £5 | everyone | **nothing** |
| £10 | top 90% | £1.4k |
| £15 | top 80% | £5.0k |
| £20 | top 80% | £9.3k |
| £30 | top 10% | £21.9k (blanket contact loses money) |

**The honest conclusion: at £5 a contact, mass-mailing everyone is also profitable.** The model improves efficiency; it does not create the business case by itself. It earns its keep when contact is expensive or capacity is limited — an outbound call, a hand-written note, a real discount. For a £2 automated email, mostly not.

Reporting the whole surface rather than the single most flattering cell is the point. Full table: [`reports/cost_sensitivity.csv`](reports/cost_sensitivity.csv).

### Where the revenue actually sits

From [`sql/07_analysis_queries.sql`](sql/07_analysis_queries.sql):

- The top 10% of customers generate **60.8% of revenue** — churn risk is highly concentrated.
- The **"at risk — high value"** RFM segment is 294 customers carrying **£425,802** of lifetime spend at a 51% churn rate. That is the list to work first.
- Champions churn at 10.9%; Hibernating customers at 70.8%.
- Customers ordering on schedule churn at 25.5%, against 55%+ once overdue.

---

## Repository

```
├── sql/                         PostgreSQL pipeline, run in order
│   ├── 00_schema.sql            tables + pipeline_params (all dates in one place)
│   ├── 01_load_data.sql         COPY loader with row-count check
│   ├── 02_clean_transactions.sql  two cleaned views: sales vs sales+returns
│   ├── 03_data_quality_checks.sql profiling + assertions that abort on failure
│   ├── 04_customer_features.sql   20 features, strictly pre-snapshot
│   ├── 05_churn_label.sql         forward-looking label
│   ├── 06_modeling_dataset.sql    join + leakage guards + CSV export
│   └── 07_analysis_queries.sql    cohort retention, RFM segments, revenue concentration
├── src/                         Python package
│   ├── config.py                every parameter and date
│   ├── data_prep.py             loading and cleaning
│   ├── features.py              feature engineering (asserts the snapshot boundary)
│   ├── labels.py                churn label + the circular label, for comparison
│   ├── build_dataset.py         features ⋈ label
│   ├── modeling.py              models, baselines, lift, campaign economics
│   ├── plotting.py              figures
│   └── run_pipeline.py          one command, end to end
├── notebooks/
│   ├── 01_data_validation.ipynb   data quality, snapshot choice, the leakage proof
│   └── 02_churn_modeling.ipynb    models, validation, campaign design
├── tests/test_pipeline.py       14 tests, including the leakage regression test
├── reports/                     metrics.json, CSV tables, figures
├── dashboard/                   Power BI file and screenshots
└── docs/METHODOLOGY.md          design decisions and why
```

**The SQL and Python feature pipelines are written independently and produce identical output** — 4,335 rows, every feature agreeing to within rounding. `test_matches_sql_output_if_present` enforces it, so a change to one that is not mirrored in the other fails the suite.

---

## Running it

```bash
git clone https://github.com/sreemaanshivkirth05/customer-segmentation-churn-ecommerce.git
cd customer-segmentation-churn-ecommerce
pip install -r requirements.txt
```

Download `online_retail_II.xlsx` into `data/raw/` ([source](https://archive.ics.uci.edu/dataset/502/online+retail+ii)), then:

```bash
python scripts/prepare_raw_csv.py     # xlsx -> csv, both sheets
python -m src.run_pipeline            # everything: dataset, models, metrics, figures
pytest -q                             # 14 tests
```

Runs in about two minutes. Writes `reports/metrics.json`, the CSV tables and every figure in this README.

<details>
<summary>SQL path (optional — produces the identical dataset)</summary>

```bash
createdb churn
psql -d churn -f sql/00_schema.sql
psql -d churn -f sql/01_load_data.sql          # run from the repo root
psql -d churn -f sql/02_clean_transactions.sql
psql -d churn -f sql/03_data_quality_checks.sql
psql -d churn -f sql/04_customer_features.sql
psql -d churn -f sql/05_churn_label.sql
psql -d churn -f sql/06_modeling_dataset.sql   # exports data/processed/modeling_dataset_sql.csv
psql -d churn -f sql/07_analysis_queries.sql   # business analysis
```

Tested on PostgreSQL 16. `pytest` then verifies the SQL and Python outputs match.
</details>

To re-run at a different point in time, change `snapshot_date` in `pipeline_params` (SQL) or `SNAPSHOT_DATE` in `src/config.py` — nothing else.

---

## Model validation

![ROC curves](reports/figures/roc_curves.png)

Three models within 0.01 AUC of each other, which says the signal is in the features rather than the algorithm. Cross-validated and test scores agree (0.784 vs 0.803), so performance is not an artefact of one split.

**Out-of-time validation is the test that matters.** Fitting on a cohort snapshotted at 2011-03-09 and scoring the 2011-06-09 cohort gives **0.793** against 0.803 in-sample. A leaking model collapses here, because the leak is specific to the period it was fitted on.

![Calibration](reports/figures/calibration.png)

Predicted probabilities track observed rates closely enough to be used as probabilities — which is what licenses the expected-value arithmetic in the campaign section. Brier 0.180 against an uninformative 0.245.

---

## Limitations

- **22.8% of transactions have no customer ID.** Guest checkouts cannot be tracked, so roughly a fifth of the business is invisible to this model. It is a real coverage gap, not a cleaning step.
- **One snapshot.** The model sees a single six-month window. Pooling several snapshots would expose it to more than one season.
- **Churn is defined by inactivity, not cancellation.** A customer who returns on day 183 is labelled churned. The 182-day horizon is forced by the length of the dataset.
- **This predicts who will leave, not who can be persuaded to stay.** Some high-risk customers will go regardless and the offer is wasted on them. That is an uplift modelling problem.
- **Campaign figures rest on stated assumptions** (contact cost, 10% save rate, value proxy), all editable in `src/config.py`. The sensitivity table exists because the conclusion changes with them.

**Next steps:** pool multiple snapshots; survival analysis to model *when* rather than *whether*; an uplift model on top of the risk score.

---

## Dashboard

Power BI file: [`dashboard/churn_dashboard.pbix`](dashboard/). It reads `data/processed/churn_scored_customers.csv`, which `src/run_pipeline.py` writes with one row per customer:

| Column | Use |
|---|---|
| `churn_probability` | predicted risk |
| `expected_6m_revenue` | projected value if retained |
| `expected_revenue_at_risk` | `probability × value` |
| `priority_rank` | **the contact order** — rank on expected revenue at risk |
| `risk_decile`, `risk_band` | slicers |

The summary panel above is generated from the same table by `python -m src.summary_panel`, so the figures in this README can never drift from the numbers the pipeline produced.

---

## Data

Online Retail II, UCI Machine Learning Repository ([Chen, D., 2019](https://doi.org/10.24432/C5CG6D)), CC BY 4.0. Not committed to this repository — see [`data/README.md`](data/README.md).

Licensed under the MIT License.
