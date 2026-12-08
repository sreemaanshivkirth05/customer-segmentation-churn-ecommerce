# Retention Experiment Design

A pre-registered plan for testing whether the model's targeting actually saves customers.

Run `python -m src.experiment` to reproduce every number below.

---

## 1. Why this document exists

The model predicts **who is likely to churn**. The campaign analysis assumes that contacting those customers **causes** some of them to stay. Those are different claims, and nothing in the dataset can settle the second one.

The £52,213 "expected revenue retained" figure in the README rests on an assumed 10% save rate. That assumption is doing more work than the model is. An experiment is the only way to replace it with a measurement.

This matters practically: if the true save rate is 2%, the campaign loses money at any contact cost above about £4, and the correct decision is not to run it.

---

## 2. Hypotheses

**H₁ (does outreach work at all?)**
Contacting at-risk customers increases 182-day retention relative to no contact.

**H₂ (does the ranking matter?)**
Ranking by **expected revenue at risk** (`churn_probability × expected_6m_revenue`) retains more *revenue* than ranking by churn probability alone, at equal contact volume.

H₂ is the one worth running. H₁ is table stakes; H₂ tests the project's central finding — that the riskiest customers are the least valuable ones (ρ = −0.82), so a risk-ranked campaign misspends the budget.

---

## 3. Design

| | |
|---|---|
| Type | Randomised controlled trial, three arms, parallel |
| Unit of randomisation | Customer |
| Assignment | Deterministic hash of `customer_id` + experiment salt, so assignment is stable across re-runs and reproducible from the data alone |
| Allocation | 1 : 1 : 1 |
| Eligibility | `churn_probability ≥ 0.35` at the snapshot — **2,937 customers** |
| Duration | 182 days after contact, matching the model's outcome window |
| Blinding | Customers unaware; analyst blinded to arm labels until the analysis plan is frozen |

### Arms

| Arm | Treatment | Purpose |
|---|---|---|
| **A — Holdout** | No contact | Counterfactual. Without it, "we contacted 1,000 customers and 40% stayed" means nothing |
| **B — Risk-ranked** | Top *n* by `churn_probability` | What a standard churn model delivers |
| **C — Risk × value** | Top *n* by `churn_probability × expected_6m_revenue` | This project's recommendation |

B and C receive an identical offer through an identical channel. **The only difference is who is selected.** If the offer differed too, a difference in outcome could not be attributed to the targeting.

Overlap between B and C is expected and is fine — a customer selected by both criteria is assigned to one arm only, by their hash, and the comparison remains between the two *selection policies*, not between disjoint customer types.

---

## 4. Metrics

### Primary
**182-day retention rate** — share of contacted customers placing ≥1 order in the 182 days after contact. Binary, matches the model's label definition exactly, and is the metric the power analysis is built on.

### Secondary
- **Revenue per customer** over 182 days (the metric the business actually cares about; see the variance problem in §5)
- **Orders per customer**
- **Offer redemption rate** — separates "never saw it" from "saw it and ignored it"

### Guardrails — any breach stops the test
| Guardrail | Threshold |
|---|---|
| Unsubscribe rate in B/C vs A | +1.0pp |
| Complaint rate | +0.5pp |
| Margin per retained customer | no more than 15% below baseline (a discount deep enough to retain unprofitably is not a win) |
| Cannibalisation: redemption by customers who would have bought anyway | monitored via A, flagged above 40% |

That last guardrail is the expensive failure mode. If most redeemers would have purchased regardless, the campaign is paying customers to do what they were already going to do — and only the holdout can reveal it.

---

## 5. Power analysis

Baseline retention among eligible customers: **40.7%**. Two-sided, α = 0.05, power = 0.80.

| Absolute lift | Relative lift | Needed per arm | Needed total | Available? |
|---|---|---|---|---|
| +2.0pp | +4.9% | 9,541 | 19,082 | **no** |
| +3.0pp | +7.4% | 4,254 | 8,508 | **no** |
| +5.0pp | +12.3% | 1,540 | 3,080 | **no** |
| +8.0pp | +19.6% | 606 | 1,212 | yes |
| +10.0pp | +24.6% | 389 | 778 | yes |

**With the whole eligible population split two ways (1,468 per arm), the minimum detectable effect is 5.12pp — a 12.6% relative lift.**

### The uncomfortable conclusion

Published retention campaigns typically move retention by **2–5pp**. This customer base cannot detect that in a single test. A null result would be uninformative: absence of evidence, not evidence of absence.

That is a finding, not a blocker, and it should be known *before* the campaign rather than after.

The revenue metric is worse. Revenue per eligible customer has mean £490 and standard deviation £1,279 — a coefficient of variation of 2.6. Detecting a 10% revenue change needs **10,678 customers per arm**, roughly seven times the available population. Revenue is therefore a *descriptive* secondary metric here, not one the test can rule on.

### What to do about it

1. **Pool snapshots.** Re-run the selection monthly and accumulate. Six monthly cohorts reach ~8,800 per arm, enough for a 2pp effect. Costs six months.
2. **Run the three-arm test as two tests.** H₁ (A vs B+C pooled) gets 1,958 treated against 979 control; H₂ (B vs C) is powered only for large differences. Prioritise H₁ first.
3. **Reduce variance with CUPED** on the revenue metric, using pre-period spend as the covariate. Given the correlation between pre- and post-period spend here, this typically cuts required sample size by 30–50% — the single highest-leverage fix.
4. **Winsorise revenue at the 99th percentile** before testing. A handful of wholesale accounts dominate the variance; one of them landing in a random arm can swing the result entirely.
5. **Accept a higher α (0.10) for a first read**, treating it explicitly as a pilot that informs a properly powered follow-up rather than a ship/no-ship decision.

**Recommendation: run H₁ first as a two-arm test** (contact vs holdout) across the full eligible population, giving an MDE of 5.1pp. If outreach shows no effect at that size, H₂ is moot — there is no effect to allocate better.

---

## 6. Analysis plan — frozen before launch

- **Primary test:** two-proportion z-test, two-sided, α = 0.05.
- **Multiple comparisons:** three arms give three pairwise contrasts. Holm–Bonferroni across the primary metric only. Secondary metrics are reported with confidence intervals and explicitly labelled exploratory — they do not support a ship decision.
- **Revenue:** Winsorised at p99, difference in means with bootstrap CIs (10,000 resamples) rather than a t-test, given the skew.
- **No peeking.** One interim look at the halfway point, for guardrails only, using an O'Brien–Fleming boundary. Guardrail breaches may stop the test; the primary metric may not be read early.
- **Analysis population:** intention-to-treat. Customers assigned to B or C are analysed there whether or not the message was delivered. Analysing only those who opened it would select for engaged customers and bias the result upward — exactly the direction the test exists to guard against.
- **Pre-specified subgroups:** segment (RFM) and risk decile. Two only, declared here, interpreted as hypothesis-generating.

### Decision rules

| Outcome | Action |
|---|---|
| H₁ significant, H₂ not | Roll out contact; keep risk×value ranking on the strength of its economics, flag the ranking question as unresolved |
| H₁ and H₂ both significant | Roll out with risk×value ranking; re-estimate save rate from the observed lift and refresh the ROI model |
| H₁ not significant, guardrails clean | Do not roll out. Re-run powered for 2–3pp via pooled snapshots before concluding outreach does not work |
| Any guardrail breached | Stop. Diagnose before any further test |

---

## 7. Threats to validity

| Threat | Mitigation |
|---|---|
| **Contamination** — holdout customers see the offer via another channel | Suppress the cohort from all other campaigns for the test window; verify with a post-hoc exposure audit |
| **Novelty effect** — the lift is from a new message, not the targeting | 182-day window is long enough for novelty to decay; report retention at 30/90/182 days |
| **Seasonality** — launching before a peak inflates every arm | Randomisation protects the *comparison*; absolute rates are period-specific and should not be quoted outside it |
| **Selection drift** — the model is retrained mid-test | Freeze the model and the scores at launch; version them with the experiment |
| **Holdout cost** — 979 customers deliberately not contacted | Real and should be stated to stakeholders: roughly £2k of foregone expected revenue, against a campaign whose annualised value is being decided |
| **Interference** — customers referring each other | Low risk in this category; not addressed, and noted as an assumption |

---

## 8. What this would cost

At £5 per contact and 1,958 contacted customers: **£9,790**, plus the holdout's opportunity cost.

Against that: the campaign's modelled annual value is in the tens of thousands, and it rests entirely on an unmeasured 10% save rate. The test is cheap relative to the decision it informs — which is the argument to make to whoever signs it off.

---

*Power calculations in `src/experiment.py` are verified against `statsmodels.stats.power.NormalIndPower` in the test suite.*
