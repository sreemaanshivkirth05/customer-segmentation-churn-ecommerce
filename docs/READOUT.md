# Readout — customer churn and retention targeting

> **Scenario document.** Written as the memo that would go back to the Head of
> CRM who sent [`BRIEF.md`](BRIEF.md). The data and every figure are real; the
> audience is invented.

**To:** Head of CRM · **From:** Data & Analytics · **Re:** customer drop-off

---

## In one paragraph

Churn is real and predictable, but it is not the problem you described, and the
campaign you asked for would be aimed at the wrong people. The customers most
likely to leave are the ones worth least — risk and value correlate at −0.82 —
so a list ranked by churn probability spends the budget on the cheapest
customers to lose. Ranking by *expected revenue at risk* instead retains about
**4.9× more revenue for the same spend**. I can give you that list today. I
cannot tell you what the campaign will save, and I would push back on anyone
who claims they can without running a holdout.

---

## 1. Retention problem or acquisition problem?

**Both, and retention is the one you can act on this quarter.**

Month-1 retention averages **21.2%** across 24 monthly cohorts and settles
around **17.8%** by month 6. There is no collapse — later cohorts behave much
like earlier ones. What there *is*, is a business where four in five new
customers never come back, which is a structural feature rather than a recent
deterioration.

One caveat worth stating because it would otherwise look like good news: the
December 2009 cohort retains far better than any other (35.3% at month 1).
That is an artefact — it absorbs every customer already active when our data
begins, so it is a survivor pool, not an acquisition cohort. Ignore that row.

**Implication:** a win-back campaign treats the symptom. The larger prize is
second-purchase conversion, which is out of scope here but worth a separate
piece of work.

## 2. Can we predict who leaves?

**Yes, modestly, and it holds up over time.**

| | |
|---|---|
| Model | Random Forest on 20 behavioural features |
| ROC-AUC | **0.803** held-out |
| Out-of-time (trained Dec, scored Jun, no window overlap) | **0.784** |
| Across 7 monthly snapshots | 0.780 – 0.796 |
| A no-model rule, ranking by recency alone | 0.743 |

The honest framing: the model beats "sort by days since last order" by about
six points of AUC. That is real and worth having, but recency alone is already
most of the signal, and anyone claiming a churn model is transformative here is
overselling it.

The top-risk decile churns at **77.7%** against a **42.9%** base rate — a 1.8×
lift. Contacting the riskiest 30% of customers reaches **half** of everyone who
actually leaves.

## 3. The finding that changes the campaign

**Your riskiest customers are your least valuable ones.**

The top risk decile holds **1.0%** of expected future revenue. The safest decile
holds **45%**. Ranking a retention budget by churn probability therefore sends
it almost exactly where the money is not.

With an identical budget of 867 contacts:

| How the list is ranked | Churners reached | Expected revenue retained |
|---|---|---|
| Churn probability | 633 | £10,589 |
| Customer value | 120 | £37,596 |
| **Probability × value** | 362 | **£52,213** |

Fewer churners contacted, nearly five times the revenue protected. The call
list I am handing over is sorted this way.

**Practical consequence:** do not let anyone filter that list by "high risk
band". In the delivered call list only **4 of the top 25 rows** sit in the High
band — a high-risk filter would discard the other **21**. Customer 18102 is the
clearest case: a 5.0% churn probability against £130,178 of expected revenue,
ranked 8th, and dropped by that filter.

*(Figures from `data/processed/call_list_2011-06-09.csv`, produced by
`python -m src.score`. The evaluation file `churn_scored_customers.csv` scores
the same customers out-of-fold rather than from a past-trained model, so its
probabilities and ranks differ slightly. The call list is the operational
artefact.)*

## 4. How deep should the campaign go?

It depends almost entirely on what a contact costs, and the answer is not
flattering to the model:

| Cost per contact | Optimal depth | Value of ranking vs contacting everyone |
|---|---|---|
| £2 – £5 | everyone | **nothing** |
| £10 | top 90% | £1.4k |
| £20 | top 80% | £9.3k |
| £30 | top 10% | £21.9k (blanket contact loses money) |

**At £5 a contact, you do not need us — mail everyone.** The targeting earns its
keep when contact is expensive or capacity is limited: an outbound call, a
hand-written note, a real discount. For an automated email, it mostly does not.

I would rather tell you that now than have it surface after the campaign.

## 5. What I cannot tell you

**What the campaign will save.** Every pound figure above assumes 10% of
contacted churners are retained. That number is not measured — it is an input.
If the true rate is 2%, the campaign loses money at any contact cost above
about £4.

Revenue attached to churning customers is not revenue a campaign recovers. The
difference is causal and no amount of historical data closes it.

[`EXPERIMENT_DESIGN.md`](EXPERIMENT_DESIGN.md) specifies the test that would.
The uncomfortable part: our eligible population of 2,937 supports a **minimum
detectable effect of 5.1 percentage points**, while published retention
campaigns typically move retention by 2–5pp. **A single test would probably be
underpowered for the effect we are looking for.** The document works through
the options — pooling monthly cohorts, variance reduction, accepting a pilot
read at α = 0.10.

## 6. Two things that will bite us in operation

**The churn rate is not a stable number.** Measured across 7 snapshots it ranges
from **43.2% to 52.3%**, and that movement is almost entirely explained by how
much of each measurement window falls in the September–November peak
(correlation **−0.99**). The 42.9% I quote above is from the most favourable
window available. **Do not let anyone track "churn rate" month over month as a
KPI** — they will be reading seasonality and calling it performance.

**The model's ranking survives time; its probabilities do not.** A model trained
in December and applied in June still ranks customers correctly (AUC 0.784) but
over-predicts churn by **7.1 percentage points**. Ranking is unaffected. The ROI
arithmetic is not, because it multiplies those probabilities by money. The
scoring job recalibrates the base rate on every run; if someone takes the model
elsewhere, they need to know this.

---

## Recommendation

1. **Run the list, ranked by expected revenue at risk.** Top 500 is a sensible
   first wave at the budget described.
2. **Hold back a randomised control group**, even for the first wave. Without
   it the campaign cannot be evaluated and we will be having this conversation
   again next year with no more evidence.
3. **Do not report churn rate as a monthly KPI** without seasonal adjustment.
4. **Treat second-purchase conversion as the larger opportunity.** Four in five
   new customers never return; that is a bigger number than anything in the
   win-back list.

**What I need from you:** a decision on the holdout. Everything else is ready.

---

*Supporting detail: [`METHODOLOGY.md`](METHODOLOGY.md) for design decisions,
[`EXPERIMENT_DESIGN.md`](EXPERIMENT_DESIGN.md) for the test, `reports/` for the
underlying tables, and the [live dashboard](https://sreemaanshivkirth05.github.io/customer-segmentation-churn-ecommerce/)
for the interactive version.*
