# Stakeholder brief

> **This is a scenario.** The transaction data is real (UCI Online Retail II, a
> UK online gift retailer, 2009–2011). The company, the people and the request
> below are invented, to frame the analysis the way it would actually arrive —
> as a vague ask from someone who is not an analyst. Nothing here describes a
> real organisation.

---

## The request, as received

**From:** Head of CRM
**To:** Data & Analytics
**Subject:** customer drop-off — can you look into this?

> Hi,
>
> Finance flagged that repeat revenue is softer than last year and the board
> wants an answer by the end of the month. My read is we're losing customers
> faster than we're replacing them but I can't prove it.
>
> Can you pull together an analysis of our churn? Ideally I want to know who's
> about to leave so we can get a win-back campaign out before Christmas. We've
> got budget for maybe a few thousand contacts.
>
> Also — the board will ask how much this is costing us, so a number on that
> would help.
>
> Thanks

---

## What is wrong with this brief

Writing this section is the job. Taking the brief literally produces a churn
model nobody uses.

**1. "Churn" is undefined.** There is no subscription and no cancellation
event. A customer who has not ordered in 90 days might be gone, or might be
an annual buyer in month four of a normal cycle. The analysis has to *choose*
a definition, and the choice determines the answer. See
[`METHODOLOGY.md`](METHODOLOGY.md) §1.

**2. The diagnosis is assumed, not established.** "We're losing customers
faster than we're replacing them" is a hypothesis. Retention and acquisition
are separable, and a churn model cannot tell them apart — it sees one snapshot.
Cohort analysis can. If the problem is acquisition quality, a win-back
campaign is the wrong intervention entirely.

**3. "Who's about to leave" is the wrong target.** The useful question is
*where is revenue most likely to be lost*. Those are different lists, and in
this data they are almost disjoint — risk and customer value correlate at
−0.82. A campaign built on the first list spends the budget on the cheapest
customers to lose.

**4. "How much is it costing us" cannot be answered observationally.**
Revenue attached to churning customers is not revenue a campaign would
recover. That gap is the save rate, it is a causal quantity, and no amount of
historical data yields it. It needs an experiment.

**5. The deadline and the horizon conflict.** A six-month churn definition
cannot be validated before the end of the month. What can be delivered on
that timeline is a model validated on history plus a targeting list — not
evidence the campaign works.

---

## Reframed scope

What was agreed instead of the brief as written:

| Question | Method | Deliverable |
|---|---|---|
| Is this a retention or an acquisition problem? | Monthly cohort retention | Retention triangle |
| Which customers are at risk, and is that predictable at all? | Churn model with forward-looking label, validated out-of-time | ROC-AUC and lift against a no-model baseline |
| Where is revenue most likely to be lost? | Risk × value ranking | Prioritised call list |
| How deep should the campaign go? | Cost-sensitivity analysis | Targeting depth by contact cost |
| What would it actually save? | **Not answerable from this data** | An experiment design instead |

### Explicitly out of scope

- Any claim about campaign effectiveness. The ROI figures are expected values
  under stated assumptions, not forecasts. See
  [`EXPERIMENT_DESIGN.md`](EXPERIMENT_DESIGN.md).
- Customers without an account. 22.8% of transactions are guest checkouts and
  cannot be tracked over time — roughly a fifth of the business is invisible
  to all of this, and that limitation does not go away with better modelling.
- Why customers leave. This predicts departure; it does not explain it.
  Attribution needs survey or support-ticket data the warehouse does not hold.

### What the stakeholder should be told up front

The deliverable will rank customers by expected revenue at risk and say how
deep to go for a given contact cost. It will not say the campaign works.
Answering that needs a holdout group, and the first decision to make is
whether we are willing to run one.

→ The answer that came back: [`READOUT.md`](READOUT.md)
