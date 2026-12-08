# Power BI build spec

A page-by-page specification for rebuilding `churn_dashboard.pbix`. Everything here is buildable in an hour from the CSVs the pipeline writes.

The current `.pbix` is a single untitled page with five unlabelled visuals. This replaces it.

> The interactive version of this dashboard already exists at [`index.html`](index.html) — built by `python -m src.build_dashboard`, deployed by GitHub Pages, no Power BI needed. Rebuild the `.pbix` if you want Power BI on the CV; the HTML one is what people will actually click.

---

## Data model

Load these as separate tables. **Do not** load `data/raw/` — it is 97 MB and nothing on these pages needs row-level transactions.

| Table | Source | Rows | Role |
|---|---|---|---|
| `Customers` | `data/processed/churn_scored_customers.csv` | 4,335 | Fact table |
| `Segments` | `data/processed/customer_segments.csv` | 4,335 | Dimension |
| `SegmentProfile` | `reports/segment_profile_rfm.csv` | 6 | Pre-aggregated |
| `Personas` | `reports/segment_profile_kmeans.csv` | 4 | Pre-aggregated |
| `DecileLift` | `reports/decile_lift.csv` | 10 | Pre-aggregated |
| `CampaignValue` | `reports/campaign_value.csv` | 11 | Pre-aggregated |
| `CohortRetention` | `reports/cohort_retention.csv` | 25 | Needs unpivoting |
| `Actions` | `reports/segment_actions.csv` | 6 | Lookup |

### Relationships
- `Customers[customer_id]` → `Segments[customer_id]` — one-to-one, single direction
- `Segments[rfm_segment]` → `SegmentProfile[rfm_segment]` — many-to-one
- `Segments[rfm_segment]` → `Actions[segment]` — many-to-one

### Power Query steps

**`CohortRetention`** — unpivot so it can drive a matrix:
```
= Table.UnpivotOtherColumns(Source, {"cohort"}, "MonthOffset", "RetentionPct")
```
Then set `MonthOffset` to Whole Number and **remove rows where `RetentionPct` is null**. Those nulls are months the data cannot observe yet — leave them in and Power BI renders them as 0%, which reports right-censoring as churn. This is the same bug the Python version guards against in `src/cohorts.py`.

**`Customers`** — add a risk band column:
```
RiskBand = if [churn_probability] >= 0.65 then "High"
           else if [churn_probability] >= 0.35 then "Medium"
           else "Low"
```
Sort it with a `RiskBandOrder` column (High = 1, Medium = 2, Low = 3) and set *Sort by column*, or it alphabetises to High/Low/Medium.

---

## Measures

```dax
Customers = COUNTROWS ( Customers )

Churned = CALCULATE ( COUNTROWS ( Customers ), Customers[churn_flag] = 1 )

Churn Rate = DIVIDE ( [Churned], [Customers] )

Avg Risk = AVERAGE ( Customers[churn_probability] )

Expected Revenue = SUM ( Customers[expected_6m_revenue] )

-- The headline measure. Churn probability times what the customer is worth:
-- the quantity the campaign should be ranked on, not probability alone.
Revenue at Risk =
SUMX ( Customers, Customers[churn_probability] * Customers[expected_6m_revenue] )

Revenue at Risk % =
DIVIDE ( [Revenue at Risk], CALCULATE ( [Revenue at Risk], ALL ( Customers ) ) )

-- Lift against the overall churn rate, for the decile chart.
Churn Lift =
DIVIDE ( [Churn Rate], CALCULATE ( [Churn Rate], ALL ( Customers ) ) )

-- Campaign economics, driven by what-if parameters (below).
Campaign Cost = [Customers] * [Contact Cost Value]

Expected Retained =
SUMX (
    FILTER ( Customers, Customers[churn_flag] = 1 ),
    Customers[expected_6m_revenue] * [Save Rate Value]
)

Net Campaign Value = [Expected Retained] - [Campaign Cost]

Campaign ROI = DIVIDE ( [Net Campaign Value], [Campaign Cost] )

-- Label that reads as a sentence in a card visual.
Verdict =
VAR Net = [Net Campaign Value]
RETURN
    IF (
        Net > 0,
        "Profitable: " & FORMAT ( Net, "£#,##0" ) & " net",
        "Loses " & FORMAT ( ABS ( Net ), "£#,##0" )
    )
```

### What-if parameters
*Modeling → New parameter → Numeric range.* These are what make the page interactive rather than a static report.

| Parameter | Min | Max | Step | Default |
|---|---|---|---|---|
| `Contact Cost` | 1 | 60 | 1 | 5 |
| `Save Rate` | 0.02 | 0.40 | 0.01 | 0.10 |

Both generate a `[... Value]` measure automatically; the measures above reference them.

---

## Page 1 — Executive summary

**Title:** `Customer Churn — Executive Summary`
**Subtitle textbox:** `Snapshot 2011-06-09 · outcome window to 2011-12-08 · Random Forest · out-of-time AUC 0.793`

| Position | Visual | Fields | Notes |
|---|---|---|---|
| Top row | 5 × Card | `[Customers]`, `[Churn Rate]`, `[Revenue at Risk]`, `[Avg Risk]`, static `0.803` | Format Churn Rate as % with 1 decimal; Revenue at Risk as `£#,##0,,.0"M"` |
| Left, mid | Clustered column | Axis `DecileLift[decile]`, value `DecileLift[actual_churn_rate]` | Add a constant line at 0.4288 labelled *Average*. Sort axis ascending by decile — Power BI defaults to sorting by value, which destroys the whole point |
| Right, mid | Scatter | X `churn_probability`, Y `expected_6m_revenue`, details `customer_id` | Set Y axis to **logarithmic**. Without it, the wholesale accounts flatten everything else onto the floor |
| Bottom left | Clustered bar | Axis `rfm_segment`, value `[Revenue at Risk]` | Sort descending |
| Bottom right | Matrix | Rows `rfm_segment`, values `[Customers]`, `[Churn Rate]`, `[Revenue at Risk]` | Conditional formatting: data bars on Revenue at Risk |

**Slicers (top, horizontal):** `RiskBand`, `rfm_segment`, `persona`.

---

## Page 2 — Campaign simulator

**Title:** `How deep should the campaign go?`

| Position | Visual | Fields |
|---|---|---|
| Left | Slider × 2 | `Contact Cost`, `Save Rate` what-if parameters |
| Left, below | Card | `[Verdict]` |
| Left, below | 3 × Card | `[Campaign Cost]`, `[Expected Retained]`, `[Campaign ROI]` |
| Centre | Line | Axis `CampaignValue[targeted_pct]`, value `CampaignValue[net_value]` |
| Right | Table | `CampaignValue` — depth, customers contacted, churners reached %, net value, ROI |

Add a textbox stating the assumptions in words:

> Contacting one customer costs £X. Y% of genuinely-churning customers who are contacted are retained. A retained customer is worth their projected next-six-months revenue. These are assumptions, not findings — see `docs/EXPERIMENT_DESIGN.md` for how the save rate would actually be measured.

A simulator without its assumptions on screen invites people to quote the output as fact.

---

## Page 3 — Segments and cohorts

| Position | Visual | Fields | Notes |
|---|---|---|---|
| Top left | Scatter | X `churn_rate`, Y `pct_of_revenue`, size `customers`, details `rfm_segment` | The four-quadrant segment view |
| Top right | Matrix | Rows `cohort`, columns `MonthOffset`, values `AVERAGE(RetentionPct)` | **Background colour → conditional formatting → diverging off**, single blue gradient. Blank cells must stay blank |
| Bottom | Table | `Actions` — segment, action, rationale | Word wrap on |

Textbox under the cohort matrix:

> Blank cells are months the data cannot yet observe, not zero retention. The December 2009 row is inflated — it absorbs every customer already active when the dataset begins.

---

## Page 4 — Priority call list

Single table visual, sorted descending by `[Revenue at Risk]`:

`customer_id`, `rfm_segment`, `RiskBand`, `churn_probability`, `expected_6m_revenue`, `[Revenue at Risk]`, `recency_days`, `frequency`

- Conditional formatting: data bars on Revenue at Risk, background colour on RiskBand (High red, Medium amber, Low green)
- Top N filter: 100
- Slicers: `RiskBand`, `rfm_segment`
- Enable *Export data* so the list can go to the campaign tool

Textbox:

> Ranked by expected revenue at risk, not by churn probability. The highest-probability customers are frequently the least valuable — risk and value correlate at −0.82 — so a probability-ranked list sends the budget at the cheapest customers to lose.

---

## Before you call it done

- [ ] Every page has a title; every visual has a title that states what it shows
- [ ] All currency formatted `£#,##0`; all rates as % with 1 decimal
- [ ] Decile axis sorted by decile, not by value
- [ ] Scatter Y axis logarithmic
- [ ] Cohort matrix blanks render blank, not 0%
- [ ] Assumptions textbox present on the simulator page
- [ ] Theme set to a single accent colour — the project's figures use `#257de0`
- [ ] Export a PNG of page 1 to `dashboard/screenshots/` and reference it in the README
