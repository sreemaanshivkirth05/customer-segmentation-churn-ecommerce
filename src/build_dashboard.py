"""
Generate the interactive dashboard as one self-contained HTML file.

    python -m src.build_dashboard

Reads the pipeline's outputs and inlines them, so the dashboard can never
show numbers that disagree with reports/metrics.json. Writes
dashboard/index.html, which opens from the filesystem with no server and is
published by GitHub Pages from the same file.

The page is deliberately dependency-free - charts are hand-built SVG. A
dashboard that still renders in five years is worth more in a portfolio than
one pinned to a charting library's CDN.
"""

from __future__ import annotations

import json

import pandas as pd

from . import config

TEMPLATE_PATH = config.ROOT / "dashboard" / "_template.html"
OUTPUT_PATH = config.ROOT / "dashboard" / "index.html"


def _build_payload() -> dict:
    metrics = json.loads((config.REPORTS / "metrics.json").read_text())
    scored = pd.read_csv(config.DATA_PROCESSED / "churn_scored_customers.csv")
    segments = pd.read_csv(config.DATA_PROCESSED / "customer_segments.csv")
    lift = pd.read_csv(config.REPORTS / "decile_lift.csv")
    retention = pd.read_csv(config.REPORTS / "cohort_retention.csv", index_col=0)
    rfm_profile = pd.read_csv(config.REPORTS / "segment_profile_rfm.csv")
    actions = pd.read_csv(config.REPORTS / "segment_actions.csv")

    frame = scored.merge(segments, on="customer_id", how="left")

    rfm_levels = sorted(frame["rfm_segment"].dropna().unique())
    persona_levels = sorted(frame["persona"].dropna().unique())
    rfm_index = {name: i for i, name in enumerate(rfm_levels)}
    persona_index = {name: i for i, name in enumerate(persona_levels)}

    # Compact row encoding keeps the inlined dataset around 200 KB.
    # [id, risk, value, segment, persona, churned, recency, frequency, monetary]
    rows = [
        [
            int(r.customer_id),
            round(float(r.churn_probability), 3),
            round(float(r.expected_6m_revenue)),
            rfm_index.get(r.rfm_segment, -1),
            persona_index.get(r.persona, -1),
            int(r.churn_flag),
            int(r.recency_days),
            int(r.frequency),
            round(float(r.monetary)),
        ]
        for r in frame.itertuples()
    ]

    heat = retention.iloc[:, 1:13]
    return {
        "meta": {
            "snapshot": metrics["snapshot_date"],
            "windowEnd": metrics["outcome_window_end"],
            "customers": metrics["customers"],
            "churnRate": metrics["churn_rate"],
            "bestModel": metrics["best_model"],
            "rocAuc": max(m["test_roc_auc"] for m in metrics["models"]),
            "baselineAuc": metrics["baselines"]["Recency ranking (no model)"]["roc_auc"],
            "ootAuc": metrics["out_of_time"]["roc_auc"],
            "topDecileLift": metrics["top_decile_lift"],
            "riskValueCorr": metrics["risk_value_spearman"],
        },
        "segmentLevels": rfm_levels,
        "personaLevels": persona_levels,
        "rows": rows,
        "lift": lift[["decile", "actual_churn_rate", "lift_vs_average",
                      "cumulative_churners_pct"]].round(4).to_dict(orient="list"),
        "cohort": {
            "index": [str(i) for i in retention.index],
            "columns": [int(c) for c in heat.columns],
            "values": [[None if pd.isna(v) else round(float(v), 1) for v in row]
                       for row in heat.to_numpy()],
        },
        "segmentProfile": rfm_profile[["rfm_segment", "customers", "churn_rate",
                                       "pct_of_revenue", "revenue_at_risk"]]
                          .round(4).to_dict(orient="records"),
        "actions": actions.to_dict(orient="records"),
    }


def build() -> str:
    payload = _build_payload()
    template = TEMPLATE_PATH.read_text()
    html = template.replace(
        "/*__DATA__*/null",
        json.dumps(payload, separators=(",", ":")),
    )
    OUTPUT_PATH.write_text(html)
    size_kb = len(html.encode()) / 1024
    print(f"written to {OUTPUT_PATH} ({size_kb:,.0f} KB, "
          f"{len(payload['rows']):,} customers inlined)")
    return html


if __name__ == "__main__":
    build()
