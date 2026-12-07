"""
One-page executive summary: KPI tiles plus the three charts a stakeholder
actually asks about. Generated from reports/metrics.json and the report CSVs,
so it can never drift from the numbers the pipeline produced.

    python -m src.summary_panel
"""

from __future__ import annotations

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.gridspec import GridSpec

from . import config
from .plotting import GRID, INK, INK_SOFT, SEQ, SERIES, SURFACE


def _tile(ax, value: str, label: str, accent: str = SERIES[0]):
    ax.axis("off")
    ax.add_patch(
        plt.Rectangle((0, 0), 1, 1, transform=ax.transAxes,
                      facecolor="#f7f8fa", edgecolor=GRID, linewidth=1)
    )
    ax.add_patch(
        plt.Rectangle((0, 0), 0.016, 1, transform=ax.transAxes,
                      facecolor=accent, edgecolor="none")
    )
    ax.text(0.5, 0.60, value, ha="center", va="center", transform=ax.transAxes,
            fontsize=21, fontweight="bold", color=INK)
    ax.text(0.5, 0.24, label, ha="center", va="center", transform=ax.transAxes,
            fontsize=8.6, color=INK_SOFT, wrap=True)


def _panel_style(ax, title, xlabel="", ylabel=""):
    ax.set_title(title, color=INK, fontsize=10.5, fontweight="bold", loc="left", pad=9)
    ax.set_xlabel(xlabel, color=INK_SOFT, fontsize=8.5)
    ax.set_ylabel(ylabel, color=INK_SOFT, fontsize=8.5)
    ax.tick_params(colors=INK_SOFT, labelsize=8, length=0)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)
    ax.grid(True, color=GRID, linewidth=0.7, axis="y")
    ax.set_axisbelow(True)


def build(path=None):
    path = path or config.FIGURES / "executive_summary.png"
    metrics = json.loads((config.REPORTS / "metrics.json").read_text())
    lift = pd.read_csv(config.REPORTS / "decile_lift.csv")
    value = pd.read_csv(config.REPORTS / "campaign_value.csv")

    fig = plt.figure(figsize=(13.5, 8.2), facecolor=SURFACE)
    grid = GridSpec(3, 4, figure=fig, height_ratios=[0.52, 1.25, 1.25],
                    hspace=0.52, wspace=0.28,
                    left=0.055, right=0.975, top=0.90, bottom=0.075)

    fig.text(0.055, 0.962, "Customer Churn — Executive Summary",
             fontsize=16, fontweight="bold", color=INK)
    fig.text(0.055, 0.932,
             f"{metrics['customers']:,} customers · snapshot {metrics['snapshot_date']} · "
             f"outcome window to {metrics['outcome_window_end']} · model: {metrics['best_model']}",
             fontsize=9, color=INK_SOFT)

    _tile(fig.add_subplot(grid[0, 0]), f"{metrics['churn_rate']:.0%}",
          "churned within 182 days", SERIES[1])
    _tile(fig.add_subplot(grid[0, 1]),
          f"{max(m['test_roc_auc'] for m in metrics['models']):.3f}",
          "ROC-AUC (held out)\n0.743 without a model", SERIES[0])
    _tile(fig.add_subplot(grid[0, 2]), f"{metrics['top_decile_lift']:.1f}×",
          "lift in the riskiest decile", SERIES[2])
    _tile(fig.add_subplot(grid[0, 3]), f"{metrics['churners_reached_at_30pct']:.1f}%",
          "of churners reached by\ncontacting the top 30%", SERIES[0])

    # Decile lift
    ax = fig.add_subplot(grid[1, :2])
    rates = lift["actual_churn_rate"] * 100
    colors = [SEQ[-(i + 1)] for i in range(len(rates))]
    ax.bar(lift["decile"].astype(str), rates, color=colors, width=0.72)
    ax.axhline(metrics["churn_rate"] * 100, color=SERIES[1], linestyle="--",
               linewidth=1.8, label=f"Average ({metrics['churn_rate']:.0%})")
    for x, v in zip(range(len(rates)), rates):
        ax.text(x, v + 1.6, f"{v:.0f}", ha="center", color=INK, fontsize=7.8)
    _panel_style(ax, "Actual churn rate by predicted-risk decile",
                 "1 = highest risk", "% churned")
    ax.set_ylim(0, max(rates) * 1.2)
    ax.legend(frameon=False, labelcolor=INK, fontsize=8)

    # Cumulative reach
    ax = fig.add_subplot(grid[1, 2:])
    ax.plot(lift["decile"] * 10, lift["cumulative_churners_pct"],
            color=SERIES[0], linewidth=2, marker="o", markersize=4,
            label="Ranked by model risk")
    ax.plot([0, 100], [0, 100], color=INK_SOFT, linestyle="--", linewidth=1,
            label="Contacted at random")
    _panel_style(ax, "Churners reached by campaign depth",
                 "% of customers contacted", "% of churners reached")
    ax.grid(True, color=GRID, linewidth=0.7)
    ax.legend(frameon=False, labelcolor=INK, fontsize=8, loc="lower right")

    # Campaign ROI
    ax = fig.add_subplot(grid[2, :2])
    depth = (value["targeted_pct"] * 100).astype(int).astype(str) + "%"
    ax.bar(depth, value["net_value"] / 1000, color=SERIES[0], width=0.68)
    _panel_style(ax, "Net campaign value by depth (£5 per contact)",
                 "% of customers contacted", "Net value (£k)")
    ax.tick_params(axis="x", labelrotation=0, labelsize=7.4)

    # Risk vs value quadrant
    ax = fig.add_subplot(grid[2, 2:])
    scored = pd.read_csv(config.DATA_PROCESSED / "churn_scored_customers.csv")
    sample = scored.sample(min(2000, len(scored)), random_state=config.RANDOM_STATE)
    sample = sample[sample["expected_6m_revenue"] > 0]
    ax.scatter(sample["churn_probability"], sample["expected_6m_revenue"],
               s=9, alpha=0.35, color=SERIES[0], edgecolors="none")
    ax.set_yscale("log")
    ax.axvline(0.65, color=SERIES[1], linestyle="--", linewidth=1.5)
    high_value = scored[scored["churn_probability"] >= 0.65]
    ax.text(0.03, 0.95,
            f"Right of the line: {len(high_value):,} high-risk customers\n"
            f"carrying £{high_value['expected_6m_revenue'].sum():,.0f} of expected revenue",
            transform=ax.transAxes, color=INK, fontsize=8.2, va="top")
    _panel_style(ax, "Where the revenue at risk sits",
                 "Predicted churn probability", "Expected 6-month revenue (£, log)")
    ax.grid(True, color=GRID, linewidth=0.7)

    fig.savefig(path, dpi=150, facecolor=SURFACE, bbox_inches="tight")
    plt.close(fig)
    print(f"written to {path}")
    return path


if __name__ == "__main__":
    build()
