"""
Figure generation for the README and the report.

Palette: fixed categorical hues assigned in slot order (never cycled), one
sequential blue ramp for magnitude. Every multi-series figure carries a legend
and direct labels, so series identity is never carried by colour alone.
"""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.calibration import calibration_curve
from sklearn.metrics import ConfusionMatrixDisplay, confusion_matrix, roc_curve

# Categorical slots, fixed order.
SERIES = ["#257de0", "#f47230", "#00b894"]
INK = "#191919"
INK_SOFT = "#666666"
GRID = "#e4e4e4"
SURFACE = "#ffffff"
SEQ = ["#dbeafe", "#bfdbfe", "#93c5fd", "#60a5fa", "#3b82f6", "#257de0", "#1d64b4", "#17508f", "#103a68", "#0a2744"]


def _style(ax, title: str, xlabel: str = "", ylabel: str = ""):
    ax.set_title(title, color=INK, fontsize=12, fontweight="bold", loc="left", pad=12)
    ax.set_xlabel(xlabel, color=INK_SOFT, fontsize=10)
    ax.set_ylabel(ylabel, color=INK_SOFT, fontsize=10)
    ax.tick_params(colors=INK_SOFT, labelsize=9, length=0)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)
    ax.set_facecolor(SURFACE)
    ax.grid(True, color=GRID, linewidth=0.8, axis="y")
    ax.set_axisbelow(True)
    return ax


def _save(fig, path):
    fig.tight_layout()
    fig.savefig(path, dpi=150, facecolor=SURFACE, bbox_inches="tight")
    plt.close(fig)
    return path


def roc_comparison(y_test, probabilities: dict, path):
    fig, ax = plt.subplots(figsize=(7, 5))
    for i, (name, proba) in enumerate(probabilities.items()):
        fpr, tpr, _ = roc_curve(y_test, proba)
        auc = np.trapezoid(tpr, fpr)
        ax.plot(
            fpr,
            tpr,
            color=SERIES[i % len(SERIES)],
            linewidth=2,
            label=f"{name} (AUC {auc:.3f})",
        )
    ax.plot([0, 1], [0, 1], color=INK_SOFT, linestyle="--", linewidth=1, label="Random")
    _style(ax, "ROC curves - churn models (held-out test set)",
           "False positive rate", "True positive rate")
    ax.grid(True, color=GRID, linewidth=0.8)
    ax.legend(frameon=False, labelcolor=INK, fontsize=9, loc="lower right")
    return _save(fig, path)


def lift_chart(lift_table, base_rate: float, path):
    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    deciles = lift_table["decile"].astype(str)
    rates = lift_table["actual_churn_rate"] * 100
    colors = [SEQ[-(i + 1)] for i in range(len(rates))]
    bars = ax.bar(deciles, rates, color=colors, width=0.72)
    ax.axhline(
        base_rate * 100, color=SERIES[1], linewidth=2, linestyle="--",
        label=f"Overall churn rate ({base_rate:.0%})",
    )
    for bar, value in zip(bars, rates):
        ax.text(
            bar.get_x() + bar.get_width() / 2, value + 1.5, f"{value:.0f}%",
            ha="center", color=INK, fontsize=9,
        )
    _style(ax, "Actual churn rate by predicted-risk decile",
           "Risk decile (1 = highest predicted risk)", "Actual churn rate")
    ax.set_ylim(0, max(rates) * 1.18)
    ax.legend(frameon=False, labelcolor=INK, fontsize=9)
    return _save(fig, path)


def cumulative_gains(y_test, y_score, path):
    order = np.argsort(-np.asarray(y_score))
    y_sorted = np.asarray(y_test)[order]
    cum = np.cumsum(y_sorted) / y_sorted.sum() * 100
    pct = np.arange(1, len(y_sorted) + 1) / len(y_sorted) * 100

    fig, ax = plt.subplots(figsize=(7, 5))
    ax.plot(pct, cum, color=SERIES[0], linewidth=2, label="Model ranking")
    ax.plot([0, 100], [0, 100], color=INK_SOFT, linestyle="--", linewidth=1,
            label="Contact customers at random")
    mark = np.searchsorted(pct, 30)
    ax.scatter([pct[mark]], [cum[mark]], s=60, color=SERIES[1], zorder=5,
               edgecolor=SURFACE, linewidth=2)
    ax.annotate(
        f"Top 30% of customers\ncontains {cum[mark]:.0f}% of churners",
        xy=(pct[mark], cum[mark]), xytext=(pct[mark] + 6, cum[mark] - 22),
        color=INK, fontsize=9,
        arrowprops=dict(arrowstyle="-", color=INK_SOFT, linewidth=1),
    )
    _style(ax, "Cumulative gains - how deep a retention campaign must go",
           "% of customers contacted (ranked by risk)", "% of churners reached")
    ax.grid(True, color=GRID, linewidth=0.8)
    ax.legend(frameon=False, labelcolor=INK, fontsize=9, loc="lower right")
    return _save(fig, path)


def confusion(y_test, y_score, path, threshold: float = 0.5):
    cm = confusion_matrix(y_test, (np.asarray(y_score) >= threshold).astype(int))
    fig, ax = plt.subplots(figsize=(5.2, 4.4))
    ConfusionMatrixDisplay(cm, display_labels=["Retained", "Churned"]).plot(
        ax=ax, cmap="Blues", colorbar=False, values_format="d"
    )
    ax.set_title(f"Confusion matrix at threshold {threshold:.2f}",
                 color=INK, fontsize=12, fontweight="bold", loc="left", pad=12)
    ax.tick_params(colors=INK_SOFT, labelsize=9, length=0)
    ax.set_xlabel("Predicted", color=INK_SOFT)
    ax.set_ylabel("Actual", color=INK_SOFT)
    ax.grid(False)
    return _save(fig, path)


def importance_chart(importance: "object", value_col: str, path, title: str):
    data = importance.head(12).iloc[::-1]
    fig, ax = plt.subplots(figsize=(7.5, 5))
    ax.barh(data["feature"], data[value_col], color=SERIES[0], height=0.68)
    for y, v in zip(range(len(data)), data[value_col]):
        ax.text(v + max(data[value_col]) * 0.015, y, f"{v:.3f}",
                va="center", color=INK, fontsize=8.5)
    axis_label = {"auc_drop": "Drop in test ROC-AUC when the feature is shuffled"}.get(
        value_col, value_col.replace("_", " ").title()
    )
    _style(ax, title, axis_label, "")
    ax.grid(True, color=GRID, linewidth=0.8, axis="x")
    ax.set_xlim(0, max(data[value_col]) * 1.16)
    return _save(fig, path)


def leakage_comparison(leaky_auc: float, honest_auc: float, path):
    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    labels = ["Circular label\n(recency percentile)", "Forward-looking label\n(next 182 days)"]
    values = [leaky_auc, honest_auc]
    bars = ax.bar(labels, values, color=[SERIES[1], SERIES[0]], width=0.55)
    for bar, v in zip(bars, values):
        ax.text(bar.get_x() + bar.get_width() / 2, v + 0.012, f"{v:.3f}",
                ha="center", color=INK, fontsize=11, fontweight="bold")
    _style(ax, "Reported ROC-AUC under each label definition", "", "ROC-AUC")
    ax.set_ylim(0, 1.08)
    ax.axhline(0.5, color=INK_SOFT, linestyle="--", linewidth=1)
    ax.text(-0.44, 0.53, "Random guessing", color=INK_SOFT, fontsize=8.5, ha="left")
    return _save(fig, path)


def calibration_plot(y_test, probabilities: dict, path):
    fig, ax = plt.subplots(figsize=(6.4, 5))
    for i, (name, proba) in enumerate(probabilities.items()):
        true_p, pred_p = calibration_curve(y_test, proba, n_bins=10, strategy="quantile")
        ax.plot(pred_p, true_p, marker="o", markersize=5, linewidth=2,
                color=SERIES[i % len(SERIES)], label=name)
    ax.plot([0, 1], [0, 1], color=INK_SOFT, linestyle="--", linewidth=1,
            label="Perfectly calibrated")
    _style(ax, "Calibration - are predicted risks believable?",
           "Mean predicted churn probability", "Observed churn rate")
    ax.grid(True, color=GRID, linewidth=0.8)
    ax.legend(frameon=False, labelcolor=INK, fontsize=9, loc="upper left")
    return _save(fig, path)


def risk_value_chart(risk_value, path):
    """
    Share of future revenue held by each risk decile. The headline is the
    mismatch: the riskiest customers hold almost none of the revenue.
    """
    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    deciles = risk_value["decile"].astype(str)
    pct = risk_value["pct_of_total_revenue"]
    bars = ax.bar(deciles, pct, color=SERIES[0], width=0.72)
    bars[0].set_color(SERIES[1])
    for bar, v in zip(bars, pct):
        ax.text(bar.get_x() + bar.get_width() / 2, v + 0.8, f"{v:.1f}%",
                ha="center", color=INK, fontsize=8.5)
    _style(ax, "Share of expected future revenue, by predicted-risk decile",
           "Risk decile (1 = highest predicted risk)", "% of expected 6-month revenue")
    ax.set_ylim(0, max(pct) * 1.18)
    ax.annotate("Riskiest decile holds\nalmost no future revenue",
                xy=(0, pct.iloc[0]), xytext=(1.1, max(pct) * 0.62),
                color=INK, fontsize=9,
                arrowprops=dict(arrowstyle="->", color=INK_SOFT, linewidth=1))
    return _save(fig, path)
