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
import pandas as pd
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


def importance_chart(importance: object, value_col: str, path, title: str):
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


def cohort_heatmap(retention, path, max_offset: int = 12):
    """
    Retention triangle. One sequential hue, light to dark - magnitude, not
    identity. Unobservable cells (cohort too young to have reached that
    month) are left blank rather than shaded as zero.
    """
    import matplotlib.colors as mcolors

    data = retention.iloc[:, 1 : max_offset + 1]  # drop month 0, always 100%
    cmap = mcolors.LinearSegmentedColormap.from_list("seq", SEQ)
    cmap.set_bad(color="#f4f5f7")

    fig, ax = plt.subplots(figsize=(11, 7.4))
    masked = np.ma.masked_invalid(data.to_numpy(dtype=float))
    mesh = ax.imshow(masked, cmap=cmap, aspect="auto", vmin=0,
                     vmax=np.nanpercentile(data.to_numpy(dtype=float), 97))

    ax.set_xticks(range(data.shape[1]))
    ax.set_xticklabels(data.columns, fontsize=9)
    ax.set_yticks(range(data.shape[0]))
    ax.set_yticklabels(data.index, fontsize=8.5)

    for i in range(data.shape[0]):
        for j in range(data.shape[1]):
            value = data.iloc[i, j]
            if np.isnan(value):
                continue
            shade = masked[i, j] / (mesh.get_clim()[1] or 1)
            ax.text(j, i, f"{value:.0f}", ha="center", va="center", fontsize=7.6,
                    color=SURFACE if shade > 0.6 else INK)

    ax.set_title("Monthly cohort retention — % of each cohort still buying",
                 color=INK, fontsize=12, fontweight="bold", loc="left", pad=12)
    ax.set_xlabel("Months after first purchase", color=INK_SOFT, fontsize=10)
    ax.set_ylabel("Acquisition cohort", color=INK_SOFT, fontsize=10)
    ax.tick_params(colors=INK_SOFT, length=0)
    for side in ax.spines.values():
        side.set_visible(False)
    ax.grid(False)
    bar = fig.colorbar(mesh, ax=ax, shrink=0.72, pad=0.02)
    bar.set_label("% retained", color=INK_SOFT, fontsize=9)
    bar.ax.tick_params(colors=INK_SOFT, labelsize=8)
    bar.outline.set_visible(False)
    return _save(fig, path)


def k_selection_chart(sweep, chosen_k: int, path):
    """
    Silhouette and inertia side by side. Two different measures on two
    different scales, so two panels - never one chart with two y-axes.
    """
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))

    ax = axes[0]
    ax.plot(sweep["k"], sweep["silhouette"], color=SERIES[0], linewidth=2,
            marker="o", markersize=6, label="Silhouette")
    best = sweep.loc[sweep["silhouette"].idxmax()]
    ax.scatter([chosen_k], [sweep.loc[sweep["k"] == chosen_k, "silhouette"].iloc[0]],
               s=150, facecolor="none", edgecolor=SERIES[1], linewidth=2.2, zorder=5)
    ax.annotate(f"k={chosen_k} chosen", xy=(chosen_k, sweep.loc[sweep["k"] == chosen_k, "silhouette"].iloc[0]),
                xytext=(chosen_k + 0.5, sweep["silhouette"].max() * 0.98),
                color=INK, fontsize=9,
                arrowprops=dict(arrowstyle="->", color=INK_SOFT, linewidth=1))
    ax.annotate(f"peak at k={int(best['k'])}", xy=(best["k"], best["silhouette"]),
                xytext=(best["k"] + 0.4, best["silhouette"] - 0.018),
                color=INK_SOFT, fontsize=8.5)
    _style(ax, "Silhouette score by k", "Number of clusters", "Silhouette")
    ax.legend(frameon=False, labelcolor=INK, fontsize=9)

    ax = axes[1]
    ax.plot(sweep["k"], sweep["inertia"] / 1000, color=SERIES[2], linewidth=2,
            marker="o", markersize=6, label="Inertia")
    _style(ax, "Within-cluster sum of squares (elbow)", "Number of clusters",
           "Inertia (thousands)")
    ax.legend(frameon=False, labelcolor=INK, fontsize=9)
    return _save(fig, path)


def segment_bubble(profile, segment_column, path, title):
    """
    Churn rate against share of revenue, bubble area = customer count.

    Every bubble is directly labelled, so identity is carried by the label,
    not by colour - which means one hue is correct here. Six cycled
    categorical hues would imply six categories that need telling apart by
    colour, and would repeat after three.
    """
    fig, ax = plt.subplots(figsize=(9.2, 5.8))
    profile = profile.reset_index(drop=True)
    sizes = profile["customers"] / profile["customers"].max() * 1500 + 110
    worst = profile["revenue_at_risk"].idxmax()

    for i, row in profile.iterrows():
        ax.scatter(row["churn_rate"] * 100, row["pct_of_revenue"],
                   s=sizes.iloc[i],
                   color=SERIES[1] if i == worst else SERIES[0],
                   alpha=0.78, edgecolor=SURFACE, linewidth=2, zorder=3)
        ax.annotate(f"{row[segment_column]}\n{int(row['customers']):,} customers",
                    xy=(row["churn_rate"] * 100, row["pct_of_revenue"]),
                    xytext=(0, sizes.iloc[i] ** 0.5 / 2 + 7),
                    textcoords="offset points", ha="center", va="bottom",
                    color=INK, fontsize=8.6, zorder=4)

    _style(ax, title, "Churn rate (%)", "Share of total revenue (%)")
    ax.grid(True, color=GRID, linewidth=0.8)
    span = profile["churn_rate"].max() * 100 - profile["churn_rate"].min() * 100
    ax.set_xlim(profile["churn_rate"].min() * 100 - span * 0.28,
                profile["churn_rate"].max() * 100 + span * 0.28)
    ax.set_ylim(-6, profile["pct_of_revenue"].max() * 1.42)
    ax.text(0.015, 0.975,
            "Bubble area = number of customers\nHighlighted: largest expected revenue at risk",
            transform=ax.transAxes, va="top", color=INK_SOFT, fontsize=8.4)
    return _save(fig, path)


def segment_revenue_at_risk(profile, segment_column, path):
    """Expected revenue at risk per segment — where to spend the budget."""
    data = profile.sort_values("revenue_at_risk")
    fig, ax = plt.subplots(figsize=(8.6, 4.6))
    bars = ax.barh(data[segment_column], data["revenue_at_risk"] / 1000,
                   color=SERIES[0], height=0.66)
    bars[-1].set_color(SERIES[1])
    for y, v in enumerate(data["revenue_at_risk"] / 1000):
        ax.text(v + data["revenue_at_risk"].max() / 1000 * 0.015, y,
                f"£{v:,.0f}k", va="center", color=INK, fontsize=9)
    _style(ax, "Expected revenue at risk, by segment",
           "Expected 6-month revenue × churn rate (£ thousands)", "")
    ax.grid(True, color=GRID, linewidth=0.8, axis="x")
    ax.set_xlim(0, (data["revenue_at_risk"].max() / 1000) * 1.2)
    return _save(fig, path)


def backtest_chart(results, path):
    """
    Model performance across monthly snapshots. Two series, each directly
    labelled and in the legend, plus the no-model baseline for reference.
    """
    fig, ax = plt.subplots(figsize=(9.5, 5))
    x = range(len(results))
    labels_x = [s[:7] for s in results["snapshot"]]

    ax.plot(x, results["refit_roc_auc"], color=SERIES[0], linewidth=2.2,
            marker="o", markersize=6, label="Refit each period (out-of-fold)")
    walk = results.get("clean_roc_auc", pd.Series([float("nan")] * len(results)))
    ax.plot(x, walk, color=SERIES[1], linewidth=2.2, marker="s", markersize=7,
            label="Walk-forward, non-overlapping outcome windows")
    if "naive_roc_auc" in results:
        ax.plot(x, results["naive_roc_auc"], color=SERIES[2], linewidth=1.6,
                marker="^", markersize=5, alpha=0.85,
                label="Walk-forward, overlapping windows (inflated)")
    ax.plot(x, results["baseline_recency_auc"], color=INK_SOFT, linewidth=1.6,
            linestyle="--", marker=".", markersize=5, label="Recency ranking (no model)")

    last = len(results) - 1
    ax.annotate("refit", xy=(last, results["refit_roc_auc"].iloc[last]),
                xytext=(6, 4), textcoords="offset points",
                color=SERIES[0], fontsize=9, fontweight="bold")
    if pd.notna(walk.iloc[last]):
        ax.annotate("walk-forward", xy=(last, walk.iloc[last]),
                    xytext=(6, -4), textcoords="offset points",
                    color=SERIES[1], fontsize=9, fontweight="bold")

    _style(ax, "Model performance across monthly snapshots", "", "ROC-AUC")
    ax.set_xticks(list(x))
    ax.set_xticklabels(labels_x, fontsize=9)
    ax.grid(True, color=GRID, linewidth=0.8)
    ax.legend(frameon=False, labelcolor=INK, fontsize=9, loc="lower left")
    return _save(fig, path)


def churn_rate_chart(results, path):
    """
    The measured churn rate by snapshot - the point being that it moves a
    long way for reasons that have nothing to do with customer behaviour
    changing, because each outcome window covers a different season.
    """
    fig, ax = plt.subplots(figsize=(9.5, 4.6))
    x = range(len(results))
    rates = results["churn_rate"] * 100
    bars = ax.bar(x, rates, color=SERIES[0], width=0.62)
    bars[int(rates.idxmin())].set_color(SERIES[1])

    median = float(rates.median())
    ax.axhline(median, color=INK_SOFT, linestyle="--", linewidth=1.6,
               label=f"Median across snapshots ({median:.1f}%)")
    for i, v in enumerate(rates):
        ax.text(i, v + 0.8, f"{v:.1f}", ha="center", color=INK, fontsize=8.6)

    ax.annotate("the snapshot this project\nreports as its headline",
                xy=(int(rates.idxmin()), rates.min()),
                xytext=(int(rates.idxmin()) - 2.1, rates.max() * 0.62),
                color=INK, fontsize=8.8,
                arrowprops=dict(arrowstyle="->", color=INK_SOFT, linewidth=1))

    _style(ax, "Measured churn rate by snapshot", "", "Churn rate (%)")
    ax.set_xticks(list(x))
    ax.set_xticklabels([s[:7] for s in results["snapshot"]], fontsize=9)
    ax.set_ylim(0, rates.max() * 1.22)
    ax.legend(frameon=False, labelcolor=INK, fontsize=9, loc="lower left")
    return _save(fig, path)


def drift_chart(drift, path, top_n: int = 10):
    """
    Worst PSI reached by each feature over the backtest, against the
    conventional 0.10 and 0.25 thresholds.
    """
    worst = (drift.groupby("feature", observed=True)["psi"].max()
             .sort_values(ascending=False).head(top_n).iloc[::-1])
    fig, ax = plt.subplots(figsize=(8.8, 5))
    colors = [SERIES[1] if v > 0.25 else (SEQ[5] if v > 0.10 else SERIES[0])
              for v in worst]
    ax.barh(worst.index, worst.to_numpy(), color=colors, height=0.66)
    for y, v in enumerate(worst):
        ax.text(v + worst.max() * 0.015, y, f"{v:.2f}", va="center",
                color=INK, fontsize=8.6)

    for threshold, label_text in [(0.10, "moderate"), (0.25, "significant")]:
        if worst.max() > threshold * 0.8:
            ax.axvline(threshold, color=INK_SOFT, linestyle="--", linewidth=1.3)
            ax.text(threshold, len(worst) - 0.3, f" {label_text}",
                    color=INK_SOFT, fontsize=8.4, va="top")

    _style(ax, "Feature drift across the backtest (worst PSI vs the first snapshot)",
           "Population Stability Index", "")
    ax.grid(True, color=GRID, linewidth=0.8, axis="x")
    ax.set_xlim(0, max(worst.max() * 1.18, 0.3))
    return _save(fig, path)
