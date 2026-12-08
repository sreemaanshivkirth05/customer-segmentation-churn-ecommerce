"""
Customer segmentation.

Two segmentations, kept separate because they do different jobs:

  rfm_scores()      Rule-based RFM quintiles. Transparent, reproducible in a
                    single SQL query, and the one to put in front of a
                    marketing team who will ask "why is this customer here?".

  kmeans_segments() K-means over log-transformed behavioural features. Finds
                    structure the fixed RFM rules cannot, at the cost of
                    needing a chart to explain.

Both are evaluated against the forward-looking churn label, which the
segmentation never sees. A segmentation that does not separate customers on
future behaviour is decoration, so this is the test that matters.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

from . import config

# Features clustered on. Deliberately behavioural: no revenue-at-risk, no
# model output, nothing derived from the label.
CLUSTER_FEATURES = [
    "recency_days",
    "frequency",
    "monetary",
    "tenure_days",
    "avg_days_between_purchases",
]

# Fixed k, chosen from the silhouette/elbow sweep in notebook 03 and pinned
# so the personas below stay attached to the clusters they describe.
N_CLUSTERS = 4


# ---------------------------------------------------------------------------
# Rule-based RFM
# ---------------------------------------------------------------------------
def rfm_scores(features: pd.DataFrame) -> pd.DataFrame:
    """
    1-5 quintile scores. Recency is reversed so 5 is always the better
    outcome on every axis - otherwise an "R5" means the opposite of an "M5"
    and every downstream reader has to remember which.
    """
    out = features[["customer_id", "recency_days", "frequency", "monetary"]].copy()

    out["r_score"] = 6 - pd.qcut(out["recency_days"], 5, labels=range(1, 6)).astype(int)
    out["f_score"] = pd.qcut(
        out["frequency"].rank(method="first"), 5, labels=range(1, 6)
    ).astype(int)
    out["m_score"] = pd.qcut(
        out["monetary"].rank(method="first"), 5, labels=range(1, 6)
    ).astype(int)
    out["rfm_score"] = out["r_score"] + out["f_score"] + out["m_score"]
    out["rfm_cell"] = (
        out["r_score"].astype(str) + out["f_score"].astype(str) + out["m_score"].astype(str)
    )
    out["rfm_segment"] = out.apply(_name_rfm_segment, axis=1)
    return out


def _name_rfm_segment(row) -> str:
    r, f = row["r_score"], row["f_score"]
    if r >= 4 and f >= 4:
        return "Champions"
    if r >= 3 and f >= 3:
        return "Loyal"
    if r >= 4 and f <= 2:
        return "New / promising"
    if r <= 2 and f >= 4:
        return "At risk - high value"
    if r <= 2 and f <= 2:
        return "Hibernating"
    return "Needs attention"


# ---------------------------------------------------------------------------
# K-means
# ---------------------------------------------------------------------------
def _cluster_matrix(features: pd.DataFrame) -> np.ndarray:
    """
    Log1p then standardise. Monetary and frequency are heavily right-skewed in
    retail, and K-means minimises squared Euclidean distance - without the log
    a handful of wholesale accounts dominate every centroid and the result is
    one cluster of whales plus three of noise.
    """
    block = features[CLUSTER_FEATURES].astype(float)
    return StandardScaler().fit_transform(np.log1p(block.clip(lower=0)))


def choose_k(features: pd.DataFrame, k_range=range(2, 9)) -> pd.DataFrame:
    """Silhouette and inertia across candidate k, for the selection chart."""
    matrix = _cluster_matrix(features)
    rows = []
    for k in k_range:
        model = KMeans(n_clusters=k, n_init=10, random_state=config.RANDOM_STATE)
        assignments = model.fit_predict(matrix)
        rows.append(
            {
                "k": k,
                "inertia": model.inertia_,
                "silhouette": silhouette_score(matrix, assignments),
            }
        )
    return pd.DataFrame(rows)


def kmeans_segments(features: pd.DataFrame, n_clusters: int = N_CLUSTERS) -> pd.DataFrame:
    """Assign each customer a cluster and a human-readable persona name."""
    matrix = _cluster_matrix(features)
    model = KMeans(n_clusters=n_clusters, n_init=25, random_state=config.RANDOM_STATE)

    out = features[["customer_id", *CLUSTER_FEATURES]].copy()
    out["cluster"] = model.fit_predict(matrix)

    centroids = out.groupby("cluster")[CLUSTER_FEATURES].median()
    naming = _name_clusters(centroids)
    out["persona"] = out["cluster"].map(naming)
    return out


def _name_clusters(centroids: pd.DataFrame) -> dict:
    """
    Name clusters from their position on the two axes that carry the most
    business meaning: how recently they bought, and how much they are worth.

    Names are derived rather than hard-coded to cluster numbers, because
    K-means label ordering is arbitrary and would silently reattach the wrong
    name if the data or the seed changed.
    """
    value_rank = centroids["monetary"].rank(ascending=False)
    recency_rank = centroids["recency_days"].rank()  # 1 = most recent

    naming = {}
    for cluster in centroids.index:
        valuable = value_rank[cluster] <= len(centroids) / 2
        recent = recency_rank[cluster] <= len(centroids) / 2
        if valuable and recent:
            naming[cluster] = "Core regulars"
        elif valuable and not recent:
            naming[cluster] = "Lapsing high value"
        elif not valuable and recent:
            naming[cluster] = "Recent light buyers"
        else:
            naming[cluster] = "Dormant low value"

    # Disambiguate if two clusters land on the same quadrant.
    seen: dict[str, int] = {}
    for cluster, name in naming.items():
        seen[name] = seen.get(name, 0) + 1
        if seen[name] > 1:
            naming[cluster] = f"{name} {seen[name]}"
    return naming


# ---------------------------------------------------------------------------
# Profiling - does the segmentation predict anything?
# ---------------------------------------------------------------------------
def profile_segments(
    dataset: pd.DataFrame, segment_column: str, churn_probability=None
) -> pd.DataFrame:
    """
    One row per segment: size, behaviour, and - the part that matters -
    the forward-looking churn rate the segmentation never saw.
    """
    frame = dataset.copy()
    if churn_probability is not None:
        frame["churn_probability"] = churn_probability

    aggregations = {
        "customers": (segment_column, "size"),
        "avg_recency_days": ("recency_days", "mean"),
        "avg_frequency": ("frequency", "mean"),
        "avg_monetary": ("monetary", "mean"),
        "total_revenue": ("monetary", "sum"),
        "expected_6m_revenue": ("expected_6m_revenue", "sum"),
        "churn_rate": (config.TARGET_COLUMN, "mean"),
    }
    if churn_probability is not None:
        aggregations["avg_predicted_risk"] = ("churn_probability", "mean")

    profile = frame.groupby(segment_column).agg(**aggregations)
    profile["pct_of_customers"] = profile["customers"] / len(frame) * 100
    profile["pct_of_revenue"] = (
        profile["total_revenue"] / profile["total_revenue"].sum() * 100
    )
    profile["revenue_at_risk"] = profile["expected_6m_revenue"] * profile["churn_rate"]
    return profile.sort_values("revenue_at_risk", ascending=False).reset_index()


def segment_separation(dataset: pd.DataFrame, segment_column: str) -> dict:
    """
    Is the segmentation actually informative about the future?

    Reported as the spread in observed churn rate between the best and worst
    segment, plus a chi-square test of independence. A segmentation whose
    segments all churn at the base rate has told you nothing.
    """
    from scipy.stats import chi2_contingency

    table = pd.crosstab(dataset[segment_column], dataset[config.TARGET_COLUMN])
    chi2, p_value, _, _ = chi2_contingency(table)
    rates = dataset.groupby(segment_column)[config.TARGET_COLUMN].mean()

    return {
        "segments": len(rates),
        "lowest_churn_segment": str(rates.idxmin()),
        "lowest_churn_rate": float(rates.min()),
        "highest_churn_segment": str(rates.idxmax()),
        "highest_churn_rate": float(rates.max()),
        "spread_pct_points": float((rates.max() - rates.min()) * 100),
        "chi2": float(chi2),
        "p_value": float(p_value),
    }


def recommended_actions() -> pd.DataFrame:
    """
    The segmentation is only useful if it ends in a different action per
    segment. Stated explicitly so the output is a plan, not a chart.
    """
    return pd.DataFrame(
        [
            ("Champions", "Protect", "Early access and referral asks. Do not discount - they are not price-sensitive and the margin is wasted."),
            ("Loyal", "Grow", "Cross-sell adjacent categories. Highest headroom per contact."),
            ("At risk - high value", "Rescue", "Personal outreach with a real incentive. Small group, largest revenue at risk - work this list first."),
            ("Needs attention", "Reactivate", "Low-cost automated reminder tied to their usual reorder cadence."),
            ("New / promising", "Onboard", "Second-purchase nudge within their median first-to-second gap."),
            ("Hibernating", "Deprioritise", "Cheapest channel only. Expected value per contact does not cover a call or a discount."),
        ],
        columns=["segment", "action", "rationale"],
    )
