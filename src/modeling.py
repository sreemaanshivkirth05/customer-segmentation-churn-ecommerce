"""
Model training and evaluation.

Three things are deliberately included that the first version lacked:

1. A business-as-usual baseline. A retention team without a model would use
   a simple rule ("no order in 90 days = at risk"). A model is only worth
   deploying if it beats that rule, so the rule is scored alongside.
2. Cross-validated scores, not a single lucky split.
3. Decile lift and a cost/benefit table, because a retention campaign has a
   budget and contacts customers in ranked order - not a fixed 0.5 cutoff.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from . import config


# --------------------------------------------------------------------------
# Model definitions
# --------------------------------------------------------------------------
def make_models(random_state: int = config.RANDOM_STATE) -> dict:
    """Pipelines so that imputation/scaling are fit inside each CV fold."""
    return {
        "Logistic Regression": Pipeline(
            [
                ("impute", SimpleImputer(strategy="median")),
                ("scale", StandardScaler()),
                (
                    "model",
                    LogisticRegression(
                        max_iter=2000,
                        class_weight="balanced",
                        random_state=random_state,
                    ),
                ),
            ]
        ),
        "Random Forest": Pipeline(
            [
                ("impute", SimpleImputer(strategy="median")),
                (
                    "model",
                    RandomForestClassifier(
                        n_estimators=500,
                        max_depth=8,
                        min_samples_leaf=20,
                        class_weight="balanced",
                        random_state=random_state,
                        n_jobs=-1,
                    ),
                ),
            ]
        ),
        "Gradient Boosting": Pipeline(
            [
                (
                    "model",
                    HistGradientBoostingClassifier(
                        max_depth=4,
                        learning_rate=0.06,
                        max_iter=400,
                        l2_regularization=1.0,
                        early_stopping=True,
                        validation_fraction=0.15,
                        random_state=random_state,
                    ),
                ),
            ]
        ),
    }


@dataclass
class Split:
    X_train: pd.DataFrame
    X_test: pd.DataFrame
    y_train: pd.Series
    y_test: pd.Series
    feature_names: list = field(default_factory=list)


def make_split(
    dataset: pd.DataFrame,
    feature_columns=None,
    test_size: float = config.TEST_SIZE,
    random_state: int = config.RANDOM_STATE,
) -> Split:
    feature_columns = list(feature_columns or config.FEATURE_COLUMNS)
    X = dataset[feature_columns]
    y = dataset[config.TARGET_COLUMN]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )
    return Split(X_train, X_test, y_train, y_test, feature_columns)


# --------------------------------------------------------------------------
# Baselines
# --------------------------------------------------------------------------
def baseline_scores(X: pd.DataFrame, y: pd.Series) -> dict:
    """
    Rule-based comparators a team could run with no model at all.

    * recency rule     - rank customers by days since last order
    * 90-day cutoff    - flag everyone silent for 90+ days
    """
    recency = X["recency_days"]
    flag_90 = (recency >= 90).astype(int)
    return {
        "Recency ranking (no model)": {
            "roc_auc": roc_auc_score(y, recency),
            "pr_auc": average_precision_score(y, recency),
        },
        "90-day silence rule": {
            "precision": precision_score(y, flag_90, zero_division=0),
            "recall": recall_score(y, flag_90, zero_division=0),
            "f1": f1_score(y, flag_90, zero_division=0),
        },
    }


# --------------------------------------------------------------------------
# Training / scoring
# --------------------------------------------------------------------------
def evaluate_models(split: Split, cv_folds: int = config.CV_FOLDS) -> tuple:
    """Fit each model, return (metrics_frame, fitted_models, test_probabilities)."""
    models = make_models()
    cv = StratifiedKFold(
        n_splits=cv_folds, shuffle=True, random_state=config.RANDOM_STATE
    )

    rows, fitted, probabilities = [], {}, {}
    for name, pipeline in models.items():
        cv_auc = cross_val_score(
            pipeline, split.X_train, split.y_train, cv=cv, scoring="roc_auc", n_jobs=-1
        )
        pipeline.fit(split.X_train, split.y_train)
        proba = pipeline.predict_proba(split.X_test)[:, 1]
        predicted = (proba >= 0.5).astype(int)

        rows.append(
            {
                "model": name,
                "cv_roc_auc_mean": cv_auc.mean(),
                "cv_roc_auc_std": cv_auc.std(),
                "test_roc_auc": roc_auc_score(split.y_test, proba),
                "test_pr_auc": average_precision_score(split.y_test, proba),
                "precision_churn": precision_score(
                    split.y_test, predicted, zero_division=0
                ),
                "recall_churn": recall_score(split.y_test, predicted, zero_division=0),
                "f1_churn": f1_score(split.y_test, predicted, zero_division=0),
                "brier": brier_score_loss(split.y_test, proba),
            }
        )
        fitted[name] = pipeline
        probabilities[name] = proba

    metrics = pd.DataFrame(rows).sort_values("test_roc_auc", ascending=False)
    return metrics.reset_index(drop=True), fitted, probabilities


def out_of_fold_predictions(
    dataset: pd.DataFrame,
    model_name: str,
    feature_columns=None,
    cv_folds: int = config.CV_FOLDS,
) -> np.ndarray:
    """
    Cross-validated predictions for every customer: each row is scored by a
    model that never saw it during training.

    Used for the decile-lift and campaign tables. A single 25% test split
    leaves only ~108 customers per decile, so observed per-decile churn rates
    bounce around by several points for no reason other than sample size.
    Out-of-fold scoring uses all 4,335 customers while keeping the
    train/score separation intact.
    """
    from sklearn.model_selection import cross_val_predict

    feature_columns = list(feature_columns or config.FEATURE_COLUMNS)
    cv = StratifiedKFold(
        n_splits=cv_folds, shuffle=True, random_state=config.RANDOM_STATE
    )
    pipeline = make_models()[model_name]
    return cross_val_predict(
        pipeline,
        dataset[feature_columns],
        dataset[config.TARGET_COLUMN],
        cv=cv,
        method="predict_proba",
        n_jobs=-1,
    )[:, 1]


def cost_sensitivity(
    y_true,
    y_score,
    customer_value: pd.Series,
    offer_costs=(2.0, 5.0, 10.0, 15.0, 20.0, 30.0),
    success_rate: float = config.OFFER_SUCCESS_RATE,
    depths=(0.10, 0.20, 0.30, 0.40, 0.50, 0.60, 0.70, 0.80, 0.90, 1.00),
) -> pd.DataFrame:
    """
    Net campaign value across both the per-contact cost and the targeting
    depth. The cheap-offer case is profitable at any depth, so the value of
    ranking only becomes obvious once contact is expensive. Showing the whole
    surface is more honest than quoting the one cell that flatters the model.
    """
    rows = []
    for cost in offer_costs:
        table = campaign_value(
            y_true, y_score, customer_value,
            offer_cost=cost, success_rate=success_rate, depths=depths,
        )
        best = table.loc[table["net_value"].idxmax()]
        rows.append({
            "offer_cost": cost,
            "optimal_depth": best["targeted_pct"],
            "customers_contacted": int(best["customers_contacted"]),
            "churners_reached_pct": round(best["churners_reached_pct"], 1),
            "net_value": round(best["net_value"], 0),
            "net_if_contact_everyone": round(
                table.loc[table["targeted_pct"] == 1.0, "net_value"].iloc[0], 0
            ),
            "gain_from_targeting": round(
                best["net_value"]
                - table.loc[table["targeted_pct"] == 1.0, "net_value"].iloc[0],
                0,
            ),
        })
    return pd.DataFrame(rows)


def feature_importance(model_name: str, pipeline, feature_names) -> pd.DataFrame:
    """Coefficients for the linear model, impurity importance for the forest."""
    step = pipeline.named_steps["model"]
    if hasattr(step, "coef_"):
        values = step.coef_[0]
        column = "coefficient"
    elif hasattr(step, "feature_importances_"):
        values = step.feature_importances_
        column = "importance"
    else:
        return pd.DataFrame()
    out = pd.DataFrame({"feature": feature_names, column: values})
    return out.reindex(out[column].abs().sort_values(ascending=False).index)


def permutation_importance_table(pipeline, X, y, n_repeats: int = 10) -> pd.DataFrame:
    """
    Permutation importance on the held-out set. Preferred over impurity
    importance for reporting, because impurity importance is biased toward
    high-cardinality continuous features.
    """
    from sklearn.inspection import permutation_importance

    result = permutation_importance(
        pipeline,
        X,
        y,
        n_repeats=n_repeats,
        random_state=config.RANDOM_STATE,
        scoring="roc_auc",
        n_jobs=-1,
    )
    return (
        pd.DataFrame(
            {
                "feature": X.columns,
                "auc_drop": result.importances_mean,
                "std": result.importances_std,
            }
        )
        .sort_values("auc_drop", ascending=False)
        .reset_index(drop=True)
    )


# --------------------------------------------------------------------------
# Business-facing evaluation
# --------------------------------------------------------------------------
def decile_lift(y_true, y_score, n_bins: int = 10) -> pd.DataFrame:
    """
    Rank customers by predicted risk, split into equal buckets, and show how
    concentrated real churn is in the riskiest buckets. This is the table a
    campaign manager actually uses to pick how deep to target.
    """
    frame = pd.DataFrame({"y": np.asarray(y_true), "p": np.asarray(y_score)})
    frame = frame.sort_values("p", ascending=False).reset_index(drop=True)
    frame["decile"] = pd.qcut(
        frame.index, n_bins, labels=range(1, n_bins + 1)
    ).astype(int)

    base_rate = frame["y"].mean()
    grouped = frame.groupby("decile").agg(
        customers=("y", "size"),
        churners=("y", "sum"),
        avg_predicted_risk=("p", "mean"),
    )
    grouped["actual_churn_rate"] = grouped["churners"] / grouped["customers"]
    grouped["lift_vs_average"] = grouped["actual_churn_rate"] / base_rate
    grouped["cumulative_churners_pct"] = (
        grouped["churners"].cumsum() / frame["y"].sum() * 100
    )
    return grouped.reset_index()


def campaign_value(
    y_true,
    y_score,
    customer_value: pd.Series,
    offer_cost: float = config.RETENTION_OFFER_COST,
    success_rate: float = config.OFFER_SUCCESS_RATE,
    depths=(0.05, 0.10, 0.20, 0.30, 0.40, 0.50, 0.60, 0.70, 0.80, 0.90, 1.00),
) -> pd.DataFrame:
    """
    Net value of contacting the top X% riskiest customers.

    Assumptions (set in config.py, not discovered by the model):
      * contacting one customer costs `offer_cost`
      * `success_rate` of genuinely-churning customers who are contacted
        are retained
      * a retained customer is worth their recent observed spend

    The point is not the exact figure - it is that ranking customers by model
    risk beats contacting everyone, and the table shows at what depth.
    """
    frame = pd.DataFrame(
        {
            "y": np.asarray(y_true),
            "p": np.asarray(y_score),
            "value": np.asarray(customer_value),
        }
    ).sort_values("p", ascending=False)

    rows = []
    for depth in depths:
        k = max(1, int(round(len(frame) * depth)))
        targeted = frame.head(k)
        saved = targeted[targeted["y"] == 1]
        revenue = saved["value"].sum() * success_rate
        cost = k * offer_cost
        rows.append(
            {
                "targeted_pct": depth,
                "customers_contacted": k,
                "churners_reached": int(saved.shape[0]),
                "churners_reached_pct": saved.shape[0] / frame["y"].sum() * 100,
                "campaign_cost": cost,
                "expected_revenue_retained": revenue,
                "net_value": revenue - cost,
                "roi": (revenue - cost) / cost if cost else np.nan,
            }
        )
    return pd.DataFrame(rows)


def risk_vs_value(
    y_score, customer_value: pd.Series, n_bins: int = 10
) -> pd.DataFrame:
    """
    How much future revenue sits in each risk decile?

    Churn risk and customer value are strongly *negatively* related in this
    dataset, so the riskiest customers are also the least valuable ones.
    Targeting on risk alone therefore chases the cheapest customers to lose.
    """
    frame = pd.DataFrame(
        {"p": np.asarray(y_score), "value": np.asarray(customer_value)}
    ).sort_values("p", ascending=False).reset_index(drop=True)
    frame["decile"] = pd.qcut(
        frame.index, n_bins, labels=range(1, n_bins + 1)
    ).astype(int)

    total = frame["value"].sum()
    grouped = frame.groupby("decile").agg(
        customers=("p", "size"),
        avg_risk=("p", "mean"),
        expected_revenue=("value", "sum"),
        median_value=("value", "median"),
    )
    grouped["pct_of_total_revenue"] = grouped["expected_revenue"] / total * 100
    return grouped.reset_index()


def targeting_strategies(
    y_true,
    y_score,
    customer_value: pd.Series,
    depth: float = 0.20,
    success_rate: float = config.OFFER_SUCCESS_RATE,
) -> pd.DataFrame:
    """
    Compare three ways of choosing who to contact with a fixed budget.

      risk only       rank by predicted churn probability
      value only      rank by expected revenue
      risk x value    rank by expected revenue AT RISK

    The third is the one to use: it answers "where is revenue most likely to
    be lost", which is the actual business question, rather than "who is most
    likely to leave".
    """
    frame = pd.DataFrame(
        {
            "y": np.asarray(y_true),
            "risk": np.asarray(y_score),
            "value": np.asarray(customer_value),
        }
    )
    frame["expected_loss"] = frame["risk"] * frame["value"]
    k = max(1, int(round(len(frame) * depth)))

    rows = []
    for name, column in [
        ("Risk only", "risk"),
        ("Value only", "value"),
        ("Risk x value (expected loss)", "expected_loss"),
    ]:
        picked = frame.nlargest(k, column)
        saved = picked[picked["y"] == 1]
        rows.append(
            {
                "strategy": name,
                "customers_contacted": k,
                "churners_reached": int(len(saved)),
                "churners_reached_pct": len(saved) / frame["y"].sum() * 100,
                "revenue_at_risk_reached": saved["value"].sum(),
                "expected_revenue_retained": saved["value"].sum() * success_rate,
            }
        )
    out = pd.DataFrame(rows)
    best = out["expected_revenue_retained"].max()
    out["vs_best_pct"] = out["expected_revenue_retained"] / best * 100
    return out


def threshold_table(y_true, y_score, thresholds=None) -> pd.DataFrame:
    """Precision/recall trade-off across cutoffs, for choosing an operating point."""
    thresholds = thresholds or np.arange(0.3, 0.75, 0.05)
    rows = []
    for t in thresholds:
        pred = (np.asarray(y_score) >= t).astype(int)
        tn, fp, fn, tp = confusion_matrix(y_true, pred, labels=[0, 1]).ravel()
        rows.append(
            {
                "threshold": round(float(t), 2),
                "flagged": int(pred.sum()),
                "precision": precision_score(y_true, pred, zero_division=0),
                "recall": recall_score(y_true, pred, zero_division=0),
                "f1": f1_score(y_true, pred, zero_division=0),
                "false_positives": int(fp),
                "false_negatives": int(fn),
            }
        )
    return pd.DataFrame(rows)


def text_report(y_true, y_score, threshold: float = 0.5) -> str:
    pred = (np.asarray(y_score) >= threshold).astype(int)
    return classification_report(
        y_true, pred, target_names=["retained", "churned"], digits=3
    )
