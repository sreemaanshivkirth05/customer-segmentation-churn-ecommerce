"""
Power analysis for the retention experiment described in
docs/EXPERIMENT_DESIGN.md.

    python -m src.experiment

The model says who is likely to churn. It does not say whether contacting
them changes anything - that is a causal question, and the only way to
answer it is to withhold the treatment from a random subset and compare.
Everything here sizes that test.
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
from scipy import stats

from . import config


def sample_size_two_proportions(
    baseline: float,
    lift: float,
    alpha: float = 0.05,
    power: float = 0.80,
    two_sided: bool = True,
) -> int:
    """
    Customers per arm for detecting an absolute change of `lift` on a
    proportion, using the normal approximation.

    n = (z_alpha * sqrt(2 p_bar q_bar) + z_beta * sqrt(p1 q1 + p2 q2))^2 / delta^2
    """
    p1, p2 = baseline, baseline + lift
    z_alpha = stats.norm.ppf(1 - alpha / (2 if two_sided else 1))
    z_beta = stats.norm.ppf(power)
    p_bar = (p1 + p2) / 2

    numerator = (
        z_alpha * np.sqrt(2 * p_bar * (1 - p_bar))
        + z_beta * np.sqrt(p1 * (1 - p1) + p2 * (1 - p2))
    ) ** 2
    return int(np.ceil(numerator / (lift ** 2)))


def mde_two_proportions(
    baseline: float, n_per_arm: int, alpha: float = 0.05, power: float = 0.80
) -> float:
    """
    The smallest absolute change a test of this size can reliably detect.

    Solved numerically because the variance term depends on the effect
    being solved for.
    """
    lo, hi = 1e-5, 0.5
    for _ in range(80):
        mid = (lo + hi) / 2
        if sample_size_two_proportions(baseline, mid, alpha, power) > n_per_arm:
            lo = mid
        else:
            hi = mid
    return hi


def sample_size_continuous(
    std: float, mde: float, alpha: float = 0.05, power: float = 0.80
) -> int:
    """Customers per arm for detecting `mde` on a continuous outcome."""
    z_alpha = stats.norm.ppf(1 - alpha / 2)
    z_beta = stats.norm.ppf(power)
    return int(np.ceil(2 * ((z_alpha + z_beta) * std / mde) ** 2))


def design(dataset: pd.DataFrame, oof_proba=None) -> dict:
    """
    Size the experiment from the actual customer base rather than from
    assumed numbers.
    """
    if oof_proba is None:
        scored = pd.read_csv(config.DATA_PROCESSED / "churn_scored_customers.csv")
        frame = scored.rename(columns={"churn_probability": "risk"})
    else:
        frame = dataset.assign(risk=oof_proba)

    frame = frame.copy()
    frame["expected_loss"] = frame["risk"] * frame["expected_6m_revenue"]

    # The eligible population: customers a campaign would plausibly contact.
    eligible = frame[frame["risk"] >= 0.35]
    baseline_retention = 1 - eligible[config.TARGET_COLUMN].mean()

    # Primary outcome: retention rate among contacted customers.
    scenarios = []
    for lift in [0.02, 0.03, 0.05, 0.08, 0.10]:
        n = sample_size_two_proportions(baseline_retention, lift)
        scenarios.append(
            {
                "absolute_lift_pp": round(lift * 100, 1),
                "relative_lift_pct": round(lift / baseline_retention * 100, 1),
                "n_per_arm": n,
                "n_total": n * 2,
                "feasible": bool(n * 2 <= len(eligible)),
            }
        )

    # What the available population can actually detect.
    half = len(eligible) // 2
    mde = mde_two_proportions(baseline_retention, half)

    # Secondary outcome: revenue per customer. Heavily skewed, so the
    # continuous MDE is dominated by the standard deviation.
    revenue_std = float(eligible["expected_6m_revenue"].std())
    revenue_mean = float(eligible["expected_6m_revenue"].mean())
    revenue_n = sample_size_continuous(revenue_std, revenue_mean * 0.10)

    return {
        "eligible_population": len(eligible),
        "baseline_retention_rate": round(float(baseline_retention), 4),
        "scenarios": scenarios,
        "max_power": {
            "n_per_arm": half,
            "mde_absolute_pp": round(mde * 100, 2),
            "mde_relative_pct": round(mde / baseline_retention * 100, 1),
        },
        "revenue_outcome": {
            "mean": round(revenue_mean, 2),
            "std": round(revenue_std, 2),
            "n_per_arm_for_10pct_mde": revenue_n,
            "detectable_with_available_sample": bool(revenue_n <= half),
        },
        "assumptions": {
            "alpha": 0.05,
            "power": 0.80,
            "two_sided": True,
            "eligibility_threshold": 0.35,
        },
    }


def main() -> None:
    dataset = pd.read_csv(
        config.DATA_PROCESSED / f"modeling_dataset_{config.SNAPSHOT_DATE.date()}.csv"
    )
    result = design(dataset)

    out = config.REPORTS / "experiment_design.json"
    out.write_text(json.dumps(result, indent=2))

    print(f"eligible population      : {result['eligible_population']:,}")
    print(f"baseline retention       : {result['baseline_retention_rate']:.1%}")
    print(f"MDE at full population   : "
          f"{result['max_power']['mde_absolute_pp']:.2f}pp "
          f"({result['max_power']['mde_relative_pct']:.1f}% relative)")
    print()
    print(pd.DataFrame(result["scenarios"]).to_string(index=False))
    print()
    rev = result["revenue_outcome"]
    print(f"revenue outcome: mean £{rev['mean']:,.0f}, sd £{rev['std']:,.0f}")
    print(f"  n/arm for a 10% revenue MDE: {rev['n_per_arm_for_10pct_mde']:,} "
          f"({'feasible' if rev['detectable_with_available_sample'] else 'NOT feasible'})")
    print(f"\nwritten to {out}")


if __name__ == "__main__":
    main()
