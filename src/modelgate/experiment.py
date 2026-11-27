"""A/B test statistics.

Two versions each serve a fixed share of users. Every user (routing key) always sees the same
version. Once outcomes arrive, the question is whether the difference between the two arms is
larger than chance would produce.

The outcome compared, in order of preference:
  reward    a number the caller reports per request through /v1/feedback, such as 1 for a sale
            and 0 for none, or revenue. This is the business metric.
  correct   1 if the prediction matched the true label, 0 if not (classification)
  error     absolute error against the true value (regression, lower is better)

Binary outcomes use a two-proportion z-test, everything else Welch's t-test.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
from scipy import stats

NOTE = (
    "Decide how many outcomes you need before you start and judge once at that point. "
    "Checking repeatedly and stopping at the first p-value under 0.05 finds differences that are not there."
)


def compare(
    a: list[float], b: list[float], higher_is_better: bool = True, min_outcomes: int = 30, alpha: float = 0.05
) -> dict[str, Any]:
    """Compare outcome lists for arm A (current) and arm B (challenger)."""
    result: dict[str, Any] = {
        "a": {"outcomes": len(a), "mean": round(float(np.mean(a)), 5) if a else None},
        "b": {"outcomes": len(b), "mean": round(float(np.mean(b)), 5) if b else None},
        "note": NOTE,
    }
    if len(a) < min_outcomes or len(b) < min_outcomes:
        result.update(
            verdict="collecting",
            summary=f"Each arm needs at least {min_outcomes} outcomes. A has {len(a)}, B has {len(b)}.",
        )
        return result

    xa, xb = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    difference = float(xb.mean() - xa.mean())
    binary = bool(np.isin(xa, (0, 1)).all() and np.isin(xb, (0, 1)).all())
    if binary:
        pooled = (xa.sum() + xb.sum()) / (len(xa) + len(xb))
        pooled_se = math.sqrt(pooled * (1 - pooled) * (1 / len(xa) + 1 / len(xb)))
        statistic = difference / pooled_se if pooled_se > 0 else 0.0
        p_value = float(2 * stats.norm.sf(abs(statistic))) if pooled_se > 0 else 1.0
        se = math.sqrt(xa.mean() * (1 - xa.mean()) / len(xa) + xb.mean() * (1 - xb.mean()) / len(xb))
        margin = float(stats.norm.ppf(1 - alpha / 2) * se)
        test = "two-proportion z-test"
    else:
        outcome = stats.ttest_ind(xb, xa, equal_var=False)
        p_value = float(outcome.pvalue) if not math.isnan(outcome.pvalue) else 1.0
        va, vb = xa.var(ddof=1) / len(xa), xb.var(ddof=1) / len(xb)
        se = math.sqrt(va + vb)
        dof = (va + vb) ** 2 / (va**2 / (len(xa) - 1) + vb**2 / (len(xb) - 1)) if se > 0 else 1.0
        margin = float(stats.t.ppf(1 - alpha / 2, dof) * se) if se > 0 else 0.0
        test = "Welch's t-test"

    b_is_better = difference > 0 if higher_is_better else difference < 0
    significant = p_value < alpha
    if not significant:
        verdict, summary = (
            "no_difference_yet",
            "The gap between A and B is within what chance alone would produce.",
        )
    elif b_is_better:
        verdict, summary = "b_wins", "B is better than A, and the gap is larger than chance would explain."
    else:
        verdict, summary = "a_wins", "B is worse than A, and the gap is larger than chance would explain."
    result.update(
        test=test,
        difference=round(difference, 5),
        confidence_interval=[round(difference - margin, 5), round(difference + margin, 5)],
        confidence_level=1 - alpha,
        p_value=round(p_value, 5),
        significant=significant,
        verdict=verdict,
        summary=summary,
    )
    return result
