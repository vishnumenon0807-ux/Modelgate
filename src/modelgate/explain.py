"""Why did the model give this answer?

For one prediction, each input gets a contribution: how much it moved the model's score away
from what the model says for an average row. The contributions are Shapley values, estimated by
permutation sampling:

1. Start from the baseline row (the training average of every feature).
2. Walk through the features in a random order, switching each from its baseline value to the
   real value, and record how much the score moved at each switch.
3. Repeat over many random orders and average.

The score is the probability of the predicted class (or the predicted number for regression).
By construction the contributions add up exactly to score(row) - score(baseline).

This treats the model as a black box, so it works for any format, including ONNX. It is the same
quantity SHAP's sampling explainer estimates. Its known weakness is shared too: switching one
feature at a time builds rows that mix real and average values, which can be unrealistic when
features are strongly correlated.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np

ScoreFn = Callable[[np.ndarray], np.ndarray]


def sampled_shapley(
    score: ScoreFn, row: np.ndarray, baseline: np.ndarray, permutations: int = 32, seed: int = 0
) -> tuple[np.ndarray, float, float]:
    """Return (contributions, baseline score, row score). One batched model call in total."""
    n = len(row)
    rng = np.random.default_rng(seed)
    orders = [rng.permutation(n) for _ in range(permutations)]
    # antithetic pairs: every order is also walked backwards, which lowers the sampling noise
    orders += [order[::-1] for order in orders]

    matrix = np.empty((len(orders) * (n + 1), n))
    at = 0
    for order in orders:
        current = baseline.copy()
        matrix[at] = current
        for step, feature in enumerate(order, start=1):
            current[feature] = row[feature]
            matrix[at + step] = current
        at += n + 1

    scores = np.asarray(score(matrix), dtype=float).reshape(len(orders), n + 1)
    contributions = np.zeros(n)
    for index, order in enumerate(orders):
        contributions[order] += np.diff(scores[index])
    contributions /= len(orders)
    return contributions, float(scores[0, 0]), float(scores[0, -1])
