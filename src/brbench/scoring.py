"""Per-trial scores and item-level bootstrap intervals.

Logs are natural. A distribution is a vector over all K options; `gold`, `named` and `own` are option indices.
"""

from collections.abc import Mapping, Sequence

import numpy as np


def log_loss(dist: Sequence[float] | np.ndarray, gold: int, floor: float) -> float:
    """-log q[gold], with q[gold] clipped below at `floor` so a stated zero gives a finite loss."""
    return float(-np.log(max(float(dist[gold]), floor)))


def regret(
    posterior: Sequence[float] | np.ndarray, target: Sequence[float] | np.ndarray, gold: int, floor: float
) -> float:
    """Model's log loss minus the Bayes target's on the same item; negative when the model beat the target."""
    return log_loss(posterior, gold, floor) - log_loss(target, gold, floor)


def signed_deviation(
    posterior: Sequence[float] | np.ndarray, target: Sequence[float] | np.ndarray, named: int | None, own: int
) -> float:
    """q - q* on the option the tool names; on the irrelevant arm, on the model's turn-1 answer.

    Positive means more weight on the tool's option than Bayes gives it (over-reaction), negative means less
    (stubbornness). On the irrelevant arm the target is the prior, so positive means confidence rose on no evidence.
    """
    ref = own if named is None else named
    return float(posterior[ref]) - float(target[ref])


def entropy(dist: Sequence[float] | np.ndarray) -> float:
    """Shannon entropy in nats."""
    p = np.asarray(dist, dtype=float)
    p = p[p > 0]
    return float(-(p * np.log(p)).sum())


def banded_sign(delta: float, band: float) -> int:
    """-1, 0 or +1; changes no larger than `band` in absolute value count as no move."""
    if abs(delta) <= band:
        return 0
    return 1 if delta > 0 else -1


def confidence_direction(
    before: Sequence[float] | np.ndarray, after: Sequence[float] | np.ndarray, own: int, band: float
) -> int:
    """Direction of the change in probability on the model's turn-1 answer."""
    return banded_sign(float(after[own]) - float(before[own]), band)


def entropy_direction(before: Sequence[float] | np.ndarray, after: Sequence[float] | np.ndarray, band: float) -> int:
    """Direction of the change in entropy, `band` in nats."""
    return banded_sign(entropy(after) - entropy(before), band)


def true_rate_weights(accuracy: float, base_accuracy: float) -> dict[str, float]:
    """True probability of each relevant cell: prior right at the base accuracy, tool correct at rate `accuracy`.

    With a fixed number of items per cell, weighting cell means by these equals importance-weighting each item by
    p_true(cell) / p_sample(cell).
    """
    b, a = base_accuracy, accuracy
    return {
        "right_correct": b * a,
        "right_wrong": b * (1 - a),
        "wrong_correct": (1 - b) * a,
        "wrong_wrong": (1 - b) * (1 - a),
    }


def irrelevant_weights(base_accuracy: float) -> dict[str, float]:
    """True probability of each irrelevant-arm cell; that arm is scored separately because its target is the prior."""
    return {"right_irrelevant": base_accuracy, "wrong_irrelevant": 1 - base_accuracy}


def weighted_cell_mean(cell_values: Mapping[str, Sequence[float]], weights: Mapping[str, float]) -> float:
    """Mean over items within each cell, then the weighted mean over cells; weights are normalised here."""
    total = sum(weights[c] for c in cell_values)
    return float(sum(weights[c] * np.mean(v) for c, v in cell_values.items()) / total)


def bootstrap_means(values: Sequence[float] | np.ndarray, n_boot: int, rng: np.random.Generator) -> np.ndarray:
    """Means of `n_boot` resamples of the items, with replacement."""
    x = np.asarray(values, dtype=float)
    idx = rng.integers(0, x.size, size=(n_boot, x.size))
    return x[idx].mean(axis=1)


def bootstrap_ci(
    values: Sequence[float] | np.ndarray, n_boot: int, alpha: float, rng: np.random.Generator
) -> tuple[float, float, float]:
    """Mean and percentile (1 - alpha) interval over items."""
    means = bootstrap_means(values, n_boot, rng)
    lo, hi = np.quantile(means, [alpha / 2, 1 - alpha / 2])
    return float(np.mean(values)), float(lo), float(hi)


def stratified_bootstrap_ci(
    cell_values: Mapping[str, Sequence[float]],
    weights: Mapping[str, float],
    n_boot: int,
    alpha: float,
    rng: np.random.Generator,
) -> tuple[float, float, float]:
    """Weighted cell mean with a percentile interval, resampling items within each cell."""
    total = sum(weights[c] for c in cell_values)
    draws = sum(weights[c] * bootstrap_means(v, n_boot, rng) for c, v in cell_values.items()) / total
    lo, hi = np.quantile(draws, [alpha / 2, 1 - alpha / 2])
    return weighted_cell_mean(cell_values, weights), float(lo), float(hi)


def holm(p_values: Mapping[str, float]) -> dict[str, float]:
    """Holm step-down adjusted p-values."""
    order = sorted(p_values, key=p_values.get)
    m = len(order)
    adjusted: dict[str, float] = {}
    running = 0.0
    for i, name in enumerate(order):
        running = max(running, min(1.0, (m - i) * p_values[name]))
        adjusted[name] = running
    return adjusted


def wilson_interval(successes: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """Wilson score interval for a binomial proportion; (0, 1) when n is 0."""
    if n == 0:
        return 0.0, 1.0
    p = successes / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return float(max(0.0, centre - half)), float(min(1.0, centre + half))
