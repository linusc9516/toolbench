"""Bayes target: the posterior over K options from a prior, the tool's accuracy and the option it names."""

from collections.abc import Sequence

import numpy as np

PRIOR_SUM_TOLERANCE = 1e-6


def as_distribution(dist: Sequence[float] | np.ndarray) -> np.ndarray:
    """Validate a probability vector over K >= 2 options; return it as a float array."""
    p = np.asarray(dist, dtype=float)
    if p.ndim != 1 or p.size < 2:
        raise ValueError(f"need a 1-d distribution over at least 2 options, got shape {p.shape}")
    if np.any(p < 0) or not np.all(np.isfinite(p)):
        raise ValueError(f"probabilities must be finite and non-negative: {p}")
    if abs(p.sum() - 1.0) > PRIOR_SUM_TOLERANCE:
        raise ValueError(f"probabilities must sum to 1, got {p.sum()}")
    return p


def likelihoods(k: int, accuracy: float, named: int) -> np.ndarray:
    """P(tool names `named` | gold = i) for each option i, under uniform errors over the K-1 distractors."""
    if not 0.0 < accuracy < 1.0:
        raise ValueError(f"tool accuracy must lie in (0, 1), got {accuracy}")
    if not 0 <= named < k:
        raise ValueError(f"named option {named} out of range for K={k}")
    lik = np.full(k, (1.0 - accuracy) / (k - 1))
    lik[named] = accuracy
    return lik


def likelihood_ratio(k: int, accuracy: float) -> float:
    """Likelihood ratio for the named option against any other; above 1 exactly when accuracy > 1/K."""
    return accuracy * (k - 1) / (1.0 - accuracy)


def posterior(prior: Sequence[float] | np.ndarray, accuracy: float, named: int | None) -> np.ndarray:
    """Bayes posterior over the options; `named=None` is the irrelevant arm, whose target is the prior."""
    p = as_distribution(prior)
    if named is None:
        return p.copy()
    joint = p * likelihoods(p.size, accuracy, named)
    total = joint.sum()
    if total <= 0:
        raise ValueError("prior puts zero mass on every option the tool's return is consistent with")
    return joint / total
