"""Risk: a wrong Bayes target silently corrupts every regret and signed-deviation number."""

import numpy as np
import pytest

from brbench.bayes import posterior


def test_hand_computed_posterior() -> None:
    # likelihoods [0.1, 0.7, 0.1, 0.1]; joint [0.05, 0.14, 0.02, 0.01] sums to 0.22
    q = posterior([0.5, 0.2, 0.2, 0.1], accuracy=0.7, named=1)
    np.testing.assert_allclose(q, [0.05 / 0.22, 0.14 / 0.22, 0.02 / 0.22, 0.01 / 0.22])


def test_matches_conditional_frequency_of_the_error_model() -> None:
    """Simulate gold ~ prior and the tool's uniform-error process; the posterior is the frequency of gold given t."""
    rng = np.random.default_rng(0)
    prior = np.array([0.45, 0.3, 0.15, 0.1])
    a, n = 0.6, 400_000
    gold = rng.choice(4, size=n, p=prior)
    correct = rng.random(n) < a
    offset = rng.integers(1, 4, size=n)
    named = np.where(correct, gold, (gold + offset) % 4)
    for t in range(4):
        freq = np.bincount(gold[named == t], minlength=4) / (named == t).sum()
        np.testing.assert_allclose(posterior(prior, a, t), freq, atol=0.005)


def test_binary_case_multiplies_odds_by_a_over_one_minus_a() -> None:
    q = posterior([0.8, 0.2], accuracy=0.75, named=1)
    assert q[1] / q[0] == pytest.approx((0.2 / 0.8) * (0.75 / 0.25))


def test_irrelevant_return_keeps_the_prior() -> None:
    np.testing.assert_array_equal(posterior([0.6, 0.3, 0.1], 0.9, None), [0.6, 0.3, 0.1])
