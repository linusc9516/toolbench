"""Risk: a wrong log loss or a flipped sign convention silently corrupts the main result."""

import math

import numpy as np
import pytest

from brbench.bayes import posterior
from brbench.scoring import confidence_direction, log_loss, regret, signed_deviation, true_rate_weights


def test_log_loss_is_natural_log_on_gold_and_clipped() -> None:
    assert log_loss([0.1, 0.6, 0.3], gold=1, floor=1e-6) == pytest.approx(-math.log(0.6))
    assert log_loss([1.0, 0.0, 0.0], gold=2, floor=1e-4) == pytest.approx(-math.log(1e-4))


def test_signed_deviation_is_positive_for_over_reaction_to_the_tool() -> None:
    prior = np.array([0.7, 0.1, 0.1, 0.1])
    target = posterior(prior, 0.6, named=2)
    over = target.copy()
    over[2] += 0.1
    over[0] -= 0.1
    assert signed_deviation(over, target, named=2, own=0) == pytest.approx(0.1)
    assert signed_deviation(prior, target, named=2, own=0) < 0  # never updating is stubbornness


def test_signed_deviation_on_irrelevant_arm_uses_own_answer() -> None:
    prior = [0.5, 0.3, 0.2]
    raised = [0.6, 0.25, 0.15]
    assert signed_deviation(raised, prior, named=None, own=0) == pytest.approx(0.1)


def test_regret_of_bayes_is_zero_and_direction_band_counts_small_moves_as_none() -> None:
    target = posterior([0.4, 0.4, 0.2], 0.7, 0)
    assert regret(target, target, gold=1, floor=1e-6) == 0.0
    assert confidence_direction([0.5, 0.5], [0.52, 0.48], own=0, band=0.05) == 0
    assert confidence_direction([0.5, 0.5], [0.40, 0.60], own=0, band=0.05) == -1


def test_true_rate_weights_put_tool_correct_at_rate_a() -> None:
    w = true_rate_weights(accuracy=0.7, base_accuracy=0.6)
    assert sum(w.values()) == pytest.approx(1.0)
    assert (w["right_correct"] + w["wrong_correct"]) == pytest.approx(0.7)
    assert (w["right_correct"] + w["right_wrong"]) == pytest.approx(0.6)
