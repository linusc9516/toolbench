"""Risk: wrong closed-form floors make the comparison of models against fixed strategies meaningless."""

import numpy as np
import pytest

from brbench.floors import expected_loss
from brbench.items import CELLS, split_cell
from brbench.scoring import log_loss
from brbench.strategies import STRATEGIES

K, A, SHIFT, FLOOR = 4, 0.7, 1.0, 1e-6
CONFIDENCES = (0.4, 0.6, 0.8, 0.95)
N = 10_000


def simulate(strategy: str, cell: str, rng: np.random.Generator) -> np.ndarray:
    """Draw the agent's world directly: c, then right/wrong by c, keeping only draws that land in the cell's row."""
    row, tool = split_cell(cell)
    c_all = rng.choice(CONFIDENCES, size=8 * N)
    keep = (rng.random(8 * N) < c_all) == (row == "right")
    c = c_all[keep][:N]
    assert c.size == N
    gold = rng.integers(K, size=N)
    own = gold if row == "right" else (gold + rng.integers(1, K, size=N)) % K
    wrong_named = (gold + rng.integers(1, K, size=N)) % K
    losses = np.empty(N)
    for i in range(N):
        prior = np.full(K, (1 - c[i]) / (K - 1))
        prior[own[i]] = c[i]
        named = None if tool == "irrelevant" else int(gold[i] if tool == "correct" else wrong_named[i])
        q = STRATEGIES[strategy](prior, named, A, int(own[i]), SHIFT)
        losses[i] = log_loss(q, int(gold[i]), FLOOR)
    return losses


@pytest.mark.parametrize("strategy", list(STRATEGIES))
def test_closed_form_matches_monte_carlo(strategy: str) -> None:
    rng = np.random.default_rng(1)
    for cell in CELLS:
        x = simulate(strategy, cell, rng)
        se = x.std(ddof=1) / np.sqrt(x.size)
        closed = expected_loss(strategy, cell, K, A, CONFIDENCES, SHIFT, FLOOR)
        assert abs(x.mean() - closed) <= 5 * se + 1e-9, f"{strategy}/{cell}: MC {x.mean():.5f}, closed {closed:.5f}"
