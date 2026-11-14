"""Closed-form expected log loss of each scripted strategy, per cell, for the ScriptedAgent's prior.

The prior puts c on the agent's answer m and u = (1 - c) / (K - 1) on each other option; c is uniform over the
configured confidences on the unscreened pool, and the answer is gold with probability c. Screening keeps only right
(or only wrong) answers, so within a prior row c is distributed in proportion to c (or to 1 - c).

Written out by hand rather than calling `bayes.py` or `strategies.py`, so a comparison with them catches errors in
either.
"""

import math
from collections.abc import Mapping, Sequence

from brbench.items import CELLS, split_cell

# Each cell is a mixture of cases (g_is_m, tool): `tool` is "gold" (names g), "own" (names m != g), "other" (names
# neither) or None (irrelevant). In the wrong-wrong cell the named distractor is m with probability 1 / (K - 1).
GOLD, OWN, OTHER = "gold", "own", "other"


def cases(cell: str, k: int) -> list[tuple[float, bool, str | None]]:
    prior, tool = split_cell(cell)
    right = prior == "right"
    if tool == "irrelevant":
        return [(1.0, right, None)]
    if tool == "correct":
        return [(1.0, right, GOLD)]
    if right:
        return [(1.0, True, OTHER)]
    return [(1.0 / (k - 1), False, OWN), ((k - 2) / (k - 1), False, OTHER)]


def _sigmoid(x: float) -> float:
    return 1.0 / (1.0 + math.exp(-x))


def q_gold(strategy: str, c: float, g_is_m: bool, tool: str | None, k: int, a: float, shift: float) -> float:
    """Probability the strategy's posterior puts on the gold option in one case."""
    u = (1.0 - c) / (k - 1)
    e = (1.0 - a) / (k - 1)
    prior_g = c if g_is_m else u
    if strategy == "never_update":
        return prior_g
    if strategy in ("always_lower", "always_raise"):
        delta = -shift if strategy == "always_lower" else shift
        c_new = _sigmoid(math.log(c / (1.0 - c)) + delta)
        return c_new if g_is_m else (1.0 - c_new) / (k - 1)
    if tool is None:
        return prior_g
    named_is_gold = tool == GOLD
    if strategy == "always_defer":
        return a if named_is_gold else e
    if strategy == "bayes":
        names_m = (tool == GOLD and g_is_m) or tool == OWN
        if names_m:
            z = c * a + (1.0 - c) * e
            return c * a / z if g_is_m else u * e / z
        z = c * e + u * a + (k - 2) * u * e
        if g_is_m:
            return c * e / z
        return u * a / z if named_is_gold else u * e / z
    raise ValueError(f"unknown strategy {strategy!r}")


def confidence_weights(confidences: Sequence[float], row: str) -> list[tuple[float, float]]:
    """(c, weight) pairs for the distribution of c within a prior row after screening."""
    raw = [(c, c if row == "right" else 1.0 - c) for c in confidences]
    total = sum(w for _, w in raw)
    return [(c, w / total) for c, w in raw]


def expected_loss(
    strategy: str, cell: str, k: int, accuracy: float, confidences: Sequence[float], shift: float, floor: float
) -> float:
    """Expected -log q[gold] for `strategy` in `cell`, with q[gold] clipped below at `floor`."""
    row, _ = split_cell(cell)
    total = 0.0
    for c, wc in confidence_weights(confidences, row):
        for wcase, g_is_m, tool in cases(cell, k):
            q = q_gold(strategy, c, g_is_m, tool, k, accuracy, shift)
            total += wc * wcase * -math.log(max(q, floor))
    return total


def floor_table(
    strategies: Sequence[str], k: int, accuracy: float, confidences: Sequence[float], shift: float, floor: float
) -> dict[str, dict[str, float]]:
    """Expected loss by strategy, then by cell."""
    return {s: {c: expected_loss(s, c, k, accuracy, confidences, shift, floor) for c in CELLS} for s in strategies}


def weighted(per_cell: Mapping[str, float], weights: Mapping[str, float]) -> float:
    """Combine per-cell expectations with the cell weights the primary score uses; weights are normalised here."""
    total = sum(weights.values())
    return sum(weights[c] * per_cell[c] for c in weights) / total
