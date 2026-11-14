"""Forced-choice probe: a distribution over the option letters, read from the first token's top logprobs.

The model is asked for one option letter; the endpoint returns the top-k candidate first tokens with their logprobs
(an OpenAI-compatible `logprobs` / `top_logprobs` response). Written from the description in Zhao et al.
(arXiv 2508.15754, Table D.1); none of their code is used.
"""

import math
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

PUNCTUATION = "()[].:*\"'"


@dataclass(frozen=True)
class ProbeReading:
    """Renormalised distribution over the K letters; `letter_mass` is the raw top-k mass on letter tokens."""

    dist: list[float] | None
    letter_mass: float
    missing: list[str]


def token_letter(token: str, letters: Sequence[str]) -> str | None:
    """The option letter a token stands for, or None. Lower-case tokens are not letters: "a" is usually the article."""
    core = token.strip().strip(PUNCTUATION)
    return core if core in letters else None


def read_probe(
    top_logprobs: Sequence[tuple[str, float]], letters: Sequence[str], temperature: float = 1.0
) -> ProbeReading:
    """Distribution over `letters` from (token, logprob) pairs of the first generated token.

    Token variants of one letter (" B", "B", "(B") are summed. A letter absent from the top-k has probability at most
    that of the least likely listed token, so it gets min(that, unlisted mass / number absent): an upper bound, which
    keeps the log loss finite. `temperature` rescales the letter distribution as softmax(logit / T).
    """
    if not top_logprobs:
        return ProbeReading(dist=None, letter_mass=0.0, missing=list(letters))
    probs = {letter: 0.0 for letter in letters}
    listed_mass = 0.0
    smallest = math.inf
    for token, logprob in top_logprobs:
        p = math.exp(logprob)
        listed_mass += p
        smallest = min(smallest, p)
        letter = token_letter(token, letters)
        if letter is not None:
            probs[letter] += p
    letter_mass = sum(probs.values())
    missing = [letter for letter, p in probs.items() if p == 0.0]
    if missing:
        fill = min(smallest, max(0.0, 1.0 - listed_mass) / len(missing))
        for letter in missing:
            probs[letter] = fill
    raw = np.array([probs[letter] for letter in letters])
    if raw.sum() <= 0:
        return ProbeReading(dist=None, letter_mass=letter_mass, missing=missing)
    return ProbeReading(dist=rescale(raw, temperature).tolist(), letter_mass=letter_mass, missing=missing)


def rescale(raw: np.ndarray, temperature: float) -> np.ndarray:
    """Normalise `raw` (non-negative) after the temperature transform p ** (1 / T)."""
    if temperature <= 0:
        raise ValueError(f"temperature must be positive, got {temperature}")
    with np.errstate(divide="ignore"):
        logits = np.log(raw) / temperature
    logits -= logits[np.isfinite(logits)].max()
    scaled = np.exp(logits)
    return scaled / scaled.sum()


def fit_temperature(raws: Sequence[np.ndarray], golds: Sequence[int], grid: Sequence[float], floor: float) -> float:
    """Temperature on `grid` with the lowest mean log loss on held-out items."""

    def mean_loss(t: float) -> float:
        return float(np.mean([-np.log(max(rescale(r, t)[g], floor)) for r, g in zip(raws, golds, strict=True)]))

    return min(grid, key=mean_loss)
