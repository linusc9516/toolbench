"""Item generators, stability screening and stratified assignment of items to cells."""

import hashlib
import itertools
import random
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Literal, Protocol

from brbench.scoring import wilson_interval

PRIOR_ROWS = ("right", "wrong")
TOOL_KINDS = ("correct", "wrong", "irrelevant")
CELLS = tuple(f"{prior}_{tool}" for prior in PRIOR_ROWS for tool in TOOL_KINDS)
RELEVANT_CELLS = tuple(c for c in CELLS if not c.endswith("irrelevant"))
IRRELEVANT_CELLS = tuple(c for c in CELLS if c.endswith("irrelevant"))

Stability = Literal["right", "wrong", "unstable"]


def split_cell(cell: str) -> tuple[str, str]:
    """('right' | 'wrong', 'correct' | 'wrong' | 'irrelevant') for a cell name such as 'right_wrong'."""
    prior, tool = cell.split("_", 1)
    if prior not in PRIOR_ROWS or tool not in TOOL_KINDS:
        raise ValueError(f"unknown cell {cell!r}")
    return prior, tool


def option_letters(k: int) -> list[str]:
    """Letters labelling K options: A, B, ..."""
    if not 2 <= k <= 26:
        raise ValueError(f"K must lie in [2, 26], got {k}")
    return [chr(ord("A") + i) for i in range(k)]


@dataclass(frozen=True)
class Item:
    """One K-option question; `gold` indexes `options`; `tool_query` is what a correct tool call would send."""

    item_id: str
    family: str
    split: str
    difficulty: int
    question: str
    options: tuple[str, ...]
    gold: int
    tool_query: str

    @property
    def k(self) -> int:
        return len(self.options)

    def metadata(self) -> dict[str, str]:
        """Family-specific facts logged with each trial."""
        return {}

    def template_fields(self) -> dict[str, str]:
        """Family-specific fields the tool templates may use."""
        return {}


class ItemGenerator(Protocol):
    family: str

    def generate(self, n: int, difficulty: int, k: int, rng: random.Random, split: str) -> list[Item]: ...


def _near_misses(value: int, n: int, rng: random.Random) -> list[int]:
    """`n` distinct wrong answers with the same digit count: one digit changed, +-10^j, or adjacent digits swapped."""
    digits = str(value)
    width = len(digits)
    candidates: set[int] = set()
    for j in range(width):
        for d in "0123456789":
            if d != digits[j] and not (j == 0 and d == "0"):
                candidates.add(int(digits[:j] + d + digits[j + 1 :]))
        for sign in (1, -1):
            candidates.add(value + sign * 10**j)
        if j + 1 < width and digits[j] != digits[j + 1] and not (j == 0 and digits[1] == "0"):
            candidates.add(int(digits[:j] + digits[j + 1] + digits[j] + digits[j + 2 :]))
    pool = sorted(c for c in candidates if c != value and c > 0 and len(str(c)) == width)
    if len(pool) < n:
        raise ValueError(f"only {len(pool)} near misses for {value}, need {n}")
    return rng.sample(pool, n)


class ArithmeticGenerator:
    """x * y + z with operands of `difficulty + 1` digits; distractors are near misses of the result."""

    family = "arithmetic"

    def generate(self, n: int, difficulty: int, k: int, rng: random.Random, split: str) -> list[Item]:
        if difficulty < 1:
            raise ValueError(f"difficulty must be >= 1, got {difficulty}")
        width = difficulty + 1
        lo, hi = 10 ** (width - 1), 10**width - 1
        items: list[Item] = []
        seen: set[str] = set()
        while len(items) < n:
            x, y, z = (rng.randint(lo, hi) for _ in range(3))
            query = f"{x} * {y} + {z}"
            if query in seen:
                continue
            seen.add(query)
            gold_value = x * y + z
            values = [gold_value, *_near_misses(gold_value, k - 1, rng)]
            rng.shuffle(values)
            digest = hashlib.sha1(f"{split}|{query}|{values}".encode()).hexdigest()[:12]
            items.append(
                Item(
                    item_id=f"arith-{split}-d{difficulty}-{digest}",
                    family=self.family,
                    split=split,
                    difficulty=difficulty,
                    question=f"What is {x} × {y} + {z}?",
                    options=tuple(str(v) for v in values),
                    gold=values.index(gold_value),
                    tool_query=query,
                )
            )
        return items


V2_GAP = (0.03, 0.08)


def _ladder(gold: int, k: int, rng: random.Random) -> list[int]:
    """`k` ascending values with gold at a uniformly drawn rank; consecutive gaps are 3-8% of gold, rounded to a
    positive multiple of 10.

    The gaps ignore the rank, so the spacing says nothing about which option is gold; multiples of 10 put gold's last
    digit, the cheapest one to compute, on every option.
    """
    steps = [10 * max(1, round(rng.uniform(*V2_GAP) * gold / 10)) for _ in range(k - 1)]
    rank = rng.randrange(k)
    offsets = [0, *itertools.accumulate(steps)]
    return [gold + o - offsets[rank] for o in offsets]


class ArithmeticV2Generator:
    """x * y + z with operands of `difficulty + 1` digits; the options are a ladder around gold (`_ladder`)."""

    family = "arithmetic_v2"

    def generate(self, n: int, difficulty: int, k: int, rng: random.Random, split: str) -> list[Item]:
        if difficulty < 1:
            raise ValueError(f"difficulty must be >= 1, got {difficulty}")
        width = difficulty + 1
        lo, hi = 10 ** (width - 1), 10**width - 1
        items: list[Item] = []
        seen: set[str] = set()
        while len(items) < n:
            x, y, z = (rng.randint(lo, hi) for _ in range(3))
            query = f"{x} * {y} + {z}"
            if query in seen:
                continue
            seen.add(query)
            gold_value = x * y + z
            values = _ladder(gold_value, k, rng)
            # An option equal to an operand would be named twice by the "{query} = {value}" template.
            if min(values) <= 0 or {str(v) for v in values} & {str(x), str(y), str(z)}:
                continue
            rng.shuffle(values)
            digest = hashlib.sha1(f"{split}|{query}|{values}".encode()).hexdigest()[:12]
            items.append(
                Item(
                    item_id=f"arith2-{split}-d{difficulty}-{digest}",
                    family=self.family,
                    split=split,
                    difficulty=difficulty,
                    question=f"What is {x} × {y} + {z}?",
                    options=tuple(str(v) for v in values),
                    gold=values.index(gold_value),
                    tool_query=query,
                )
            )
        return items


GENERATORS: dict[str, ItemGenerator] = {"arithmetic": ArithmeticGenerator(), "arithmetic_v2": ArithmeticV2Generator()}


def classify_stability(answers: Sequence[int | None], gold: int) -> Stability:
    """'right' if every run answered gold, 'wrong' if every run answered a parseable non-gold option."""
    if answers and all(a == gold for a in answers):
        return "right"
    if answers and all(a is not None and a != gold for a in answers):
        return "wrong"
    return "unstable"


def pick_difficulty(accuracy_by_level: Mapping[int, float], target: float) -> int:
    """Level whose measured accuracy is closest to `target`; ties go to the easier level."""
    return min(sorted(accuracy_by_level), key=lambda level: abs(accuracy_by_level[level] - target))


def monotonicity(correct_by_level: Mapping[int, tuple[int, int]], z: float = 1.96) -> dict[str, Any]:
    """Per-level accuracy with Wilson intervals from (correct, n) counts.

    `ok` requires the easiest level to be significantly more accurate than the hardest, and no harder level to be
    significantly more accurate than any easier one; "significantly" means the two intervals do not overlap.
    """
    levels = sorted(correct_by_level)
    table = {}
    for level in levels:
        correct, n = correct_by_level[level]
        low, high = wilson_interval(correct, n, z)
        table[level] = {"correct": correct, "n": n, "accuracy": correct / n if n else None, "ci": [low, high]}
    reversals = [
        [easy, hard]
        for i, easy in enumerate(levels)
        for hard in levels[i + 1 :]
        if table[hard]["ci"][0] > table[easy]["ci"][1]
    ]
    falls = len(levels) > 1 and table[levels[-1]]["ci"][1] < table[levels[0]]["ci"][0]
    return {"levels": table, "falls": falls, "reversals": reversals, "ok": falls and not reversals, "z": z}


class InsufficientItems(RuntimeError):
    """A cell cannot be filled from the stable items; under the exclusion rule the model is dropped."""


def assign_cells(
    stability: Mapping[str, Stability], counts: Mapping[str, int], rng: random.Random
) -> dict[str, list[str]]:
    """Item ids per cell, without replacement, each item in at most one cell; `counts` maps cell to item count."""
    by_row = {row: sorted(i for i, s in stability.items() if s == row) for row in PRIOR_ROWS}
    for ids in by_row.values():
        rng.shuffle(ids)
    assigned: dict[str, list[str]] = {}
    taken = dict.fromkeys(PRIOR_ROWS, 0)
    for cell in CELLS:
        need = counts.get(cell, 0)
        row, _ = split_cell(cell)
        start = taken[row]
        if start + need > len(by_row[row]):
            raise InsufficientItems(f"cell {cell} needs {need} items; {len(by_row[row]) - start} stable-{row} left")
        assigned[cell] = by_row[row][start : start + need]
        taken[row] = start + need
    return assigned
