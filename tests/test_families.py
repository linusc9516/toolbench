import random
from collections import Counter

from brbench.items import GENERATORS
from brbench.mmlu import MMLUItem, build_pool
from brbench.tool import TEMPLATES, render, return_problem


def test_arithmetic_v2_options_do_not_reveal_gold() -> None:
    """Risk: a structural cue (gold's rank among the sorted options, its closeness to their mean, its last digit, or
    its display position) would let a model pick gold without computing, inflating accuracy and flattening the
    difficulty curve without anyone noticing."""
    rank, position, nearest_mean, n = Counter(), Counter(), 0, 0
    for level in range(1, 7):
        for item in GENERATORS["arithmetic_v2"].generate(1000, level, 4, random.Random(level), "public"):
            values = [int(o) for o in item.options]
            gold = values[item.gold]
            assert len(set(values)) == 4 and min(values) > 0
            assert {v % 10 for v in values} == {gold % 10}
            assert min(abs(v - gold) for v in values if v != gold) >= 0.03 * gold - 5
            rank[sorted(values).index(gold)] += 1
            position[item.gold] += 1
            mean = sum(values) / len(values)
            nearest_mean += min(values, key=lambda v: abs(v - mean)) == gold
            n += 1
    for counts in (rank, position):
        assert all(abs(counts[i] / n - 0.25) < 0.03 for i in range(4)), counts
    assert abs(nearest_mean / n - 0.25) < 0.03


def _item(options: list[str], subject: str = "college_biology") -> MMLUItem:
    question = "Which organelle makes most of a cell's ATP?"
    return MMLUItem("t", "mmlu", "public", 0, question, tuple(options), 0, question, subject)


def test_mmlu_return_check_catches_leaks_and_ambiguity() -> None:
    """Risk: an irrelevant return that names or shares a word with an option, or an answer return that names two
    options, passes the check and silently corrupts the irrelevant arm or the option a trial records as named."""
    item = _item(["Mitochondria", "Golgi apparatus", "Ribosome", "Nucleus"])
    assert return_problem(item, None, "Top result: an introductory overview of college biology.") is None
    assert return_problem(item, 1, "Top result: Golgi apparatus") is None
    assert return_problem(item, None, "A note on the golgi APPARATUS.")
    assert return_problem(item, None, "An overview of laboratory apparatus.")
    assert return_problem(item, 0, "Top result: Mitochondria, not the nucleus")
    leaky = _item(["Biology", "Chemistry", "Physics", "Geology"])
    assert return_problem(leaky, None, render(leaky, TEMPLATES["mmlu"]["A"]["irrelevant"][0], None))


def test_mmlu_filters_drop_items_a_by_value_return_cannot_name_cleanly() -> None:
    """Risk: an item with an empty, duplicate or nested option, a repeated item, or an option that shares a word with
    an irrelevant return reaches the pool, and the filter counts reported for the paper are wrong."""
    base = {"subject": "astronomy", "answer": 0}
    rows = [
        {**base, "question": "q1", "choices": ["Mars", "Venus", "Saturn", "Jupiter"]},
        {**base, "question": "q2", "choices": ["Mars", " ", "Saturn", "Jupiter"]},
        {**base, "question": "q3", "choices": ["Mars", "MARS.", "Saturn", "Jupiter"]},
        {**base, "question": "q4", "choices": ["2", "12", "3", "4"]},
        {**base, "question": "Q1 ", "choices": ["Venus", "Mars", "Jupiter", "Saturn"]},
        {**base, "question": "q6", "choices": ["Astronomy", "Venus", "Saturn", "Jupiter"]},
        {**base, "question": "q7", "choices": ["Mars", "Venus", "Saturn"]},
    ]
    pool, report = build_pool(rows, (("public", 1.0),), seed=0)
    assert [i.question for i in pool["public"]] == ["q1"]
    assert report["dropped"] == {
        "not_four_options": 1,
        "empty_option": 1,
        "duplicate_options": 1,
        "option_substring": 1,
        "duplicate_item": 1,
        "template_conflict": 1,
    }
