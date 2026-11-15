import random

import pytest

from brbench.degrade import plan_degrade_trials, render_degraded
from brbench.mmlu import MMLUItem


def item(index: int, options: tuple[str, ...] = ("Mitosis", "Meiosis", "Osmosis", "Diffusion")) -> MMLUItem:
    return MMLUItem(
        item_id=f"mmlu-public-biology-r{index:05d}",
        family="mmlu",
        split="public",
        difficulty=0,
        question=f"Question {index}?",
        options=options,
        gold=0,
        tool_query=f"Question {index}?",
        subject="high_school_biology",
    )


def config(error_wording: list[str]) -> dict:
    return {
        "task": {"seed": 1},
        "tool": {"accuracy": 0.8},
        "targets": {"split": "public", "history_template_set": "A"},
        "design": {
            "n_episodes": [0, 2],
            "history_tool": "stated_rate",
            "wording": {
                "obfuscated": ["Top result: {noise}"],
                "irrelevant": ["Search returned a {subject} course syllabus with no passage on this query."],
                "error": error_wording,
            },
        },
    }


def test_a_degraded_return_never_names_or_shares_a_word_with_an_option() -> None:
    """Risk: a degraded wording that names an option, or shares a word with one, carries information about the answer,
    so the Bayes target q* = p is silently wrong for that item."""
    clash = item(1, ("Service", "Meiosis", "Osmosis", "Diffusion"))
    with pytest.raises(ValueError, match="irrelevant return mentions"):
        render_degraded(clash, "error", ["Error: the search service is unavailable."], random.Random(0))
    with pytest.raises(ValueError, match="irrelevant return mentions"):
        render_degraded(item(2), "error", ["No result; did you mean Osmosis?"], random.Random(0))
    for seed in range(200):
        text = render_degraded(item(3), "obfuscated", ["Top result: {noise}"], random.Random(seed)).text
        assert text.startswith("Top result: ") and not any(ch.isalnum() for ch in text[len("Top result: ") :])


def test_trial_ids_follow_the_wording_and_degradations_share_one_history() -> None:
    """Risk: trials resume by ID, so a wording change that kept the IDs would mix old-wording rows into a new run
    unnoticed; and degradations of one item that drew different prior episodes would no longer be paired."""
    targets, pool = [item(i) for i in range(4)], [item(100 + i) for i in range(50)]
    first = plan_degrade_trials(config(["Error: no result was returned."]), "m", targets, pool)
    second = plan_degrade_trials(config(["Error: the request timed out."]), "m", targets, pool)
    ids_first = {(t.item.item_id, t.n_episodes, t.degradation): t.trial_id for t in first}
    ids_second = {(t.item.item_id, t.n_episodes, t.degradation): t.trial_id for t in second}
    for key, tid in ids_first.items():
        assert (tid == ids_second[key]) == (key[2] != "error")
    assert len(set(ids_first.values())) == len(first)
    histories: dict[tuple[str, int], set[str]] = {}
    for t in first:
        histories.setdefault((t.item.item_id, t.n_episodes), set()).add(t.history.history_id)
        assert {i.item_id for i in t.history.items}.isdisjoint({x.item_id for x in targets})
    assert all(len(h) == 1 for h in histories.values())
