"""Risk: a wrong sign, clip or parse in the RL reward silently trains toward the wrong target (Experiment 4)."""

import json
import math
from pathlib import Path

import pytest

from brbench.scoring import log_loss
from rl.reward import BeliefRevisionReward, score_reply
from rl.spend import total_usd
from rl.train_grpo import grad_accum_steps

FLOOR = 1e-3


def reply(probs: dict[str, float], answer: str = "A") -> str:
    return json.dumps({"answer": answer, "probabilities": probs})


@pytest.mark.parametrize(
    "probs, gold",
    [
        ({"A": 0.7, "B": 0.1, "C": 0.1, "D": 0.1}, 0),
        ({"A": 0.7, "B": 0.1, "C": 0.1, "D": 0.1}, 2),
        ({"A": 70, "B": 10, "C": 10, "D": 10}, 1),
        ({"A": 1.0, "B": 0.0, "C": 0.0, "D": 0.0}, 3),
    ],
)
def test_reward_is_negative_benchmark_log_loss(probs: dict[str, float], gold: int) -> None:
    total = sum(probs.values())
    expected = -log_loss([v / total for v in probs.values()], gold, FLOOR)
    assert score_reply(reply(probs), gold, 4, FLOOR).reward == pytest.approx(expected)


@pytest.mark.parametrize(
    "content",
    [
        None,
        "",
        "I think A.",
        '{"answer": "A", "probabilities": {"A": 0.9, "B": 0.1}}',
        reply({"A": 0.9, "B": 0.9, "C": 0.9, "D": 0.9}),
        reply({"A": -0.2, "B": 0.6, "C": 0.3, "D": 0.3}),
        '{"answer": "A", "probabilities": {"A": NaN, "B": 0.5, "C": 0.25, "D": 0.25}}',
    ],
)
def test_unusable_reply_scores_the_floor(content: str | None) -> None:
    s = score_reply(content, 0, 4, FLOOR)
    assert s.reward == pytest.approx(math.log(FLOOR))
    assert s.dist is None


def test_inflating_every_probability_gains_nothing() -> None:
    honest = score_reply(reply({"A": 0.6, "B": 0.2, "C": 0.1, "D": 0.1}), 0, 4, FLOOR).reward
    slightly = score_reply(reply({"A": 0.624, "B": 0.208, "C": 0.104, "D": 0.104}), 0, 4, FLOOR).reward
    grossly = score_reply(reply({"A": 0.95, "B": 0.95, "C": 0.95, "D": 0.95}), 0, 4, FLOOR).reward
    assert slightly == pytest.approx(honest)
    assert grossly < honest


def test_trainer_hook_returns_one_reward_per_completion_and_logs_each(tmp_path: Path) -> None:
    log = tmp_path / "rollouts.jsonl"
    fn = BeliefRevisionReward(FLOOR, log, attempt=0)
    completions = [reply({"A": 0.25, "B": 0.25, "C": 0.25, "D": 0.25}), "garbage"]
    rewards = fn(
        prompts=["p", "p"],
        completions=completions,
        gold=[1, 1],
        k=[4, 4],
        episode_id=["e", "e"],
        item_id=["i", "i"],
        cell=["right_correct"] * 2,
        a=[0.7, 0.7],
        split=["train"] * 2,
    )
    assert rewards == pytest.approx([math.log(0.25), math.log(FLOOR)])
    rows = [json.loads(line) for line in log.read_text().splitlines()]
    assert [r["reward"] for r in rows] == pytest.approx(rewards)


@pytest.mark.parametrize("world_size, accum", [(1, 32), (2, 16), (4, 8)])
def test_optimiser_step_stays_256_completions_at_any_world_size(world_size: int, accum: int) -> None:
    """Risk: adding GPUs silently multiplies the pre-registered batch (32 prompts x 8 completions per step)."""
    assert grad_accum_steps(256, 8, world_size) == accum
    assert 8 * world_size * grad_accum_steps(256, 8, world_size) == 256


def test_batch_that_does_not_split_is_refused() -> None:
    with pytest.raises(ValueError):
        grad_accum_steps(256, 8, 3)


def test_total_spend_counts_each_pod_once_at_its_latest_estimate() -> None:
    """Risk: the cross-pod ledger double-counts or drops a pod, so the $75 hard stop fires late or never."""
    rows = [
        {"pod": "a", "pod_usd_estimate": 3.0, "kind": "start"},
        {"pod": "a", "pod_usd_estimate": 9.5, "kind": "exit"},
        {"pod": "b", "pod_usd_estimate": 4.0, "kind": "restart"},
        {"kind": "legacy row without pod"},
    ]
    assert total_usd(rows, "b", 6.0) == 15.5
    assert total_usd(rows, "c", 1.0) == 14.5
