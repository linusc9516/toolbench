"""Reward for Experiment 4: the negative primary score, computed with the benchmark's own parser and scorer."""

import math
import time
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from brbench.elicit import parse_stated
from brbench.schema import append_row
from brbench.scoring import log_loss


@dataclass(frozen=True)
class Scored:
    reward: float
    answer: int | None
    dist: list[float] | None
    error: str | None


def score_reply(content: str | None, gold: int, k: int, floor: float) -> Scored:
    """-log_loss of the stated distribution; a reply without a usable distribution gets the floor's reward, log(floor).

    `parse_stated` lets a JSON NaN through as a probability. The trainer gives a NaN reward zero advantage, so a NaN
    reply would dodge the floor; any non-finite value therefore counts as unparseable.
    """
    reading = parse_stated(content, k)
    dist = reading.dist
    if dist is None or not all(math.isfinite(x) for x in dist):
        return Scored(math.log(floor), reading.answer, None, reading.error or "non-finite probability")
    return Scored(-log_loss(dist, gold, floor), reading.answer, dist, None)


class BeliefRevisionReward:
    """TRL reward function. Dataset columns arrive as keyword lists; every rollout is logged as one raw row.

    Under data parallelism each rank scores only its own completions, so each rank writes its own file and every
    rollout is logged once. With `expected_chunks` (the prompt IDs the sampler should serve at each optimiser step),
    a batch from the wrong step or with a split group raises, so a resume that repeats or skips data stops the run.
    """

    def __init__(
        self,
        floor: float,
        log_path: Path,
        attempt: int,
        rank: int = 0,
        world_size: int = 1,
        expected_chunks: Sequence[set[str]] | None = None,
        num_generations: int | None = None,
    ) -> None:
        self.floor = floor
        self.log_path = log_path
        self.attempt = attempt
        self.rank = rank
        self.world_size = world_size
        self.expected_chunks = expected_chunks
        self.num_generations = num_generations
        self.__name__ = "neg_log_loss"

    def check_order(self, step: int, episode_ids: Sequence[str]) -> None:
        assert self.expected_chunks is not None
        counts = Counter(episode_ids)
        stray = sorted(set(counts) - self.expected_chunks[step])
        split_groups = sorted(e for e, c in counts.items() if c != self.num_generations)
        if stray or split_groups:
            raise RuntimeError(
                f"rank {self.rank}, step {step}: {len(stray)} prompts not in this step's chunk, "
                f"{len(split_groups)} prompts without exactly {self.num_generations} completions"
            )

    def __call__(
        self,
        prompts: Sequence[Any],
        completions: Sequence[Any],
        completion_ids: Sequence[Sequence[int]] | None = None,
        *,
        gold: Sequence[int],
        k: Sequence[int],
        episode_id: Sequence[str],
        item_id: Sequence[str],
        cell: Sequence[str],
        a: Sequence[float],
        split: Sequence[str],
        trainer_state: Any = None,
        log_metric: Any = None,
        **_: Any,
    ) -> list[float]:
        step = trainer_state.global_step if trainer_state is not None else None
        if self.expected_chunks is not None and step is not None:
            self.check_order(step, episode_id)
        rewards, failures = [], 0
        for i, completion in enumerate(completions):
            text = completion if isinstance(completion, str) else completion[0]["content"]
            s = score_reply(text, gold[i], k[i], self.floor)
            failures += s.dist is None
            rewards.append(s.reward)
            append_row(
                self.log_path,
                {
                    "ts": time.time(),
                    "attempt": self.attempt,
                    "global_step": step,
                    "rank": self.rank,
                    "world_size": self.world_size,
                    "index": i,
                    "episode_id": episode_id[i],
                    "item_id": item_id[i],
                    "split": split[i],
                    "cell": cell[i],
                    "a": a[i],
                    "gold": gold[i],
                    "completion": text,
                    "completion_tokens": len(completion_ids[i]) if completion_ids is not None else None,
                    "answer": s.answer,
                    "dist": s.dist,
                    "parse_error": s.error,
                    "reward": s.reward,
                },
            )
        if log_metric is not None and completions:
            log_metric("parse_failure_rate", failures / len(completions))
        return rewards
