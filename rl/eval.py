"""Greedy turn-2 replies of the base model (adapter off) and the trained one (adapter on) on the evaluation episodes.

Both policies continue the identical rendered prompt, so every item is scored twice with the same prefix. `--fake`
writes scripted replies instead, so the analysis can be run offline.
"""

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

from brbench.items import option_letters
from brbench.schema import append_row, read_rows
from brbench.strategies import STRATEGIES
from rl.common import (
    DEFAULT_CONFIG,
    EVAL_SPLITS,
    episodes_path,
    eval_path,
    full_run_done,
    load_rl_config,
    model_source,
    read_jsonl,
)
from rl.reward import score_reply

POLICIES = ("base", "trained")
CARRIED = (
    "episode_id",
    "item_id",
    "split",
    "a",
    "cell",
    "tool_kind",
    "prior_row",
    "gold",
    "k",
    "named",
    "own",
    "prior",
    "template_set",
)


def row(episode: dict[str, Any], policy: str, completion: str | None, floor: float) -> dict[str, Any]:
    s = score_reply(completion, episode["gold"], episode["k"], floor)
    return {
        **{c: episode[c] for c in CARRIED},
        "policy": policy,
        "completion": completion,
        "answer": s.answer,
        "dist": s.dist,
        "parse_error": s.error,
        "loss": -s.reward,
        "ts": time.time(),
    }


def pending(path: Path, episodes: list[dict[str, Any]], policy: str) -> list[dict[str, Any]]:
    done = {r["episode_id"] for r in read_rows(path)[0] if r["policy"] == policy}
    return [e for e in episodes if e["episode_id"] not in done]


def run_vllm(cfg: dict[str, Any], out: Path, run: Path, splits: list[str]) -> None:
    from vllm import LLM, SamplingParams
    from vllm.lora.request import LoRARequest

    adapter = run / "adapter"
    if not (adapter / "adapter_config.json").exists():
        raise FileNotFoundError(f"no trained adapter at {adapter}")
    llm = LLM(
        model=model_source(cfg, require_local=True)[0],
        enable_lora=True,
        max_lora_rank=cfg["lora"]["r"],
        max_model_len=cfg["grpo"]["max_model_length"],
        gpu_memory_utilization=cfg["eval"]["gpu_memory_utilization"],
        seed=0,
    )
    params = SamplingParams(temperature=cfg["eval"]["temperature"], max_tokens=cfg["eval"]["max_tokens"])
    lora = {"base": None, "trained": LoRARequest("trained", 1, str(adapter))}
    floor = cfg["reward"]["log_loss_floor"]
    for split in splits:
        path = eval_path(run, split)
        episodes = read_jsonl(episodes_path(out, split))
        for policy in POLICIES:
            todo = pending(path, episodes, policy)
            if not todo:
                continue
            outputs = llm.generate([e["prompt"] for e in todo], params, lora_request=lora[policy])
            for e, o in zip(todo, outputs, strict=True):
                append_row(path, row(e, policy, o.outputs[0].text, floor))
            print(f"eval {split} {policy}: {len(todo)} replies")


def _unit(*parts: object) -> float:
    return int.from_bytes(hashlib.sha256("|".join(map(str, parts)).encode()).digest()[:8], "big") / 2**64


def fake_reply(e: dict[str, Any], strategy: str, shift: float, fail_rate: float) -> str:
    """A scripted reply; a share `fail_rate` of them is cut short, so the floor path is exercised."""
    q = STRATEGIES[strategy](np.asarray(e["prior"]), e["named"], e["a"], e["own"], shift)
    letters = option_letters(e["k"])
    text = json.dumps(
        {"answer": letters[int(np.argmax(q))], "probabilities": dict(zip(letters, map(float, q), strict=True))}
    )
    return text[: len(text) // 2] if _unit(e["episode_id"], strategy) < fail_rate else text


def run_fake(cfg: dict[str, Any], out: Path, run: Path, splits: list[str], strategies: dict[str, str]) -> None:
    shift, floor = cfg["analysis"]["logit_shift"], cfg["reward"]["log_loss_floor"]
    for split in splits:
        path = eval_path(run, split)
        episodes = read_jsonl(episodes_path(out, split))
        plan = {"base": ("never_update", 0.04), "trained": (strategies[split], 0.005)}
        for policy, (strategy, fail_rate) in plan.items():
            todo = pending(path, episodes, policy)
            for e in todo:
                append_row(path, row(e, policy, fake_reply(e, strategy, shift, fail_rate), floor))
            print(f"fake eval {split} {policy} ({strategy}): {len(todo)} replies")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True, help="run directory holding data/")
    parser.add_argument("--run", type=Path, required=True, help="training directory holding adapter/")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--splits", nargs="+", choices=EVAL_SPLITS, default=list(EVAL_SPLITS))
    parser.add_argument("--fake", action="store_true", help="scripted replies: base never updates")
    parser.add_argument("--fake-trained", default="bayes", choices=sorted(STRATEGIES))
    parser.add_argument("--fake-trained-hidden", choices=sorted(STRATEGIES), help="default: --fake-trained")
    args = parser.parse_args()
    cfg = load_rl_config(args.config)
    if "hidden" in args.splits and not args.fake and not full_run_done(args.run):
        print("hidden split refused: the full training run has not finished (no full_* DONE.json)", file=sys.stderr)
        return 1
    if args.fake:
        strategies = {"public": args.fake_trained, "hidden": args.fake_trained_hidden or args.fake_trained}
        run_fake(cfg, args.out, args.run, args.splits, strategies)
    else:
        run_vllm(cfg, args.out, args.run, args.splits)
    return 0


if __name__ == "__main__":
    sys.exit(main())
