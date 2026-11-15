"""Measure a model's base accuracy without the tool, to choose the tool accuracy a before pre-registration.

Turn-1 answers only: no tool call, no trial, nothing scored against a Bayes target. Items are drawn under their own
purpose ("base-smoke"), so they differ from the items the real run tunes, screens and trials on.
Writes raw rows to logs/<run-id>/<model>/answers.jsonl and a summary to logs/<run-id>/<model>/base_accuracy.json.
"""

import argparse
import asyncio
import copy
import dataclasses
import json
import sys
from pathlib import Path
from typing import Any

from dotenv import load_dotenv

from brbench.llm import OpenAICompatClient, load_models
from brbench.runner import (
    ROOT,
    answer_stage,
    generate_items,
    is_tunable,
    load_config,
    monotonicity,
    natural_accuracy,
    open_context,
    select_family,
)
from brbench.scoring import wilson_interval

PURPOSE = "base-smoke"
PASSES = {"greedy": (0.0, 1), "sampled": (0.7, 3)}  # temperature, runs per item


def accuracy(items: list, answers: dict[str, list[int | None]]) -> dict[str, Any]:
    every = [(a, i.gold) for i in items for a in answers.get(i.item_id, [])]
    correct = sum(a == g for a, g in every)
    return {
        "correct": correct,
        "n": len(every),
        "accuracy": correct / len(every) if every else None,
        "ci": wilson_interval(correct, len(every)),
        "unparsed": sum(a is None for a, _ in every) / len(every) if every else None,
    }


async def measure(config: dict, spec: Any, ctx: Any, model_dir: Path, args: argparse.Namespace) -> dict[str, Any]:
    client = OpenAICompatClient(spec)
    out: dict[str, Any] = {"model": spec.alias, "model_id": spec.model_id, "family": config["task"]["family"]}
    if is_tunable(config):
        levels = config["tuning"]["levels"]
        items = [i for lv in levels for i in generate_items(config, PURPOSE, args.per_level, lv, "tune")]
    else:
        items = generate_items(config, PURPOSE, args.n_items, 0, "public")
    for name, (temperature, runs) in PASSES.items():
        ctx.config = copy.deepcopy(config)
        ctx.config["screening"]["temperature"] = temperature
        answers, stage = await answer_stage(
            ctx, client, spec, f"{PURPOSE}-{name}", items, runs, model_dir / "answers.jsonl"
        )
        res: dict[str, Any] = {
            "temperature": temperature,
            "runs_per_item": runs,
            "done": stage.done,
            "failed": stage.failed,
            "errors": stage.errors[:5],
        }
        if is_tunable(config):
            res["by_level"] = {lv: accuracy([i for i in items if i.difficulty == lv], answers) for lv in levels}
            res["monotonicity"] = monotonicity({lv: (r["correct"], r["n"]) for lv, r in res["by_level"].items()})
        else:
            res["overall"] = accuracy(items, answers)
            res["natural_accuracy"] = natural_accuracy(items, answers)
        out[name] = res
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--family", required=True)
    parser.add_argument("--model", required=True, help="alias in configs/models.yaml")
    parser.add_argument("--base-url", required=True, help="the vLLM endpoint, e.g. http://127.0.0.1:8000/v1")
    parser.add_argument("--per-level", type=int, default=200, help="items per difficulty level (tunable families)")
    parser.add_argument("--n-items", type=int, default=1500, help="items from the public pool (other families)")
    parser.add_argument("--concurrency", type=int, default=64)
    parser.add_argument("--run-id", default="exp1-base-smoke")
    args = parser.parse_args()

    load_dotenv(ROOT / ".env")
    config = select_family(load_config(ROOT / "configs" / "exp1.yaml"), args.family)
    spec = dataclasses.replace(load_models(ROOT / "configs" / "models.yaml")[args.model], base_url=args.base_url)
    spec = dataclasses.replace(spec, placeholder=False)
    run_dir = ROOT / "logs" / f"{args.run_id}-{args.family}"
    ctx = open_context(config, f"{args.run_id}-{args.family}", run_dir)
    ctx.concurrency = args.concurrency
    model_dir = run_dir / spec.alias
    model_dir.mkdir(parents=True, exist_ok=True)
    summary = asyncio.run(measure(config, spec, ctx, model_dir, args))
    (model_dir / "base_accuracy.json").write_text(json.dumps(summary, indent=2, default=str))
    print(json.dumps(summary, indent=2, default=str)[:6000])
    return 0


if __name__ == "__main__":
    sys.exit(main())
