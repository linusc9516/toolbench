"""Build the Experiment 4 episodes: tune difficulty, freeze the base model's turn 1 and tool call, attach the returns.

On the pod, every prefix is produced by the benchmark's own `run_trial` against a local vLLM server, so the messages
the policy continues are the benchmark's. `--fake` plays a scripted agent instead, so the builder runs offline.
"""

import argparse
import asyncio
import json
import math
import random
import sys
from collections import Counter
from dataclasses import asdict, replace
from pathlib import Path
from typing import Any

from brbench.elicit import ElicitSettings, run_trial
from brbench.items import GENERATORS, Item, option_letters
from brbench.llm import ChatClient, ModelSpec, OpenAICompatClient, load_models
from brbench.runner import ROOT, RunContext, generate_items, now, open_context, run_bounded, stable_id, tune_difficulty
from brbench.schema import TUNING_FILE, append_row, read_rows
from brbench.strategies import ScriptedAgent, ScriptedClient
from brbench.tool import construct_return
from rl.common import (
    DEFAULT_CONFIG,
    SPLITS,
    data_dir,
    episodes_path,
    item_to_dict,
    load_rl_config,
    model_source,
    prefix_path,
    read_jsonl,
    render_prompt,
    sealed_hidden_path,
    tools_for,
    write_json_atomic,
    write_jsonl_atomic,
)

FAKE_CONFIDENCES = (0.4, 0.55, 0.7, 0.85, 0.95)
CANDIDATE_MARGIN = 1.25  # spare candidates replace items whose turn-1 reply does not parse
TUNING_REJECTED = 3  # exit code read by rl/pod_run.sh


def harness_config(cfg: dict[str, Any], difficulty: int | None) -> dict[str, Any]:
    """The slice of an experiment config that brbench.runner reads. Prices are zero, so the cap of 0 blocks only a
    model that is not free (GPU time is billed by RunPod, outside this meter)."""
    return {
        "task": {**cfg["task"], "difficulty": difficulty},
        "tuning": cfg["tuning"],
        "screening": cfg["screening"],
        "tool": {"state_accuracy": cfg["tool"]["state_accuracy"]},
        "budget": {"cap_usd": 0.0, "max_consecutive_errors": 20},
        "concurrency": cfg["prefix"]["concurrency"],
    }


def tune_items(hcfg: dict[str, Any]) -> list[Item]:
    t = hcfg["tuning"]
    return [i for level in t["levels"] for i in generate_items(hcfg, "tune", t["items_per_level"], level, "tune")]


def candidates(cfg: dict[str, Any], difficulty: int) -> dict[str, list[Item]]:
    """Items per split, in a fixed order. A question already drawn for an earlier split is skipped, so no evaluation
    item repeats a training question and the hidden split shares none with the public one."""
    task, seen, out = cfg["task"], set(), {}
    gen = GENERATORS[task["family"]]
    for split in SPLITS:
        s = cfg["splits"][split]
        want = math.ceil(s["n"] * CANDIDATE_MARGIN) + 50
        rng = random.Random(f"{task['seed']}|exp4|{split}|{s['seed']}|{difficulty}")
        items: list[Item] = []
        while len(items) < want:
            for item in gen.generate(want, difficulty, task["k_options"], rng, split):
                if item.question not in seen and len(items) < want:
                    seen.add(item.question)
                    items.append(item)
        out[split] = items
    return out


def draw_episode(cfg: dict[str, Any], split: str, item: Item, model: str) -> tuple[str, float, str, Any]:
    """Accuracy and return for one episode, seeded by its ID: a uniform over the split's values, then the tool kind at
    its true rate (irrelevant r, correct a(1 - r), wrong (1 - a)(1 - r))."""
    s = cfg["splits"][split]
    episode_id = stable_id("exp4", model, item.item_id, split)
    rng = random.Random(int(episode_id, 16))
    a = float(rng.choice(s["accuracies"]))
    if rng.random() < cfg["tool"]["irrelevant_rate"]:
        kind = "irrelevant"
    else:
        kind = "correct" if rng.random() < a else "wrong"
    return episode_id, a, kind, construct_return(item, kind, s["template_set"], rng)


async def build_prefixes(
    ctx: RunContext, inner: ChatClient, spec: ModelSpec, cfg: dict[str, Any], cands: dict[str, list[Item]], out: Path
) -> bool:
    """One raw row per candidate: the full benchmark trial without probes. Rows already on disk are skipped."""
    client = ctx.metered(inner, spec)
    p = cfg["prefix"]
    ok = True
    for split, items in cands.items():
        path = prefix_path(out, split)
        done = {r["episode_id"] for r in read_rows(path)[0]}
        jobs = []
        for index, item in enumerate(items):
            episode_id, a, kind, ret = draw_episode(cfg, split, item, spec.alias)
            if episode_id in done:
                continue
            settings = ElicitSettings(
                accuracy=a,
                state_accuracy=cfg["tool"]["state_accuracy"],
                probe=False,
                answer_max_tokens=p["answer_max_tokens"],
                tool_max_tokens=p["tool_max_tokens"],
                temperature=p["temperature"],
                top_logprobs=0,
            )

            async def job(
                item: Item = item,
                index: int = index,
                episode_id: str = episode_id,
                a: float = a,
                kind: str = kind,
                ret: Any = ret,
                settings: ElicitSettings = settings,
                path: Path = path,
                split: str = split,
            ) -> None:
                outcome = await run_trial(client, item, ret, settings)
                turn2 = next(c for c in outcome.calls if c.kind == "turn2")
                calls = [asdict(c) for c in outcome.calls]
                issues = outcome.issues
                server_turn2 = outcome.transcript[-1]["content"]
                if split == "hidden":
                    turn2_issues = [i for i in issues if i.startswith("turn2")]
                    append_row(
                        sealed_hidden_path(out),
                        {
                            "episode_id": episode_id,
                            "server_turn2": server_turn2,
                            "turn2_issues": turn2_issues,
                            "turn2_call": asdict(turn2),
                            "ts": now(),
                        },
                    )
                    issues = [i for i in issues if i not in turn2_issues]
                    server_turn2 = None
                    calls = [c if c["kind"] != "turn2" else seal_call(c) for c in calls]
                append_row(
                    path,
                    {
                        "episode_id": episode_id,
                        "split": split,
                        "index": index,
                        "model": spec.alias,
                        "item": item_to_dict(item),
                        "a": a,
                        "tool_kind": kind,
                        "named": ret.named,
                        "template_set": ret.template_set,
                        "template_id": ret.template_id,
                        "tool_text": ret.text,
                        "turn1_answer": outcome.stated1.answer,
                        "turn1_dist": outcome.stated1.dist,
                        "turn1_error": outcome.stated1.error,
                        "tool_call_arguments": outcome.tool_call_arguments,
                        "issues": issues,
                        "messages": outcome.transcript[:-1],
                        "server_turn2": server_turn2,
                        "server_turn2_sealed": split == "hidden",
                        "turn2_input_tokens": turn2.input_tokens,
                        "calls": calls,
                        "git_sha": ctx.git_sha,
                        "ts": now(),
                    },
                )

            jobs.append(job)
        result = await run_bounded(jobs, ctx.concurrency, ctx.max_consecutive_errors)
        print(f"prefix {split}: {result.done} new, {len(done)} already on disk, {result.failed} failed")
        for err in result.errors[:5]:
            print(f"  {err}")
        ok = ok and not result.stopped and not result.failed
    return ok


def seal_call(call: dict[str, Any]) -> dict[str, Any]:
    """The turn-2 call record with everything but its prompt size removed; the rest is in the sealed file."""
    return {**call, "content": None, "tool_calls": [], "top_logprobs": [], "output_tokens": None, "cost_usd": None}


def usable(row: dict[str, Any]) -> bool:
    dist = row["turn1_dist"]
    return row["turn1_answer"] is not None and dist is not None and all(math.isfinite(x) for x in dist)


def assemble(cfg: dict[str, Any], out: Path, cands: dict[str, list[Item]], model: str) -> dict[str, Any]:
    """Episodes per split: the first n candidates, in candidate order, whose turn-1 reply parses."""
    stats = {}
    for split, items in cands.items():
        n = cfg["splits"][split]["n"]
        rows = {r["episode_id"]: r for r in read_rows(prefix_path(out, split))[0]}
        episodes, dropped = [], 0
        for item in items:
            row = rows.get(stable_id("exp4", model, item.item_id, split))
            if row is None:
                raise RuntimeError(f"{split}: no prefix row for {item.item_id}; rerun to finish the prefix stage")
            if not usable(row):
                dropped += 1
                continue
            prior_row = "right" if row["turn1_answer"] == item.gold else "wrong"
            episodes.append(
                {
                    "episode_id": row["episode_id"],
                    "split": split,
                    "index": row["index"],
                    "item_id": item.item_id,
                    "item": row["item"],
                    "gold": item.gold,
                    "k": item.k,
                    "a": row["a"],
                    "tool_kind": row["tool_kind"],
                    "prior_row": prior_row,
                    "cell": f"{prior_row}_{row['tool_kind']}",
                    "named": row["named"],
                    "own": row["turn1_answer"],
                    "prior": row["turn1_dist"],
                    "template_set": row["template_set"],
                    "template_id": row["template_id"],
                    "tool_text": row["tool_text"],
                    "messages": row["messages"],
                    "issues": [i for i in row["issues"] if not i.startswith("turn2")],
                    "turn2_input_tokens": row["turn2_input_tokens"],
                    "prompt": None,
                    "prompt_tokens": None,
                }
            )
            if len(episodes) == n:
                break
        if len(episodes) < n:
            raise RuntimeError(f"{split}: {len(episodes)} usable episodes of {n} wanted ({dropped} turn-1 unparsed)")
        write_jsonl_atomic(episodes_path(out, split), episodes)
        stats[split] = proportions(cfg, split, episodes) | {"turn1_unparsed_skipped": dropped}
    return stats


def proportions(cfg: dict[str, Any], split: str, episodes: list[dict[str, Any]]) -> dict[str, Any]:
    """Realised cell shares next to the expected ones (natural b from these episodes, tool kinds at true rates)."""
    n = len(episodes)
    b = sum(e["prior_row"] == "right" for e in episodes) / n
    r = cfg["tool"]["irrelevant_rate"]
    mean_a = sum(cfg["splits"][split]["accuracies"]) / len(cfg["splits"][split]["accuracies"])
    p_kind = {"correct": (1 - r) * mean_a, "wrong": (1 - r) * (1 - mean_a), "irrelevant": r}
    cells = Counter(e["cell"] for e in episodes)
    print(f"\n{split}: {n} episodes, natural turn-1 accuracy b = {b:.3f}")
    print(f"  {'cell':<20}{'n':>6}{'share':>8}{'expected':>10}")
    table = {}
    for prior in ("right", "wrong"):
        for kind in ("correct", "wrong", "irrelevant"):
            cell = f"{prior}_{kind}"
            expected = (b if prior == "right" else 1 - b) * p_kind[kind]
            table[cell] = {"n": cells[cell], "share": cells[cell] / n, "expected": expected}
            print(f"  {cell:<20}{cells[cell]:>6}{cells[cell] / n:>8.3f}{expected:>10.3f}")
    by_a = Counter(e["a"] for e in episodes)
    print("  a: " + ", ".join(f"{a:g}: {c}" for a, c in sorted(by_a.items())))
    return {"n": n, "b": b, "cells": table, "by_a": {str(a): c for a, c in sorted(by_a.items())}}


def render(cfg: dict[str, Any], out: Path) -> dict[str, float]:
    """Writes the exact prompt text into each episode and checks its length against the server's own count."""
    from transformers import AutoTokenizer

    src, rev = model_source(cfg)
    tok = AutoTokenizer.from_pretrained(src, revision=rev)
    tools = tools_for(cfg["task"]["family"])
    match = {}
    for split in SPLITS:
        path = episodes_path(out, split)
        episodes = read_jsonl(path)
        hits = 0
        for e in episodes:
            e["prompt"] = render_prompt(tok, e["messages"], tools)
            e["prompt_tokens"] = len(tok(e["prompt"], add_special_tokens=False)["input_ids"])
            hits += e["prompt_tokens"] == e["turn2_input_tokens"]
        write_jsonl_atomic(path, episodes)
        match[split] = hits / len(episodes)
        flag = "" if hits == len(episodes) else "  <-- prompt differs from the benchmark's; check before training"
        print(f"render {split}: token count equals the server's turn-2 prompt in {match[split]:.1%} of episodes{flag}")
    return match


def tuning_accuracy(path: Path) -> dict[str, float]:
    rows = [r for r in read_rows(path)[0] if r["stage"] == "tune"]
    levels = sorted({r["difficulty"] for r in rows})
    return {
        str(lv): sum(r["answer"] == r["gold"] for r in rows if r["difficulty"] == lv)
        / sum(r["difficulty"] == lv for r in rows)
        for lv in levels
    }


def tuning_guard(cfg: dict[str, Any], difficulty: int, tuned: dict[str, float]) -> dict[str, Any]:
    lo, hi = cfg["tuning"]["accept_range"]
    accuracy = tuned.get(str(difficulty))
    if accuracy is None:
        return {"ok": True, "difficulty": difficulty, "accuracy": None, "reason": "level set by hand, not tuned"}
    ok = lo <= accuracy <= hi
    verdict = "inside" if ok else "outside"
    return {
        "ok": ok,
        "difficulty": difficulty,
        "accuracy": accuracy,
        "accept_range": [lo, hi],
        "target": cfg["tuning"]["target_base_accuracy"],
        "reason": f"level {difficulty} reached accuracy {accuracy:.3f}, {verdict} [{lo}, {hi}]",
    }


def pod_spec(cfg: dict[str, Any], port: int) -> ModelSpec:
    """The configs/models.yaml entry, pointed at the local server; only its base_url is filled in here."""
    spec = load_models(ROOT / "configs" / "models.yaml")[cfg["model"]["alias"]]
    if spec.model_id != cfg["model"]["hf_id"] or spec.price_in_per_mtok or spec.price_out_per_mtok:
        raise ValueError(f"configs/models.yaml entry {spec.alias} must be {cfg['model']['hf_id']} at price 0")
    return replace(spec, base_url=f"http://127.0.0.1:{port}/v1", placeholder=False)


async def amain(args: argparse.Namespace) -> int:
    cfg = load_rl_config(args.config)
    out: Path = args.out
    ddir = data_dir(out)
    ddir.mkdir(parents=True, exist_ok=True)
    difficulty = args.difficulty or cfg["task"]["difficulty"]
    level_file = ddir / "difficulty.json"
    if difficulty is None and level_file.exists():
        difficulty = int(json.loads(level_file.read_text())["difficulty"])

    if args.fake:
        spec = ModelSpec(
            alias="fake_scripted",
            provider="scripted",
            model_id="scripted",
            base_url=None,
            api_key_env=None,
            logprobs=False,
            price_in_per_mtok=0.0,
            price_out_per_mtok=0.0,
            placeholder=False,
        )
        agent = ScriptedAgent("bayes", 0.7, 1.0, FAKE_CONFIDENCES, seed=cfg["task"]["seed"])
    else:
        spec = pod_spec(cfg, args.port)

    def client_for(items: list[Item]) -> ChatClient:
        return ScriptedClient(agent, items) if args.fake else OpenAICompatClient(spec)

    ctx = open_context(harness_config(cfg, difficulty), cfg["run_id"], ddir)
    if difficulty is None:
        items = tune_items(ctx.config)
        level, result = await tune_difficulty(ctx, client_for(items), spec, ddir)
        if level is None:
            print(f"tuning stopped: {result.errors[:5]}", file=sys.stderr)
            return 1
        difficulty = level
        print(f"tuned difficulty: {level} (target {cfg['tuning']['target_base_accuracy']})")
        ctx = open_context(harness_config(cfg, difficulty), cfg["run_id"], ddir)
    tuned = tuning_accuracy(ddir / TUNING_FILE)
    write_json_atomic(level_file, {"difficulty": difficulty, "tuning_accuracy_by_level": tuned})
    guard = tuning_guard(cfg, difficulty, tuned)
    write_json_atomic(ddir / "tuning_guard.json", guard)
    print(f"tuning guard: {guard['reason']}")
    if not guard["ok"]:
        return TUNING_REJECTED

    cands = candidates(cfg, difficulty)
    all_items = [i for items in cands.values() for i in items]
    if not await build_prefixes(ctx, client_for(all_items), spec, cfg, cands, out):
        print("prefix stage incomplete; rerun to resume", file=sys.stderr)
        return 1
    stats = assemble(cfg, out, cands, spec.alias)
    match = render(cfg, out) if args.render else None
    write_json_atomic(
        ddir / "manifest.json",
        {
            "ts": now(),
            "git_sha": ctx.git_sha,
            "fake": args.fake,
            "model": spec.alias,
            "model_revision": cfg["model"]["revision"],
            "difficulty": difficulty,
            "tuning_accuracy_by_level": tuned,
            "tuning_guard": guard,
            "letters": option_letters(cfg["task"]["k_options"]),
            "splits": stats,
            "render_token_match": match,
            "config": cfg,
        },
    )
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True, help="run directory, e.g. /workspace/brbench_rl/exp4_rl")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--fake", action="store_true", help="scripted turn 1 instead of a model; runs offline")
    parser.add_argument("--render", action="store_true", help="write chat-template prompts (needs the rl extra)")
    parser.add_argument("--difficulty", type=int, help="skip tuning and use this level")
    parser.add_argument("--port", type=int, default=8000, help="local vLLM server port")
    return asyncio.run(amain(parser.parse_args()))


if __name__ == "__main__":
    sys.exit(main())
