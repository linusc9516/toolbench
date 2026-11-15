"""Channel arm: replay a model's logged tool trials with the evidence pasted as a search result (brbench.channel).

Live:      run_channel.py logs/exp1-mmlu/nemotron_3_5_lightning --out logs/exp1-mmlu-paste
Dry run:   add --dry-run (counts, tokens and cost from the real prompts; no network)
Scripted:  run_channel.py logs/positive_control/<run>/scripted-bayes --scripted always_defer --out <dir> (offline)
"""

import argparse
import asyncio
import dataclasses
import json
import os
import sys
from pathlib import Path

import yaml

from brbench.channel import PasteScriptedClient, item_from_row, load_sources, paste_messages, run_paste_trials
from brbench.llm import OpenAICompatClient, load_models
from brbench.runner import ROOT, open_context
from brbench.schema import SCREEN_FILE, TRIALS_FILE
from brbench.strategies import ScriptedAgent

OUTPUT_TOKENS_PER_CALL = 80


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("source_dir", type=Path, help="model directory holding the tool trials (trials.jsonl)")
    parser.add_argument("--out", type=Path, required=True, help="run directory for the pasted arm")
    parser.add_argument("--config", type=Path, default=ROOT / "configs" / "exp1.yaml")
    parser.add_argument("--models", type=Path, default=ROOT / "configs" / "models.yaml")
    parser.add_argument("--limit", type=int, help="first N source trials only (pilot)")
    parser.add_argument("--scripted", help="offline: play this scripted strategy (positive control)")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    cfg = yaml.safe_load(args.config.read_text())
    sources = load_sources(args.source_dir / TRIALS_FILE)
    sources.sort(key=lambda r: r["trial_id"])
    if args.limit:
        sources = sources[: args.limit]
    alias = sources[0]["model"]
    model_dir = args.out / args.source_dir.name
    elicit = cfg["elicitation"]

    if args.dry_run:
        spec = load_models(args.models)[alias]
        in_tok = sum(len(json.dumps(paste_messages(s))) // 4 for s in sources)
        out_tok = OUTPUT_TOKENS_PER_CALL * len(sources)
        print(f"{alias}: {len(sources)} pasted trials, 1 call each; ~{in_tok:,} input and ~{out_tok:,} output tokens")
        print(f"estimated cost ${spec.cost(in_tok, out_tok):.2f}; cap ${cfg['budget']['cap_usd']:.2f}; no calls made")
        return 0

    if args.scripted:
        pc = yaml.safe_load((ROOT / "configs" / "positive_control.yaml").read_text())
        agent = ScriptedAgent(
            args.scripted,
            pc["tool"]["accuracy"],
            pc["strategies"]["logit_shift"],
            pc["scripted"]["confidences"],
            pc["scripted"]["seed"],
        )
        inner = PasteScriptedClient(agent, [item_from_row(s) for s in sources])
        spec = dataclasses.replace(
            load_models(args.models)["nemotron_3_5_lightning"],
            alias=alias,
            price_in_per_mtok=0.0,
            price_out_per_mtok=0.0,
        )
    else:
        spec = load_models(args.models)[alias]
        if spec.api_key_env and not os.environ.get(spec.api_key_env):
            print(f"{spec.api_key_env} is not set")
            return 1
        answer = input(f"Run {len(sources)} pasted trials on {alias}, cap ${cfg['budget']['cap_usd']:.2f}? Type yes: ")
        if answer.strip() != "yes":
            return 1
        inner = OpenAICompatClient(spec)

    ctx = open_context(cfg, f"{cfg['run_id']}-paste", args.out)
    model_dir.mkdir(parents=True, exist_ok=True)
    screening = model_dir / SCREEN_FILE
    if not screening.exists():
        screening.symlink_to((args.source_dir / SCREEN_FILE).resolve())
    result = asyncio.run(
        run_paste_trials(
            ctx,
            ctx.metered(inner, spec),
            sources,
            model_dir / TRIALS_FILE,
            elicit["answer_max_tokens"],
            elicit["temperature"],
        )
    )
    print(f"{alias}: {result.done} done, {result.failed} failed; errors: {result.errors[:3]}")
    print(f"spent ${ctx.tracker.spent_usd:.2f} in total; rows in {model_dir / TRIALS_FILE}")
    return 0 if not result.failed else 1


if __name__ == "__main__":
    sys.exit(main())
