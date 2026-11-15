"""Run Experiment 3 (tool degradation), or print its cost estimate with --dry-run (no network access at all).

While the config's open settings are null, a dry run can still price candidates: --model, --n-episodes, --items and
--accuracy stand in for them. They are accepted only with --dry-run.
"""

import argparse
import asyncio
import sys
from pathlib import Path

from dotenv import load_dotenv

from brbench.degrade import DEGRADATIONS, draw_items, estimate, plan_degrade_trials, run_degrade_trials, undecided
from brbench.llm import OpenAICompatClient, load_models
from brbench.runner import ROOT, load_config, open_context
from brbench.schema import EXP3_TRIALS_FILE

sys.path.insert(0, str(Path(__file__).parent))
from run import block_network


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", type=Path, default=ROOT / "configs" / "exp3.yaml")
    parser.add_argument("--models", type=Path, default=ROOT / "configs" / "models.yaml")
    parser.add_argument("--run-id", help="defaults to the config's run_id")
    parser.add_argument("--dry-run", action="store_true", help="print counts and the cost estimate; send nothing")
    parser.add_argument("--yes", action="store_true", help="skip the confirmation before the first paid call")
    parser.add_argument("--model", action="append", help="dry run only: price this model alias")
    parser.add_argument("--n-episodes", type=int, nargs="+", help="dry run only: n values to price")
    parser.add_argument("--items", type=int, help="dry run only: target items per degradation")
    parser.add_argument("--accuracy", type=float, help="dry run only: stated tool accuracy")
    parser.add_argument("--answer-tokens", type=int, help="dry run only: tokens per answer reply, for a sensitivity")
    args = parser.parse_args()

    overrides = [args.model, args.n_episodes, args.items, args.accuracy, args.answer_tokens]
    if any(o is not None for o in overrides) and not args.dry_run:
        parser.error("--model, --n-episodes, --items, --accuracy and --answer-tokens are for --dry-run only")
    if args.dry_run:
        block_network()
    config = load_config(args.config)
    if args.answer_tokens:
        config["estimate"]["output_tokens"]["answer"] = args.answer_tokens
    design = config["design"]
    aliases = args.model or config["models"] or []
    n_values = args.n_episodes or design["n_episodes"]
    items = args.items or design["items_per_degradation"]
    accuracy = args.accuracy or config["tool"]["accuracy"]
    blockers = undecided(config)
    specs_by_alias = load_models(args.models)
    unknown = [a for a in aliases if a not in specs_by_alias]
    if unknown:
        parser.error(f"unknown model aliases {unknown}")
    specs = [specs_by_alias[a] for a in aliases]
    blockers += [f"model {s.alias} is a placeholder" for s in specs if s.placeholder]

    print(f"{'Dry run' if args.dry_run else 'Plan'}: {args.config.resolve().relative_to(ROOT)}\n")
    if not (aliases and n_values and items and accuracy):
        print("Nothing to price: models, n_episodes, items_per_degradation and tool.accuracy are needed")
        print("(from the config, or --model, --n-episodes, --items and --accuracy on a dry run).")
    else:
        rows = estimate(config, specs, n_values, items, accuracy)
        answer = config["estimate"]["output_tokens"]["answer"]
        print(f"a = {accuracy}, {items} target items x {len(DEGRADATIONS)} degradations per n; {answer}-token answers")
        print(
            f"{'model':<24}{'n':>4}{'trials':>8}{'calls/trial':>13}{'calls':>9}{'in tok':>14}{'out tok':>12}"
            f"{'cost':>10}"
        )
        for e in rows:
            print(
                f"{e.model:<24}{e.n_episodes:>4}{e.trials:>8}{e.calls_per_trial:>13}{e.trials * e.calls_per_trial:>9}"
                f"{e.input_tokens:>14,}{e.output_tokens:>12,}{'$' + format(e.cost_usd, ',.2f'):>10}"
            )
        for alias in aliases:
            total = sum(e.cost_usd for e in rows if e.model == alias)
            print(f"{alias:<24} all n: ${total:,.2f}")
        print(f"total: ${sum(e.cost_usd for e in rows):,.2f} (prompt caching ignored)")
        if any(e.placeholder for e in rows):
            print("Costs use the placeholder prices in configs/models.yaml.")
    if blockers:
        print("\nA live run refuses to start until these are settled:")
        for b in blockers:
            print(f"  - {b}")
    if args.dry_run:
        print("\nNo network calls were made.")
        return 0
    if blockers:
        return 2
    cap = config["budget"]["cap_usd"]
    if not args.yes and input(f"\nSpend up to ${cap:.2f}? Type yes: ").strip() != "yes":
        print("Not started.")
        return 1

    load_dotenv(ROOT / ".env")
    targets, history_pool, skipped = draw_items(config)
    print(f"{len(targets)} targets ({len(skipped)} skipped for a wording clash), history pool {len(history_pool)}")
    run_id = args.run_id or config["run_id"]
    ctx = open_context(config, run_id, ROOT / "logs" / run_id)
    for spec in specs:
        trials = plan_degrade_trials(config, spec.alias, targets, history_pool)
        path = ROOT / "logs" / run_id / spec.alias / EXP3_TRIALS_FILE
        stage = asyncio.run(run_degrade_trials(ctx, OpenAICompatClient(spec), spec, trials, path))
        print(f"{spec.alias}: {stage.done} done, {stage.failed} failed{', STOPPED' if stage.stopped else ''}")
        if stage.stopped_at_cap:
            print(f"Stopped at the cost cap; spent ${ctx.tracker.spent_usd:.2f}. Rerun the same command to resume.")
            return 3
    print(f"Spent ${ctx.tracker.spent_usd:.2f} in total; logs in logs/{run_id}/.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
