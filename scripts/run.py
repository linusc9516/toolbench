"""Run an experiment config, or print its plan and cost estimate with --dry-run (no network access at all)."""

import argparse
import asyncio
import socket
import sys
from pathlib import Path

from dotenv import load_dotenv

from brbench import mmlu
from brbench.llm import OpenAICompatClient, load_models
from brbench.runner import (
    DATA_DIR,
    ROOT,
    estimate,
    load_config,
    open_context,
    run_model,
    select_family,
    undecided,
)


def block_network() -> None:
    def refuse(*args: object, **kwargs: object) -> None:
        raise RuntimeError("network access attempted during a dry run")

    socket.socket.connect = refuse  # type: ignore[method-assign]
    socket.create_connection = refuse  # type: ignore[assignment]
    socket.getaddrinfo = refuse  # type: ignore[assignment]


def print_estimate(config_path: Path, config: dict, estimates: list) -> None:
    header = (
        f"{'model':<18}{'tuning':>8}{'screening':>11}{'trials':>8}{'calls/trial':>13}{'calls':>9}"
        f"{'in tok':>12}{'out tok':>11}{'est. cost':>11}"
    )
    print(header)
    for e in estimates:
        print(
            f"{e.model:<18}{e.tuning_calls:>8}{e.screening_calls:>11}{e.trials:>8}{e.calls_per_trial:>13}"
            f"{e.calls:>9}{e.input_tokens:>12,}{e.output_tokens:>11,}{'$' + format(e.cost_usd, ',.2f'):>11}"
        )
    total_calls = sum(e.calls for e in estimates)
    total_cost = sum(e.cost_usd for e in estimates)
    print(f"{'total':<18}{'':>40}{total_calls:>9}{'':>23}{'$' + format(total_cost, ',.2f'):>11}")
    pool = sum(s["pool_size"] for s in config["splits"].values() if any((s["items_per_cell"] or {}).values()))
    trial_items = sum(e.trials for e in estimates) // max(1, len(estimates))
    tune_items = estimates[0].tuning_calls if estimates else 0
    print(
        f"\nItems per model: {tune_items} for difficulty tuning, {pool} screened "
        f"({config['screening']['n_runs']} runs each), {trial_items} in trials."
    )
    print(f"Cap: ${config['budget']['cap_usd']:.2f} for the whole run.")
    if any(e.placeholder for e in estimates):
        print("Costs use the placeholder prices in configs/models.yaml.")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "configs" / "exp1.yaml")
    parser.add_argument("--models", type=Path, default=ROOT / "configs" / "models.yaml")
    parser.add_argument("--run-id", help="defaults to the config's run_id and the family, as exp1-mmlu")
    parser.add_argument("--family", help="task family from the config's `families`; defaults to task.family")
    parser.add_argument("--only", help="run just this model alias from the config's list")
    parser.add_argument("--dry-run", action="store_true", help="print counts and the cost estimate; send nothing")
    parser.add_argument("--yes", action="store_true", help="skip the confirmation before the first paid call")
    args = parser.parse_args()

    if args.dry_run:
        block_network()
    config = select_family(load_config(args.config), args.family)
    specs_by_alias = load_models(args.models)
    aliases = [a for a in config["models"] if args.only in (None, a)]
    if not aliases:
        parser.error(f"--only {args.only} is not in the config's models {config['models']}")
    specs = [specs_by_alias[a] for a in aliases]
    estimates = estimate(config, specs)
    family = config["task"]["family"]
    print(f"{'Dry run' if args.dry_run else 'Plan'}: {args.config.relative_to(ROOT)}, family {family}\n")
    if family == mmlu.FAMILY:
        report = mmlu.load(config["task"]["dataset"], DATA_DIR)[1]
        print(f"MMLU {report['revision'][:12]}: {report['kept']} of {report['rows']} rows kept, {report['by_split']}\n")
    print_estimate(args.config, config, estimates)

    blockers = undecided(config) + [f"model {s.alias} is a placeholder" for s in specs if s.placeholder]
    if blockers:
        print("\nA live run refuses to start until these are settled:")
        for b in blockers:
            print(f"  - {b}")
    if args.dry_run:
        print("\nNo network calls were made.")
        return 0
    if blockers:
        return 2
    if not args.yes and input(f"\nSpend up to ${config['budget']['cap_usd']:.2f}? Type yes: ").strip() != "yes":
        print("Not started.")
        return 1

    load_dotenv(ROOT / ".env")
    run_id = args.run_id or f"{config['run_id']}-{family}"
    ctx = open_context(config, run_id, ROOT / "logs" / run_id)
    for spec in specs:
        report = asyncio.run(run_model(ctx, spec, OpenAICompatClient(spec)))
        print(f"{spec.alias}: difficulty {report.difficulty}, stable {report.stable}, excluded {report.excluded}")
        for warning in report.warnings:
            print(f"  WARNING {warning}")
        for name, stage in report.stages.items():
            print(f"  {name}: {stage.done} done, {stage.failed} failed{', STOPPED' if stage.stopped else ''}")
        if any(s.stopped_at_cap for s in report.stages.values()):
            print(f"Stopped at the cost cap; spent ${ctx.tracker.spent_usd:.2f}. Rerun the same command to resume.")
            return 3
    print(f"Spent ${ctx.tracker.spent_usd:.2f} in total; logs in logs/{run_id}/.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
