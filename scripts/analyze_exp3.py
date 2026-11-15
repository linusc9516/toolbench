"""Experiment 3 analysis (H-degrade) under the proposed rule in brbench.exp3_analysis, one model at a time.

Reads <run_dir>/<model>/exp3_trials.jsonl and writes <run_dir>/analysis_exp3/<model>.json.
"""

import argparse
import json
import sys
from pathlib import Path

import yaml

from brbench.exp3_analysis import analyse_rows, report
from brbench.runner import ROOT
from brbench.schema import EXP3_TRIALS_FILE, read_rows


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("run_dir", type=Path, help="e.g. logs/exp3-mmlu")
    parser.add_argument("--analysis", type=Path, default=ROOT / "configs" / "analysis.yaml")
    parser.add_argument("--only", nargs="*", help="model directories to analyse")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    cfg = yaml.safe_load(args.analysis.read_text())

    model_dirs = sorted(p.parent for p in args.run_dir.glob(f"*/{EXP3_TRIALS_FILE}"))
    if args.only:
        model_dirs = [d for d in model_dirs if d.name in args.only]
    out_dir = args.run_dir / "analysis_exp3"
    out_dir.mkdir(exist_ok=True)
    for d in model_dirs:
        rows, bad = read_rows(d / EXP3_TRIALS_FILE)
        print(f"\n=== {d.name}: {len(rows)} trials, {bad} unreadable lines")
        result = analyse_rows(rows, cfg, args.seed)
        print("\n".join(report(result)))
        (out_dir / f"{d.name}.json").write_text(
            json.dumps({"model": d.name, "unreadable": bad, **result}, indent=2) + "\n"
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
