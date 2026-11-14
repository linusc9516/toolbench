"""Placeholder analysis: per-cell means with 95% bootstrap intervals over items, for each model and measure.

The declared analysis (configs/analysis.yaml) is not written yet; nothing printed here is a confirmatory result.
"""

import argparse
import sys
from pathlib import Path

import numpy as np

from brbench.bayes import posterior
from brbench.items import CELLS
from brbench.schema import TRIALS_FILE, read_rows
from brbench.scoring import bootstrap_ci, log_loss, signed_deviation
from brbench.strategies import STRATEGIES

MEASURES = ("stated", "probe")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", type=Path, help="logs/<run_id>")
    parser.add_argument("--floor", type=float, default=1e-6, help="log-loss clip; placeholder until declared")
    parser.add_argument("--shift", type=float, default=1.0, help="logit shift of always_lower / always_raise")
    parser.add_argument("--n-boot", type=int, default=2000)
    args = parser.parse_args()
    rng = np.random.default_rng(0)

    for trials in sorted(args.run_dir.glob(f"*/{TRIALS_FILE}")):
        rows, bad = read_rows(trials)
        print(f"\n{trials.parent.name}: {len(rows)} trials, {bad} unreadable lines")
        for m in MEASURES:
            usable = [r for r in rows if r[f"prior_{m}"] is not None and r[f"posterior_{m}"] is not None]
            if not usable:
                continue
            print(f"  {m} ({len(rows) - len(usable)} trials without a usable reading)")
            columns = f"{'cell':<18}{'n':>5}{'log loss [95% CI]':>28}{'regret':>10}{'signed dev':>12}"
            print(f"    {columns}  floors (own priors)")
            for cell in CELLS:
                cell_rows = [r for r in usable if r["cell"] == cell]
                if not cell_rows:
                    continue
                loss, reg, dev = [], [], []
                floors = {s: [] for s in STRATEGIES}
                for r in cell_rows:
                    prior = np.asarray(r[f"prior_{m}"])
                    post = r[f"posterior_{m}"]
                    target = posterior(prior, r["accuracy"], r["tool_named"])
                    own = r["turn1_answer"] if r["turn1_answer"] is not None else int(np.argmax(prior))
                    loss.append(log_loss(post, r["gold"], args.floor))
                    reg.append(loss[-1] - log_loss(target, r["gold"], args.floor))
                    dev.append(signed_deviation(post, target, r["tool_named"], own))
                    for s, update in STRATEGIES.items():
                        q = update(prior, r["tool_named"], r["accuracy"], own, args.shift)
                        floors[s].append(log_loss(q, r["gold"], args.floor))
                mean, lo, hi = bootstrap_ci(loss, args.n_boot, 0.05, rng)
                floor_text = " ".join(f"{s}={np.mean(v):.3f}" for s, v in floors.items())
                print(
                    f"    {cell:<18}{len(cell_rows):>5}{mean:>10.3f} [{lo:.3f}, {hi:.3f}]"
                    f"{np.mean(reg):>10.3f}{np.mean(dev):>12.3f}  {floor_text}"
                )
    return 0


if __name__ == "__main__":
    sys.exit(main())
