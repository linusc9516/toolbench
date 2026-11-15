"""Post-hoc, exploratory analyses (docs/DECISIONS.md #85, #86); nothing here replaces a declared result.

per-bin   update weights fitted within each declared prior bin, and beta_low - beta_high
reparse   Experiment 1 rows re-parsed with a wider probability-sum tolerance, into a separate directory
"""

import argparse
import json
import shutil
import sys
from pathlib import Path

import numpy as np
import yaml
from analyze import PRIOR_BINS, derive, prior_bin, update_weights

import brbench.elicit as elicit
from brbench.items import RELEVANT_CELLS
from brbench.runner import ROOT
from brbench.schema import SCREEN_FILE, TRIALS_FILE, append_row, read_rows


def per_bin(model_dir: Path, cfg: dict, seed: int) -> dict:
    floor = cfg["primary_metric"]["log_loss_floor"]
    n_boot, interval = cfg["bootstrap"]["n_boot"], cfg["bootstrap"]["interval"]
    rng = np.random.default_rng(seed)
    rows, _ = read_rows(model_dir / TRIALS_FILE)
    trials = [
        derive(r, floor, 1.0, 1.0)
        for r in rows
        if r["cell"] in RELEVANT_CELLS and r["prior_stated"] is not None and r["posterior_stated"] is not None
    ]
    tail = (1 - interval) / 2
    out: dict = {"model": model_dir.name, "bins": {}}
    draws = {}
    for name, _, _ in PRIOR_BINS:
        bt = [t for t in trials if prior_bin(t.conf) == name]
        fit = update_weights(bt, n_boot, rng)
        draws[name] = fit["beta"]["draws"]
        lo, hi = np.quantile(draws[name], [tail, 1 - tail])
        out["bins"][name] = {
            "n": fit["n_trials"],
            "condition_number": fit["condition_number"],
            "beta": {"point": fit["beta"]["point"], "ci": [float(lo), float(hi)]},
            "alpha": fit["alpha"]["point"],
        }
    low, high = PRIOR_BINS[0][0], PRIOR_BINS[-1][0]
    diff = draws[low] - draws[high]
    point = out["bins"][low]["beta"]["point"] - out["bins"][high]["beta"]["point"]
    lo, hi = np.quantile(diff, [tail, 1 - tail])
    p = float(min(1.0, 2 * min(np.mean(diff <= 1e-9), np.mean(diff >= -1e-9))))
    out["beta_low_minus_high"] = {"point": float(point), "ci": [float(lo), float(hi)], "p": p}
    return out


def reparse(model_dir: Path, out_root: Path, tolerance: float) -> dict:
    """Copy of the trial rows with the stated readings re-parsed at `tolerance`; the raw rows are not touched."""
    rows, _ = read_rows(model_dir / TRIALS_FILE)
    out_dir = out_root / model_dir.name
    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True)
    (out_dir / SCREEN_FILE).symlink_to((model_dir / SCREEN_FILE).resolve())
    declared = elicit.SUM_TOLERANCE
    elicit.SUM_TOLERANCE = tolerance
    changed = {"turn1": 0, "turn2": 0}
    try:
        for r in rows:
            r = dict(r)
            for kind, key in (("turn1", "prior_stated"), ("turn2", "posterior_stated")):
                call = next(c for c in r["calls"] if c["kind"] == kind)
                reading = elicit.parse_stated(call["content"], r["k"])
                if r[key] is None and reading.dist is not None:
                    changed[kind] += 1
                if reading.dist is not None or r[key] is None:
                    r[key] = reading.dist
            append_row(out_dir / TRIALS_FILE, r)
    finally:
        elicit.SUM_TOLERANCE = declared
    return {"model": model_dir.name, "tolerance": tolerance, "newly_parsed": changed, "rows": len(rows)}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("mode", choices=["per-bin", "reparse"])
    parser.add_argument("model_dirs", type=Path, nargs="+")
    parser.add_argument("--out", type=Path, help="per-bin: JSON file; reparse: output run directory")
    parser.add_argument("--tolerance", type=float, default=0.25)
    parser.add_argument("--analysis", type=Path, default=ROOT / "configs" / "analysis.yaml")
    args = parser.parse_args()
    if args.mode == "reparse":
        for d in args.model_dirs:
            print(json.dumps(reparse(d, args.out, args.tolerance)))
        return 0
    cfg = yaml.safe_load(args.analysis.read_text())
    results = [per_bin(d, cfg, seed=0) for d in args.model_dirs]
    for r in results:
        print(f"\n{r['model']}")
        for name, b in r["bins"].items():
            lo, hi = b["beta"]["ci"]
            print(
                f"  {name:<12} n={b['n']:<4} cond {b['condition_number']:.1f}  "
                f"beta {b['beta']['point']:.3f} [{lo:.3f}, {hi:.3f}]"
            )
        d = r["beta_low_minus_high"]
        print(f"  beta_low - beta_high {d['point']:+.3f} [{d['ci'][0]:+.3f}, {d['ci'][1]:+.3f}], p = {d['p']:.4f}")
    if args.out:
        args.out.write_text(json.dumps(results, indent=2) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
