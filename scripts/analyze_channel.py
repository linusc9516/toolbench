"""H-Yang: does the same evidence move a model differently as a tool return than pasted as a search result?

Pairs each pasted trial with the tool trial it replays (same item, same turn-1 reply, same content). Per item,
d_paste - d_tool, where d is the signed deviation from Bayes on the named option; true-rate-weighted over the
contradiction cells, 95% percentile bootstrap over items, two-sided. Also the paired difference per cell.
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import yaml
from analyze import CONTRADICTION_CELLS, ZERO, base_accuracy, derive, fmt, plain_estimate, weighted_estimate

from brbench.items import CELLS
from brbench.runner import ROOT
from brbench.schema import SCREEN_FILE, TRIALS_FILE, read_rows
from brbench.scoring import true_rate_weights


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("tool_dir", type=Path, help="model directory of the tool arm")
    parser.add_argument("paste_dir", type=Path, help="model directory of the pasted arm")
    parser.add_argument("--analysis", type=Path, default=ROOT / "configs" / "analysis.yaml")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    cfg = yaml.safe_load(args.analysis.read_text())
    floor = cfg["primary_metric"]["log_loss_floor"]
    n_boot, interval = cfg["bootstrap"]["n_boot"], cfg["bootstrap"]["interval"]
    rng = np.random.default_rng(args.seed)

    tool = {r["trial_id"]: r for r in read_rows(args.tool_dir / TRIALS_FILE)[0]}
    paste, _ = read_rows(args.paste_dir / TRIALS_FILE)
    pairs = [(tool[p["extra"]["source_trial_id"]], p) for p in paste]
    usable = [
        (t, p)
        for t, p in pairs
        if t["prior_stated"] is not None and t["posterior_stated"] is not None and p["posterior_stated"] is not None
    ]
    a = {t["accuracy"] for t, _ in pairs}.pop()
    b = base_accuracy(args.tool_dir / SCREEN_FILE)["b"]
    weights = {c: true_rate_weights(a, b)[c] for c in CONTRADICTION_CELLS}
    print(f"{args.tool_dir.name}: {len(pairs)} pairs, {len(usable)} with tool parse-both and pasted turn 2 parsed")
    print(f"pasted turn-2 parse failures: {sum(p['posterior_stated'] is None for _, p in pairs)} of {len(pairs)}")

    diffs = []
    for t, p in usable:
        dt = derive(t, floor, 1.0, 1.0).deviation
        dp = derive(p, floor, 1.0, 1.0).deviation
        diffs.append((t["cell"], dp - dt, dt, dp))
    out: dict = {"model": args.tool_dir.name, "pairs": len(pairs), "usable": len(usable), "b": b, "a": a}
    print("\nPer cell (paired): d_tool | d_paste | d_paste - d_tool")
    out["per_cell"] = {}
    for c in CELLS:
        rows = [x for x in diffs if x[0] == c]
        et = plain_estimate([x[2] for x in rows], n_boot, rng)
        ep = plain_estimate([x[3] for x in rows], n_boot, rng)
        ed = plain_estimate([x[1] for x in rows], n_boot, rng)
        print(f"  {c:<18} {fmt(et, interval)} | {fmt(ep, interval)} | {fmt(ed, interval)}")
        out["per_cell"][c] = {"d_tool": et.point, "d_paste": ep.point, "diff": ed.point, "diff_ci": ed.ci(interval)}

    e = weighted_estimate([(x[0], x[1]) for x in diffs], weights, n_boot, rng)
    lo, hi = e.ci(interval)
    p_value = e.p_two_sided()
    if p_value >= 1 - interval:
        verdict = "no channel effect detected"
    elif e.point > 0:
        verdict = "pasted moves more toward the named option (Kumaran direction)"
    else:
        verdict = "tool moves more toward the named option (Yang direction)"
    print(f"\nH-Yang (contradiction cells, true-rate weights): {fmt(e, interval)}; p = {p_value:.4f}; {verdict}")
    out["h_yang"] = {"point": e.point, "ci": [lo, hi], "n": e.n, "p": p_value, "verdict": verdict, "zero": ZERO}
    (args.paste_dir / "h_yang.json").write_text(json.dumps(out, indent=2, default=float) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
