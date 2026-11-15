"""Exploratory (docs/DECISIONS.md #90): the declared update-weight fit on turn-2 replies off and on the 0.05 grid."""

import json
import sys

import numpy as np

sys.path.insert(0, "scripts")
from pathlib import Path

from analyze import derive, update_weights

from brbench.items import RELEVANT_CELLS
from brbench.schema import read_rows

A = "../agent-a27af1347212a6a42/logs"
runs = {
    "qwen3_8_27b": f"{A}/exp1-mmlu/qwen3_8_27b",
    "nemotron_3_5_lightning": f"{A}/exp1-mmlu/nemotron_3_5_lightning",
    "deepseek_v4_pro": "logs/exp1-deepseek-mmlu/deepseek_v4_pro",
}


def on(d):
    return all(abs(x * 20 - round(x * 20)) < 1e-6 for x in d)


out = {}
for m, d in runs.items():
    rows, _ = read_rows(Path(d) / "trials.jsonl")
    rows = [r for r in rows if r["cell"] in RELEVANT_CELLS and r["prior_stated"] and r["posterior_stated"]]
    out[m] = {}
    for name, sel in (
        ("off_grid", lambda r: not on(r["posterior_stated"])),
        ("on_grid", lambda r: on(r["posterior_stated"])),
    ):
        sub = [derive(r, 1e-3, 1.0, 1.0) for r in rows if sel(r)]
        fit = update_weights(sub, 10000, np.random.default_rng(0))
        res = {"n": len(sub)}
        for k in ("alpha", "beta"):
            lo, hi = np.quantile(fit[k]["draws"], [0.025, 0.975])
            res[k] = [round(fit[k]["point"], 3), round(float(lo), 3), round(float(hi), 3)]
        out[m][name] = res
    print(m, out[m])
Path("results/exploratory/offgrid_refit.json").write_text(json.dumps(out, indent=2) + "\n")
