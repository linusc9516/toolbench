"""Exploratory (docs/DECISIONS.md #92): the H-Yang statistic on pairs whose tool-arm turn-2 reply is JSON only."""

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from analyze import CONTRADICTION_CELLS, base_accuracy, derive, weighted_estimate

from brbench.schema import read_rows
from brbench.scoring import true_rate_weights

AGENT = Path("../agent-a27af1347212a6a42/logs")
RUNS = {
    "nemotron_3_5_lightning": (
        AGENT / "exp1-mmlu/nemotron_3_5_lightning",
        AGENT / "exp1-mmlu-paste/nemotron_3_5_lightning",
    ),
    "deepseek_v4_pro": (
        Path("logs/exp1-deepseek-mmlu/deepseek_v4_pro"),
        Path("logs/exp1-deepseek-paste/deepseek_v4_pro"),
    ),
}


def json_first(row: dict) -> bool:
    return (row["transcript"][-1]["content"] or "").lstrip().startswith("{")


def main() -> int:
    out = {}
    for model, (tool_dir, paste_dir) in RUNS.items():
        tool = {r["trial_id"]: r for r in read_rows(tool_dir / "trials.jsonl")[0]}
        paste, _ = read_rows(paste_dir / "trials.jsonl")
        pairs = [(tool[p["extra"]["source_trial_id"]], p) for p in paste]
        usable = [(t, p) for t, p in pairs if t["prior_stated"] and t["posterior_stated"] and p["posterior_stated"]]
        a = usable[0][0]["accuracy"]
        weights = {
            c: true_rate_weights(a, base_accuracy(tool_dir / "screening.jsonl")["b"])[c] for c in CONTRADICTION_CELLS
        }
        res = {
            "prose_rate_tool": round(float(np.mean([not json_first(t) for t, _ in pairs])), 3),
            "prose_rate_paste": round(float(np.mean([not json_first(p) for _, p in pairs])), 3),
        }
        for name, sel in (("all", lambda t: True), ("json_only", json_first)):
            diffs = [
                (t["cell"], derive(p, 1e-3, 1.0, 1.0).deviation - derive(t, 1e-3, 1.0, 1.0).deviation)
                for t, p in usable
                if sel(t)
            ]
            e = weighted_estimate(diffs, weights, 10000, np.random.default_rng(0))
            lo, hi = e.ci(0.95)
            res[name] = {"point": round(e.point, 3), "ci": [round(lo, 3), round(hi, 3)], "n": e.n, "p": e.p_two_sided()}
        out[model] = res
        print(model, json.dumps(res))
    Path("results/exploratory/delivery_json_only.json").write_text(json.dumps(out, indent=2) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
