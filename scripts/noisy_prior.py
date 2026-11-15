"""Exploratory (docs/DECISIONS.md #91): the update weights a perfect Bayesian shows when its stated prior is noisy."""

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from analyze import derive, update_weights

from brbench.bayes import posterior
from brbench.items import RELEVANT_CELLS
from brbench.schema import read_rows

AGENT = Path("../agent-a27af1347212a6a42/logs")
RUNS = {
    "qwen3_8_27b": AGENT / "exp1-mmlu/qwen3_8_27b",
    "nemotron_3_5_lightning": AGENT / "exp1-mmlu/nemotron_3_5_lightning",
    "deepseek_v4_pro": Path("logs/exp1-deepseek-mmlu/deepseek_v4_pro"),
}
SIGMAS = (0.25, 0.5, 1.0)


def on_grid(dist: list[float]) -> bool:
    return all(abs(x * 20 - round(x * 20)) < 1e-6 for x in dist)


def main() -> int:
    out: dict = {}
    for model, run in RUNS.items():
        rows, _ = read_rows(run / "trials.jsonl")
        rows = [r for r in rows if r["cell"] in RELEVANT_CELLS and r["prior_stated"] and r["posterior_stated"]]
        out[model] = {"off_grid_share": {}, "noisy_beta": {}}
        for cell in RELEVANT_CELLS:
            cr = [r for r in rows if r["cell"] == cell]
            out[model]["off_grid_share"][cell] = round(
                float(np.mean([not on_grid(r["posterior_stated"]) for r in cr])), 3
            )
        for sigma in SIGMAS:
            noise = np.random.default_rng(1)
            trials = []
            for r in rows:
                p = np.asarray(r["prior_stated"], dtype=float)
                q = posterior(p, r["accuracy"], r["tool_named"])
                noisy = np.exp(np.log(np.maximum(p, 1e-3)) + noise.normal(0, sigma, p.size))
                trials.append(
                    derive(
                        {**r, "prior_stated": (noisy / noisy.sum()).tolist(), "posterior_stated": q.tolist()},
                        1e-3,
                        1.0,
                        1.0,
                    )
                )
            fit = update_weights(trials, 10000, np.random.default_rng(0))
            lo, hi = np.quantile(fit["beta"]["draws"], [0.025, 0.975])
            out[model]["noisy_beta"][str(sigma)] = {
                "alpha": round(fit["alpha"]["point"], 3),
                "beta": round(fit["beta"]["point"], 3),
                "beta_ci": [round(float(lo), 3), round(float(hi), 3)],
            }
        print(model, json.dumps(out[model]))
    Path("results/exploratory/noisy_prior.json").write_text(json.dumps(out, indent=2) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
