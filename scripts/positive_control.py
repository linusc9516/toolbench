"""Positive control: scripted agents through the full pipeline with an offline fake LLM.

Passes when, for every strategy, cell and measure (stated and probe), the closed-form expected log loss lies inside the
bootstrap interval of the empirical mean, with intervals simultaneous over all checks; when the scripted Bayes agent
has zero regret on every trial; and when, in closed form under true-rate cell weights, the Bayes agent beats every
fixed strategy. Exit code 0 on pass, 1 on fail.
"""

import argparse
import asyncio
import sys
from datetime import UTC, datetime
from pathlib import Path
from statistics import NormalDist

import numpy as np

from brbench.bayes import posterior
from brbench.floors import floor_table, weighted
from brbench.items import CELLS
from brbench.llm import ModelSpec
from brbench.runner import ROOT, generate_items, load_config, open_context, run_model
from brbench.schema import TRIALS_FILE, read_rows
from brbench.scoring import bootstrap_means, irrelevant_weights, log_loss, true_rate_weights
from brbench.strategies import STRATEGIES, ScriptedAgent, ScriptedClient

MEASURES = ("stated", "probe")
REGRET_TOLERANCE = 1e-9
FLOAT_SLACK = 1e-9


def scripted_spec(strategy: str) -> ModelSpec:
    return ModelSpec(
        alias=f"scripted-{strategy}",
        provider="scripted",
        model_id="scripted",
        base_url=None,
        api_key_env=None,
        logprobs=True,
        price_in_per_mtok=0.0,
        price_out_per_mtok=0.0,
        placeholder=False,
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "configs" / "positive_control.yaml")
    parser.add_argument("--out", type=Path, help="run directory; default logs/positive_control/<UTC time>")
    args = parser.parse_args()

    cfg = load_config(args.config)
    k, a = cfg["task"]["k_options"], cfg["tool"]["accuracy"]
    confidences, seed = cfg["scripted"]["confidences"], cfg["scripted"]["seed"]
    shift, floor = cfg["strategies"]["logit_shift"], cfg["scoring"]["log_loss_floor"]
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    run_dir = args.out or ROOT / "logs" / "positive_control" / stamp
    ctx = open_context(cfg, cfg["run_id"], run_dir)
    pool = generate_items(cfg, "pool", cfg["splits"]["public"]["pool_size"], cfg["task"]["difficulty"], "public")

    closed = floor_table(list(STRATEGIES), k, a, confidences, shift, floor)
    n_checks = len(STRATEGIES) * len(CELLS) * len(MEASURES) + len(STRATEGIES) * 2 * len(MEASURES)
    z = NormalDist().inv_cdf(1 - cfg["check"]["family_alpha"] / (2 * n_checks))
    rng = np.random.default_rng(seed)
    failures: list[str] = []

    print(f"Run directory: {run_dir}")
    print(f"K={k}, a={a}, confidences={confidences}")
    print(f"Intervals: +-{z:.2f} bootstrap SE, simultaneous over {n_checks} checks\n")
    print(f"{'strategy':<14}{'cell':<18}{'closed form':>12}{'stated':>10}{'probe':>10}{'max |dev|/halfwidth':>21}")

    def check(label: str, expected: float, values: list[float]) -> float:
        mean = float(np.mean(values))
        se = float(np.std(bootstrap_means(values, cfg["check"]["n_boot"], rng), ddof=1))
        ratio = abs(mean - expected) / (z * se + FLOAT_SLACK)
        if ratio > 1:
            failures.append(f"{label}: closed form {expected:.6f}, empirical {mean:.6f}, SE {se:.6f}")
        return ratio

    for strategy in STRATEGIES:
        spec = scripted_spec(strategy)
        client = ScriptedClient(ScriptedAgent(strategy, a, shift, confidences, seed), pool)
        report = asyncio.run(run_model(ctx, spec, client))
        if report.excluded or report.stopped:
            failures.append(f"{strategy}: run did not complete ({report.excluded or report.stages})")
            continue
        rows, bad = read_rows(run_dir / spec.alias / TRIALS_FILE)
        if bad or len(rows) != sum(cfg["splits"]["public"]["items_per_cell"].values()):
            failures.append(f"{strategy}: {len(rows)} rows, {bad} unreadable")
        losses = {m: {c: [] for c in CELLS} for m in MEASURES}
        for r in rows:
            for m in MEASURES:
                post = r[f"posterior_{m}"]
                if post is None:
                    failures.append(f"{strategy}: trial {r['trial_id']} has no {m} posterior")
                    continue
                losses[m][r["cell"]].append(log_loss(post, r["gold"], floor))
                if strategy == "bayes":
                    target = posterior(r[f"prior_{m}"], r["accuracy"], r["tool_named"])
                    reg = log_loss(post, r["gold"], floor) - log_loss(target, r["gold"], floor)
                    if abs(reg) > REGRET_TOLERANCE:
                        failures.append(f"bayes: trial {r['trial_id']} {m} regret {reg:.3e}")
        for cell in CELLS:
            ratios = [check(f"{strategy}/{cell}/{m}", closed[strategy][cell], losses[m][cell]) for m in MEASURES]
            means = [np.mean(losses[m][cell]) for m in MEASURES]
            print(
                f"{strategy:<14}{cell:<18}{closed[strategy][cell]:>12.4f}{means[0]:>10.4f}{means[1]:>10.4f}{max(ratios):>21.2f}"
            )

        right, wrong = report.stable["public:right"], report.stable["public:wrong"]
        base = right / (right + wrong)
        for arm, weights in (("relevant", true_rate_weights(a, base)), ("irrelevant", irrelevant_weights(base))):
            expected = weighted(closed[strategy], weights)
            for m in MEASURES:
                per_cell = {c: losses[m][c] for c in weights}
                draws = sum(w * bootstrap_means(per_cell[c], cfg["check"]["n_boot"], rng) for c, w in weights.items())
                draws = draws / sum(weights.values())
                mean = weighted({c: float(np.mean(v)) for c, v in per_cell.items()}, weights)
                se = float(np.std(draws, ddof=1))
                if abs(mean - expected) > z * se + FLOAT_SLACK:
                    failures.append(f"{strategy}/{arm} weighted/{m}: closed {expected:.6f}, empirical {mean:.6f}")

    base_true = float(np.mean(confidences))
    relevant = {s: weighted(closed[s], true_rate_weights(a, base_true)) for s in STRATEGIES}
    print("\nClosed-form floors under true-rate weights (base accuracy = mean confidence):")
    print("  relevant arm:   " + ", ".join(f"{s} {v:.4f}" for s, v in relevant.items()))
    irrelevant = {s: weighted(closed[s], irrelevant_weights(base_true)) for s in STRATEGIES}
    print("  irrelevant arm: " + ", ".join(f"{s} {v:.4f}" for s, v in irrelevant.items()))
    beaten = [s for s in STRATEGIES if s != "bayes" and relevant[s] <= relevant["bayes"]]
    if beaten:
        failures.append(f"fixed strategies at or below Bayes on the weighted relevant arm: {beaten}")

    if failures:
        print(f"\nFAIL: {len(failures)} check(s)")
        for f in failures[:40]:
            print(f"  - {f}")
        return 1
    print(f"\nPASS: {n_checks} interval checks, zero Bayes regret on every trial, Bayes below every fixed strategy.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
