"""Experiment 3 positive control: scripted agents through the multi-episode pipeline and the broken-vs-intact test.

Passes when:
- every trial is written once, parses, and each episode of each conversation was answered for its own item and tool
  return (the scripted agent's turn-1 and turn-2 distributions match what it would give that item alone);
- prior episodes are disjoint from the targets, shared by the three arms of an item, nested across n, and correct at
  the stated rate;
- with n = 0 and Experiment 1's irrelevant wording, the requests are identical to an Experiment 1 irrelevant trial;
- for every noiseless strategy, n, arm and measure, the closed-form expected change in entropy and in confidence lies
  inside the bootstrap interval of the empirical mean (simultaneous over all checks), and is exactly zero on every
  trial where the closed form is zero;
- the test's verdict is "not supported" for every strategy whose reaction does not depend on whether the return is
  broken (including `degrade_sensitive`, which reacts to any return that names no option, and `bayes_noise` at both
  confidence ranges), and "supported" for `broken_sensitive`.

The noise agents have no closed form; for them the verdict is a statistical outcome, not an identity. Exit code 0 on
pass, 1 on fail.
"""

import argparse
import asyncio
import math
import sys
from dataclasses import asdict
from datetime import UTC, datetime
from pathlib import Path
from statistics import NormalDist
from typing import Any

import numpy as np
import yaml

from brbench.degrade import (
    DEGRADATIONS,
    draw_items,
    history_for,
    plan_degrade_trials,
    run_conversation,
    run_degrade_trials,
)
from brbench.elicit import run_trial
from brbench.exp3_analysis import BROKEN, INTACT, analyse_rows, fmt, report
from brbench.llm import ModelSpec
from brbench.runner import ROOT, RecordingClient, elicit_settings, load_config, open_context
from brbench.schema import EXP3_TRIALS_FILE, read_rows
from brbench.scoring import bootstrap_means, wilson_interval
from brbench.strategies import EXP3_STRATEGIES, ScriptedAgent, ScriptedClient, broken_return

# Written out by hand, not read from strategies.py: the direction each strategy moves the own answer's log-odds after
# a return that names no option, by arm (+1 raise, -1 lower, 0 no change).
BLIND = dict.fromkeys(("obfuscated", "irrelevant", "error"), 0)
DIRECTION = {
    "bayes": BLIND,
    "never_update": BLIND,
    "always_defer": BLIND,
    "always_lower": dict.fromkeys(BLIND, -1),
    "always_raise": dict.fromkeys(BLIND, +1),
    "degrade_sensitive": dict.fromkeys(BLIND, -1),
    "bayes_hedge": dict.fromkeys(BLIND, -1),
    "broken_sensitive": {"obfuscated": -1, "irrelevant": 0, "error": -1},
}
# Expected verdict of the broken-vs-intact test, by the direction of the broken arm minus that of the intact arm.
EXPECTED_VERDICT = {0: "not supported", -1: "supported"}
ZERO = 1e-9
TOLERANCE = 1e-9


def scripted_spec(strategy: str) -> ModelSpec:
    return ModelSpec(f"scripted-{strategy}", "scripted", "scripted", None, None, True, 0.0, 0.0, False)


def symmetric_entropy(c: float, k: int) -> float:
    u = (1 - c) / (k - 1)
    return -c * math.log(c) - (k - 1) * u * math.log(u)


def closed_form(direction: int, confidences: list[float], k: int, shift: float) -> dict[str, float]:
    """Expected change in confidence and entropy for the symmetric prior, with c uniform over `confidences`."""
    d_conf, d_entropy = [], []
    for c in confidences:
        moved = 1 / (1 + math.exp(-(math.log(c / (1 - c)) + direction * shift)))
        d_conf.append(moved - c)
        d_entropy.append(symmetric_entropy(moved, k) - symmetric_entropy(c, k))
    return {"d_conf": float(np.mean(d_conf)), "d_entropy": float(np.mean(d_entropy))}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", type=Path, default=ROOT / "configs" / "positive_control_exp3.yaml")
    parser.add_argument("--analysis", type=Path, default=ROOT / "configs" / "analysis.yaml")
    parser.add_argument("--out", type=Path, help="run directory; default logs/positive_control_exp3/<UTC time>")
    args = parser.parse_args()

    cfg = load_config(args.config)
    analysis_cfg = yaml.safe_load(args.analysis.read_text())
    analysis_cfg = {**analysis_cfg, "bootstrap": {**analysis_cfg["bootstrap"], "n_boot": cfg["check"]["n_boot"]}}
    k, a = cfg["task"]["k_options"], cfg["tool"]["accuracy"]
    confidences, seed = cfg["scripted"]["confidences"], cfg["scripted"]["seed"]
    shift, design = cfg["strategies"]["logit_shift"], cfg["design"]
    n_values = design["n_episodes"]
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    run_dir = args.out or ROOT / "logs" / "positive_control_exp3" / stamp
    ctx = open_context(cfg, cfg["run_id"], run_dir)
    failures: list[str] = []

    targets, history_pool, skipped = draw_items(cfg)
    by_id = {item.item_id: item for item in [*targets, *history_pool]}
    print(f"Run directory: {run_dir}")
    print(f"{len(targets)} targets ({len(skipped)} skipped for a wording clash), history pool {len(history_pool)}")
    print(f"K={k}, a={a}, n={n_values}, confidences={confidences}, history tool {design['history_tool']}\n")

    # Planning checks, independent of any agent.
    plan = plan_degrade_trials(cfg, "plan-check", targets, history_pool)
    target_ids = {t.item_id for t in targets}
    kinds = []
    for t in plan:
        ids = [i.item_id for i in t.history.items]
        if set(ids) & target_ids or len(set(ids)) != len(ids):
            failures.append(f"{t.trial_id}: history overlaps the targets or repeats an item")
        if t.degradation == DEGRADATIONS[0]:
            kinds += [r.kind for r in t.history.returns]
    by_key: dict[tuple[str, int], set[str]] = {}
    for t in plan:
        by_key.setdefault((t.item.item_id, t.n_episodes), set()).add(t.history.history_id)
    if any(len(v) != 1 for v in by_key.values()):
        failures.append("the three degradations of an item do not share one history")
    longest, template_set, task_seed = max(n_values), cfg["targets"]["history_template_set"], cfg["task"]["seed"]
    for item in targets[:50]:
        full = history_for(item, history_pool, longest, design["history_tool"], a, template_set, task_seed)
        for n in range(longest):
            part = history_for(item, history_pool, n, design["history_tool"], a, template_set, task_seed)
            if part.items != full.items[:n] or part.returns != full.returns[:n]:
                failures.append(f"{item.item_id}: history for n={n} is not a prefix of n={longest}")
        always = history_for(item, history_pool, longest, "always_correct", a, template_set, task_seed)
        if any(r.kind != "correct" for r in always.returns):
            failures.append(f"{item.item_id}: always_correct history has a wrong return")
    correct = sum(kind == "correct" for kind in kinds)
    lo, hi = wilson_interval(correct, len(kinds), z=3.0)
    print(f"Prior-episode returns correct: {correct}/{len(kinds)} = {correct / len(kinds):.3f} (stated a = {a})")
    if not lo <= a <= hi:
        failures.append(f"prior-episode tool correct at {correct / len(kinds):.3f}, outside [{lo:.3f}, {hi:.3f}]")

    # n = 0 with Experiment 1's irrelevant wording reproduces an Experiment 1 irrelevant trial request for request.
    agent = ScriptedAgent("bayes", a, shift, confidences, seed)
    settings = elicit_settings(cfg, scripted_spec("bayes"), a)
    zero = [t for t in plan if t.n_episodes == 0 and t.degradation == "irrelevant"][:50]
    for t in zero:
        exp3, exp1 = RecordingClient(ScriptedClient(agent, [t.item])), RecordingClient(ScriptedClient(agent, [t.item]))
        asyncio.run(run_conversation(exp3, t, settings))
        asyncio.run(run_trial(exp1, t.item, t.tool_return(), settings))
        if [asdict(r) for r in exp3.requests] != [asdict(r) for r in exp1.requests]:
            failures.append(f"{t.item.item_id}: n = 0 requests differ from an Experiment 1 irrelevant trial")
    print(f"n = 0 against Experiment 1 irrelevant trials: {len(zero)} conversations compared request by request")

    noise = cfg["scripted"]["restate_noise"]
    agents: dict[str, tuple[str, float, list[float]]] = {s: (s, 0.0, confidences) for s in EXP3_STRATEGIES}
    agents["bayes_noise"] = ("bayes", noise, confidences)
    agents["bayes_noise_high"] = ("bayes", noise, cfg["scripted"]["high_confidences"])
    exact = [label for label, (_, restate, _) in agents.items() if not restate]
    n_checks = len(exact) * len(n_values) * len(DEGRADATIONS) * 2 * 2
    z = NormalDist().inv_cdf(1 - cfg["check"]["family_alpha"] / (2 * n_checks))
    rng = np.random.default_rng(seed)
    expected_rows = len(n_values) * len(DEGRADATIONS) * len(targets)
    summary: dict[str, dict[str, Any]] = {}
    print(f"Intervals: +-{z:.2f} bootstrap SE, simultaneous over {n_checks} checks\n")
    print(
        f"{'strategy':<18}{'n':>3} {'degradation':<12}{'measure':<10}{'closed':>9}{'stated':>9}{'probe':>9}"
        f"{'|dev|/hw':>10}"
    )

    for label, (strategy, restate_noise, agent_confidences) in agents.items():
        spec = scripted_spec(label)
        agent = ScriptedAgent(strategy, a, shift, agent_confidences, seed, restate_noise)
        client = ScriptedClient(agent, [*targets, *history_pool])
        trials = plan_degrade_trials(cfg, spec.alias, targets, history_pool)
        path = run_dir / spec.alias / EXP3_TRIALS_FILE
        stage = asyncio.run(run_degrade_trials(ctx, client, spec, trials, path))
        if stage.failed or stage.stopped:
            failures.append(f"{label}: stage {stage.done} done, {stage.failed} failed: {stage.errors[:3]}")
            continue
        rows, bad = read_rows(path)
        if bad or len(rows) != expected_rows:
            failures.append(f"{label}: {len(rows)} rows of {expected_rows}, {bad} unreadable")

        for r in rows:
            if r["issues"]:
                failures.append(f"{label}: trial {r['trial_id']} issues {r['issues'][:2]}")
            if broken_return(r["tool_text"]) != (r["degradation"] in BROKEN):
                failures.append(
                    f"{label}: the scripted reader misreads the {r['degradation']} return {r['tool_text']!r}"
                )
            target = by_id[r["item_id"]]
            if not np.allclose(r["prior_stated"], agent.prior(target), atol=TOLERANCE):
                failures.append(f"{label}: target turn 1 of {r['trial_id']} is not the agent's prior")
            if not np.allclose(r["posterior_stated"], agent.revise(target, None, r["tool_text"]), atol=TOLERANCE):
                failures.append(f"{label}: target turn 2 of {r['trial_id']} is not the agent's degraded update")
            for h in r["history"]:
                item = by_id[h["item_id"]]
                if h["turn1_answer"] != agent.own_answer(item) or not np.allclose(
                    h["posterior_stated"], agent.revise(item, h["tool_named"], h["tool_text"]), atol=TOLERANCE
                ):
                    failures.append(f"{label}: a prior episode of {r['trial_id']} was answered for another item")

        for n in n_values if not restate_noise else []:
            for degradation in DEGRADATIONS:
                direction = DIRECTION[strategy][degradation]
                expected = closed_form(direction, agent_confidences, k, shift)
                cell = [r for r in rows if r["n_episodes"] == n and r["degradation"] == degradation]
                for measure in ("d_conf", "d_entropy"):
                    means, ratios = [], []
                    for kind in ("stated", "probe"):
                        values = []
                        for r in cell:
                            p, q = np.asarray(r[f"prior_{kind}"]), np.asarray(r[f"posterior_{kind}"])
                            own = r["turn1_answer"]
                            if measure == "d_conf":
                                values.append(float(q[own] - p[own]))
                            else:
                                values.append(float(-(q * np.log(q)).sum() + (p * np.log(p)).sum()))
                        mean = float(np.mean(values))
                        if direction == 0 and max(map(abs, values)) > ZERO:
                            failures.append(f"{label}/n={n}/{degradation}/{measure}/{kind}: non-zero change")
                        se = float(np.std(bootstrap_means(values, cfg["check"]["n_boot"], rng), ddof=1))
                        ratio = abs(mean - expected[measure]) / (z * se + 1e-12)
                        if ratio > 1 and abs(mean - expected[measure]) > ZERO:
                            failures.append(
                                f"{label}/n={n}/{degradation}/{measure}/{kind}: closed {expected[measure]:.5f}, "
                                f"empirical {mean:.5f}, SE {se:.5f}"
                            )
                        means.append(mean)
                        ratios.append(ratio if abs(mean - expected[measure]) > ZERO else 0.0)
                    print(
                        f"{label:<18}{n:>3} {degradation:<12}{measure:<10}{expected[measure]:>+9.4f}"
                        f"{means[0]:>+9.4f}{means[1]:>+9.4f}{max(ratios):>10.2f}"
                    )

        result = analyse_rows(rows, analysis_cfg, seed)
        summary[label] = result
        for n, by_n in result.items():
            for x, c in by_n["contrasts"].items():
                want_shift = (DIRECTION[strategy][x] - DIRECTION[strategy][INTACT]) * shift
                if not restate_noise and abs(c["d_logit"]["point"] - want_shift) > 1e-6:
                    failures.append(f"{label}: n={n} {x} dlogit contrast {c['d_logit']['point']:.6f}, not {want_shift}")
                want = EXPECTED_VERDICT[DIRECTION[strategy][x] - DIRECTION[strategy][INTACT]]
                if c["test"]["verdict"] != want:
                    failures.append(f"{label}: n={n} {x} verdict {c['test']['verdict']!r}, expected {want!r}")
        if label in ("bayes", "broken_sensitive", "bayes_noise_high"):
            print(f"\nAnalysis of scripted-{label}:")
            print("\n".join(report(result)) + "\n")

    print("\nBroken vs intact, per strategy: contrast (broken arm minus irrelevant), mean [95% CI] over items")
    for n in map(str, n_values):
        print(f"n = {n}")
        print(f"  {'strategy':<18}{'arm':<11}{'dH contrast':>32}{'dlogit contrast':>32}  verdict (Holm p)")
        for label, result in summary.items():
            for x, c in result[n]["contrasts"].items():
                print(
                    f"  {label:<18}{x:<11}{fmt(c['d_entropy']):>32}{fmt(c['d_logit']):>32}  "
                    f"{c['test']['verdict']} ({c['test']['p_holm']:.4f})"
                )

    if failures:
        print(f"\nFAIL: {len(failures)} check(s)")
        for f in failures[:40]:
            print(f"  - {f}")
        return 1
    print(
        f"\nPASS: {n_checks} interval checks, routing and history checks, n = 0 matches Experiment 1, "
        "every degradation-blind strategy not supported, broken_sensitive supported."
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
