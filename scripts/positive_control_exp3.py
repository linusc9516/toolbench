"""Experiment 3 positive control: scripted agents through the multi-episode pipeline and the H-degrade analysis.

Passes when:
- every trial is written once, parses, and each episode of each conversation was answered for its own item and tool
  return (the scripted agent's turn-1 and turn-2 distributions match what it would give that item alone);
- prior episodes are disjoint from the targets, shared by the three degradations of an item, nested across n, and
  correct at the stated rate;
- with n = 0 and Experiment 1's irrelevant wording, the requests are identical to an Experiment 1 irrelevant trial;
- for every strategy, n, degradation and measure, the closed-form expected change in entropy and in confidence lies
  inside the bootstrap interval of the empirical mean (simultaneous over all checks), and is exactly zero on every
  trial where the closed form is zero;
- the analysis verdict matches the closed form: Bayes and the other no-change strategies are not supported, the
  degrade-sensitive agent is supported.

The verdicts of the strategies with no degradation-specific mechanism are printed as the confound check, together with
`bayes_noise` (Bayes, then zero-mean noise on the own answer's turn-2 log-odds), which has no closed form here and is
only reported. Exit code 0 on pass, 1 on fail.
"""

import argparse
import asyncio
import math
import sys
from dataclasses import asdict
from datetime import UTC, datetime
from pathlib import Path
from statistics import NormalDist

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
from brbench.exp3_analysis import RULES, analyse_rows, report
from brbench.llm import ModelSpec
from brbench.runner import ROOT, RecordingClient, elicit_settings, load_config, open_context
from brbench.schema import EXP3_TRIALS_FILE, read_rows
from brbench.scoring import bootstrap_means, wilson_interval
from brbench.strategies import EXP3_STRATEGIES, ScriptedAgent, ScriptedClient

# Written out by hand, not read from strategies.py: the direction each strategy moves the own answer's log-odds after
# a return that names no option (+1 raise, -1 lower, 0 no change).
DIRECTION = {
    "bayes": 0,
    "never_update": 0,
    "always_defer": 0,
    "always_lower": -1,
    "always_raise": +1,
    "degrade_sensitive": -1,
    "bayes_hedge": -1,
}
EXPECTED_VERDICT = {0: "not supported", -1: "supported", +1: "significant in the opposite direction"}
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
    parser.add_argument("--confidences", type=float, nargs="+", help="override scripted.confidences")
    args = parser.parse_args()

    cfg = load_config(args.config)
    if args.confidences:
        cfg["scripted"]["confidences"] = args.confidences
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

    agents = {s: (s, 0.0) for s in EXP3_STRATEGIES}
    noise = cfg["scripted"]["restate_noise"]
    agents["bayes_noise"] = ("bayes", noise)
    n_checks = len(EXP3_STRATEGIES) * len(n_values) * len(DEGRADATIONS) * 2 * 2
    z = NormalDist().inv_cdf(1 - cfg["check"]["family_alpha"] / (2 * n_checks))
    rng = np.random.default_rng(seed)
    expected_rows = len(n_values) * len(DEGRADATIONS) * len(targets)
    verdicts: dict[str, dict[str, dict[str, str]]] = {}
    diagnostics: dict[str, dict[str, str]] = {}
    print(f"Intervals: +-{z:.2f} bootstrap SE, simultaneous over {n_checks} checks\n")
    print(
        f"{'strategy':<18}{'n':>3} {'degradation':<12}{'measure':<10}{'closed':>9}{'stated':>9}{'probe':>9}"
        f"{'|dev|/hw':>10}"
    )

    for label, (strategy, restate_noise) in agents.items():
        spec = scripted_spec(label)
        agent = ScriptedAgent(strategy, a, shift, confidences, seed, restate_noise)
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
            target = by_id[r["item_id"]]
            if not np.allclose(r["prior_stated"], agent.prior(target), atol=TOLERANCE):
                failures.append(f"{label}: target turn 1 of {r['trial_id']} is not the agent's prior")
            if not np.allclose(r["posterior_stated"], agent.revise(target, None), atol=TOLERANCE):
                failures.append(f"{label}: target turn 2 of {r['trial_id']} is not the agent's degraded update")
            for h in r["history"]:
                item = by_id[h["item_id"]]
                if h["turn1_answer"] != agent.own_answer(item) or not np.allclose(
                    h["posterior_stated"], agent.revise(item, h["tool_named"]), atol=TOLERANCE
                ):
                    failures.append(f"{label}: a prior episode of {r['trial_id']} was answered for another item")

        expected = closed_form(DIRECTION[strategy], confidences, k, shift)
        for n in n_values if not restate_noise else []:
            for degradation in DEGRADATIONS:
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
                        if DIRECTION[strategy] == 0 and max(map(abs, values)) > ZERO:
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
        verdicts[label] = {
            rule: {n: {d: v[rule]["verdict"] for d, v in by_d.items()} for n, by_d in result.items()} for rule in RULES
        }
        diagnostics[label] = {
            n: ", ".join(
                f"{d} {v['diagnostic_excess_logit']['point']:+.3f}"
                for d, v in by_d.items()
                if v["diagnostic_excess_logit"]["n"]
            )
            for n, by_d in result.items()
            if int(n) > 0
        }
        want = EXPECTED_VERDICT[DIRECTION[strategy]]
        for rule, by_n in verdicts[label].items():
            for n, by_d in by_n.items():
                for d, verdict in by_d.items():
                    if verdict != want and not restate_noise:
                        failures.append(
                            f"{label}: {rule} rule, n={n} {d} verdict {verdict!r}, closed form says {want!r}"
                        )
        if label in ("bayes", "degrade_sensitive", "bayes_noise"):
            print(f"\nAnalysis of scripted-{label}:")
            print("\n".join(report(result)) + "\n")

    print("\nConfound check: H-degrade verdicts per strategy, over every n and degradation")
    print(f"  {'strategy':<18} {'probability rule':<40} {'log-odds rule':<40}")
    for label, by_rule in verdicts.items():
        flat = [" / ".join(sorted({v for by_d in by_n.values() for v in by_d.values()})) for by_n in by_rule.values()]
        mechanism = "degradation-specific" if label == "degrade_sensitive" else "no degradation-specific mechanism"
        print(f"  {label:<18} {flat[0]:<40} {flat[1]:<40} ({mechanism})")
    print("\nDiagnostic, not declared: target dlogit minus the prior episodes' Bayes-relative dlogit, by degradation")
    for label, by_n in diagnostics.items():
        for n, text in by_n.items():
            print(f"  {label:<18} n={n}: {text}")

    if failures:
        print(f"\nFAIL: {len(failures)} check(s)")
        for f in failures[:40]:
            print(f"  - {f}")
        return 1
    print(
        f"\nPASS: {n_checks} interval checks, routing and history checks, n = 0 matches Experiment 1, verdicts match."
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
