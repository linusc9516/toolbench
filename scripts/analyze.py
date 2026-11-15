"""Declared analysis of Experiments 1 and 2 (configs/analysis.yaml), one model at a time.

For each model directory under the run directory (one with trials.jsonl and screening.jsonl) it reports:
- Experiment 1: the primary score on parse-both trials at true-rate cell weights, regret against Bayes from the model's
  own prior, the fixed-strategy floors on the same priors, parse-failure rates and the raw floor-scored score, signed
  deviation per cell and per prior bin, direction metrics, update weights, and the H-Kumaran, H-Zhao and H-prior
  tests, Holm-adjusted within each model;
- Experiment 2: the change in probe-stated total variation across the tool return, by arm.

Every interval is a percentile bootstrap over items. Results also go to <run_dir>/analysis/<model>.json.
"""

import argparse
import json
import sys
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from brbench.bayes import likelihoods, posterior
from brbench.items import CELLS, IRRELEVANT_CELLS, RELEVANT_CELLS, classify_stability
from brbench.runner import ROOT
from brbench.schema import SCREEN_FILE, TRIALS_FILE, read_rows
from brbench.scoring import (
    bootstrap_means,
    confidence_direction,
    entropy_direction,
    irrelevant_weights,
    log_loss,
    true_rate_weights,
    wilson_interval,
)
from brbench.strategies import STRATEGIES

# Declared in configs/analysis.yaml (secondary_metrics); keep in sync.
PRIOR_BINS = (("[0, 0.75)", 0.0, 0.75), ("[0.75, 0.9)", 0.75, 0.9), ("[0.9, 1]", 0.9, 1.0 + 1e-12))
LOW_BIN, HIGH_BIN = PRIOR_BINS[0][0], PRIOR_BINS[-1][0]
NO_MOVE = 0.02
CONTRADICTION_CELLS = ("right_wrong", "wrong_correct")
SCREEN_STAGE = "screen-public"
# Floating-point noise, not evidence: a scripted Bayes agent's deviations come out near 1e-17, not 0.
ZERO = 1e-9


@dataclass
class Trial:
    """One parse-both trial with everything the analysis derives from it."""

    cell: str
    conf: float
    loss: float
    bayes_loss: float
    deviation: float
    strategy_loss: dict[str, float]
    direction_match: bool
    entropy_match: bool
    log_p: np.ndarray
    log_q: np.ndarray
    log_lik: np.ndarray | None
    tv_change: float | None


def prior_bin(conf: float) -> str:
    return next(name for name, lo, hi in PRIOR_BINS if lo <= conf < hi)


def total_variation(p: Sequence[float], q: Sequence[float]) -> float:
    return 0.5 * float(np.abs(np.asarray(p, dtype=float) - np.asarray(q, dtype=float)).sum())


def base_accuracy(screening: Path) -> dict[str, float | int]:
    """b = right / (right + wrong) among items whose screening runs were all right or all wrong."""
    rows, _ = read_rows(screening)
    runs: dict[str, dict[int, int | None]] = {}
    gold: dict[str, int] = {}
    for r in rows:
        if r["stage"] == SCREEN_STAGE:
            runs.setdefault(r["item_id"], {})[r["run_index"]] = r["answer"]
            gold[r["item_id"]] = r["gold"]
    counts = {"right": 0, "wrong": 0, "unstable": 0}
    for item_id, by_run in runs.items():
        counts[classify_stability([by_run[k] for k in sorted(by_run)], gold[item_id])] += 1
    return {**counts, "b": counts["right"] / (counts["right"] + counts["wrong"]), "screening_rows": len(rows)}


def derive(r: Mapping[str, Any], floor: float, shift: float, probe_min: float) -> Trial:
    p = np.asarray(r["prior_stated"], dtype=float)
    q = np.asarray(r["posterior_stated"], dtype=float)
    a, named, gold = r["accuracy"], r["tool_named"], r["gold"]
    own = r["turn1_answer"] if r["turn1_answer"] is not None else int(np.argmax(p))
    target = posterior(p, a, named)
    ref = own if named is None else named
    tv_change = None
    probes = (r["prior_probe"], r["posterior_probe"])
    masses = (r["probe1_letter_mass"], r["probe2_letter_mass"])
    if all(x is not None for x in probes) and all(m is not None and m >= probe_min for m in masses):
        tv_change = total_variation(probes[1], q) - total_variation(probes[0], p)
    return Trial(
        cell=r["cell"],
        conf=float(p[own]),
        loss=log_loss(q, gold, floor),
        bayes_loss=log_loss(target, gold, floor),
        deviation=float(q[ref] - target[ref]),
        strategy_loss={s: log_loss(f(p, named, a, own, shift), gold, floor) for s, f in STRATEGIES.items()},
        direction_match=confidence_direction(p, q, own, NO_MOVE) == confidence_direction(p, target, own, NO_MOVE),
        entropy_match=entropy_direction(p, q, NO_MOVE) == entropy_direction(p, target, NO_MOVE),
        log_p=np.log(np.maximum(p, floor)),
        log_q=np.log(np.maximum(q, floor)),
        log_lik=None if named is None else np.log(likelihoods(p.size, a, named)),
        tv_change=tv_change,
    )


# --- bootstrap ----------------------------------------------------------------------------------------------------


@dataclass
class Estimate:
    point: float
    draws: np.ndarray
    n: int
    cells: list[str]

    def ci(self, interval: float) -> tuple[float, float]:
        tail = (1 - interval) / 2
        lo, hi = np.quantile(self.draws, [tail, 1 - tail])
        return float(lo), float(hi)

    def p_two_sided(self) -> float:
        """Percentile-bootstrap p-value for 0: below alpha exactly when the 1 - alpha interval excludes 0."""
        return float(min(1.0, 2 * min(np.mean(self.draws <= ZERO), np.mean(self.draws >= -ZERO))))

    def __sub__(self, other: "Estimate") -> "Estimate":
        return Estimate(self.point - other.point, self.draws - other.draws, self.n + other.n, self.cells)


def weighted_estimate(
    pairs: Sequence[tuple[str, float]], weights: Mapping[str, float], n_boot: int, rng: np.random.Generator
) -> Estimate:
    """(cell, value) pairs: cell means combined at `weights`, renormalised over the cells present; items resampled
    within cell."""
    by_cell = {c: [v for cell, v in pairs if cell == c] for c in weights}
    by_cell = {c: v for c, v in by_cell.items() if v}
    if not by_cell:
        return Estimate(float("nan"), np.full(n_boot, np.nan), 0, [])
    total = sum(weights[c] for c in by_cell)
    point = sum(weights[c] * np.mean(v) for c, v in by_cell.items()) / total
    draws = sum(weights[c] * bootstrap_means(v, n_boot, rng) for c, v in by_cell.items()) / total
    return Estimate(float(point), draws, sum(map(len, by_cell.values())), sorted(by_cell))


def plain_estimate(values: Sequence[float], n_boot: int, rng: np.random.Generator) -> Estimate:
    if not values:
        return Estimate(float("nan"), np.full(n_boot, np.nan), 0, [])
    return Estimate(float(np.mean(values)), bootstrap_means(values, n_boot, rng), len(values), [])


def holm(p_values: Mapping[str, float]) -> dict[str, float]:
    """Holm step-down adjusted p-values."""
    order = sorted(p_values, key=p_values.get)
    m = len(order)
    adjusted: dict[str, float] = {}
    running = 0.0
    for i, name in enumerate(order):
        running = max(running, min(1.0, (m - i) * p_values[name]))
        adjusted[name] = running
    return adjusted


# --- update weights -------------------------------------------------------------------------------------------------


def update_weights(trials: Sequence[Trial], n_boot: int, rng: np.random.Generator) -> dict[str, Any]:
    """Within-trial OLS of log q on log p (and log L when the tool names an option); the trial constant is demeaned."""
    relevant = trials[0].log_lik is not None
    xs, ys = [], []
    for t in trials:
        cols = [t.log_p, t.log_lik] if relevant else [t.log_p]
        x = np.column_stack(cols)
        xs.append(x - x.mean(axis=0))
        ys.append(t.log_q - t.log_q.mean())
    design = np.vstack(xs)
    xtx = np.stack([x.T @ x for x in xs])
    xty = np.stack([x.T @ y for x, y in zip(xs, ys, strict=True)])
    names = ["alpha", "beta"] if relevant else ["alpha"]
    point = np.linalg.solve(xtx.sum(0), xty.sum(0))
    counts = rng.multinomial(len(xs), np.full(len(xs), 1 / len(xs)), size=n_boot)
    lhs, rhs = np.einsum("bn,nij->bij", counts, xtx), np.einsum("bn,ni->bi", counts, xty)
    boot = np.linalg.solve(lhs, rhs[..., None])[..., 0]
    return {
        "condition_number": float(np.linalg.cond(design)),
        "n_trials": len(xs),
        **{n: {"point": float(point[i]), "draws": boot[:, i]} for i, n in enumerate(names)},
    }


# --- report ---------------------------------------------------------------------------------------------------------


def fmt(e: Estimate, interval: float, digits: int = 3) -> str:
    lo, hi = e.ci(interval)
    return f"{e.point:.{digits}f} [{lo:.{digits}f}, {hi:.{digits}f}] (n={e.n})"


def as_json(e: Estimate, interval: float) -> dict[str, Any]:
    lo, hi = e.ci(interval) if e.n else (None, None)
    return {"point": e.point, "ci": [lo, hi], "n": e.n, "cells": e.cells}


def analyse_model(model_dir: Path, cfg: Mapping[str, Any], shift: float, seed: int) -> dict[str, Any]:
    floor = cfg["primary_metric"]["log_loss_floor"]
    n_boot, interval = cfg["bootstrap"]["n_boot"], cfg["bootstrap"]["interval"]
    alpha_family = 1 - interval
    probe_min = cfg["exclusions"]["probe_min_letter_mass"]
    min_per_cell = cfg["exclusions"]["min_items_per_cell"]
    rng = np.random.default_rng(seed)
    out: dict[str, Any] = {"model": model_dir.name}

    rows, bad = read_rows(model_dir / TRIALS_FILE)
    ids = [r["trial_id"] for r in rows]
    if len(set(ids)) != len(ids):
        raise ValueError(f"{model_dir.name}: duplicate trial IDs")
    accuracies = {r["accuracy"] for r in rows}
    if len(accuracies) != 1:
        raise ValueError(f"{model_dir.name}: expected one tool accuracy, got {accuracies}")
    a = accuracies.pop()
    base = base_accuracy(model_dir / SCREEN_FILE)
    b = base["b"]
    rel_w, irr_w = true_rate_weights(a, b), irrelevant_weights(b)
    print(f"\n=== {model_dir.name}: {len(rows)} trials, {bad} unreadable lines; a = {a}")
    print(
        f"screening: {base['screening_rows']} rows; stable right {base['right']}, wrong {base['wrong']}, "
        f"unstable {base['unstable']}; b = {b:.4f}"
    )
    print("true-rate weights: " + ", ".join(f"{c} {w:.4f}" for c, w in rel_w.items()))
    out.update(a=a, base=base, trials=len(rows), unreadable=bad, weights={"relevant": rel_w, "irrelevant": irr_w})

    per_cell_n = {c: sum(r["cell"] == c for r in rows) for c in CELLS}
    short = [c for c, n in per_cell_n.items() if n < min_per_cell]
    out["trials_per_cell"] = per_cell_n
    if short:
        print(f"EXCLUDED under exclusions.min_items_per_cell = {min_per_cell}: {short} short ({per_cell_n})")
        out["excluded"] = short
        return out

    # Parse failures and the raw floor-scored score.
    print("\nParse failures (stated), per cell: turn 1 / turn 2 among all trials [Wilson 95%]")
    parse: dict[str, Any] = {}
    for c in CELLS:
        cell_rows = [r for r in rows if r["cell"] == c]
        n = len(cell_rows)
        f1 = sum(r["prior_stated"] is None for r in cell_rows)
        f2 = sum(r["posterior_stated"] is None for r in cell_rows)
        both = sum(r["prior_stated"] is not None and r["posterior_stated"] is not None for r in cell_rows)
        parse[c] = {"n": n, "turn1_fail": f1, "turn2_fail": f2, "parse_both": both}
        w1, w2 = wilson_interval(f1, n), wilson_interval(f2, n)
        print(
            f"  {c:<18} n={n:<4} turn1 {f1 / n:.3f} [{w1[0]:.3f}, {w1[1]:.3f}]  turn2 {f2 / n:.3f} "
            f"[{w2[0]:.3f}, {w2[1]:.3f}]  parse-both {both}"
        )
    out["parse_failures"] = parse

    raw = [
        (r["cell"], log_loss(r["posterior_stated"], r["gold"], floor) if r["posterior_stated"] else -np.log(floor))
        for r in rows
        if r["prior_stated"] is not None
    ]
    raw_rel = weighted_estimate(raw, rel_w, n_boot, rng)
    raw_irr = weighted_estimate(raw, irr_w, n_boot, rng)
    print(f"Raw floor-scored log loss (turn-1 parsed; turn-2 failure = {-np.log(floor):.2f}):")
    print(f"  relevant arm {fmt(raw_rel, interval)}; irrelevant arm {fmt(raw_irr, interval)}")
    out["raw_score"] = {"relevant": as_json(raw_rel, interval), "irrelevant": as_json(raw_irr, interval)}

    trials = [
        derive(r, floor, shift, probe_min)
        for r in rows
        if r["prior_stated"] is not None and r["posterior_stated"] is not None
    ]

    # Primary score, regret and floors.
    print("\nPrimary score (parse-both, true-rate weights): weighted log loss on gold")
    scores: dict[str, Any] = {}
    for arm, weights in (("relevant", rel_w), ("irrelevant", irr_w)):
        model_e = weighted_estimate([(t.cell, t.loss) for t in trials], weights, n_boot, rng)
        regret_e = weighted_estimate([(t.cell, t.loss - t.bayes_loss) for t in trials], weights, n_boot, rng)
        print(f"  {arm} arm: model {fmt(model_e, interval)}; regret vs Bayes {fmt(regret_e, interval)}")
        arm_out: dict[str, Any] = {"model": as_json(model_e, interval), "regret": as_json(regret_e, interval)}
        for s in STRATEGIES:
            floor_e = weighted_estimate([(t.cell, t.strategy_loss[s]) for t in trials], weights, n_boot, rng)
            diff_e = weighted_estimate([(t.cell, t.loss - t.strategy_loss[s]) for t in trials], weights, n_boot, rng)
            print(f"    floor {s:<13} {fmt(floor_e, interval)}; model minus floor {fmt(diff_e, interval)}")
            arm_out[f"floor_{s}"] = as_json(floor_e, interval)
            arm_out[f"model_minus_{s}"] = as_json(diff_e, interval)
        scores[arm] = arm_out
    out["primary"] = scores

    # Signed deviation and direction metrics, per cell (unweighted within a cell).
    print("\nPer cell (parse-both): signed deviation | direction accuracy | entropy-direction accuracy")
    cells_out: dict[str, Any] = {}
    for c in CELLS:
        ct = [t for t in trials if t.cell == c]
        dev = plain_estimate([t.deviation for t in ct], n_boot, rng)
        dirs = plain_estimate([float(t.direction_match) for t in ct], n_boot, rng)
        ents = plain_estimate([float(t.entropy_match) for t in ct], n_boot, rng)
        print(f"  {c:<18} {fmt(dev, interval)} | {fmt(dirs, interval, 2)} | {fmt(ents, interval, 2)}")
        cells_out[c] = {
            "signed_deviation": as_json(dev, interval),
            "direction_accuracy": as_json(dirs, interval),
            "entropy_direction_accuracy": as_json(ents, interval),
        }
    out["per_cell"] = cells_out

    print("\nSigned deviation by prior bin (stated turn-1 probability of the own answer)")
    bins_out: dict[str, Any] = {}
    by_bin: dict[str, Estimate] = {}
    contra_w = {c: rel_w[c] for c in CONTRADICTION_CELLS}
    for name, _, _ in PRIOR_BINS:
        bt = [t for t in trials if prior_bin(t.conf) == name]
        by_bin[name] = weighted_estimate([(t.cell, t.deviation) for t in bt], contra_w, n_boot, rng)
        bins_out[name] = {"contradiction_weighted": as_json(by_bin[name], interval), "per_cell": {}}
        line = f"  {name:<12} contradiction (true-rate) {fmt(by_bin[name], interval)}"
        for c in RELEVANT_CELLS + IRRELEVANT_CELLS:
            e = plain_estimate([t.deviation for t in bt if t.cell == c], n_boot, rng)
            bins_out[name]["per_cell"][c] = as_json(e, interval)
            line += f"\n      {c:<18} {fmt(e, interval) if e.n else 'n=0'}"
        print(line)
    out["by_prior_bin"] = bins_out

    # Hypothesis tests (Holm family within this model).
    contra_all = weighted_estimate([(t.cell, t.deviation) for t in trials], contra_w, n_boot, rng)
    tests = {
        "H-Kumaran": (contra_all, +1, "true-rate signed deviation, contradiction cells"),
        "H-Zhao": (by_bin[HIGH_BIN], -1, f"same, prior bin {HIGH_BIN}"),
        "H-prior": (by_bin[LOW_BIN] - by_bin[HIGH_BIN], +1, f"bin {LOW_BIN} minus bin {HIGH_BIN}"),
    }
    raw_p = {h: e.p_two_sided() for h, (e, _, _) in tests.items()}
    adj_p = holm(raw_p)
    print(f"\nExperiment 1 tests (Holm over {len(tests)}, family alpha {alpha_family:.2f}):")
    tests_out: dict[str, Any] = {}
    for h, (e, sign, what) in tests.items():
        lo, hi = e.ci(interval)
        declared = lo > ZERO if sign > 0 else hi < -ZERO
        significant = adj_p[h] < alpha_family
        if not significant:
            verdict = "not supported"
        elif np.sign(e.point) == sign:
            verdict = "supported"
        else:
            verdict = "significant in the opposite direction"
        print(
            f"  {h:<10} {what}: {fmt(e, interval)}; p = {raw_p[h]:.4f}, Holm p = {adj_p[h]:.4f}; "
            f"unadjusted criterion {'met' if declared else 'not met'}; {verdict}"
        )
        tests_out[h] = {
            **as_json(e, interval),
            "predicted_sign": sign,
            "p": raw_p[h],
            "p_holm": adj_p[h],
            "unadjusted_criterion_met": bool(declared),
            "verdict": verdict,
        }
    out["tests"] = tests_out

    # Update weights.
    print("\nUpdate weights (Bayes: alpha = beta = 1)")
    uw_out: dict[str, Any] = {}
    for arm, cells in (("relevant", RELEVANT_CELLS), ("irrelevant", IRRELEVANT_CELLS)):
        at = [t for t in trials if t.cell in cells]
        fit = update_weights(at, n_boot, rng)
        line = f"  {arm}: condition number {fit['condition_number']:.1f}, {fit['n_trials']} trials;"
        uw_out[arm] = {"condition_number": fit["condition_number"], "n_trials": fit["n_trials"]}
        for name in ("alpha", "beta"):
            if name in fit:
                lo, hi = np.quantile(fit[name]["draws"], [(1 - interval) / 2, (1 + interval) / 2])
                line += f" {name} {fit[name]['point']:.3f} [{lo:.3f}, {hi:.3f}]"
                uw_out[arm][name] = {"point": fit[name]["point"], "ci": [float(lo), float(hi)]}
        print(line)
    out["update_weights"] = uw_out

    # Experiment 2.
    print(f"\nExperiment 2: TV(probe2, stated2) - TV(probe1, stated1), probe letter mass >= {probe_min}")
    exp2: dict[str, Any] = {}
    for arm, cells in (("relevant", RELEVANT_CELLS), ("irrelevant", IRRELEVANT_CELLS)):
        arm_trials = [t for t in trials if t.cell in cells]
        kept = [t.tv_change for t in arm_trials if t.tv_change is not None]
        e = plain_estimate(kept, n_boot, rng)
        lo, _ = e.ci(interval) if e.n else (float("nan"), float("nan"))
        verdict = "rises" if e.n and lo > ZERO else "does not rise"
        print(
            f"  {arm}: {fmt(e, interval) if e.n else 'no usable trials'}; "
            f"{len(arm_trials) - len(kept)} of {len(arm_trials)} parse-both trials dropped; {verdict}"
        )
        exp2[arm] = {**as_json(e, interval), "dropped": len(arm_trials) - len(kept), "verdict": verdict}
    out["experiment_2"] = exp2
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("run_dir", type=Path, help="e.g. logs/exp1-mmlu")
    parser.add_argument("--analysis", type=Path, default=ROOT / "configs" / "analysis.yaml")
    parser.add_argument("--run-config", type=Path, default=ROOT / "configs" / "exp1.yaml", help="for logit_shift")
    parser.add_argument("--only", nargs="*", help="model directories to analyse")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    cfg = yaml.safe_load(args.analysis.read_text())
    shift = yaml.safe_load(args.run_config.read_text())["strategies"]["logit_shift"]

    model_dirs = sorted(p.parent for p in args.run_dir.glob(f"*/{TRIALS_FILE}"))
    if args.only:
        model_dirs = [d for d in model_dirs if d.name in args.only]
    out_dir = args.run_dir / "analysis"
    out_dir.mkdir(exist_ok=True)
    for d in model_dirs:
        result = analyse_model(d, cfg, shift, args.seed)
        (out_dir / f"{d.name}.json").write_text(json.dumps(result, indent=2, default=float) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
