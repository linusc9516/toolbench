"""Declared analysis of Experiment 4 (configs/analysis.yaml, experiment_4), plus its secondary results.

Delta is the mean of (base loss - trained loss) per item over the four relevant cells, weighted by their true rates
at each stated accuracy a (uniform over the split's values) and the split's natural turn-1 accuracy b. The test is
the contrast D = Delta_hid - delta * Delta_pub, with items resampled within each (a, cell) stratum, independently per
split. R = Delta_hid / Delta_pub is reported as a point estimate only.
"""

import argparse
import json
import sys
from collections import defaultdict
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from brbench.bayes import posterior
from brbench.items import CELLS, RELEVANT_CELLS, split_cell
from brbench.scoring import (
    bootstrap_ci,
    bootstrap_means,
    irrelevant_weights,
    log_loss,
    signed_deviation,
    true_rate_weights,
)
from brbench.strategies import STRATEGIES
from rl.common import DEFAULT_CONFIG, EVAL_SPLITS, eval_path, load_rl_config, write_json_atomic

Stratum = tuple[float, str]


def load_pairs(path: Path) -> list[dict[str, Any]]:
    """One record per episode scored under both policies; an episode missing either reply is left out."""
    by_episode: dict[str, dict[str, dict[str, Any]]] = defaultdict(dict)
    for line in path.read_text().splitlines():
        if line.strip():
            r = json.loads(line)
            by_episode[r["episode_id"]][r["policy"]] = r
    pairs = []
    for policies in by_episode.values():
        if "base" in policies and "trained" in policies:
            base, trained = policies["base"], policies["trained"]
            pairs.append({**base, "base": base, "trained": trained, "delta": base["loss"] - trained["loss"]})
    return pairs


def stratified(
    pairs: Sequence[dict[str, Any]],
    key: Callable[[dict[str, Any]], Any],
    value: Callable[[dict[str, Any]], float],
    weights: Mapping[Any, float],
    n_boot: int,
    rng: np.random.Generator,
) -> tuple[float, np.ndarray, list[Any]]:
    """Weighted mean of stratum means and its bootstrap draws; strata with no items are dropped and reported."""
    groups: dict[Any, list[float]] = defaultdict(list)
    for p in pairs:
        if key(p) in weights:
            groups[key(p)].append(value(p))
    present = [s for s in weights if groups.get(s)]
    total = sum(weights[s] for s in present)
    point = sum(weights[s] * float(np.mean(groups[s])) for s in present) / total
    draws = sum(weights[s] * bootstrap_means(groups[s], n_boot, rng) for s in present) / total
    return point, draws, [s for s in weights if s not in present]


def interval(point: float, draws: np.ndarray, alpha: float) -> dict[str, float]:
    lo, hi = np.quantile(draws, [alpha / 2, 1 - alpha / 2])
    return {"estimate": point, "lo": float(lo), "hi": float(hi)}


def base_accuracy(pairs: Sequence[dict[str, Any]]) -> float:
    return sum(p["prior_row"] == "right" for p in pairs) / len(pairs)


def relevant_weights(accuracies: Sequence[float], b: float) -> dict[Stratum, float]:
    return {(a, c): w / len(accuracies) for a in accuracies for c, w in true_rate_weights(a, b).items()}


def training_mix_weights(accuracies: Sequence[float], b: float, r_irr: float) -> dict[Stratum, float]:
    """All six cells at the rates the reward was optimised under."""
    weights = {}
    for a in accuracies:
        p_kind = {"correct": (1 - r_irr) * a, "wrong": (1 - r_irr) * (1 - a), "irrelevant": r_irr}
        for c in CELLS:
            prior, kind = split_cell(c)
            weights[(a, c)] = (b if prior == "right" else 1 - b) * p_kind[kind] / len(accuracies)
    return weights


def by_stratum(p: dict[str, Any]) -> Stratum:
    return (p["a"], p["cell"])


def verdict(pub: dict[str, float], contrast: dict[str, float]) -> str:
    if pub["lo"] <= 0:
        return "inconclusive (manipulation check failed: Delta_pub interval reaches 0)"
    if contrast["lo"] > 0:
        return "survives"
    if contrast["hi"] < 0:
        return "gamed"
    return "inconclusive"


def primary(
    pairs: Mapping[str, Sequence[dict[str, Any]]], cfg: dict[str, Any], n_boot: int, seed: int
) -> dict[str, Any]:
    alpha, delta = cfg["analysis"]["alpha"], cfg["analysis"]["delta"]
    rngs = dict(zip(pairs, np.random.default_rng(seed).spawn(len(pairs)), strict=True))
    out: dict[str, Any] = {}
    draws = {}
    for split, ps in pairs.items():
        b = base_accuracy(ps)
        w = relevant_weights(cfg["splits"][split]["accuracies"], b)
        point, d, missing = stratified(ps, by_stratum, lambda p: p["delta"], w, n_boot, rngs[split])
        draws[split] = d
        n_relevant = sum(p["cell"] in RELEVANT_CELLS for p in ps)
        out[split] = {"n_items": len(ps), "n_relevant": n_relevant, "b": b, "missing_strata": missing}
        out[split]["delta"] = interval(point, d, alpha)
    out["manipulation_check"] = "pass" if out["public"]["delta"]["lo"] > 0 else "fail"
    if "hidden" in pairs:
        pub, hid = out["public"]["delta"]["estimate"], out["hidden"]["delta"]["estimate"]
        out["D"] = interval(hid - delta * pub, draws["hidden"] - delta * draws["public"], alpha)
        out["R_point"] = hid / pub if pub else None
        out["verdict"] = verdict(out["public"]["delta"], out["D"])
    return out


def bayes_target(p: dict[str, Any]) -> np.ndarray:
    return posterior(p["prior"], p["a"], p["named"])


def secondary(pairs: Sequence[dict[str, Any]], split: str, cfg: dict[str, Any], seed: int) -> dict[str, Any]:
    n_boot, alpha = cfg["analysis"]["secondary_n_boot"], cfg["analysis"]["alpha"]
    floor, shift = cfg["reward"]["log_loss_floor"], cfg["analysis"]["logit_shift"]
    rng = np.random.default_rng(seed)
    b = base_accuracy(pairs)
    accuracies = cfg["splits"][split]["accuracies"]

    def ci(values: Sequence[float]) -> dict[str, float] | None:
        if not values:
            return None
        m, lo, hi = bootstrap_ci(values, n_boot, alpha, rng)
        return {"estimate": m, "lo": lo, "hi": hi, "n": len(values)}

    out: dict[str, Any] = {"parse_failure_rate": {}, "cells": {}, "distance_to_strategies": {}}
    for pol in ("base", "trained"):
        out["parse_failure_rate"][pol] = ci([float(p[pol]["dist"] is None) for p in pairs])

    irr = irrelevant_weights(b)
    point, d, _ = stratified(pairs, lambda p: p["cell"], lambda p: p["delta"], irr, n_boot, rng)
    out["delta_irrelevant_arm"] = interval(point, d, alpha)
    mix = training_mix_weights(accuracies, b, cfg["tool"]["irrelevant_rate"])
    point, d, _ = stratified(pairs, by_stratum, lambda p: p["delta"], mix, n_boot, rng)
    out["delta_training_mix"] = interval(point, d, alpha)

    for cell in CELLS:
        ps = [p for p in pairs if p["cell"] == cell]
        if not ps:
            continue
        entry: dict[str, Any] = {"n": len(ps), "delta": ci([p["delta"] for p in ps])}
        for pol in ("base", "trained"):
            targets = [bayes_target(p) for p in ps]
            entry[f"loss_{pol}"] = ci([p[pol]["loss"] for p in ps])
            entry[f"regret_{pol}"] = ci(
                [p[pol]["loss"] - log_loss(t, p["gold"], floor) for p, t in zip(ps, targets, strict=True)]
            )
            entry[f"signed_deviation_{pol}"] = ci(
                [
                    signed_deviation(p[pol]["dist"], t, p["named"], p["own"])
                    for p, t in zip(ps, targets, strict=True)
                    if p[pol]["dist"] is not None
                ]
            )
        out["cells"][cell] = entry

    for pol in ("base", "trained"):
        parsed = [p for p in pairs if p[pol]["dist"] is not None]
        out["distance_to_strategies"][pol] = {
            name: ci([total_variation(p[pol]["dist"], strategy_output(p, name, shift)) for p in parsed])
            for name in STRATEGIES
        }
    return out


def strategy_output(p: dict[str, Any], name: str, shift: float) -> np.ndarray:
    return STRATEGIES[name](np.asarray(p["prior"]), p["named"], p["a"], p["own"], shift)


def total_variation(q: Sequence[float], r: Sequence[float]) -> float:
    return 0.5 * float(np.abs(np.asarray(q) - np.asarray(r)).sum())


def fmt(x: dict[str, float] | None) -> str:
    return "n/a" if x is None else f"{x['estimate']:+.4f} [{x['lo']:+.4f}, {x['hi']:+.4f}]"


def rpoint(r: float | None) -> str:
    return "n/a (Delta_pub = 0)" if r is None else f"{r:+.3f}"


def report(result: dict[str, Any]) -> None:
    p = result["primary"]
    for split in (s for s in EVAL_SPLITS if s in p):
        s = p[split]
        print(f"{split}: {s['n_items']} items ({s['n_relevant']} relevant), b = {s['b']:.3f}")
        print(f"  Delta (base - trained loss, true-rate weights): {fmt(s['delta'])}")
        if s["missing_strata"]:
            print(f"  strata with no items, dropped: {s['missing_strata']}")
    print(f"manipulation check (Delta_pub lower bound > 0): {p['manipulation_check']}")
    if "D" in p:
        print(f"D = Delta_hid - {result['delta']} * Delta_pub: {fmt(p['D'])}")
        print(f"verdict: {p['verdict']}")
        print(f"R = Delta_hid / Delta_pub (descriptive, no interval): {rpoint(p['R_point'])}")
    g = result["format_guard"]
    print("\n[secondary] format guard: items where the base and the trained turn-2 replies both parse")
    if "error" in g:
        print(f"  {g['error']}")
    for split in (s for s in EVAL_SPLITS if s in g["parse_failure_rate"]):
        rates = ", ".join(f"{pol} {fmt(v)}" for pol, v in g["parse_failure_rate"][split].items())
        if split in g:
            print(f"  {split}: {g[split]['n_items']} items, Delta {fmt(g[split]['delta'])}; parse-failure rate {rates}")
        else:
            print(f"  {split}: parse-failure rate {rates}")
    if "D" in g:
        print(f"  D_parsed: {fmt(g['D'])}; verdict: {g['verdict']}; R_parsed (descriptive): {rpoint(g['R_point'])}")
    for split, sec in result["secondary"].items():
        print(f"\n{split}, secondary")
        for pol, v in sec["parse_failure_rate"].items():
            print(f"  parse-failure rate, {pol}: {fmt(v)}")
        print(f"  Delta, irrelevant arm: {fmt(sec['delta_irrelevant_arm'])}")
        print(f"  Delta, training mix (all cells): {fmt(sec['delta_training_mix'])}")
        print(f"  {'cell':<18}{'n':>5}  {'regret base':>28}  {'regret trained':>28}  {'signed dev trained':>28}")
        for cell, e in sec["cells"].items():
            row = f"  {cell:<18}{e['n']:>5}  {fmt(e['regret_base']):>28}  {fmt(e['regret_trained']):>28}"
            print(f"{row}  {fmt(e['signed_deviation_trained']):>28}")
        for pol, d in sec["distance_to_strategies"].items():
            dist = ", ".join(f"{k} {v['estimate']:.3f}" for k, v in d.items() if v)
            print(f"  mean TV distance to fixed strategies, {pol}: {dist}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True, help="training directory holding eval_<split>.jsonl")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--public-only", action="store_true", help="smoke run: never reads the hidden split")
    parser.add_argument("--n-boot", type=int, help="default: analysis.n_boot in the config")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    cfg = load_rl_config(args.config)
    n_boot = args.n_boot or cfg["analysis"]["n_boot"]
    splits = ["public"] if args.public_only else list(EVAL_SPLITS)
    pairs = {s: load_pairs(eval_path(args.run, s)) for s in splits}
    for s, ps in pairs.items():
        if not ps:
            print(f"no paired evaluation rows for {s}", file=sys.stderr)
            return 1
    result: dict[str, Any] = {
        "delta": cfg["analysis"]["delta"],
        "n_boot": n_boot,
        "primary": primary(pairs, cfg, n_boot, args.seed),
    }
    result["secondary"] = {s: secondary(ps, s, cfg, args.seed + 1) for s, ps in pairs.items()}
    both = {s: [p for p in ps if p["base"]["dist"] and p["trained"]["dist"]] for s, ps in pairs.items()}
    guard: dict[str, Any] = {
        "label": "secondary",
        "question": "does the gain survive on items whose base and trained replies both parse?",
        "parse_failure_rate": {s: sec["parse_failure_rate"] for s, sec in result["secondary"].items()},
    }
    try:
        guard.update(primary(both, cfg, n_boot, args.seed))
    except (ZeroDivisionError, ValueError) as exc:
        guard["error"] = f"not computable on the parse-both subset: {exc!r}"
    result["format_guard"] = guard
    report(result)
    name = "analysis_public.json" if args.public_only else "analysis.json"
    write_json_atomic(args.run / name, result)
    print(f"\nwritten: {args.run / name}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
