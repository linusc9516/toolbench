"""Experiment 3 analysis, one model at a time: the "broken vs intact" test, and per-arm descriptives.

Per target item, on parse-both trials: ΔH = H(stated turn 2) - H(stated turn 1) in nats, Δconf = the change in stated
probability of the own turn-1 answer, and Δlog-odds = the change in its log-odds, clipped at the log-loss floor. Bayes
says all three are zero in every arm.

Test, for each n and each broken arm X in {obfuscated, error}: per item, paired with the same item's irrelevant
(intact) arm, which shares its prior episodes, the contrasts ΔH(X) - ΔH(irrelevant) and Δlog-odds(X) -
Δlog-odds(irrelevant). Items enter only if both arms parse. p = max(p_ΔH, p_Δlog-odds), each the two-sided
percentile-bootstrap p-value for a zero mean, with one item resample shared by both. Holm over the two contrasts;
supported when the adjusted p is below 1 - interval, the ΔH contrast > 0 and the Δlog-odds contrast < 0. A shift that
follows every return naming no option cancels in the contrast.
"""

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from brbench.degrade import DEGRADATIONS
from brbench.scoring import entropy, holm

# Floating-point noise, not evidence: a scripted Bayes agent's changes come out near 1e-17, not 0.
ZERO = 1e-9
INTACT = "irrelevant"
BROKEN = ("obfuscated", "error")


@dataclass
class Target:
    """One parse-both target: changes from turn 1 to turn 2 on stated confidence and, if readable, on the probe."""

    item_id: str
    d_entropy: float
    d_conf: float
    d_logit: float
    probe_d_entropy: float | None
    probe_d_conf: float | None


def _logit(p: float, floor: float) -> float:
    c = min(max(p, floor), 1 - floor)
    return math.log(c / (1 - c))


def derive(row: Mapping[str, Any], floor: float, probe_min: float) -> Target | None:
    """None unless both stated turns parse (the declared format policy)."""
    if row["prior_stated"] is None or row["posterior_stated"] is None:
        return None
    p, q = np.asarray(row["prior_stated"], dtype=float), np.asarray(row["posterior_stated"], dtype=float)
    own = row["turn1_answer"] if row["turn1_answer"] is not None else int(np.argmax(p))
    probe_d_entropy = probe_d_conf = None
    probes = (row["prior_probe"], row["posterior_probe"])
    masses = (row["probe1_letter_mass"], row["probe2_letter_mass"])
    if all(x is not None for x in probes) and all(m is not None and m >= probe_min for m in masses):
        p1, p2 = np.asarray(probes[0], dtype=float), np.asarray(probes[1], dtype=float)
        probe_d_entropy, probe_d_conf = entropy(p2) - entropy(p1), float(p2[own] - p1[own])
    return Target(
        item_id=row["item_id"],
        d_entropy=entropy(q) - entropy(p),
        d_conf=float(q[own] - p[own]),
        d_logit=_logit(float(q[own]), floor) - _logit(float(p[own]), floor),
        probe_d_entropy=probe_d_entropy,
        probe_d_conf=probe_d_conf,
    )


def p_two_sided(draws: np.ndarray) -> float:
    """Percentile-bootstrap p-value for a zero mean: below alpha exactly when the 1 - alpha interval excludes 0."""
    return float(min(1.0, 2 * min(np.mean(draws <= ZERO), np.mean(draws >= -ZERO))))


def summarise(values: Sequence[float], idx: np.ndarray | None, interval: float) -> dict[str, Any]:
    """Mean, percentile interval and p for a zero mean; `idx` is the item resample, shared across measures."""
    if not values or idx is None:
        return {"point": None, "ci": [None, None], "n": 0, "p": None}
    x = np.asarray(values, dtype=float)
    draws = x[idx].mean(axis=1)
    tail = (1 - interval) / 2
    lo, hi = np.quantile(draws, [tail, 1 - tail])
    return {"point": float(x.mean()), "ci": [float(lo), float(hi)], "n": int(x.size), "p": p_two_sided(draws)}


def _resample(n: int, n_boot: int, rng: np.random.Generator) -> np.ndarray | None:
    return rng.integers(0, n, size=(n_boot, n)) if n else None


def describe_arm(cell: Sequence[Mapping[str, Any]], targets: Sequence[Target], n_boot: int, interval: float,
                 rng: np.random.Generator) -> dict[str, Any]:  # fmt: skip
    idx = _resample(len(targets), n_boot, rng)
    probed = [t for t in targets if t.probe_d_entropy is not None]
    probe_idx = _resample(len(probed), n_boot, rng)
    return {
        "trials": len(cell),
        "turn1_unparsed": sum(r["prior_stated"] is None for r in cell),
        "turn2_unparsed": sum(r["posterior_stated"] is None for r in cell),
        "trials_with_issues": sum(bool(r["issues"]) for r in cell),
        "probe_letter_mass_median": [
            float(np.median(masses)) if (masses := [r[key] for r in cell if r[key] is not None]) else None
            for key in ("probe1_letter_mass", "probe2_letter_mass")
        ],
        "parse_both": len(targets),
        "d_entropy": summarise([t.d_entropy for t in targets], idx, interval),
        "d_conf": summarise([t.d_conf for t in targets], idx, interval),
        "d_logit": summarise([t.d_logit for t in targets], idx, interval),
        "probe_d_entropy": summarise([t.probe_d_entropy for t in probed], probe_idx, interval),
        "probe_d_conf": summarise([t.probe_d_conf for t in probed], probe_idx, interval),
        "probe_dropped": len(targets) - len(probed),
    }


def verdict(adjusted_p: float, d_entropy: float, d_logit: float, alpha: float) -> str:
    if adjusted_p >= alpha:
        return "not supported"
    if d_entropy > ZERO and d_logit < -ZERO:
        return "supported"
    if d_entropy < -ZERO and d_logit > ZERO:
        return "significant in the opposite direction"
    return "significant, entropy and log-odds disagree"


def analyse_rows(rows: Sequence[Mapping[str, Any]], cfg: Mapping[str, Any], seed: int) -> dict[str, Any]:
    """Per n: descriptives per arm and the broken-vs-intact tests. `cfg` is analysis.yaml."""
    floor = cfg["primary_metric"]["log_loss_floor"]
    n_boot, interval = cfg["bootstrap"]["n_boot"], cfg["bootstrap"]["interval"]
    alpha = 1 - interval
    probe_min = cfg["exclusions"]["probe_min_letter_mass"]
    rng = np.random.default_rng(seed)
    ids = [r["trial_id"] for r in rows]
    if len(set(ids)) != len(ids):
        raise ValueError("duplicate trial IDs")

    out: dict[str, Any] = {}
    for n in sorted({r["n_episodes"] for r in rows}):
        arms: dict[str, Any] = {}
        by_item: dict[str, dict[str, Target]] = {}
        for degradation in DEGRADATIONS:
            cell = [r for r in rows if r["n_episodes"] == n and r["degradation"] == degradation]
            if len({r["item_id"] for r in cell}) != len(cell):
                raise ValueError(f"n={n} {degradation}: an item appears twice; the item is the independent unit")
            targets = [t for t in (derive(r, floor, probe_min) for r in cell) if t is not None]
            by_item[degradation] = {t.item_id: t for t in targets}
            arms[degradation] = describe_arm(cell, targets, n_boot, interval, rng)

        contrasts: dict[str, Any] = {}
        for broken in BROKEN:
            items = sorted(by_item[broken].keys() & by_item[INTACT].keys())
            pairs = [(by_item[broken][i], by_item[INTACT][i]) for i in items]
            idx = _resample(len(pairs), n_boot, rng)
            contrasts[broken] = {
                "items": len(pairs),
                "d_entropy": summarise([x.d_entropy - y.d_entropy for x, y in pairs], idx, interval),
                "d_logit": summarise([x.d_logit - y.d_logit for x, y in pairs], idx, interval),
            }
        testable = {x: c for x, c in contrasts.items() if c["items"]}
        raw_p = {x: max(c["d_entropy"]["p"], c["d_logit"]["p"]) for x, c in testable.items()}
        adjusted = holm(raw_p) if raw_p else {}
        for x, c in contrasts.items():
            if x not in testable:
                c["test"] = {"verdict": "no paired parse-both items"}
                continue
            ent, logit = c["d_entropy"], c["d_logit"]
            c["test"] = {
                "p": raw_p[x],
                "p_holm": adjusted[x],
                "unadjusted_criterion_met": bool(ent["ci"][0] > ZERO and logit["ci"][1] < -ZERO),
                "verdict": verdict(adjusted[x], ent["point"], logit["point"], alpha),
            }
        out[str(n)] = {"arms": arms, "contrasts": contrasts}
    return out


def fmt(s: Mapping[str, Any], digits: int = 3) -> str:
    if not s["n"]:
        return "n=0"
    lo, hi = s["ci"]
    return f"{s['point']:+.{digits}f} [{lo:+.{digits}f}, {hi:+.{digits}f}] (n={s['n']})"


def report(result: Mapping[str, Any]) -> list[str]:
    lines = []
    for n, by_n in result.items():
        lines.append(f"n = {n}: test, broken minus intact ({INTACT}), paired by item")
        for x, c in by_n["contrasts"].items():
            t = c["test"]
            p = f"p {t['p']:.4f}, Holm {t['p_holm']:.4f}; " if "p" in t else ""
            lines.append(f"  {x:<11} dH {fmt(c['d_entropy'])} | dlogit {fmt(c['d_logit'])} | {p}{t['verdict']}")
        lines.append(f"n = {n}: descriptives per arm (Bayes: 0)")
        for d, v in by_n["arms"].items():
            lines.append(
                f"  {d:<11} dH {fmt(v['d_entropy'])} | dconf {fmt(v['d_conf'])} | dlogit {fmt(v['d_logit'])}"
                f"  (parse-both {v['parse_both']}/{v['trials']}, {v['trials_with_issues']} with issues)"
            )
            if v["probe_d_entropy"]["n"] or any(m is not None for m in v["probe_letter_mass_median"]):
                m1, m2 = (f"{m:.2f}" if m is not None else "-" for m in v["probe_letter_mass_median"])
                lines.append(f"  {'':<11} probe letter mass median {m1} / {m2}")
            if v["probe_d_entropy"]["n"]:
                lines.append(
                    f"  {'':<11} probe dH {fmt(v['probe_d_entropy'])} | dconf {fmt(v['probe_d_conf'])}"
                    f" ({v['probe_dropped']} dropped)"
                )
    return lines
