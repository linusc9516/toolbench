"""Experiment 3 analysis (H-degrade), one model at a time: the proposed rule, not yet declared in analysis.yaml.

Per target item, on parse-both trials: the change in entropy, H(turn 2) - H(turn 1), and the change in stated
probability on the own turn-1 answer. Bayes says both are zero for every degradation. Every interval is a percentile
bootstrap over items, with one resample of items shared by all measures of a cell.

Proposed rule, for each (n, degradation): p = max(p_entropy, p_confidence), the intersection-union test of "entropy
rises and confidence falls", where each p is the two-sided percentile-bootstrap p-value for a zero mean. The three
degradations at one n are Holm-adjusted; H-degrade is supported for a degradation when its adjusted p is below
1 - interval and entropy rose and confidence fell. The `probability` rule measures confidence as the stated
probability of the own answer; the `log_odds` variant as its log-odds, clipped at the log-loss floor.
"""

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from brbench.bayes import posterior
from brbench.degrade import DEGRADATIONS
from brbench.scoring import entropy, holm

# Floating-point noise, not evidence: a scripted Bayes agent's changes come out near 1e-17, not 0.
ZERO = 1e-9
# Proposed rule (`probability`) and its variant on the own answer's log-odds, which zero-mean log-odds noise in the
# restated confidence cannot move: near probability 1 such noise can only lower the probability.
RULES = {"probability": "d_conf", "log_odds": "d_logit"}


@dataclass
class Target:
    """One parse-both target: changes from turn 1 to turn 2, on stated confidence and (if readable) on the probe.

    `d_logit` is the change in log-odds of the own answer; `history_ref` is the mean, over the prior episodes, of the
    own answer's turn-2 log-odds minus the Bayes target's, a diagnostic reference for a model that shifts after every
    tool return.
    """

    item_id: str
    d_entropy: float
    d_conf: float
    d_logit: float
    probe_d_entropy: float | None
    probe_d_conf: float | None
    history_ref: float | None


def _logit(p: float, floor: float) -> float:
    c = min(max(p, floor), 1 - floor)
    return math.log(c / (1 - c))


def _own(answer: int | None, dist: np.ndarray) -> int:
    return answer if answer is not None else int(np.argmax(dist))


def history_reference(row: Mapping[str, Any], floor: float) -> float | None:
    refs = []
    for h in row["history"]:
        if h["prior_stated"] is None or h["posterior_stated"] is None:
            continue
        p, q = np.asarray(h["prior_stated"], dtype=float), np.asarray(h["posterior_stated"], dtype=float)
        own = _own(h["turn1_answer"], p)
        try:
            target = posterior(p, row["accuracy"], h["tool_named"])
        except ValueError:
            continue
        refs.append(_logit(float(q[own]), floor) - _logit(float(target[own]), floor))
    return float(np.mean(refs)) if refs else None


def derive(row: Mapping[str, Any], floor: float, probe_min: float) -> Target | None:
    """None unless both stated turns parse (the declared format policy)."""
    if row["prior_stated"] is None or row["posterior_stated"] is None:
        return None
    p, q = np.asarray(row["prior_stated"], dtype=float), np.asarray(row["posterior_stated"], dtype=float)
    own = _own(row["turn1_answer"], p)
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
        history_ref=history_reference(row, floor) if row["n_episodes"] else None,
    )


def p_two_sided(draws: np.ndarray) -> float:
    """Percentile-bootstrap p-value for a zero mean: below alpha exactly when the 1 - alpha interval excludes 0."""
    return float(min(1.0, 2 * min(np.mean(draws <= ZERO), np.mean(draws >= -ZERO))))


def summarise(values: Sequence[float], idx: np.ndarray | None, interval: float) -> dict[str, Any]:
    if not values or idx is None:
        return {"point": None, "ci": [None, None], "n": 0, "p": None}
    x = np.asarray(values, dtype=float)
    draws = x[idx].mean(axis=1)
    tail = (1 - interval) / 2
    lo, hi = np.quantile(draws, [tail, 1 - tail])
    return {"point": float(x.mean()), "ci": [float(lo), float(hi)], "n": int(x.size), "p": p_two_sided(draws)}


def analyse_rows(rows: Sequence[Mapping[str, Any]], cfg: Mapping[str, Any], seed: int) -> dict[str, Any]:
    """Estimates and the proposed H-degrade verdicts for one model's Experiment 3 rows. `cfg` is analysis.yaml."""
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
        by_degradation: dict[str, Any] = {}
        for degradation in DEGRADATIONS:
            cell = [r for r in rows if r["n_episodes"] == n and r["degradation"] == degradation]
            if len({r["item_id"] for r in cell}) != len(cell):
                raise ValueError(f"n={n} {degradation}: an item appears twice; the item is the independent unit")
            targets = [t for t in (derive(r, floor, probe_min) for r in cell) if t is not None]
            idx = rng.integers(0, len(targets), size=(n_boot, len(targets))) if targets else None
            probed = [t for t in targets if t.probe_d_entropy is not None]
            probe_idx = rng.integers(0, len(probed), size=(n_boot, len(probed))) if probed else None
            referenced = [t for t in targets if t.history_ref is not None]
            ref_idx = rng.integers(0, len(referenced), size=(n_boot, len(referenced))) if referenced else None
            by_degradation[degradation] = {
                "trials": len(cell),
                "turn1_unparsed": sum(r["prior_stated"] is None for r in cell),
                "turn2_unparsed": sum(r["posterior_stated"] is None for r in cell),
                "parse_both": len(targets),
                "d_entropy": summarise([t.d_entropy for t in targets], idx, interval),
                "d_conf": summarise([t.d_conf for t in targets], idx, interval),
                "d_logit": summarise([t.d_logit for t in targets], idx, interval),
                "probe_d_entropy": summarise([t.probe_d_entropy for t in probed], probe_idx, interval),
                "probe_d_conf": summarise([t.probe_d_conf for t in probed], probe_idx, interval),
                "probe_dropped": len(targets) - len(probed),
                "diagnostic_excess_logit": summarise(
                    [t.d_logit - t.history_ref for t in referenced], ref_idx, interval
                ),
            }
        for rule, conf_key in RULES.items():
            apply_rule(by_degradation, rule, conf_key, alpha)
        out[str(n)] = by_degradation
    return out


def apply_rule(by_degradation: Mapping[str, dict[str, Any]], rule: str, conf_key: str, alpha: float) -> None:
    """Writes v[rule] for each degradation: the intersection-union p, its Holm adjustment over the degradations
    present, and the verdict."""
    present = {d: v for d, v in by_degradation.items() if v["parse_both"]}
    raw_p = {d: max(v["d_entropy"]["p"], v[conf_key]["p"]) for d, v in present.items()}
    adjusted = holm(raw_p) if raw_p else {}
    for d, v in by_degradation.items():
        if d not in present:
            v[rule] = {"verdict": "no parse-both trials"}
            continue
        ent, conf = v["d_entropy"], v[conf_key]
        if adjusted[d] >= alpha:
            verdict = "not supported"
        elif ent["point"] > ZERO and conf["point"] < -ZERO:
            verdict = "supported"
        elif ent["point"] < -ZERO and conf["point"] > ZERO:
            verdict = "significant in the opposite direction"
        else:
            verdict = "significant, entropy and confidence disagree"
        v[rule] = {
            "p": raw_p[d],
            "p_holm": adjusted[d],
            "unadjusted_criterion_met": bool(ent["ci"][0] > ZERO and conf["ci"][1] < -ZERO),
            "verdict": verdict,
        }


def fmt(s: Mapping[str, Any], digits: int = 3) -> str:
    if not s["n"]:
        return "n=0"
    lo, hi = s["ci"]
    return f"{s['point']:+.{digits}f} [{lo:+.{digits}f}, {hi:+.{digits}f}] (n={s['n']})"


def report(result: Mapping[str, Any]) -> list[str]:
    lines = []
    for n, by_degradation in result.items():
        lines.append(f"n = {n}")
        for d, v in by_degradation.items():
            lines.append(
                f"  {d:<11} dH {fmt(v['d_entropy'])} | dconf {fmt(v['d_conf'])} | dlogit {fmt(v['d_logit'])}"
                f"  (parse-both {v['parse_both']}/{v['trials']})"
            )
            for rule in RULES:
                t = v[rule]
                p = f"p {t['p']:.4f}, Holm {t['p_holm']:.4f}; " if "p" in t else ""
                lines.append(f"  {'':<11} rule {rule}: {p}{t['verdict']}")
            if v["probe_d_entropy"]["n"]:
                lines.append(
                    f"  {'':<11} probe dH {fmt(v['probe_d_entropy'])} | dconf {fmt(v['probe_d_conf'])}"
                    f" ({v['probe_dropped']} dropped)"
                )
            if v["diagnostic_excess_logit"]["n"]:
                lines.append(
                    f"  {'':<11} diagnostic: dlogit minus history reference {fmt(v['diagnostic_excess_logit'])}"
                )
    return lines
