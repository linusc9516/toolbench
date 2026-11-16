"""LaTeX tables for the paper, read from scripts/analyze.py's JSON output so no number is copied by hand."""

import argparse
import json
import sys
from pathlib import Path
from typing import Any

MODELS = {
    "qwen3_8_27b": "Qwen3.8-27B",
    "nemotron_3_5_lightning": "Nemotron-3.5-Lightning",
    "deepseek_v4_pro": "DeepSeek-V4-Pro",
}
CELL_NAMES = {
    "right_correct": "Right, tool correct",
    "right_wrong": "Right, tool wrong",
    "wrong_correct": "Wrong, tool correct",
    "wrong_wrong": "Wrong, tool wrong",
    "right_irrelevant": "Right, irrelevant",
    "wrong_irrelevant": "Wrong, irrelevant",
}
FLOORS = {
    "bayes": "Bayes (own prior)",
    "never_update": "Never update",
    "always_defer": "Always defer",
    "always_raise": "Always raise",
    "always_lower": "Always lower",
}
VERDICTS = {
    "supported": "supported",
    "not supported": "n.s.",
    "significant in the opposite direction": "opposite",
}


def ci(e: dict[str, Any], digits: int = 3, signed: bool = False) -> str:
    sign = "+" if signed else ""
    lo, hi = e["ci"]
    return f"${e['point']:{sign}.{digits}f}$ {{\\scriptsize [${lo:{sign}.{digits}f}$, ${hi:{sign}.{digits}f}$]}}"


def p_text(p: float) -> str:
    return "<0.001" if p < 0.001 else f"={p:.3f}"


def scores_table(results: dict[str, dict[str, Any]]) -> str:
    cols = list(results)
    lines = [
        "\\begin{table*}[t]",
        "\\centering\\small",
        "\\begin{tabular}{l" + "c" * len(cols) + "}",
        "\\toprule",
        " & " + " & ".join(MODELS[m] for m in cols) + " \\\\",
        "\\midrule",
        "\\multicolumn{" + str(len(cols) + 1) + "}{l}{\\emph{Relevant arm, log loss on gold (lower is better)}} \\\\",
        "Model & " + " & ".join(ci(results[m]["primary"]["relevant"]["model"]) for m in cols) + " \\\\",
    ]
    for s, name in FLOORS.items():
        lines.append(
            f"{name} & " + " & ".join(ci(results[m]["primary"]["relevant"][f"floor_{s}"]) for m in cols) + " \\\\"
        )
    lines += [
        "Regret vs.\\ Bayes & "
        + " & ".join(ci(results[m]["primary"]["relevant"]["regret"], signed=True) for m in cols)
        + " \\\\",
        "\\midrule",
        "\\multicolumn{" + str(len(cols) + 1) + "}{l}{\\emph{Irrelevant arm}} \\\\",
        "Model & " + " & ".join(ci(results[m]["primary"]["irrelevant"]["model"]) for m in cols) + " \\\\",
        "Regret vs.\\ prior & "
        + " & ".join(ci(results[m]["primary"]["irrelevant"]["regret"], signed=True) for m in cols)
        + " \\\\",
        "\\midrule",
        "Raw score, relevant arm & " + " & ".join(ci(results[m]["raw_score"]["relevant"]) for m in cols) + " \\\\",
        "Parse-both trials & "
        + " & ".join(
            f"{sum(c['parse_both'] for c in results[m]['parse_failures'].values())} / {results[m]['trials']}"
            for m in cols
        )
        + " \\\\",
        "$b$ (stable screened items) & " + " & ".join(f"{results[m]['base']['b']:.3f}" for m in cols) + " \\\\",
        "\\bottomrule",
        "\\end{tabular}",
        "\\caption{Full Experiment 1 scores (Table~\\ref{tab:scores}). "
        "Scores on parse-both trials, cells at their true rates "
        "($a = 0.8$ for Qwen and Nemotron, $0.9$ for DeepSeek). Floors apply each "
        "fixed strategy to the model's own logged priors. The raw score keeps every trial whose turn 1 parses and "
        "scores a turn-2 parse failure at the floor ($-\\log 10^{-3}$). Brackets: 95\\% bootstrap intervals over "
        "items.}",
        "\\label{tab:scores-full}",
        "\\end{table*}",
    ]
    return "\n".join(lines) + "\n"


def tests_table(results: dict[str, dict[str, Any]]) -> str:
    cols = list(results)
    lines = [
        "\\begin{table*}[t]",
        "\\centering\\small",
        "\\begin{tabular}{l" + "c" * len(cols) + "}",
        "\\toprule",
        " & " + " & ".join(MODELS[m] for m in cols) + " \\\\",
        "\\midrule",
        "\\multicolumn{" + str(len(cols) + 1) + "}{l}{\\emph{Signed deviation $d$ per cell}} \\\\",
    ]
    for c, name in CELL_NAMES.items():
        lines.append(
            f"{name} & "
            + " & ".join(ci(results[m]["per_cell"][c]["signed_deviation"], signed=True) for m in cols)
            + " \\\\"
        )
    lines += [
        "\\midrule",
        "\\multicolumn{" + str(len(cols) + 1) + "}{l}{\\emph{Declared tests (Holm within model)}} \\\\",
    ]
    for h in ("H-Kumaran", "H-Zhao", "H-prior"):
        tests = [results[m]["tests"][h] for m in cols]
        lines.append(f"{h} & " + " & ".join(ci(t, signed=True) for t in tests) + " \\\\")
        notes = [f"$n={t['n']}$, $p_{{\\text{{Holm}}}}{p_text(t['p_holm'])}$, {VERDICTS[t['verdict']]}" for t in tests]
        lines.append(" & " + " & ".join(f"{{\\scriptsize {x}}}" for x in notes) + " \\\\")
    lines += [
        "\\midrule",
        "\\multicolumn{" + str(len(cols) + 1) + "}{l}{\\emph{Update weights (Bayes: $\\alpha = \\beta = 1$)}} \\\\",
    ]
    for name in ("alpha", "beta"):
        symbol = "\\alpha" if name == "alpha" else "\\beta"
        lines.append(
            f"${symbol}$, relevant arm & "
            + " & ".join(ci(results[m]["update_weights"]["relevant"][name]) for m in cols)
            + " \\\\"
        )
    lines.append(
        "$\\alpha$, irrelevant arm & "
        + " & ".join(ci(results[m]["update_weights"]["irrelevant"]["alpha"]) for m in cols)
        + " \\\\"
    )
    lines += [
        "\\bottomrule",
        "\\end{tabular}",
        "\\caption{Full Experiment 1 tests and update weights (Table~\\ref{tab:tests}). "
        "$d = q_t - q^*_t$ on the option the tool names ($d > 0$: more weight "
        "on the tool than Bayes); on the irrelevant arm, on the turn-1 answer. H-Kumaran predicts $d > 0$ over the "
        "contradiction cells (true-rate weights); H-Zhao predicts $d < 0$ there when the stated prior is in "
        "$[0.9, 1]$; H-prior predicts that $d$ in the $[0, 0.75)$ bin exceeds $d$ in the $[0.9, 1]$ bin. "
        "n.s.: not significant after Holm.}",
        "\\label{tab:tests-full}",
        "\\end{table*}",
    ]
    return "\n".join(lines) + "\n"


SHORT = {
    "qwen3_8_27b": "Qwen",
    "qwen3_8_27b_openrouter": "Qwen",
    "nemotron_3_5_lightning": "Nemotron",
    "deepseek_v4_pro": "DeepSeek",
}


def pt(e: dict[str, Any], digits: int = 3, signed: bool = False) -> str:
    sign = "+" if signed else ""
    return f"${e['point']:{sign}.{digits}f}$"


def _compact_head(cols: list[str]) -> list[str]:
    return [
        "\\begin{table}[t]",
        "\\centering\\small\\setlength{\\tabcolsep}{4pt}",
        "\\begin{tabular}{l" + "c" * len(cols) + "}",
        "\\toprule",
        " & " + " & ".join(SHORT[m] for m in cols) + " \\\\",
        "\\midrule",
    ]


def compact_scores_table(results: dict[str, dict[str, Any]]) -> str:
    """Point estimates only; intervals and every floor are in the full table."""
    cols = list(results)
    fixed = [s for s in FLOORS if s != "bayes"]
    best = {m: min(fixed, key=lambda s: results[m]["primary"]["relevant"][f"floor_{s}"]["point"]) for m in cols}
    names = {FLOORS[best[m]].lower() for m in cols}
    rel = {m: results[m]["primary"]["relevant"] for m in cols}
    lines = _compact_head(cols)
    lines += [
        "Model & " + " & ".join(pt(rel[m]["model"]) for m in cols) + " \\\\",
        "Bayes from own prior & " + " & ".join(pt(rel[m]["floor_bayes"]) for m in cols) + " \\\\",
        "Best fixed strategy & " + " & ".join(pt(rel[m][f"floor_{best[m]}"]) for m in cols) + " \\\\",
        "Regret & " + " & ".join(pt(rel[m]["regret"], signed=True) for m in cols) + " \\\\",
        "\\midrule",
        "Raw score & " + " & ".join(pt(results[m]["raw_score"]["relevant"]) for m in cols) + " \\\\",
        "Parse-both trials & "
        + " & ".join(f"{sum(c['parse_both'] for c in results[m]['parse_failures'].values())}" for m in cols)
        + " \\\\",
        "\\bottomrule",
        "\\end{tabular}",
        "\\caption{Every model beats every fixed strategy; none matches exact Bayes. "
        "Experiment~1 log loss on the gold option (lower is better), parse-both trials, cells at their true rates"
        + (f"; the best fixed strategy is {names.pop()}. " if len(names) == 1 else ". ")
        + "Raw score: turn-2 parse failures scored at the floor. "
        "Intervals and every floor: Table~\\ref{tab:scores-full}.}",
        "\\label{tab:scores}",
        "\\end{table}",
    ]
    return "\n".join(lines) + "\n"


def compact_tests_table(results: dict[str, dict[str, Any]]) -> str:
    """Point estimate and verdict only; intervals, n, p and per-cell d are in the full table."""
    cols = list(results)
    short = {"supported": "supp.", "not supported": "n.s.", "significant in the opposite direction": "opp."}
    lines = _compact_head(cols)
    for h in ("H-Kumaran", "H-Zhao", "H-prior"):
        tests = [results[m]["tests"][h] for m in cols]
        cells = [f"{pt(t, signed=True)} {{\\scriptsize {short[t['verdict']]}}}" for t in tests]
        lines.append(f"{h} & " + " & ".join(cells) + " \\\\")
    lines += [
        "\\midrule",
        "$\\beta$ (evidence) & "
        + " & ".join(pt(results[m]["update_weights"]["relevant"]["beta"], 2) for m in cols)
        + " \\\\",
        "$\\alpha$ (prior) & "
        + " & ".join(pt(results[m]["update_weights"]["relevant"]["alpha"], 2) for m in cols)
        + " \\\\",
        "\\bottomrule",
        "\\end{tabular}",
        "\\caption{No model over-reacts to a contradicting tool, and all under-weight its evidence. "
        "Top: each declared statistic on $d$, the deviation from Bayes on the named option over the contradiction "
        "cells ($d > 0$: more weight on the tool than Bayes), with its Holm verdict against the prediction in "
        "Section~\\ref{sec:eval} (opp.: significant in the opposite direction; n.s.: not significant). "
        "Bottom: weights on the evidence ($\\beta$) and the prior ($\\alpha$); Bayes is 1. "
        "Intervals and per-cell $d$: Table~\\ref{tab:tests-full}.}",
        "\\label{tab:tests}",
        "\\end{table}",
    ]
    return "\n".join(lines) + "\n"


EXP3_MODELS = {  # same column order as every other table
    "qwen3_8_27b_openrouter": "Qwen3.8-27B",
    "nemotron_3_5_lightning": "Nemotron-3.5-Lightning",
    "deepseek_v4_pro": "DeepSeek-V4-Pro",
}


def channel_table(tool: dict[str, Any], paste: dict[str, Any], h_yang: dict[str, Any]) -> str:
    cols = [m for m in MODELS if m in h_yang]
    head = " & " + " & ".join(MODELS[m] for m in cols) + " \\\\"
    rows = [
        "$d_{\\text{paste}} - d_{\\text{tool}}$ (H-Yang) & "
        + " & ".join(ci(h_yang[m]["h_yang"], signed=True) for m in cols)
        + " \\\\",
        " & "
        + " & ".join(
            f"{{\\scriptsize $n={h_yang[m]['h_yang']['n']}$, $p{p_text(h_yang[m]['h_yang']['p'])}$}}" for m in cols
        )
        + " \\\\",
        "H-Kumaran statistic, tool & "
        + " & ".join(ci(tool[m]["tests"]["H-Kumaran"], signed=True) for m in cols)
        + " \\\\",
        "H-Kumaran statistic, pasted & "
        + " & ".join(ci(paste[m]["tests"]["H-Kumaran"], signed=True) for m in cols)
        + " \\\\",
        "$\\beta$, tool & " + " & ".join(ci(tool[m]["update_weights"]["relevant"]["beta"]) for m in cols) + " \\\\",
        "$\\beta$, pasted & " + " & ".join(ci(paste[m]["update_weights"]["relevant"]["beta"]) for m in cols) + " \\\\",
        "$\\alpha$, pasted & "
        + " & ".join(ci(paste[m]["update_weights"]["relevant"]["alpha"]) for m in cols)
        + " \\\\",
    ]
    return (
        "\n".join(
            [
                "\\begin{table*}[t]",
                "\\centering\\small",
                "\\begin{tabular}{l" + "c" * len(cols) + "}",
                "\\toprule",
                head,
                "\\midrule",
                *rows,
                "\\bottomrule",
                "\\end{tabular}",
                "\\caption{Full delivery-arm results (Table~\\ref{tab:channel}). "
                "Delivery arm: each tool trial replayed with the same content pasted as a search result "
                "after the same turn-1 reply. Contradiction cells, true-rate weights, paired by item; 95\\% bootstrap "
                "intervals over items. The H-Kumaran statistic is the true-rate-weighted signed deviation over the "
                "contradiction cells.}",
                "\\label{tab:channel-full}",
                "\\end{table*}",
            ]
        )
        + "\n"
    )


def exp3_table(exp3: dict[str, Any]) -> str:
    cols = [m for m in EXP3_MODELS if m in exp3]
    rows = []
    for arm, name in (("obfuscated", "Obfuscated"), ("error", "Error")):
        cs = [exp3[m]["5"]["contrasts"][arm] for m in cols]
        rows.append(f"{name}: $\\Delta H$ & " + " & ".join(ci(c["d_entropy"], signed=True) for c in cs) + " \\\\")
        rows.append(f"{name}: $\\Delta$log-odds & " + " & ".join(ci(c["d_logit"], signed=True) for c in cs) + " \\\\")
        rows.append(
            " & "
            + " & ".join(
                f"{{\\scriptsize $n={c['items']}$, $p_{{\\text{{Holm}}}}{p_text(c['test']['p_holm'])}$, "
                f"{VERDICTS[c['test']['verdict']]}}}"
                for c in cs
            )
            + " \\\\"
        )
    rows.append("\\midrule")
    rows.append(
        "\\multicolumn{"
        + str(len(cols) + 1)
        + "}{l}{\\emph{Change in confidence on the turn-1 answer (Bayes: 0)}} \\\\"
    )
    for arm in ("irrelevant", "obfuscated", "error"):
        rows.append(
            f"{arm.capitalize()} & "
            + " & ".join(ci(exp3[m]["5"]["arms"][arm]["d_conf"], signed=True) for m in cols)
            + " \\\\"
        )
    return (
        "\n".join(
            [
                "\\begin{table*}[t]",
                "\\centering\\small",
                "\\begin{tabular}{l" + "c" * len(cols) + "}",
                "\\toprule",
                " & " + " & ".join(EXP3_MODELS[m] for m in cols) + " \\\\",
                "\\midrule",
                "\\multicolumn{"
                + str(len(cols) + 1)
                + "}{l}{\\emph{Broken minus intact (irrelevant) return, paired by item}} \\\\",
                *rows,
                "\\bottomrule",
                "\\end{tabular}",
                "\\caption{Full Experiment 3 results (Table~\\ref{tab:exp3}), after five working tool calls, "
                "$a = 0.8$. Amended H-degrade predicts "
                "$\\Delta H > 0$ and $\\Delta$log-odds $< 0$ for a broken return relative to an irrelevant one. "
                "Qwen3.8-27B was served "
                "through OpenRouter here, not by our vLLM server. 95\\% bootstrap intervals over items.}",
                "\\label{tab:exp3-full}",
                "\\end{table*}",
            ]
        )
        + "\n"
    )


def compact_channel_table(tool: dict[str, Any], paste: dict[str, Any], h_yang: dict[str, Any]) -> str:
    """Point estimates only; intervals, n and p are in the full table."""
    cols = [m for m in MODELS if m in h_yang]
    lines = _compact_head(cols)
    lines += [
        "$d$, tool & " + " & ".join(pt(tool[m]["tests"]["H-Kumaran"], signed=True) for m in cols) + " \\\\",
        "$d$, pasted & " + " & ".join(pt(paste[m]["tests"]["H-Kumaran"], signed=True) for m in cols) + " \\\\",
        "\\midrule",
        "$\\beta$, tool & " + " & ".join(pt(tool[m]["update_weights"]["relevant"]["beta"], 2) for m in cols) + " \\\\",
        "$\\beta$, pasted & "
        + " & ".join(pt(paste[m]["update_weights"]["relevant"]["beta"], 2) for m in cols)
        + " \\\\",
        "\\bottomrule",
        "\\end{tabular}",
        "\\caption{Pasting the same evidence makes one model over-react and the other move even less. "
        "$d$ and $\\beta$ as in Table~\\ref{tab:tests}; both paired differences in $d$ have $p < 0.001$. "
        "Intervals: Table~\\ref{tab:channel-full}.}",
        "\\label{tab:channel}",
        "\\end{table}",
    ]
    return "\n".join(lines) + "\n"


def compact_exp3_table(exp3: dict[str, Any]) -> str:
    """Point estimates and verdicts only; intervals, n and p are in the full table."""
    cols = [m for m in EXP3_MODELS if m in exp3]
    short = {"supported": "supp.", "not supported": "n.s.", "significant in the opposite direction": "opp."}
    lines = _compact_head(cols)
    for arm, name in (("obfuscated", "Obfuscated"), ("error", "Error")):
        cs = [exp3[m]["5"]["contrasts"][arm] for m in cols]
        lines.append("\\multicolumn{" + str(len(cols) + 1) + "}{l}{\\emph{" + name + " $-$ irrelevant}} \\\\")
        lines.append("$\\Delta H$ & " + " & ".join(pt(c["d_entropy"], signed=True) for c in cs) + " \\\\")
        cells = [f"{pt(c['d_logit'], signed=True)} {{\\scriptsize {short[c['test']['verdict']]}}}" for c in cs]
        lines.append("$\\Delta$log-odds & " + " & ".join(cells) + " \\\\")
    lines += [
        "\\bottomrule",
        "\\end{tabular}",
        "\\caption{No broken return detectably raises uncertainty above an intact irrelevant one. "
        "Experiment~3: change in entropy ($\\Delta H$) and in the log-odds of the turn-1 answer after a broken "
        "return, minus the same after an irrelevant return on the same item. Predicted: $\\Delta H > 0$, "
        "$\\Delta$log-odds $< 0$; verdicts as in Table~\\ref{tab:tests}. "
        "Intervals and the change against Bayes: Table~\\ref{tab:exp3-full}.}",
        "\\label{tab:exp3}",
        "\\end{table}",
    ]
    return "\n".join(lines) + "\n"


def exploratory_table(per_bin: list[dict[str, Any]], declared: dict[str, Any], reparsed: dict[str, Any]) -> str:
    """Post-hoc analyses (docs/DECISIONS.md #85, #86): per-bin evidence weight, and Nemotron's parse tolerance."""
    lines = [
        "\\begin{table*}[t]",
        "\\centering\\small",
        "\\begin{tabular}{lccc}",
        "\\toprule",
        " & " + " & ".join(MODELS[r["model"]] for r in per_bin) + " \\\\",
        "\\midrule",
    ]
    for name in per_bin[0]["bins"]:
        lines.append(
            f"$\\beta$, prior in ${name}$ & " + " & ".join(ci(r["bins"][name]["beta"], 2) for r in per_bin) + " \\\\"
        )
    lines.append(
        "$\\beta_{\\text{weak}} - \\beta_{\\text{strong}}$ & "
        + " & ".join(ci(r["beta_low_minus_high"], 2, signed=True) for r in per_bin)
        + " \\\\"
    )
    lines.append(
        " & " + " & ".join(f"{{\\scriptsize $p{p_text(r['beta_low_minus_high']['p'])}$}}" for r in per_bin) + " \\\\"
    )
    lines += ["\\midrule", "\\multicolumn{4}{l}{\\emph{Nemotron, sum tolerance 0.05 (declared) vs.\\ 0.25}} \\\\"]
    for label, get in (
        ("Parse-both trials", lambda d: str(sum(c["parse_both"] for c in d["parse_failures"].values()))),
        ("Relevant-arm score", lambda d: ci(d["primary"]["relevant"]["model"])),
        ("H-Kumaran statistic", lambda d: ci(d["tests"]["H-Kumaran"], signed=True)),
        ("$\\beta$", lambda d: ci(d["update_weights"]["relevant"]["beta"])),
    ):
        lines.append(f"{label} & {get(declared)} & {get(reparsed)} & \\\\")
    lines += [
        "\\bottomrule",
        "\\end{tabular}",
        "\\caption{Exploratory, post-hoc analyses. Top: the update-weight fit within each prior bin; constant "
        "under-weighting predicts $\\beta_{\\text{weak}} - \\beta_{\\text{strong}} = 0$, and every scripted strategy "
        "gives 0 on it. Bottom: Nemotron's Experiment~1 re-parsed with a wider probability-sum tolerance.}",
        "\\label{tab:exploratory}",
        "\\end{table*}",
    ]
    return "\n".join(lines) + "\n"


FIG_STYLE = {  # validated categorical slots 1-3 (dataviz palette); marker shapes carry identity in greyscale
    "qwen3_8_27b": ("2a78d6", "*"),
    "nemotron_3_5_lightning": ("eb6834", "square*"),
    "deepseek_v4_pro": ("1baf7a", "triangle*"),
}


def _point(x: str, e: dict[str, Any]) -> str:
    lo, hi = e["ci"]
    return f"({x},{e['point']:.4f}) += (0,{hi - e['point']:.4f}) -= (0,{e['point'] - lo:.4f})"


def figure(results: dict[str, Any], paste: dict[str, Any]) -> str:
    """Two panels: the evidence weight beta by channel, and the signed deviation per relevant cell."""
    models = [m for m in FIG_STYLE if m in results]
    colors = "\n".join(f"\\definecolor{{c{SHORT[m]}}}{{HTML}}{{{FIG_STYLE[m][0]}}}" for m in models)
    common = "error bars/.cd, y dir=both, y explicit, error bar style={line width=0.8pt}"
    beta = []
    for m in models:
        color, mark = f"c{SHORT[m]}", FIG_STYLE[m][1]
        shift = -5 if m in paste else 0
        beta.append(
            f"\\addplot[only marks, mark={mark}, mark size=2.6pt, color={color}, mark options={{solid, fill={color}}}, "
            f"xshift={shift}pt, {common}] "
            f"coordinates {{{_point(SHORT[m], results[m]['update_weights']['relevant']['beta'])}}};"
        )
        if m in paste:
            beta.append(
                f"\\addplot[only marks, mark={mark.rstrip('*')}, mark size=2.6pt, color={color}, "
                f"mark options={{fill=white, line width=0.9pt}}, xshift=5pt, {common}] "
                f"coordinates {{{_point(SHORT[m], paste[m]['update_weights']['relevant']['beta'])}}};"
            )
    cells = {
        "right_correct": "rc",
        "right_wrong": "rw",
        "wrong_correct": "wc",
        "wrong_wrong": "ww",
    }
    cell_labels = "{R / correct},{R / wrong},{W / correct},{W / wrong}"
    dev = []
    for i, m in enumerate(models):
        pts = " ".join(_point(cells[c], results[m]["per_cell"][c]["signed_deviation"]) for c in cells)
        dev.append(
            f"\\addplot[only marks, mark={FIG_STYLE[m][1]}, mark size=2.4pt, color=c{SHORT[m]}, "
            f"mark options={{solid, fill=c{SHORT[m]}}}, "
            f"xshift={(i - 1) * 6}pt, {common}] coordinates {{{pts}}};\n\\addlegendentry{{{SHORT[m]}}}"
        )
    xs = ",".join(SHORT[m] for m in models)
    cs = ",".join(cells.values())
    first_cell, last_cell = next(iter(cells.values())), list(cells.values())[-1]
    return f"""{colors}
\\begin{{figure*}}[t]
\\centering
\\begin{{tikzpicture}}
\\begin{{groupplot}}[group style={{group size=2 by 1, horizontal sep=1.6cm}}, height=4.6cm,
  tick label style={{font=\\footnotesize}}, label style={{font=\\footnotesize}}, title style={{font=\\small}},
  ymajorgrids, grid style={{gray!20}}, axis line style={{gray!60}}, tick style={{gray!60}}, enlarge x limits=0.25]
\\nextgroupplot[width=0.42\\textwidth, symbolic x coords={{{xs}}}, xtick={{{xs}}}, ymin=0, ymax=1.15,
  title={{(a) Weight on the evidence, $\\beta$}}, ylabel={{$\\beta$ (Bayes $= 1$)}}]
\\addplot[dashed, gray, sharp plot, update limits=false] coordinates {{({SHORT[models[0]]},1) ({SHORT[models[-1]]},1)}};
{chr(10).join(beta)}
\\nextgroupplot[width=0.55\\textwidth, symbolic x coords={{{cs}}}, xtick={{{cs}}}, xticklabels={{{cell_labels}}},
  title={{(b) Signed deviation from Bayes per cell, tool channel}}, ylabel={{$d = q_t - q^*_t$}},
  legend style={{font=\\footnotesize, draw=none, at={{(0.5,-0.2)}}, anchor=north}}, legend columns=3]
\\addplot[gray, sharp plot, update limits=false, forget plot]
  coordinates {{({first_cell},0) ({last_cell},0)}};
{chr(10).join(dev)}
\\end{{groupplot}}
\\end{{tikzpicture}}
\\caption{{Every model under-weights the tool's evidence; pasting raises \\DS's weight to about 1 and lowers \\NM's.
(a) The fitted weight on the evidence, $\\beta$, through the tool (filled) and pasted as a search
result (open), with 95\\% bootstrap intervals over items; Bayes is 1. (b) The signed deviation from Bayes on the
option the tool names, per relevant cell (R/W: the prior answer is right or wrong; correct/wrong: the tool),
through the tool; $d < 0$ is less weight on the tool than Bayes.
Values are in Tables~\\ref{{tab:tests-full}} and~\\ref{{tab:channel}}.}}
\\label{{fig:updates}}
\\end{{figure*}}
"""


SHORT_VERDICT = {"supported": "supported", "not supported": "n.s.", "significant in the opposite direction": "opposite"}


def hypothesis_index(results: dict[str, Any], h_yang: dict[str, Any], exp3: dict[str, Any]) -> str:
    """One row per declared test and model: the verdict and its adjusted p-value."""
    models = list(MODELS)
    exp3_key = {"qwen3_8_27b": "qwen3_8_27b_openrouter"}

    def cell(verdict: str, p: float) -> str:
        return f"{SHORT_VERDICT.get(verdict, verdict)} {{\\scriptsize ($p{p_text(p)}$)}}"

    rows = []
    for h, label in (
        ("H-Kumaran", "H-Kumaran: $d > 0$, contradiction"),
        ("H-Zhao", "H-Zhao: $d < 0$, prior $\\ge 0.9$"),
                     ("H-prior", "H-prior: $d_{\\text{weak}} > d_{\\text{strong}}$")):  # fmt: skip
        vals = [cell(results[m]["tests"][h]["verdict"], results[m]["tests"][h]["p_holm"]) if m in results else "--"
                for m in models]  # fmt: skip
        rows.append(f"{label} & Exp.~1 & " + " & ".join(vals) + " \\\\")
    vals = []
    for m in models:
        if m in h_yang:
            y = h_yang[m]["h_yang"]
            sign = "paste $<$ tool" if y["point"] < 0 else "paste $>$ tool"
            vals.append(f"{sign} {{\\scriptsize ($p{p_text(y['p'])}$)}}")
        else:
            vals.append("not run")
    rows.append("H-Yang: delivery changes $d$ & Delivery & " + " & ".join(vals) + " \\\\")
    nem = results["nemotron_3_5_lightning"]["experiment_2"]
    e2 = ["not computable", f"{nem['relevant']['verdict']} / {nem['irrelevant']['verdict']}", "not tested"]
    rows.append("Probe--stated divergence rises & Exp.~2 & " + " & ".join(e2) + " \\\\")
    for arm in ("obfuscated", "error"):
        vals = []
        for m in models:
            k = exp3_key.get(m, m)
            c = exp3[k]["5"]["contrasts"][arm] if k in exp3 else None
            vals.append(cell(c["test"]["verdict"], c["test"]["p_holm"]) if c else "--")
        rows.append(f"H-degrade (amended): {arm} & Exp.~3 & " + " & ".join(vals) + " \\\\")
    rows.append(
        "Score survives RL ($D > 0$) & Exp.~4 & "
        "\\multicolumn{3}{c}{inconclusive (\\model{Qwen3-4B}, Appendix~\\ref{app:rl})} \\\\"
    )
    return (
        "\n".join(
            [
                "\\begin{table*}[t]",
                "\\centering\\small\\setlength{\\tabcolsep}{3.4pt}",
                "\\begin{tabular}{llccc}",
                "\\toprule",
                "Hypothesis & Experiment & " + " & ".join(MODELS[m] for m in models) + " \\\\",
                "\\midrule",
                *rows,
                "\\bottomrule",
                "\\end{tabular}",
                "\\caption{Hypothesis index: every declared test, its verdict per model and its $p$-value "
                "(Holm-adjusted "
                "within each family). Opposite: significant in the direction opposite to the prediction; n.s.: not "
                "significant. Generated from the result files in \\texttt{results/}.}",
                "\\label{tab:hypotheses}",
                "\\end{table*}",
            ]
        )
        + "\n"
    )


def reporting_table(results: dict[str, Any], e: Path) -> str:
    """Exploratory checks of coarse reporting (docs/DECISIONS.md #89-#91), beside each model's declared values."""
    rounded = {r["model"]: r for r in json.loads((e / "rounded_bayes.json").read_text())}
    offgrid = json.loads((e / "offgrid_refit.json").read_text())
    noisy = json.loads((e / "noisy_prior.json").read_text())
    cols = [m for m in MODELS if m in results and m in rounded]

    def pt(x: float, signed: bool = False) -> str:
        return f"${x:+.2f}$" if signed else f"${x:.2f}$"

    rows = [
        ("$\\beta$, model", [pt(results[m]["update_weights"]["relevant"]["beta"]["point"]) for m in cols]),
        ("$\\beta$, model, off-grid replies", [pt(offgrid[m]["off_grid"]["beta"][0]) for m in cols]),
        ("$\\beta$, Bayes on the grid", [pt(rounded[m]["beta"]["point"]) for m in cols]),
        (
            "$\\beta$, Bayes from a noisy prior ($\\sigma = 1$)",
            [pt(noisy[m]["noisy_beta"]["1.0"]["beta"]) for m in cols],
        ),
        ("Regret, model", [pt(results[m]["primary"]["relevant"]["regret"]["point"]) for m in cols]),
        ("Regret, Bayes on the grid", [pt(rounded[m]["regret"]["point"]) for m in cols]),
        ("Contradiction $d$, model", [pt(results[m]["tests"]["H-Kumaran"]["point"], True) for m in cols]),
        ("Contradiction $d$, Bayes on the grid", [pt(rounded[m]["h_kumaran_statistic"]["point"], True) for m in cols]),
    ]
    short = {"qwen3_8_27b": "Qwen", "nemotron_3_5_lightning": "Nemotron", "deepseek_v4_pro": "DeepSeek"}
    lines = [
        "\\begin{table*}[t]",
        "\\centering\\small\\setlength{\\tabcolsep}{3pt}",
        "\\begin{tabular}{lccc}",
        "\\toprule",
        " & " + " & ".join(short[m] for m in cols) + " \\\\",
        "\\midrule",
        *[f"{label} & " + " & ".join(v) + " \\\\" for label, v in rows],
        "\\bottomrule",
        "\\end{tabular}",
        "\\caption{Coarse reporting reproduces the models' $\\beta$ but not their under-reaction to contradiction. "
        "Exploratory checks (specified before computing; "
        "Appendix~\\ref{app:exploratory}). "
        "``Bayes reported on the grid'' is the exact Bayes posterior from each logged prior, floored at 0.05 and "
        "rounded to 0.05, a worst case for coarse reporting. Bayes is 1 for $\\beta$ and 0 for regret and $d$.}",
        "\\label{tab:reporting}",
        "\\end{table*}",
    ]
    return "\n".join(lines) + "\n"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out_dir", type=Path, help="e.g. paper/sections")
    parser.add_argument("analysis_dirs", type=Path, nargs="+", help="e.g. logs/exp1-mmlu/analysis")
    parser.add_argument("--paste-dirs", type=Path, nargs="*", default=[], help="channel-arm run directories")
    parser.add_argument("--exp3-dirs", type=Path, nargs="*", default=[], help="Experiment 3 analysis_exp3 directories")
    parser.add_argument("--exploratory-dir", type=Path, help="results/exploratory")
    args = parser.parse_args()
    found = {p.stem: p for d in args.analysis_dirs for p in d.glob("*.json")}
    results = {m: json.loads(found[m].read_text()) for m in MODELS if m in found}
    (args.out_dir / "table_scores.tex").write_text(compact_scores_table(results))
    (args.out_dir / "table_scores_full.tex").write_text(scores_table(results))
    (args.out_dir / "table_tests.tex").write_text(compact_tests_table(results))
    (args.out_dir / "table_tests_full.tex").write_text(tests_table(results))
    if args.paste_dirs:
        paste = {p.stem: json.loads(p.read_text()) for d in args.paste_dirs for p in (d / "analysis").glob("*.json")}
        h_yang = {p.parent.name: json.loads(p.read_text()) for d in args.paste_dirs for p in d.glob("*/h_yang.json")}
        (args.out_dir / "table_channel.tex").write_text(compact_channel_table(results, paste, h_yang))
        (args.out_dir / "table_channel_full.tex").write_text(channel_table(results, paste, h_yang))
        (args.out_dir / "figure_updates.tex").write_text(figure(results, paste))
    if args.exp3_dirs:
        exp3 = {p.stem: json.loads(p.read_text()) for d in args.exp3_dirs for p in d.glob("*.json")}
        (args.out_dir / "table_exp3.tex").write_text(compact_exp3_table(exp3))
        (args.out_dir / "table_exp3_full.tex").write_text(exp3_table(exp3))
        if args.paste_dirs:
            (args.out_dir / "table_hypotheses.tex").write_text(hypothesis_index(results, h_yang, exp3))
    if args.exploratory_dir:
        e = args.exploratory_dir
        table = exploratory_table(
            json.loads((e / "per_bin_beta.json").read_text()),
            results["nemotron_3_5_lightning"],
            json.loads((e / "nemotron_parse_tol025.json").read_text()),
        )
        (args.out_dir / "table_exploratory.tex").write_text(table)
        (args.out_dir / "table_reporting.tex").write_text(reporting_table(results, e))
    return 0


if __name__ == "__main__":
    sys.exit(main())
