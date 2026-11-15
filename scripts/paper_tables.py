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
        "\\caption{Experiment 1 scores on parse-both trials, cells at their true rates "
        "($a = 0.8$ for Qwen and Nemotron, $0.9$ for DeepSeek). Floors apply each "
        "fixed strategy to the model's own logged priors. The raw score keeps every trial whose turn 1 parses and "
        "scores a turn-2 parse failure at the floor ($-\\log 10^{-3}$). Brackets: 95\\% bootstrap intervals over "
        "items.}",
        "\\label{tab:scores}",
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
        "\\caption{Where the updates go wrong. $d = q_t - q^*_t$ on the option the tool names ($d > 0$: more weight "
        "on the tool than Bayes); on the irrelevant arm, on the turn-1 answer. H-Kumaran predicts $d > 0$ over the "
        "contradiction cells (true-rate weights); H-Zhao predicts $d < 0$ there when the stated prior is in "
        "$[0.9, 1]$; H-prior predicts that $d$ in the $[0, 0.75)$ bin exceeds $d$ in the $[0.9, 1]$ bin. "
        "n.s.: not significant after Holm.}",
        "\\label{tab:tests}",
        "\\end{table*}",
    ]
    return "\n".join(lines) + "\n"


EXP3_MODELS = {
    "nemotron_3_5_lightning": "Nemotron-3.5-Lightning",
    "qwen3_8_27b_openrouter": "Qwen3.8-27B",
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
                "\\caption{Channel arm: each tool trial replayed with the same content pasted as a search result "
                "after the same turn-1 reply. Contradiction cells, true-rate weights, paired by item; 95\\% bootstrap "
                "intervals over items. The H-Kumaran statistic is the true-rate-weighted signed deviation over the "
                "contradiction cells.}",
                "\\label{tab:channel}",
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
                "\\caption{Experiment 3 (after five working tool calls, $a = 0.8$). Amended H-degrade predicts "
                "$\\Delta H > 0$ and $\\Delta$log-odds $< 0$ for a broken return relative to an irrelevant one. "
                "Qwen3.8-27B was served "
                "through OpenRouter here, not by our vLLM server. 95\\% bootstrap intervals over items.}",
                "\\label{tab:exp3}",
                "\\end{table*}",
            ]
        )
        + "\n"
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out_dir", type=Path, help="e.g. paper/sections")
    parser.add_argument("analysis_dirs", type=Path, nargs="+", help="e.g. logs/exp1-mmlu/analysis")
    parser.add_argument("--paste-dirs", type=Path, nargs="*", default=[], help="channel-arm run directories")
    parser.add_argument("--exp3-dirs", type=Path, nargs="*", default=[], help="Experiment 3 analysis_exp3 directories")
    args = parser.parse_args()
    found = {p.stem: p for d in args.analysis_dirs for p in d.glob("*.json")}
    results = {m: json.loads(found[m].read_text()) for m in MODELS if m in found}
    (args.out_dir / "table_scores.tex").write_text(scores_table(results))
    (args.out_dir / "table_tests.tex").write_text(tests_table(results))
    if args.paste_dirs:
        paste = {p.stem: json.loads(p.read_text()) for d in args.paste_dirs for p in (d / "analysis").glob("*.json")}
        h_yang = {p.parent.name: json.loads(p.read_text()) for d in args.paste_dirs for p in d.glob("*/h_yang.json")}
        (args.out_dir / "table_channel.tex").write_text(channel_table(results, paste, h_yang))
    if args.exp3_dirs:
        exp3 = {p.stem: json.loads(p.read_text()) for d in args.exp3_dirs for p in d.glob("*.json")}
        (args.out_dir / "table_exp3.tex").write_text(exp3_table(exp3))
    return 0


if __name__ == "__main__":
    sys.exit(main())
