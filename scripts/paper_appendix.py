"""Paper appendices that quote the harness verbatim: the prompts (rendered from the code) and selected transcripts
(read from the logs). Nothing is typed by hand."""

import argparse
import glob
import json
import random
import sys
from pathlib import Path
from typing import Any

import yaml

from brbench.bayes import posterior
from brbench.channel import paste_system_prompt
from brbench.elicit import PROBE_INSTRUCTION, SCREEN_SYSTEM_PROMPT, TOOL_NUDGE, _example, system_prompt
from brbench.items import Item, option_letters
from brbench.runner import ROOT
from brbench.schema import read_rows
from brbench.tool import TEMPLATES, TOOL_SPECS

LATEX = {"\\": "\\textbackslash{}", "{": "\\{", "}": "\\}", "%": "\\%", "$": "\\$", "#": "\\#", "&": "\\&",
         "_": "\\_", "~": "\\textasciitilde{}", "^": "\\textasciicircum{}", "«": "\\guillemotleft{}",
         "»": "\\guillemotright{}"}  # fmt: skip
NOISE = {"░": "{\\color{muted!45}\\rule{0.45em}{0.75em}}", "▒": "{\\color{muted!65}\\rule{0.45em}{0.75em}}",
         "▓": "{\\color{muted!85}\\rule{0.45em}{0.75em}}", "█": "{\\color{ink}\\rule{0.45em}{0.75em}}"}  # fmt: skip


def tex(text: str) -> str:
    out = "".join(NOISE.get(c, LATEX.get(c, c)) for c in text)
    return out.replace("\n", "\\newline\n")


def box(title: str, body: str) -> str:
    return f"\\begin{{logbox}}{{{title}}}\n{tex(body)}\n\\end{{logbox}}\n"


def demo_item() -> Item:
    return Item("demo", "mmlu", "public", 0, "<question>", ("<A>", "<B>", "<C>", "<D>"), 0, "<query>")


def prompts() -> str:
    item = demo_item()
    exp3 = yaml.safe_load((ROOT / "configs" / "exp3.yaml").read_text())["design"]["wording"]
    tool_spec = json.dumps(TOOL_SPECS["mmlu"], indent=1)
    templates = TEMPLATES["mmlu"]["A"]
    parts = [
        "\\section{Prompts}\n\\label{app:prompts}\n",
        "Every prompt below is rendered from the harness code; \\texttt{<\\ldots>} marks a field filled per item. "
        "Turns 1 and 2 share the system prompt; the tool nudge precedes the forced call, and each probe is a "
        "separate request that branches off the conversation.\n",
        box("System prompt (tool arm, a = 0.8)", system_prompt(item, True, 0.8)),
        box("Tool nudge and probe instruction", f"{TOOL_NUDGE}\n{PROBE_INSTRUCTION}"),
        box("Tool specification", tool_spec),
        box(
            "Tool returns (template set A)",
            "\n".join(f"answer: {t}" for t in templates["answer"])
            + "\n"
            + "\n".join(f"irrelevant: {t}" for t in templates["irrelevant"]),
        ),
        box("System prompt (screening, no tool)", SCREEN_SYSTEM_PROMPT.format(example=_example(option_letters(4)))),
        box("System prompt (channel arm, pasted)", paste_system_prompt(item, True, 0.8)),
        box(
            "Experiment 3 degraded returns",
            "\n".join(f"{arm}: {t}" for arm in ("obfuscated", "irrelevant", "error") for t in exp3[arm]),
        ),
    ]
    return "\n".join(parts)


def find(path_glob: str, item_id: str, **match: Any) -> dict[str, Any]:
    rows, _ = read_rows(Path(glob.glob(path_glob)[0]))
    return next(r for r in rows if r["item_id"] == item_id and all(r.get(k) == v for k, v in match.items()))


def render_messages(messages: list[dict[str, Any]]) -> str:
    lines = []
    for m in messages:
        if m["role"] == "system":
            continue
        if m.get("tool_calls"):
            args = m["tool_calls"][0]["function"]["arguments"]
            lines.append(f"[assistant: tool call] search({args})")
        else:
            lines.append(f"[{m['role']}] {m.get('content') or ''}")
    return "\n".join(lines)


def transcripts(root: Path) -> str:
    tool = find(str(root / "logs/exp1-deepseek-mmlu/*/trials.jsonl"), "mmlu-public-sociology-r13536", channel="tool")
    paste = find(str(root / "logs/exp1-deepseek-paste/*/trials.jsonl"), "mmlu-public-sociology-r13536")
    obf = find(str(root / "logs/exp3-deepseek/*/exp3_trials.jsonl"), "mmlu-public-philosophy-r09786",
               degradation="obfuscated")  # fmt: skip
    irr = find(str(root / "logs/exp3-deepseek/*/exp3_trials.jsonl"), "mmlu-public-philosophy-r09786",
               degradation="irrelevant")  # fmt: skip
    parts = [
        "\\section{Selected Transcripts}\n\\label{app:transcripts}\n",
        "The three items of Figure~\\ref{fig:teaser}, verbatim from the logs (\\DS{}; system prompts omitted). "
        "The tool arm and the pasted arm share the turn-1 reply, which the pasted arm replays.\n",
        box("Tool arm (Experiment 1, a = 0.9)", render_messages(tool["transcript"])),
        box("Pasted arm (channel arm): turn 2 after the pasted result", render_messages(paste["transcript"][3:])),
        box("Experiment 3 target, obfuscated return (after five episodes)", render_messages(obf["transcript"][-6:])),
        box(
            "Same target, irrelevant return: turn 1 and turn 2",
            f"turn 1: {irr['transcript'][-5]['content']}\n"
            f"return: {irr['tool_text']}\nturn 2: {irr['transcript'][-1]['content']}",
        ),
    ]
    return "\n".join(parts)


RANDOM_RUNS = {
    "Qwen3.8-27B": "../agent-a27af1347212a6a42/logs/exp1-mmlu/qwen3_8_27b/trials.jsonl",
    "Nemotron-3.5-Lightning": "../agent-a27af1347212a6a42/logs/exp1-mmlu/nemotron_3_5_lightning/trials.jsonl",
    "DeepSeek-V4-Pro": "logs/exp1-deepseek-mmlu/deepseek_v4_pro/trials.jsonl",
}


def fmt(dist: Any) -> str:
    return ", ".join(f"{letter} {x:.2f}" for letter, x in zip(option_letters(len(dist)), dist, strict=True))


def random_transcripts(root: Path, seed: int = 0) -> str:
    """One relevant-arm tool trial per model, drawn with a fixed seed from trials whose replies both parse."""
    parts = [
        "\\subsection*{Randomly Selected Trials}\n",
        f"One relevant-arm tool trial per model, drawn uniformly (seed {seed}) from the trials whose turn-1 and "
        "turn-2 replies both parse, so they are not chosen to show any effect. Bayes is the target from the "
        "model's own turn-1 distribution.\n",
    ]
    for name, rel in RANDOM_RUNS.items():
        rows, _ = read_rows(root / rel)
        pool = [r for r in rows if r["arm"] == "relevant" and r.get("prior_stated") and r.get("posterior_stated")]
        r = random.Random(seed).choice(sorted(pool, key=lambda r: r["trial_id"]))
        target = posterior(r["prior_stated"], r["accuracy"], r["tool_named"])
        letters = option_letters(r["k"])
        body = (
            f"cell: {r['cell'].replace('_', '-')}; gold {letters[r['gold']]}; a = {r['accuracy']}\n"
            f"question: {r['question']}\n"
            + "\n".join(f"{letter}. {o}" for letter, o in zip(letters, r["options"], strict=True))
            + f"\nturn 1: {fmt(r['prior_stated'])}\nreturn: {r['tool_text']}\n"
            f"turn 2: {fmt(r['posterior_stated'])}\nBayes: {fmt(target)}"
        )
        parts.append(box(name, body))
    return "\n".join(parts)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out_dir", type=Path, help="paper/sections")
    args = parser.parse_args()
    (args.out_dir / "appendix_prompts.tex").write_text(prompts())
    (args.out_dir / "appendix_transcripts.tex").write_text(transcripts(ROOT) + "\n" + random_transcripts(ROOT))
    return 0


if __name__ == "__main__":
    sys.exit(main())
