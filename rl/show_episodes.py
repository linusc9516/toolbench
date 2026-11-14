"""Print episodes as the policy sees them, per split and cell, for a check by hand before launch.

Look for: the gold option leaking into the prompt outside the tool return, the stated accuracy matching `a`, template
set A on train and public and B on hidden, and an irrelevant return that names no option.
"""

import argparse
import json
import sys
from pathlib import Path
from typing import Any

from brbench.items import CELLS, option_letters
from rl.common import (
    DEFAULT_CONFIG,
    SPLITS,
    episodes_path,
    load_rl_config,
    model_source,
    read_jsonl,
    render_prompt,
    tools_for,
)


def option(e: dict[str, Any], index: int | None) -> str:
    if index is None:
        return "none"
    return f"{option_letters(e['k'])[index]} ({e['item']['options'][index]})"


def show(e: dict[str, Any], text: str, source: str) -> None:
    print("=" * 100)
    print(f"{e['split']} | {e['cell']} | a = {e['a']:g} | {e['template_id']} | episode {e['episode_id']}")
    print(f"gold {option(e, e['gold'])} | tool names {option(e, e['named'])} | turn-1 answer {option(e, e['own'])}")
    print(f"turn-1 distribution {[round(x, 3) for x in e['prior']]} | issues {e['issues'] or 'none'}")
    print(f"--- {source} ---")
    print(text)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True, help="run directory holding data/")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--n", type=int, default=1, help="episodes per split and cell")
    parser.add_argument("--splits", nargs="+", choices=SPLITS, default=list(SPLITS))
    parser.add_argument("--tokenizer", action="store_true", help="render with the model's chat template if missing")
    args = parser.parse_args()
    cfg = load_rl_config(args.config)
    tok = None
    if args.tokenizer:
        from transformers import AutoTokenizer

        src, rev = model_source(cfg)
        tok = AutoTokenizer.from_pretrained(src, revision=rev)
    tools = tools_for(cfg["task"]["family"])
    for split in args.splits:
        episodes = read_jsonl(episodes_path(args.out, split))
        for cell in CELLS:
            for e in [e for e in episodes if e["cell"] == cell][: args.n]:
                if e["prompt"] is not None:
                    show(e, e["prompt"], "rendered prompt, exactly as trained and evaluated")
                elif tok is not None:
                    show(e, render_prompt(tok, e["messages"], tools), "rendered now with the chat template")
                else:
                    show(e, json.dumps(e["messages"], indent=1, ensure_ascii=False), "messages (not rendered)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
