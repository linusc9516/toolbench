# CLAUDE.md

## Project

Belief-revision benchmark in a tool loop, for the Apart Research AI × Epistemics sprint (submission closes Mon 16 Nov 2026, 20:00 SGT). Design, experiments and open decisions: `README.md`.

## At the start of every task

Re-read `~/Chat/NAIS-sprint/decisions.md`, and `~/Chat/NAIS-sprint/handoff.md` if it has changed. Research decisions are recorded there and may have moved since the last session. That directory is read-only for agents: never write to it.

## Where decisions go

- **Research decisions** (hypotheses, cells, weights, task family, models, budget): stop and ask the user. The user records them in `~/Chat/NAIS-sprint/decisions.md`.
- **Implementation decisions**: append to `docs/DECISIONS.md` (append-only; never edit or delete an entry).

## Non-negotiable

- **No paid call without a dry run and the user's approval.** Run `scripts/run.py --dry-run`, show the estimate, ask. Smoke-test with the smallest run first. Never pass `--yes` unless the user asks for it.
- **Pre-register before any real run**: commit `configs/analysis.yaml` before the first paid call. `paper/sections/appendix_prereg.tex` mirrors it, but paper `.tex` and `.pdf` files stay untracked (gitignored) until the final submission. Do not change a declared design or analysis without asking.
- **Positive control first.** `scripts/positive_control.py` must pass before any model runs.
- **Raw JSONL, one row per trial**, append-only. Never rewrite or summarise away a row.
- **The independent unit is the item.** Bootstrap over items, never over calls or turns.
- **No code from Zhao et al.** Their repository has no licence. Do not open it. `probe.py` is written from the paper.
- **Write all code fresh.** `~/Code/NAIS/bid-pricing-collusion` is a reference for structure and style only; do not copy or adapt its code. Cite every paper the design builds on, in the README and the report, where its idea is used. Never invent a citation: use only IDs recorded in the sprint's `decisions.md`.
- Only call models listed in `configs/models.yaml`.

## Commands

```sh
uv sync
uv run pytest
uv run ruff check && uv run ruff format --check
uv run python scripts/positive_control.py
uv run python scripts/run.py --dry-run
```

## Gotchas

- `floors.py` is written out by hand, independently of `bayes.py` and `strategies.py`. Keep it that way: the floor test and the positive control compare the two, which only catches errors if they share no code.
- Every stage meters its own calls (`RunContext.metered`). A new stage that calls a model must do the same, or the cost cap does not see it.
- Trial IDs are hashes of model, item, cell, split, accuracy and channel. Changing any of them starts new trials instead of resuming old ones.
- Tool returns name options by value. An irrelevant template must never contain a number as long as an option.
- Tests follow the global rule: write one only where a wrong result would be costly and go unnoticed, and state the risk in its docstring.
