# Plan: amendment_2 (Gemma-4-31B) and the channel arm

Written 15 Nov 2026, about 16:00 SGT. A plan, not a decision record: research decisions are the user's and go in the sprint's `decisions.md`; implementation decisions go in `docs/DECISIONS.md`.

## The user's decisions so far (15 Nov 2026, about 15:50 SGT)

- Experiment 3 (tool degradation) is not run.
- `google/gemma-4-31b-it` is added as a third model, so that Experiment 2 has a second model whose probe can be read. Qwen3.8-27B's Experiment 2 stays reported as not computable: its probe's first token is the opening of a JSON object.
- The channel arm (H-Yang) is planned for Nemotron-3.5-Lightning and Gemma-4-31B.
- OpenRouter budget: cap $50. `analysis.yaml` still declares API soft $5, hard $10, so the next amendment must update it.

## 1. Gemma-4-31B (amendment_2)

Provider check (OpenRouter endpoint metadata, no paid call): Novita serves bf16 weights with `logprobs`, `top_logprobs`, `tools`, `tool_choice` and a reasoning toggle, at $0.14 / $0.40 per million input / output tokens. It is pinned with fallbacks off, as for Nemotron (`configs/models.yaml`, alias `gemma_4_31b`).

Steps, each paid step after a dry run and the user's go:

1. Feasibility pilot (`configs/exp1_gemma_pilot.yaml`): 24 trials on a separately seeded pool, dry-run estimate $0.12. It checks the provider, reasoning off, the forced tool call and parsing. Pass rule, declared before the pilot runs: the median probe letter mass is at least 0.5 at both probes on the relevant arm. If it fails, the user picks the next model (`mistralai/mistral-small-3.2-24b-instruct` was the fallback named).
2. Base accuracy b: `scripts/measure_base.py`, 1,500 public items, about 6,000 calls, about $0.30 (Nemotron's run cost $0.14 at half the price).
3. The user sets a close to b.
4. Commit amendment_2 in `configs/analysis.yaml`, before any Gemma trial result is read: the model, the provider, a, the new API budget, and why the model was added.
5. Full run: 30,000 screening calls and 900 trials, dry-run estimate about $2.60.
6. Run `scripts/analyze.py`, then `scripts/paper_tables.py` with a third column.

## 2. Channel arm (H-Yang), on Nemotron and Gemma

H-Yang was pre-registered as conditional on time ("tested only if the channel arm runs"). Its design is fixed now, after Nemotron's tool-arm results were read and before Gemma's; the paper must say so.

Draft design, for the user to settle:

- **Paired with the tool trials:** the same items, the same cells and the same constructed content (`tool_text` in each trial row), so each item contributes a tool-channel and a pasted-channel update.
- **Same prior:** the logged turn-1 reply is replayed verbatim, so only the channel differs. The alternative is to rerun turn 1, which lets the prior drift.
- **Pasted channel:** no tool. After turn 1, the user turn carries the same content, with the accuracy stated the same way, and asks for the final answer. The wording is the user's call.
- **Cells:** all six (900 trials per model, about $1–2 per model), which gives a full paired comparison and a second irrelevant-arm check. The minimum is the two contradiction cells (300 trials per model). The README proposed the tool-wrong cell only.
- **Test:** per item, d_paste − d_tool, true-rate-weighted over the contradiction cells, with a 95% bootstrap interval over items and a two-sided test. The direction is open: Yang et al. predict more adoption through the tool, while Kumaran et al.'s over-reaction was found with pasted advice. It forms its own Holm family per model, because adding it to the declared Experiment 1 family now would change that family.

Build: a pasted-channel trial runner that replays logged transcripts, about 2–3 hours, plus a pass of the positive control through it.

## 3. Experiment 3 or the channel arm

| | Channel arm | Experiment 3 |
|---|---|---|
| Supports the main claim | Directly: it tests the one alternative explanation the Discussion leaves open, that the gap to Kumaran et al. is the channel | No: a separate claim (H-degrade). Its n = 0 irrelevant case is already the Experiment 1 irrelevant arm, null for both models |
| Pre-registered | Yes, conditional on time; the design is fixed now | Declared confirmatory, but n, wording and models are still null |
| Build | 2–3 h, reuses the trial pipeline and logged transcripts | 4–6 h, a new multi-episode harness, a new analysis and three wordings |
| API cost | about $1–2 per model | about $1–3 per model |

Recommendation: run the channel arm; keep Experiment 3 as declared but not run.
