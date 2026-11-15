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

## 4. Pilot result and risks, before any real Gemma run (15 Nov 2026, about 16:45 SGT)

Pilot: `logs/exp1-gemma-pilot-mmlu/` (24 trials, 1,500 screening rows, $0.15 in all). Only feasibility metrics were read; no score.

- **The probe gate fails.** The median letter mass at probe 1 is 1.000, but at probe 2 (after the tool) it is 0.054 on the relevant arm, with 7 of 16 trials at or above 0.5. The irrelevant arm's median at probe 2 is 0.278. The top first tokens at probe 2 are `{"` (8 trials) and a code fence (6). By the rule declared before the pilot, Gemma is not a valid Experiment 2 model.
- **The cause is the probe design, not the model.** The probe asks for one letter, while the system prompt says to reply with JSON only. After a tool return, models revert to JSON. Qwen fails at both probes, Gemma at probe 2, and Nemotron only just passes (probe-2 median 0.56; 260 of 526 relevant trials dropped). Experiment 2 therefore keeps only the trials where a model answered with a bare letter, a selected subset; this weakens Experiment 2 for every model.
- **The fallback model is not usable.** No OpenRouter provider for `mistralai/mistral-small-3.2-24b-instruct` offers both `top_logprobs` and `tool_choice`.
- **Rate limit.** Novita returned 429 at concurrency 64. At concurrency 8, screening ran at about 0.8 calls/s, so the full run (34,500 calls) would take about 10 hours.
- **Cell filling.** Screening found 266 stable-right, 27 stable-wrong and 7 unstable items out of 300. At 6,000 items that gives about 540 stable-wrong items, against the 450 the three wrong cells need. If it falls short, the declared exclusion rule (150 per cell) drops Gemma. Amendment_2 could declare a larger pool (the public split has 7,668 items) before the run.
- **Tool accuracy.** The stable-right share (about 0.91) suggests b well above 0.8. The declared rule sets a close to b, so Gemma may get a different a from the other two models. Each model is analysed on its own, but any comparison across models then also varies a.
- **Format.** Gemma wraps its JSON in a code fence. The parser handles it: 24 of 24 trials parse, and 0 of 1,500 screening answers fail.
- **Pilot items** come from the same public split under another seed, so some overlap with the real pool. The pilot is not analysed.
- **Still to declare in amendment_2,** after checking it on the positive control: the per-bin β test for H-prior, and a check of its identifiability in the weak-prior bin.
- **The channel arm's design** is fixed after Nemotron's tool-arm results were read; the paper must say so.

## 5. Decision after the pilot (15 Nov 2026, about 16:50 SGT)

The user dropped Gemma-4-31B: it failed the probe gate, and the full run would have taken about 12 hours. Experiment 2 stays Nemotron-only, with the probe-design weakness stated in the paper. The channel arm runs on Nemotron only. No amendment_2 for Gemma is made; the `gemma_4_31b` entry in `configs/models.yaml` and the pilot data stay as a record.

## 6. Channel arm done (15 Nov 2026, about 17:40 SGT)

- Amendment_2 committed as `d419606` after the offline positive control and a 30-trial feasibility pilot (29 of 30 parsed; the estimate was not read).
- Full run: 900 pasted trials, 0 failed, $0.03 (`logs/exp1-mmlu-paste/`).
- H-Yang on Nemotron: d_paste − d_tool = −0.078 [−0.112, −0.044], 261 contradiction-cell pairs, p < 0.001. The pasted search result moves Nemotron less towards the named option than the tool return does. β falls from 0.55 (tool) to 0.42 [0.37, 0.47] (pasted), and the paired difference in the irrelevant cells is within ±0.01.
- Experiment 3: the offline build is on branch `exp3-setup` and not merged. Its declared H-degrade statistic is confounded: it comes out positive for an agent that lowers its confidence after any tool return. It is not run.

## 7. Experiment 3 run (15 Nov 2026, about 18:10–18:45 SGT)

- The user reversed the decision not to run it. Amendment_3 (`f907b81`) replaced the confounded H-degrade test with a broken-versus-intact contrast, after a 9-trial smoke test. Nemotron only, n = 5, 300 targets × 3 arms.
- The run is on branch `exp3-setup` (`logs/exp3/` in that worktree): 891 of 900 trials, with 9 failing on a provider 400 (DECISIONS #75); $1.68.
- Result: error − irrelevant is null (Holm p = 0.35); obfuscated − irrelevant is significant in the opposite direction (Δlog-odds +0.240 [+0.161, +0.336]), so a garbled return raises confidence. Confidence rises slightly against Bayes after all three uninformative returns.

## 8. Amendment_4 runs (15 Nov 2026, 20:54–22:20 SGT)

- Amendment_4 (`4cc4f48`; its time is corrected in `57f1ea6`). DeepSeek-V4-Pro runs on StreamLake (fp8) with the tool call requested, not forced (`force_tool: false`). Qwen3.8-27B runs on Near AI (fp8) for Experiment 3.
- DeepSeek Experiment 1 (a = 0.9): 900 trials, $2.09; 453 stable-wrong items against the 450 needed. H-Kumaran is significant in the opposite direction (−0.140); H-Zhao and H-prior are not significant; β = 0.63.
- DeepSeek channel arm: d_paste − d_tool = +0.296 [+0.256, +0.336]. Pasted, the H-Kumaran statistic is +0.156: DeepSeek over-reacts to pasted contradiction, the opposite of Nemotron.
- Experiment 3: Qwen null on both contrasts (error Holm p = 0.051); DeepSeek's obfuscated contrast significant in the opposite direction (Holm p = 0.042), its error contrast null. Every model's confidence rises after uninformative returns.
- Paper: all four tables are generated by `scripts/paper_tables.py`; the text is updated for three models.
