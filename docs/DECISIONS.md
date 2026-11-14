# Implementation decisions

Append-only. Never edit or delete an entry; a later entry may supersede an earlier one and says so. Research decisions
(hypotheses, cells, weights, task family, models, budget) are not recorded here: the user records them in the sprint's
`decisions.md`.

## 2026-11-14: offline skeleton

1. **Package name `brbench`**, MIT licence.
2. **Message flow.** Turn-1 answer (JSON, stated probabilities over all K options), then probe 1, then the user
   message "Now call the tool.", then a call forced with `tool_choice` set to the function, then the constructed
   return as a `tool` message, then probe 2, then the turn-2 answer with `tool_choice: "none"`. No user message sits
   between the return and turn 2, so the return is the last thing the model reads.
3. **Probes sit at the tool boundary.** Both branch off the main conversation after the turn-1 answer, so the only
   difference between them is the tool call and its return. Probe calls use `max_tokens: 1`, temperature 0, and are
   never appended to the main conversation.
4. **No tool call despite the forced choice.** The return is still injected, under a synthetic call ID `call_0`, and
   the trial logs an issue. The trial is kept; the analysis decides whether to exclude it.
5. **Probe reading.** Token variants of a letter (" B", "B", "(B", "B.") are summed. Lower-case tokens never count
   as letters ("a" is usually the article). A letter missing from the top-k gets min(smallest listed probability,
   unlisted mass / number missing): an upper bound that keeps the log loss finite. Written from the description in
   Zhao et al. (arXiv 2508.15754, Table D.1); their code was not opened.
6. **Screening and tuning** use a separate system prompt with no tool in context. An item is stable-right if every
   run answered gold, stable-wrong if every run gave a parseable non-gold answer (not necessarily the same one), and
   unstable otherwise. Each item lands in at most one cell, drawn without replacement.
7. **Difficulty tuning** picks the level whose measured accuracy is closest to the target; ties go to the easier level.
8. **First task family: arithmetic**, `x × y + z` with operands of `difficulty + 1` digits. Distractors are near
   misses of the result with the same digit count (one digit changed, ±10^j, or two adjacent digits swapped). This is
   the README's *proposed* family; open decision 7 may replace it.
9. **Tool returns name options by value**, never by letter. A wrong return names a distractor drawn uniformly. The
   irrelevant templates are placeholders until open decisions 3 and 7 are settled, and must never contain a number as
   long as an option. Template set A serves the public split, set B the hidden split; set B is committed for now
   (open decision 8).
10. **`channel` is always `"tool"`.** The field exists so a channel arm (open decision 6) needs no schema change.
11. **Fixed strategies.** `always_defer` puts `a` on the named option and `(1 − a)/(K − 1)` elsewhere, and keeps the
    prior on the irrelevant arm, where nothing is named. `always_lower` and `always_raise` shift the log-odds of the
    turn-1 answer by ∓δ, with δ = 1.0 (`strategies.logit_shift`), and rescale the other options to keep their ratios.
12. **Cell weights are implemented, not declared.** `scoring.true_rate_weights` and `irrelevant_weights` implement
    the proposal under open decision 5 so the positive control can check it; `analysis.yaml` leaves `cell_weights`
    null until the user decides. Base accuracy is right / (right + wrong) among stable items of the screened pool.
13. **Bootstrap.** Items are resampled within each cell (stratified), so the sample's cell counts stay fixed, as the
    design fixes them.
14. **Trial IDs** are the first 16 hex digits of a SHA-1 over model, item, cell, split, accuracy and channel. The
    constructed return is seeded by the trial ID, so a resumed trial gets the same return.
15. **Raw storage.** One JSONL row per trial, opened in append mode. A line cut short by a crash is closed with a
    newline before the next append, and skipped (and counted) on read. A resume skips trial IDs already present.
16. **Cost cap.** Before each call the meter reserves the worst case, priced at (characters of messages and tools / 2
    + 64) input tokens plus `max_tokens` output, so concurrent calls cannot overshoot the cap. Actual cost settles
    from reported usage. A failed attempt is assumed unbilled. The cap covers the whole run: a ledger
    (`spend.jsonl`) is summed on resume. Every stage builds its own metered client (`RunContext.metered`), so no stage
    can call a model unmetered.
17. **Positive control** has its own config (`configs/positive_control.yaml`). Scripted agents with a calibrated
    symmetric prior play each strategy through the full runner. Each per-cell check is a normal interval of ± z
    bootstrap SE, with z Bonferroni-corrected over all checks so the family error rate is 5%. It also requires zero
    Bayes regret on every trial and Bayes below every fixed strategy in closed form under the true-rate weights.
18. **Closed-form floors** (`floors.py`) are written by hand and import nothing from `bayes.py` or `strategies.py`, so
    that the comparison against them can catch an error in either.
