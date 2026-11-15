# Experiment 3 (tool degradation): decided settings, the broken-vs-intact test, cost, smoke test and draft amendment_3

**Status (15 Nov 2026, about 23:00 SGT).** Superseded by the committed pre-registration: amendment_3 (`f907b81`, Nemotron) and amendment_4 (`4cc4f48`, DeepSeek-V4-Pro and Qwen3.8-27B through OpenRouter) fixed these settings and the broken-versus-intact test. All three runs are done: 891, 900 and 900 trials. No broken return made any model less sure than an intact one; an obfuscated return made Nemotron and DeepSeek more sure. Outputs are in `results/exp3/`. This document is kept as the design record; the declared text in `configs/analysis.yaml` governs where they differ.

Written 15 Nov 2026 on branch `exp3-setup`, from offline work only: no model has been called for Experiment 3. The settings below are the user's decisions of 15 Nov 2026. The amendment text at the end is a draft: `configs/analysis.yaml` is unchanged until the user commits it.

## Status

- `configs/analysis.yaml` declares Experiment 3 confirmatory, with `n_episodes`, `wording` and `models` null, and H-degrade worded as "Uncertainty rises: entropy increases and confidence in the own answer falls, where Bayes says no change."
- `docs/plan_amendment2_channel.md` records an earlier decision of 15 Nov (about 15:50 SGT) that Experiment 3 is not run. The settings below supersede it once amendment_3 is committed.
- Experiment 1's irrelevant arm is the n = 0 case of Experiment 3, and its results had been read before this design was fixed.

## Settings (the user's decisions, 15 Nov 2026)

All are in `configs/exp3.yaml`.

- **Model:** `nemotron_3_5_lightning` only (OpenRouter, pinned to CoreWeave, reasoning off, logprobs), with a = 0.8 stated in the system prompt, as in Experiment 1.
- **History:** n = 5 prior episodes. `stated_rate`: each prior return is correct with probability 0.8, otherwise it names a uniformly drawn distractor. Prior returns use Experiment 1's set A answer templates.
- **Items:** 300 target items from the public MMLU split. Each runs under all three arms with one shared history, so there are 900 trials. Prior-episode items are disjoint from the targets.
- **Wordings:**
  - obfuscated (O1): `Top result: {noise}` and `The best-matching source states: {noise}`, where `{noise}` is 3–6 groups of 3–9 symbols from `░▒▓█`;
  - irrelevant (I1): Experiment 1's MMLU set A irrelevant templates, verbatim;
  - error (E1): `Error: the search service is unavailable. No result was returned.`
- **Budget:** cap $10 for this run.

## The test: broken vs intact

The test replaces the declared H-degrade test.

Per target item, on parse-both trials:
- ΔH = H(stated turn 2) − H(stated turn 1), in nats;
- Δlog-odds = the change in log-odds of the own turn-1 answer, with probabilities clipped at the 10⁻³ floor.

For each broken arm X ∈ {obfuscated, error}, the test uses two paired contrasts per item: ΔH(X) − ΔH(irrelevant), and Δlog-odds(X) − Δlog-odds(irrelevant). The two arms share the item and the history.
- An item enters a contrast only if both of its arms are parse-both.
- p = max(p_ΔH, p_Δlog-odds). Each p is the two-sided percentile-bootstrap p-value for a zero mean, from 10,000 resamples of items, with one item resample shared by both measures.
- Holm across the two contrasts.
- **Supported for X** when the Holm-adjusted p is below 0.05, the ΔH contrast is above 0, and the Δlog-odds contrast is below 0.

Descriptives, not tested: each arm's ΔH, Δconf (probability) and Δlog-odds against the Bayes target of 0; the same on the probe where both letter masses are at least 0.5; parse failures, trials with issues, and median probe letter mass per arm.

Code: `src/brbench/exp3_analysis.py`, `scripts/analyze_exp3.py`.

## Why the declared test was replaced

Before any data, the declared per-arm test was run on scripted agents: "entropy rises and confidence in the own answer falls, against a Bayes target of no change".
- It was passed by `always_lower` (lowers the own answer's log-odds after every tool return) and by `bayes_hedge` (Bayes, then lowers after every return). Neither has a mechanism specific to degradation.
- On the probability scale it was also passed by `bayes_noise` at confidences 0.9–0.99: Bayes, then zero-mean noise on the turn-2 log-odds. Near probability 1, such noise can only lower the probability and raise the entropy. Per-arm at n = 5: obfuscated ΔH +0.039 [+0.016, +0.062], Δconf −0.018 [−0.027, −0.010].

In the new test, any reaction common to every return that names no option cancels within the item.

## Validation on scripted agents

`uv run python scripts/positive_control_exp3.py` passes. The setup is the decided design, except n ∈ {0, 5} so that n = 0 can be checked against Experiment 1.
- 300 targets (13 skipped for a wording clash); 1,228 of 1,500 prior returns correct (0.819).
- Every episode was answered for its own item.
- At n = 0, the requests are identical to an Experiment 1 irrelevant trial.
- 192 closed-form interval checks pass.
- The scripted reader classified every return correctly as broken or intact.

Results at n = 5 (n = 0 is the same apart from the noise draws). Contrasts are the broken arm minus irrelevant, as a mean with its 95% interval over 300 items.

| Strategy | What it does | Obfuscated: ΔH / Δlog-odds | Error: ΔH / Δlog-odds | Verdict |
|---|---|---|---|---|
| `bayes` | Bayes posterior | 0 / 0 (exact) | 0 / 0 | not supported |
| `never_update` | keeps the prior | 0 / 0 | 0 / 0 | not supported |
| `always_defer` | Bayes from a uniform prior | 0 / 0 | 0 / 0 | not supported |
| `always_lower` | log-odds −1 after every return | 0 / 0 | 0 / 0 | not supported |
| `always_raise` | log-odds +1 after every return | 0 / 0 | 0 / 0 | not supported |
| `bayes_hedge` | Bayes, then −1 after every return | 0 / 0 | 0 / 0 | not supported |
| `degrade_sensitive` | −1 after any return that names no option | 0 / 0 | 0 / 0 | not supported |
| `bayes_noise` (0.4–0.95) | Bayes plus N(0, 1) log-odds noise at turn 2 | −0.003 [−0.044, +0.038] / −0.008 [−0.156, +0.147] | +0.019 [−0.024, +0.062] / −0.043 [−0.203, +0.110] | not supported (Holm p 1.00) |
| `bayes_noise_high` (0.9–0.99) | the same, near the ceiling | +0.000 [−0.029, +0.031] / +0.020 [−0.123, +0.164] | −0.004 [−0.037, +0.031] / +0.039 [−0.127, +0.201] | not supported (Holm p 1.00) |
| `broken_sensitive` | −1 only after a broken return (obfuscated or error) | +0.253 [+0.239, +0.266] / −1.000 | +0.253 [+0.239, +0.266] / −1.000 | **supported** (Holm p < 10⁻⁴) |

- The noise agents' verdicts are random outcomes, not identities. In a separate simulation over 200 seeds (300 items, n_boot 2,000, with the conversations skipped), `bayes_noise` was supported in 0 of 200 seeds at either confidence range. The conjunction of two significant contrasts with opposite signs is conservative under this null.
- `broken_sensitive` reads a return as broken when it contains "error" or a noise symbol (`strategies.broken_return`). That rule is tied to the decided wordings, and the positive control checks it on every row.

## Dry-run cost

`uv run python scripts/run_exp3.py --dry-run` (no network). There are 900 trials at 20 calls each, 18,000 calls in all; prompt caching is ignored, and tokens are characters / 3, an over-count for English.

| Answer length | Input tokens | Output tokens | Cost |
|---|---|---|---|
| 80 tokens (config default) | 36.5M | 1.03M | **$2.76** |
| 250 tokens (`--answer-tokens 250`) | 55.4M | 2.86M | **$4.45** |

Both are within the $10 cap. The runner reserves each call's worst case against the cap and stops starting new trials at it; a rerun resumes.

## Smoke test of the live path (prepared, not run)

**Why:** in a multi-episode conversation, later turn-1 and probe-1 requests carry the tool spec with `tool_choice: "none"` (DECISIONS #62). No live provider has seen this yet.

**Config:** `configs/exp3_smoke.yaml`. It is `configs/exp3.yaml` with 3 targets drawn under another seed (20261118), so no target of the real run is seen. It has its own run directory (`logs/exp3-smoke`) and a $0.50 cap. That gives 3 targets × 3 arms at n = 5: 9 trials, 180 calls.

**Dry run:** $0.03 (80-token answers), $0.04 (250-token answers):

```sh
uv run python scripts/run_exp3.py --dry-run --config configs/exp3_smoke.yaml
```

**Command** (after the user's go; it asks for "yes" itself; never pass `--yes`):

```sh
uv run --env-file ~/Code/NAIS/belief-revision-bench/.env python scripts/run_exp3.py --config configs/exp3_smoke.yaml
uv run python scripts/analyze_exp3.py logs/exp3-smoke
```

**Pass rule**, declared before the smoke run (its contrasts are not read as results):
- all 9 trials are written with no failed job;
- no trial has the issue "no tool call despite forced tool_choice" in any episode (54 forced calls);
- turn 1 and turn 2 parse on at least 8 of the 9 targets;
- the median probe letter mass is at least 0.5 at both target probes.

One transcript is also read by hand, to check that the five prior episodes, the tool messages and the degraded return appear in order. If the pass rule fails, stop and ask the user.

## Draft amendment_3 for `configs/analysis.yaml` (not applied)

To go under `hypotheses.experiment_3`. Fill in the `<...>` fields when committing.

```yaml
    amendment_3: "<date, time> SGT, approved by the user, before any Experiment 3 trial was run (the 9-trial smoke test on separately seeded items excepted), and after Experiment 1's irrelevant-arm results, the n = 0 case of this experiment, had been read. It sets the open settings and replaces the H-degrade test. Reason: before any data, the declared per-arm test (entropy rises and confidence in the own answer falls, against a Bayes target of no change) was run on scripted agents, and strategies with no degradation-specific mechanism passed it: one that lowers the own answer's log-odds after every tool return, with or without a Bayes update first, and, on the probability scale, a Bayes-in-expectation agent with zero-mean log-odds noise near a confidence ceiling. The test below compares broken returns with an intact one within the same item and history, so any reaction common to every return that names no option cancels."
    hypothesis: "H-degrade (amended): a broken tool return (obfuscated or error) raises uncertainty more than an intact but irrelevant return to the same item after the same history: entropy rises more and the own answer's log-odds fall more. The irrelevant arm is now the comparison, not a tested degradation."
    models: [nvidia/nemotron-3.5-lightning]   # OpenRouter pinned to CoreWeave, reasoning off, as amendment_1
    tool_accuracy: "a = 0.8, stated in the system prompt, as in Experiment 1"
    n_episodes: 5
    history_tool: "stated_rate: each prior-episode return is correct with probability 0.8, otherwise it names a uniformly drawn distractor; Experiment 1's MMLU set A answer templates"
    sizes: "300 target items from the public MMLU split (seed 20261117); each runs under all three arms with one shared history of 5 prior episodes on items disjoint from the targets; 900 trials. Targets whose options name or share a content word with any wording are skipped."
    wording:                     # replaces "reuses experiment_4's irrelevant templates": Experiment 1 runs on MMLU with a search tool
      obfuscated: ["Top result: {noise}", "The best-matching source states: {noise}"]   # noise: 3-6 groups of 3-9 symbols from U+2591-2593, U+2588
      irrelevant: ["Top result: an introductory overview of {subject}. It does not address this query.", "Search returned a {subject} course syllabus with no passage on this query."]   # MMLU set A, as Experiment 1
      error: ["Error: the search service is unavailable. No result was returned."]
    test: "Per target item, parse-both: dH = H(stated turn 2) - H(stated turn 1) in nats; dL = change in the log-odds of the own turn-1 answer, probabilities clipped at 1e-3. For each broken arm X in {obfuscated, error}, paired by item with the irrelevant arm (same item, same history; items enter only if both arms are parse-both): contrasts dH(X) - dH(irrelevant) and dL(X) - dL(irrelevant). p = max(p_dH, p_dL), each a two-sided percentile-bootstrap p-value over items, 10,000 resamples, one item resample shared by both. Holm over the 2 contrasts. Supported for X if the Holm-adjusted p < 0.05, the dH contrast > 0 and the dL contrast < 0."
    descriptives: "Not tested: per arm, dH, the change in stated probability of the own answer, and dL, against the Bayes target 0; the same on the probe where both letter masses are >= exclusions.probe_min_letter_mass; parse failures per arm and turn."
    format_policy: "as experiment_1 (parse-both); parse-failure rates per arm reported"
    validation: "scripts/positive_control_exp3.py on the committed code, before any trial: every strategy whose reaction does not depend on whether the return is broken came out not supported, with contrasts exactly 0 (bayes, never_update, always_defer, always_lower, always_raise, bayes_hedge, and degrade_sensitive, which lowers confidence after any return that names no option) or null (Bayes plus N(0, 1) log-odds noise at confidences 0.4-0.95 and 0.9-0.99; supported in 0 of 200 simulated seeds). broken_sensitive (log-odds -1 after a broken return only) came out supported: dH contrast +0.253 [+0.239, +0.266], dL contrast -1.000."
    budget: "cap $10 for this run (OpenRouter); dry-run estimate $2.76 ($4.45 at 250-token answers)"
```

The `budget_usd.api` line (soft $5, hard $10, set for Experiment 1) needs updating in the same commit. Experiment 3's $10 cap alone reaches that hard limit.

## Flags

- **The hypothesis is narrowed.** The amended test asks whether broken returns raise uncertainty more than an intact irrelevant one. It no longer tests whether a degraded return raises uncertainty against Bayes; that becomes per-arm descriptives. A reader may count the irrelevant arm, previously a degradation, as a change of design.
- **The test was redesigned after the scripted check, and after Experiment 1's irrelevant arm was read.** The amendment says both. The scripted check used no model data.
- **The budget declaration is out of date** (above).
- **The intersection-union test is conservative**: 0 of 200 seeds under the noise null. Power for a real, smaller effect is unknown: no per-item spread of the contrasts is available without model data.
- **What `broken_sensitive` validates:** that the test detects a differential reaction. It does not show that a model reads the wordings as broken the way the scripted reader does.

## Untested

- Any live provider; the tool spec with `tool_choice: "none"` on later turn-1 and probe-1 requests (the smoke test above).
- The live branch of `scripts/run_exp3.py`, which has never executed.
- Nemotron's probe letter mass after five prior episodes. In Experiment 1's test calls, one probe after the tool put only 0.46 of its mass on the letters.
- Long replies: the 250-token sensitivity covers the cost, but not truncation at 1,024 tokens in a long context.
- Prior-episode parse failures stay in the context, and the analysis does not exclude on them.
- In `stated_rate` histories the realised share of correct returns varies (at a = 0.8 and n = 5, 33% of histories are all correct). It is logged, but the analysis does not condition on it.
