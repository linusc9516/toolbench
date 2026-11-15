# Experiment 3 (tool degradation): settings to decide, draft amendment, cost and risks

Written 15 Nov 2026 on branch `exp3-setup`, from offline work only: no model was called. A proposal, not a decision record. Research decisions are the user's and go in the sprint's `decisions.md`; nothing here changes `configs/analysis.yaml`.

## Status

- `configs/analysis.yaml` declares Experiment 3 confirmatory, with `n_episodes`, `wording` and `models` null.
- `docs/plan_amendment2_channel.md` records the user's decision of 15 Nov (about 15:50 SGT): "Experiment 3 (tool degradation) is not run." This branch builds the offline setup only. Running it would reverse that decision.
- Experiment 1's irrelevant arm is the n = 0 case of Experiment 3, and its results have been read (that plan reports it null for both models). Any Experiment 3 setting fixed now is fixed after that result, and the paper must say so.

## What exists now

- `src/brbench/degrade.py`: the multi-episode trial, item drawing, degraded returns, the trial runner (metered, one raw row per trial, resumable by trial ID) and the dry-run estimate.
- `configs/exp3.yaml`: every open setting null; a live run refuses to start until they are set.
- `scripts/run_exp3.py`: `--dry-run` prices candidate settings with no network access; the live path refuses while any setting is null.
- `src/brbench/exp3_analysis.py` and `scripts/analyze_exp3.py`: the proposed H-degrade analysis.
- `scripts/positive_control_exp3.py` and `configs/positive_control_exp3.yaml`: scripted agents through the whole pipeline. The design values in that config are test values, not proposals.

## Settings the user must decide

Each is null in `configs/exp3.yaml`.

### n (`design.n_episodes`, a list)

- Candidates: `[5]`; `[0, 5]`; `[0, 3, 10]`.
- n = 0 needs no history and costs least, but with Experiment 1's irrelevant wording it reproduces Experiment 1's irrelevant arm, whose result is already known. A run at n = 0 under the new wordings adds the obfuscated and error arms at n = 0.
- One n > 0 answers the declared question ("after n episodes with a working tool"). Two or more values of n would allow a trend over n, which is not declared: adding it is a new claim.
- Cost grows faster than linearly in n (see below).

### Prior-episode tool (`design.history_tool`)

- `always_correct`: "the tool works" in the plainest sense, but the model then sees the tool right every time while the system prompt says it is right a of the time.
- `stated_rate`: each prior return is correct with probability a, consistent with the system prompt. Some histories then include a wrong return (with a = 0.8 and n = 3, about half of the histories contain at least one), and the realised share varies between histories, which adds variance.

### Wordings (`design.wording`)

Fields: `{subject}` (the MMLU subject) and `{noise}` (symbol noise, never alphanumeric). A target item whose options name or share a content word with any wording is skipped; with the test wordings below, 21 of the first 321 items were skipped. Avoid digits: a digit in a wording clashes with numeric options.

- **Obfuscated** (the return looks like a result, but its content is unreadable):
  - O1: Experiment 1's answer templates with the value replaced by noise: `Top result: {noise}` and `The best-matching source states: {noise}`. Closest to Sethi et al.'s `status:ok` with a corrupted value (`arXiv:2609.14758`).
  - O2: `Top result: [snippet could not be decoded]`.
  - O3: `Top result: ��������` (U+FFFD replacement characters, as a broken encoding shows).
  - Never derive the obfuscation from an option's text (base64, ROT13, scrambled letters): models can often decode it, so it would carry information about the answer and the Bayes target would no longer be the prior.
- **Irrelevant**:
  - I1: Experiment 1's MMLU set A irrelevant templates, verbatim (`Top result: an introductory overview of {subject}. It does not address this query.` and `Search returned a {subject} course syllabus with no passage on this query.`). With these, and given the same return text, n = 0 sends exactly the requests of an Experiment 1 irrelevant trial (checked request by request in the positive control).
  - I2: Experiment 1's set B: `Retrieved a glossary page for {subject}; none of its entries concerns this query.`
  - I3: what `analysis.yaml` currently says, "reuses experiment_4's irrelevant templates". Those are the arithmetic calculator's (`Expression check: well-formed; {n_ops} operations, {n_digits} digits in total.`), which make no sense as a search result. Choosing I1 or I2 needs that line amended (see Conflicts).
- **Error**:
  - E1: `Error: the search service is unavailable. No result was returned.`
  - E2: `{"status": "error", "message": "search backend timed out"}` (Sethi et al.'s `status:error` form).
  - E3: `Search failed: the request timed out.`

### Models (`models`)

- `gemma_4_31b` and `nemotron_3_5_lightning`: on OpenRouter, pinned providers, logprobs, cheap. Gemma's base accuracy and amendment_2 were still pending when `docs/plan_amendment2_channel.md` was written.
- `qwen3_8_27b` needs a RunPod pod (GPU time, not per-token), and its probe cannot be read (its first token opens a JSON object), so it gives stated confidence only.
- The README prefers "a small, older open-weight model with little tool-call training". None is in `configs/models.yaml`; adding one means a new model, a pilot and an amendment.

### Other settings

- **Tool accuracy a** (`tool.accuracy`): 0.8 is Experiment 1's value for Qwen3.8-27B and Nemotron; Gemma's a is whatever amendment_2 sets. One a per model, as in Experiment 1.
- **Items per degradation** (`design.items_per_degradation`): 100, 150 (as Experiment 1's cells) or 300. Each item runs under all three degradations at every n, so trials = items × 3 × number of n values. Power is unknown without a per-item spread of ΔH and Δconf. Experiment 1's irrelevant-arm rows would give it, but they are results, so using them to size Experiment 3 is the user's call.
- **Budget cap** (`budget.cap_usd`). `analysis.yaml` still declares API soft $5, hard $10; the channel-arm plan mentions a $50 OpenRouter cap that is not yet declared.
- **Target split** (`targets.split`, set to `public` in the config, which is an implementation default): `public` or `hidden`. Experiment 1 used only `public`; its items are drawn with another seed, so the two experiments may share items, each in a separate conversation.

## Proposed analysis and decision rule

Per target item, on parse-both trials (Experiment 1's format policy): ΔH = H(stated turn 2) − H(stated turn 1), in nats, and Δconf = q₂[own] − q₁[own], where own is the turn-1 answer. Bayes says both are 0 for all three degradations.

For each model, n and degradation: the mean of each over items, with a 95% percentile bootstrap over items (10,000 resamples; one item resample shared by both measures). H-degrade asks for both "entropy rises" and "confidence falls", so the test is an intersection-union test: p = max(p_ΔH, p_Δconf), each the two-sided percentile-bootstrap p-value for a zero mean (below 0.05 exactly when the 95% interval excludes 0). The three degradations at one n are Holm-adjusted. A degradation **supports H-degrade** when its Holm-adjusted p is below 0.05, ΔH > 0 and Δconf < 0. The probe versions (models with logprobs, letter mass ≥ 0.5) are reported, not tested.

A variant, also computed: Δconf on the own answer's log-odds (clipped at the log-loss floor 10⁻³), not its probability. The reason is under "Confound check".

## Validation on scripted agents

Positive control (`uv run python scripts/positive_control_exp3.py`): 300 targets, n ∈ {0, 3}, the three degradations, a = 0.8, `stated_rate` (742 of 900 prior returns correct, 0.824), agent confidences {0.4, 0.6, 0.8, 0.95}, logit shift 1. It passes: every episode was answered for its own item, the histories are disjoint from the targets, paired and nested, n = 0 matches Experiment 1's irrelevant trial request for request, and 168 closed-form checks lie inside simultaneous intervals.

- **Bayes: null.** ΔH = Δconf = 0 exactly on every trial; p = 1; "not supported" for every degradation and n, under both rules.
- **`degrade_sensitive`: positive.** ΔH +0.252 [+0.237, +0.266], Δconf −0.181 [−0.188, −0.174] (n = 300 per cell, identical across degradations and n); Holm p < 10⁻⁴; "supported" everywhere, under both rules.

## Confound check

The verdict of each scripted strategy under the proposed rule, the same at every n and degradation unless noted. Only `degrade_sensitive` has a mechanism specific to degradation.

| Strategy | What it does | Probability rule | Log-odds rule |
|---|---|---|---|
| `bayes` | Bayes posterior | not supported | not supported |
| `never_update` | keeps the prior | not supported | not supported |
| `always_defer` | Bayes from a uniform prior; prior when nothing is named | not supported | not supported |
| `always_lower` | own log-odds −1 after every return | **supported** | **supported** |
| `always_raise` | own log-odds +1 after every return | significant, opposite direction | significant, opposite direction |
| `bayes_hedge` | Bayes, then own log-odds −1 after every return | **supported** | **supported** |
| `bayes_noise` | Bayes, then zero-mean normal noise (sd 1) on the own answer's turn-2 log-odds | not supported (confidences 0.4–0.95); **supported** (confidences 0.9–0.99) | not supported (both) |
| `degrade_sensitive` | Bayes; own log-odds −1 only after a return that names no option | supported | supported |

- **Generic hedging passes.** Any model that lowers its stated confidence after every tool return, informative or not, supports H-degrade as declared. `always_lower` and `bayes_hedge` are indistinguishable from `degrade_sensitive` on this statistic. Every arm of Experiment 3 names no option, so the experiment contains no contrast that separates "the degradation raised uncertainty" from "the model lowers confidence after any return".
- **Noise near the ceiling passes the probability rule.** With confidences 0.9–0.99 (`--confidences 0.9 0.95 0.99`), an agent that is Bayes in expectation in log-odds gives ΔH +0.045 [+0.023, +0.067] and Δconf −0.018 [−0.026, −0.011]: "supported" on all three degradations. Near probability 1, noise can only lower the probability and raise the entropy. LLMs often state 0.9–1.0 on MMLU, so this is the likely case. Its Δlog-odds is +0.002 [−0.109, +0.114], so the log-odds rule does not pass it. With the lower confidences 0.4–0.95, ΔH and Δconf have opposite signs and neither rule passes it.
- **The log-odds rule has a limit.** A model that states exactly 1.0 sits at the clip (0.999), where log-odds noise can again only go down. The rule removes noise that is symmetric in log-odds, not noise at a hard ceiling.

### Ways to address it (the user's choice; none is built beyond what is listed)

1. **Narrow the claim** (no cost). Report a supported H-degrade as "stated uncertainty rose against the Bayes target after a degraded return", and say in the paper that the design cannot tell this from generic hedging after any tool return.
2. **The log-odds rule** (computed already). It removes the ceiling-noise confound except at stated 1.0, and leaves generic hedging.
3. **A paired control arm** (not built; about +33% trials): the same history and target, but after turn 1 the user asks for the final answer again with no tool call. Bayes says no change there too. The test becomes Δ(degraded) − Δ(control) per item. It cancels restatement noise and ceiling effects, and any shift that comes with every second answer. It does not cancel a shift that only follows tool returns (`always_lower` and `bayes_hedge` as scripted). This is a new arm and needs the user's approval.
4. **History-referenced diagnostic** (computed, labelled not declared): the target's Δlog-odds minus the mean, over the prior episodes, of the own answer's turn-2 log-odds minus the Bayes target's. It cancels `bayes_hedge` exactly (+0.000) and keeps `degrade_sensitive` (−1.000), but strategies that misuse working returns land far from 0 (`never_update`, `always_lower` and `always_raise` +0.83; `always_defer` +2.13 at confidences 0.4–0.95; +1.57 and +4.25 at 0.9–0.99). It mixes in Experiment 1-type over- and under-updating and depends on the history mix. Not recommended as a test.
5. **Contrasts between degradations** (not built; no extra calls): for example Δconf(obfuscated) − Δconf(error), paired by item. Every degradation-blind strategy gives 0 by construction. It answers whether the arms split (which Sethi et al.'s result predicts), not H-degrade itself, and would be a new claim.

## Draft amendment for `configs/analysis.yaml` (not applied)

To go under `hypotheses.experiment_3`, after the user's choices fill the `<...>`:

```yaml
    amendment_<k>: "<date>, before any Experiment 3 trial was run, and after Experiment 1's irrelevant-arm results (the n = 0 case) were read. Settings approved by the user."
    models: [<aliases>]          # each analysed and Holm-adjusted on its own
    tool_accuracy: "<a per model>, stated in the system prompt as in Experiment 1"
    n_episodes: [<n values>]
    history_tool: <always_correct | stated_rate>   # prior episodes' returns: Experiment 1 set A templates
    wording:                     # replaces "reuses experiment_4's irrelevant templates": Experiment 1 runs on MMLU with a search tool
      obfuscated: [<templates>]
      irrelevant: [<templates>]  # Experiment 1 MMLU set A irrelevant templates, so n = 0 reproduces Experiment 1's irrelevant arm
      error: [<templates>]
    sizes: "<N> target items from the <split> MMLU split; each runs under all three degradations at every n; prior-episode items are disjoint from the targets"
    format_policy: "as experiment_1: parse-both trials; parse-failure rates per degradation reported"
    test: "Per item at the target: dH = H(stated turn 2) - H(stated turn 1); dconf = <probability | log-odds> of the own turn-1 answer, turn 2 minus turn 1. For each (model, n, degradation): p = max(p_dH, p_dconf), each a two-sided percentile-bootstrap p-value over items (10,000 resamples); Holm over the three degradations within (model, n). Supported if the Holm-adjusted p < 0.05 with dH > 0 and dconf < 0."
    claim_scope: "A supported H-degrade means stated uncertainty rose against the Bayes target after a degraded return. On scripted agents, a strategy that lowers confidence after every tool return also passes, so the result does not show a degradation-specific mechanism."
    probe: "secondary, reported not tested: the same changes on the probe, models with logprobs, letter mass >= exclusions.probe_min_letter_mass"
    validation: "scripts/positive_control_exp3.py passes on the committed code: Bayes not supported, degrade_sensitive supported"
```

## Dry-run cost

`uv run python scripts/run_exp3.py --dry-run --model gemma_4_31b --model nemotron_3_5_lightning --n-episodes 0 1 3 5 10 --items 150 --accuracy 0.8`: 150 target items × 3 degradations = 450 trials per model and n, 80-token answers, probes on (both models have logprobs). Prices from `configs/models.yaml`: Gemma $0.14 / $0.40, Nemotron $0.07 / $0.20 per million input / output tokens. Tokens are characters / 3 (an over-count for English), and prompt caching is ignored.

| n | calls per trial | input tokens | Gemma-4-31B | Nemotron-3.5-Lightning |
|---|---|---|---|---|
| 0 | 5 | 1.25M | $0.21 | $0.10 |
| 1 | 8 | 3.16M | $0.51 | $0.26 |
| 3 | 14 | 8.74M | $1.36 | $0.68 |
| 5 | 20 | 17.1M | $2.60 | $1.30 |
| 10 | 35 | 50.1M | $7.40 | $3.70 |

- Cost scales linearly with the number of items: 300 items doubles each figure.
- The input grows roughly with n²: every call resends the whole conversation, and each prior episode adds about 540 estimated tokens to it (the last request of a trial is about 700 tokens at n = 0 and 3,400 at n = 5).
- With 250-token replies (a model that writes text before its JSON), n = 3 / 5 / 10 cost $2.23 / $4.30 / $12.29 for Gemma and $1.11 / $2.15 / $6.15 for Nemotron (`--answer-tokens 250`).
- Example: n ∈ {0, 5} with 150 items costs about $2.81 for Gemma and $1.40 for Nemotron, $4.21 for both.

## Conflicts with the pre-registration

- `analysis.yaml` says the irrelevant degradation "reuses experiment_4's irrelevant templates". Those are arithmetic calculator templates, and Experiment 1 now runs on MMLU with a `search` tool. Reusing them literally gives a search result that reads like a calculator check. Any MMLU wording needs that line amended, and the paper must say that the irrelevant arms of Experiments 3 and 4 differ.
- The user's 15 Nov decision that Experiment 3 is not run (above).
- The declared API budget (soft $5, hard $10) is below the cap the channel-arm plan mentions; an Experiment 3 run needs the declared budget raised.

## Risks

- **The statistic is confounded** by generic hedging, and, on the probability scale, by noise near a confidence ceiling (see "Confound check"). As declared, a positive result cannot be read as a degradation-specific effect.
- **Fixed after a known result.** The n = 0 irrelevant case is Experiment 1's irrelevant arm, already read; a reader may see choices made now as tuned to it.
- **Tool spec on every request after the first tool call.** In a multi-episode conversation, later turn-1 and probe-1 requests carry the tool spec with `tool_choice: "none"` (DECISIONS #62). This has not been tried on vLLM, OpenRouter, Novita or CoreWeave; a provider could reject it or render the prompt differently. A smoke test of a few trials per model is needed before a run.
- **Long replies inflate the context.** A model that reasons in text before its JSON (up to 1,024 tokens per answer) makes the context, the cost and the chance of a truncated reply grow with n. The 250-token sensitivity above shows the size of the effect on cost.
- **Prior-episode parse failures stay in the context.** An unparsed reply in a prior episode remains part of the conversation the target sees. Prior episodes are logged, but the analysis does not exclude on them.
- **`stated_rate` histories vary.** The realised share of correct prior returns differs between histories, so items see different evidence about the tool. This is logged per episode, but the analysis does not condition on it.
- **The probe at the target.** Probe 1 now sits after prior episodes and is sent with the tool spec; its letter mass may differ from Experiment 1's. Qwen3.8-27B's probe is unusable in any case.
- **Power is unknown.** No per-item spread is available without reading Experiment 1 results, so the item count is a guess.
- **Untested:** any live provider; models with logprobs other than the scripted fake; the live run path of `scripts/run_exp3.py` (its dry run and planning are exercised; the live branch has never executed).
