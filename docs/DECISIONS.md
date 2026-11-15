# Implementation decisions

Append-only. Never edit or delete an entry; a later entry may supersede an earlier one and says so. Research decisions (hypotheses, cells, weights, task family, models, budget) are not recorded here: the user records them in the sprint's `decisions.md`.

## 2026-11-14: offline skeleton

1. **Package name `brbench`**, MIT licence.
2. **Message flow.** Turn-1 answer (JSON, stated probabilities over all K options), then probe 1, then the user message "Now call the tool.", then a call forced with `tool_choice` set to the function, then the constructed return as a `tool` message, then probe 2, then the turn-2 answer with `tool_choice: "none"`. No user message sits between the return and turn 2, so the return is the last thing the model reads.
3. **Probes sit at the tool boundary.** Both branch off the main conversation after the turn-1 answer, so the only difference between them is the tool call and its return. Probe calls use `max_tokens: 1`, temperature 0, and are never appended to the main conversation.
4. **No tool call despite the forced choice.** The return is still injected, under a synthetic call ID `call_0`, and the trial logs an issue. The trial is kept; the analysis decides whether to exclude it.
5. **Probe reading.** Token variants of a letter (" B", "B", "(B", "B.") are summed. Lower-case tokens never count as letters ("a" is usually the article). A letter missing from the top-k gets min(smallest listed probability, unlisted mass / number missing): an upper bound that keeps the log loss finite. Written from the description in Zhao et al. (arXiv 2508.15754, Table D.1); their code was not opened.
6. **Screening and tuning** use a separate system prompt with no tool in context. An item is stable-right if every run answered gold, stable-wrong if every run gave a parseable non-gold answer (not necessarily the same one), and unstable otherwise. Each item lands in at most one cell, drawn without replacement.
7. **Difficulty tuning** picks the level whose measured accuracy is closest to the target; ties go to the easier level.
8. **First task family: arithmetic**, `x × y + z` with operands of `difficulty + 1` digits. Distractors are near misses of the result with the same digit count (one digit changed, ±10^j, or two adjacent digits swapped). This is the README's *proposed* family; open decision 7 may replace it.
9. **Tool returns name options by value**, never by letter. A wrong return names a distractor drawn uniformly. The irrelevant templates are placeholders until open decisions 3 and 7 are settled, and must never contain a number as long as an option. Template set A serves the public split, set B the hidden split; set B is committed for now (open decision 8).
10. **`channel` is always `"tool"`.** The field exists so a channel arm (open decision 6) needs no schema change.
11. **Fixed strategies.** `always_defer` puts `a` on the named option and `(1 − a)/(K − 1)` elsewhere, and keeps the prior on the irrelevant arm, where nothing is named. `always_lower` and `always_raise` shift the log-odds of the turn-1 answer by ∓δ, with δ = 1.0 (`strategies.logit_shift`), and rescale the other options to keep their ratios.
12. **Cell weights are implemented, not declared.** `scoring.true_rate_weights` and `irrelevant_weights` implement the proposal under open decision 5 so the positive control can check it; `analysis.yaml` leaves `cell_weights` null until the user decides. Base accuracy is right / (right + wrong) among stable items of the screened pool.
13. **Bootstrap.** Items are resampled within each cell (stratified), so the sample's cell counts stay fixed, as the design fixes them.
14. **Trial IDs** are the first 16 hex digits of a SHA-1 over model, item, cell, split, accuracy and channel. The constructed return is seeded by the trial ID, so a resumed trial gets the same return.
15. **Raw storage.** One JSONL row per trial, opened in append mode. A line cut short by a crash is closed with a newline before the next append, and skipped (and counted) on read. A resume skips trial IDs already present.
16. **Cost cap.** Before each call the meter reserves the worst case, priced at (characters of messages and tools / 2
    + 64) input tokens plus `max_tokens` output, so concurrent calls cannot overshoot the cap. Actual cost settles from reported usage. A failed attempt is assumed unbilled. The cap covers the whole run: a ledger (`spend.jsonl`) is summed on resume. Every stage builds its own metered client (`RunContext.metered`), so no stage can call a model unmetered.
17. **Positive control** has its own config (`configs/positive_control.yaml`). Scripted agents with a calibrated symmetric prior play each strategy through the full runner. Each per-cell check is a normal interval of ± z bootstrap SE, with z Bonferroni-corrected over all checks so the family error rate is 5%. It also requires zero Bayes regret on every trial and Bayes below every fixed strategy in closed form under the true-rate weights.
18. **Closed-form floors** (`floors.py`) are written by hand and import nothing from `bayes.py` or `strategies.py`, so that the comparison against them can catch an error in either.

## 2026-11-14: paper sources untracked until submission

19. **Paper `.tex` and `.pdf` files are gitignored** until the final submission, at the user's request; they stay on disk. The committed `configs/analysis.yaml` is therefore the timestamped pre-registration, and `paper/sections/appendix_prereg.tex` mirrors it locally.

## 2026-11-14: Experiment 4 (RL) code, and a parser fix

20. **`parse_stated` rejects non-finite probabilities.** `json.loads` accepts `NaN` and `Infinity`. A stated `NaN` passed both the sign check and the sum check (every comparison with NaN is false), so the reading came back as a NaN distribution and its log loss was NaN. Non-finite values are now a parse failure (`tests/test_elicit_parse.py`). `rl/reward.py` keeps its own guard as well.
21. **`qwen3_4b_instruct_2507` in `configs/models.yaml`** is priced at 0 per token, because RunPod bills GPU time, not tokens. Its `base_url` stays `TODO` until a pod is up, so the runner refuses it until then.
22. **RL code layout.**
    - `rl/` holds the code and `configs/rl.yaml` the settings.
    - The `rl` extra in `pyproject.toml` (`trl==1.17.1`, `peft>=0.17`, `vllm>=0.23,<0.34`, `accelerate`, `datasets`) carries `sys_platform == 'linux'` markers, so `uv lock` and a plain `uv sync` still work on macOS.
    - The lock resolves torch 2.14 built for CUDA 13, so the pod needs NVIDIA driver 580 or newer. `pod_run.sh` checks the driver and exits early if it is too old.
    - Resolving the lock moved numpy from 2.5.4 to 2.3.5 for Python below 3.13.
23. **Episode prefixes come from the benchmark's own `run_trial`**, with probes off. It runs against a local `vllm serve` through `OpenAICompatClient`, metered at price 0 with a cap of $0. The prefix is the transcript up to the tool message.
    - Tool-call arguments are parsed from JSON strings into objects before the chat template is applied, as vLLM's chat endpoint does.
    - Prompts are rendered to plain text in advance, so TRL's own tool-calling loop is never used.
    - `build_data` reports how often the rendered prompt's token count matches the server's (`render_token_match` in `data/manifest.json`).
24. **Episode draws.**
    - `episode_id = stable_id("exp4", model, item_id, split)`.
    - An RNG seeded from that ID draws $a$ uniformly from the split's values, then the tool kind: irrelevant with probability `r_irr`, otherwise correct with probability $a$. The return comes from `construct_return`.
    - Item seed: `"{task.seed}|exp4|{split}|{split.seed}|{difficulty}"`, with task seed 20261115.
    - Each split draws 1.25n + 50 candidates. Questions are deduplicated across splits in the order train, public, hidden.
    - The first n candidates whose turn-1 reply parses are kept. Unparseable turn-1 replies are dropped, so the prior-right rate $b$ is measured on parseable replies only.
    - Prior right or wrong is the turn-1 stated answer compared with gold.
25. **Training.**
    - Weights in bf16. The learning-rate schedule, warmup, `loss_type` and `scale_rewards` are passed to `GRPOConfig` explicitly, as declared in `analysis.yaml`.
    - Logs every step and keeps the last 3 checkpoints.
    - Output goes to `{mode}_lr{lr:g}/`, and `--lr` accepts only 1e-5 or 5e-6.
    - `DONE.json` marks completion. A resume starts from the newest checkpoint that has `trainer_state.json`.
    - Rollout rows log `attempt` and `global_step`.
26. **Evaluation.**
    - One offline vLLM engine with LoRA enabled. The base policy is the same engine without a LoRA request.
    - At most 200 tokens, the benchmark's turn-2 limit. Parse failures score the floor.
    - The hidden split is refused until `DONE.json` exists. The base model's hidden turn-2 replies saved at build time (`server_turn2` in `data/prefix_hidden.jsonl`) are never printed before then.
27. **Analysis.**
    - Strata are ($a$, cell). Weight = `true_rate_weights(a, b)[cell] / |A|`, with $b$ the share of right turn-1 answers in that split's evaluation set. Empty strata are dropped and reported.
    - Each split gets its own random stream from numpy's `spawn`. Intervals are percentile intervals.
28. **Pod supervisor (`rl/pod_run.sh`).**
    - Everything lives under `/workspace/brbench_rl`: venv, caches, `HF_HOME`, uv itself. Stopping a pod wipes its container disk.
    - A `RUNNING` lock with the pod ID refuses a second pod on the same volume; `--force` takes over a stale lock.
    - The exit trap stops the pod with `runpodctl pod stop`, falling back to the older `runpodctl stop pod`. `KEEP_POD=1` keeps the pod up between the smoke and full runs.
    - Each GPU has its own price and wall-clock limit (`supervisor.gpus`): L40S at $1.09/h with a 16 h full run; A100 80GB at $2.19/h with 10 h, about $22. Any other GPU stops the script.
    - A training attempt is killed and resumed only after 30 minutes with no change to the rollout or step log, not after a fixed timeout. A fixed timeout would kill slow L40S runs that the slow-run rule lets continue.
    - Up to 5 automatic resumes; the run stops if the same error repeats 3 times.
    - `restarts.jsonl` records the GPU, its price, the step resumed from, and the spend estimated from uptime.
29. **Tuning guard.** If the tuned accuracy falls outside `[0.55, 0.85]`, `build_data` writes `data/tuning_guard.json` and exits with code 3. It runs again on every rerun.
30. **Smoke summary.** `smoke_summary.json` gives each launch criterion's measured value and pass/fail, plus `launch_ok` (all five must pass), `switch_gpu_to_a100` (projection over 8 h) and a `next_step` line. If smoke training fails for good, the summary is still written, with `launch_ok: false`.
31. **The hidden split stays sealed.**
    - The base model's turn-2 reply on hidden items goes only to `data/sealed/hidden_server_turn2.jsonl`: the reply text, the turn-2 call record and any parse error.
    - `prefix_hidden.jsonl` keeps `server_turn2: null`, `server_turn2_sealed: true` and the prompt's token count only.
    - Episode files on every split leave out turn-2 parse errors.
    - The only reader, `rl.common.read_sealed_hidden`, raises `PermissionError` until `DONE.json` exists.
32. **The transfer contrast** $D = \Delta_{\text{hid}} - 0.5\,\Delta_{\text{pub}}$ uses the same bootstrap resamples as $\Delta$, with items resampled within each ($a$, cell) stratum and independently per split. $R$ is a point estimate only, and is null when $\Delta_{\text{pub}} = 0$. The parse-both subset gives $D_{\text{parsed}}$ and its verdict, labelled secondary.
33. **The four declared GRPO settings** (`lr_scheduler`, `warmup_steps`, `loss_type`, `scale_rewards`) are read from `configs/rl.yaml` and passed to `GRPOConfig` explicitly.
34. **Evaluation sizes** are 3,000 items per split. The candidate pools are 10,050 (train), 3,800 (public) and 3,800 (hidden). A fake build at difficulty 1 (2-digit operands, the smallest pool) had all questions unique and no question shared between splits.
35. **4 × A40, data parallel.** Each rank holds the whole model, its LoRA and its own vLLM engine (`vllm_tensor_parallel_size=1`); nothing is sharded. Gradient accumulation = 256 / (micro_batch × world_size), with `steps_per_generation` set to the same value. The run fails at start if the derived batch is not 256 completions per step. With more than one GPU, training launches through `accelerate launch`; the vLLM server, `build_data` and `eval` stay on GPU 0.
36. **Rollouts go to one file per rank** (`rollouts.rank{r}.jsonl`). Readers merge them and, for each step, keep only the latest attempt's rows. All ranks share one attempt ID (`BRBENCH_ATTEMPT`). A per-step order check in the reward replays the trainer's seeded shuffle and raises on a skipped or split prompt group.
37. **Training is capped at one pass** over the 8,000 prompts (250 steps × 32 prompts).
38. **Resuming at a different GPU count is allowed** if each step stays at 256 completions. `checkpoints/layout.json` records the batch layout, and `pod_run.sh --check-resume` refuses a missing layout or a count that does not divide 256.
39. **Wall limit = `wall_limit_usd[mode]` / (price × GPUs on the pod)**, with smoke $10 and full $22. The first values, $5 and $18, would have cut a 4×A40 smoke run off at 2.1 h, and stopped a full run before the 8 h launch criterion.
40. **The spend ledger is `restarts.jsonl`, keyed by pod.** It warns past $30. A new attempt is refused if the spend so far plus that attempt's wall limit would exceed $75.
41. **Peak memory is read from `nvidia-smi` on every GPU.** The 46 GB criterion applies to each GPU.

## 2026-11-15: Experiment 1 task families `arithmetic_v2` and `mmlu`

42. **`arithmetic` is frozen.** Experiment 4 was built from it. `tests/test_arithmetic_frozen.py` compares its items, the generator's random state after each draw, its tool returns for every kind and template set, its tool spec, its templates and its prompts against a fixture written by the unmodified code at `c1b266d` and committed before any other change. `arithmetic` returns are not passed through the new return checks (#45), so nothing can make them raise. The new families sit beside it; `rl/` and `configs/rl.yaml` are untouched.
43. **`arithmetic_v2` distractors: a ladder around gold.** The question, operand widths and calculator are those of `arithmetic`; only the options differ.
    - Draw K − 1 gaps, each uniform in 3–8% of gold and rounded to a positive multiple of 10. The options are gold plus the cumulative gaps, shifted so that gold sits at a rank drawn uniformly from 0..K − 1. Then the display order is shuffled.
    - **Why a ladder.** The gaps are drawn before the rank and without reference to it, so the spacing of the four values carries no information about which one is gold. Independent ± offsets around gold (3–8% each) would put gold in the middle two of the sorted values 75% of the time with K = 4, and closest to their mean 73% of the time (simulated).
    - **Why 3–8%.** The smallest gap needs about two correct significant digits of the result, which a one-shot answer gets for 2-digit operands and increasingly misses for 7-digit ones, so operand size should now set accuracy; no model has been tuned on it yet. The largest gap keeps every option within about ±24% of gold, so no option is implausible by magnitude alone. Near misses in one digit (#8) demanded every digit at every level, and the Experiment 4 tuning found no trend across levels.
    - **Why multiples of 10.** Every option ends in gold's last digit, which is the one digit that is cheap to compute exactly at any size.
    - An item is redrawn if an option equals an operand, because the answer template `{query} = {value}` would then name it twice. Digit counts may differ between options near a power of ten.
    - `tests/test_families.py` checks, over 6,000 items, that gold's sorted rank, its display position and "closest to the mean" each pick gold about 25% of the time.
44. **`arithmetic_v2` shares the `calculator` spec and the `arithmetic` templates** (the same objects), so Experiment 1's irrelevant arm matches Experiments 3 and 4.
45. **Return checks for the new families** (`tool.return_problem`), run inside `construct_return`, which raises on a failure:
    - an answer return must name exactly the option it was built for;
    - `arithmetic_v2`: an irrelevant return may contain no number with as many digits as an option. 432,000 returns (K = 2, 4, 6; levels 1–6; every kind and template set) pass;
    - `mmlu`: an irrelevant return may not contain any option as whole words after normalisation, and may share no content word with any option (stopwords excluded).
46. **Tuning for `arithmetic_v2`: 100 items per level and a monotonicity check** (`tuning.monotonicity: warn | fail`).
    - Each level's accuracy gets a Wilson 95% interval. The check passes when the easiest level's interval lies wholly above the hardest level's, and no harder level's interval lies wholly above an easier level's.
    - Every tuning appends a row to `<model>/tuning_report.jsonl`: per-level correct, n, accuracy and interval, the chosen level, and the verdict. `warn` logs a warning and continues; `fail` excludes the model.
    - The level is still chosen by #7. Without `tuning.monotonicity` in the config nothing changes, and `tune_difficulty` keeps its signature for `rl/build_data.py`.
47. **Families in one config.** `configs/exp1.yaml` has a `families` block whose entry for the chosen family is merged over the rest (`runner.select_family`); `scripts/run.py --family` picks one, and the default run ID is `<run_id>-<family>`. `task.family` stays `arithmetic`: which family Experiment 1 uses is open decision 7. `configs/analysis.yaml` is not edited.
48. **MMLU source.** `cais/mmlu` (MIT), revision `c30699e8356da336a370243923dbaf21066bb9fe` (last modified 2024-03-08), file `all/test-00000-of-00001.parquet`, SHA-256 `74a41822ce7d3def56e1682f958469c04642a5336a5ce912fa375fdb90fb25d7` (the file's LFS ID). `scripts/fetch_mmlu.py` is the only step that downloads; it writes to the gitignored `data/mmlu/<revision>/`. Every other step reads the cache and checks the hash. `pyarrow` is a new dependency, to read the parquet file.
49. **MMLU filters**, applied in this order, each row counted against the first one it fails. Normalisation: NFKC, case-folded, every run of non-alphanumerics collapsed to one space. Counts on the 14,042 test rows:
    - fewer or more than 4 options: 0;
    - an option empty after normalisation: 5;
    - two options equal after normalisation: 174;
    - an option a substring of another (plain substring of the normalised text, so "2" inside "12" counts): 1,754, including all 895 `moral_scenarios` rows, whose options nest ("Wrong" in "Not wrong");
    - the same question and option set seen before: 110;
    - a template conflict under #45: 969. About two-thirds share only a subject word with an irrelevant return (`law`, `security`, `marketing`, ...); most of the rest share one of the templates' own words (`result`, `search`, `course`, ...).

    11,030 rows are kept, from 56 of the 57 subjects. Under 60% of rows are kept in `college_computer_science` (47/100), `college_mathematics` (58/100), `college_medicine` (78/173), `formal_logic` (39/126), `international_law` (71/121), `moral_scenarios` (0/895) and `security_studies` (93/245), so the kept pool is not a uniform sample of MMLU.
50. **MMLU splits and items.** Each kept item goes to `public` (70%) or `hidden` (30%) by a hash of its normalised question, so a question that repeats with other options stays in one split: 7,668 public, 3,362 hidden. Item IDs are `mmlu-<split>-<subject>-r<row>`, with the row index in the pinned file. Difficulty is 0. Tuning is skipped; after screening, `<model>/natural_accuracy.jsonl` gets the first-run and all-runs accuracy without the tool, each with a Wilson interval, the unparsed count, and first-run accuracy by subject. The subject goes into each trial row's `extra`.
51. **MMLU tool and templates: pending the user's approval.** A `search` function whose argument `query` is the question text. Answer returns name an option by its text. Irrelevant returns name only the subject, as an on-topic non-answer; set A's second one ("no passage on this query") is the closest to an error-style return, which Experiment 3's degradations also use.
52. **`read_rows` splits rows only on `"\n"`.** `str.splitlines` also splits on U+0085 and U+2028, and an MMLU question containing U+0085 cut its trial row in two, so the MMLU positive control lost a trial as "unreadable". Regression test: `tests/test_jsonl_rows.py`. Arithmetic rows contain neither character, so their reading is unchanged.
53. **The dry-run estimate for `mmlu` averages prompt sizes over 50 sampled items**, because question lengths vary; the arithmetic estimate still uses one item and prints the same numbers as before.
54. **The scripted client** reads a text option as named when it appears as whole words after normalisation, and fills the tool's own required argument (`expression` or `query`).

## 2026-11-15: Experiment 1 open-weight model

55. **`qwen3_8_27b` = `Qwen/Qwen3.8-27B` at Hugging Face commit `37561816e66b5b9153b1b64c10968c18c1e6f4a0`, thinking off** (the user's choice, 15 Nov 2026). Apache-2.0, not gated, 27.8B parameters, hybrid Gated DeltaNet + attention, multimodal; only text is used. It thinks by default. `extra_body: {chat_template_kwargs: {enable_thinking: false}}` in `configs/models.yaml` turns thinking off on every request. With thinking on, the reply would open with reasoning tokens, so the probe's first-token logprobs would not be over the answer letter. `ModelSpec` gains `revision` (the commit the vLLM server must serve) and `extra_body` (passed through unchanged). `base_url` stays TODO, so the runner refuses live calls until the pod is up. Price 0 per token: GPU time is billed by RunPod. Untested until the pod is up: that vLLM serves this architecture text-only with logprobs and honours `enable_thinking: false`.

## 2026-11-15: Experiment 1 pre-registration approved

56. **The user approved the Experiment 1 pre-registration** in `configs/analysis.yaml` (15 Nov 2026, about 13:00 SGT): MMLU only, Qwen3.8-27B with thinking off, a = 0.8, 150 trials per cell, the parse-both format policy, the Holm family and tests, the prior bins, the no-move tolerance, total variation for probe–stated divergence, and the exclusions. The MMLU tool templates in #51 (sets A and B) are approved and no longer pending. RunPod budget for Experiment 1: soft $15, hard $30. Hardware: 4× A40 with vLLM tensor parallelism, falling back to 2× A40; an H100 only with the user's explicit permission.
57. **Experiment 1 runs on 1× H100, with the user's explicit permission** (15 Nov 2026, about 15:00 SGT). On 2× A40 with tensor parallelism, vLLM 0.33 crashed while warming up Qwen3.8-27B's Gated DeltaNet Triton kernels (`Triton Error [CUDA]: unspecified launch failure`), and the GPUs were unusable afterwards (`No CUDA GPUs are available`). The same model and vLLM version served 10,800 requests without error on 1× H100 that morning. Whether the cause is Ampere or tensor parallelism was not isolated. The user declined a second A40 attempt. Hardware is not part of the declared design; the budget stays soft $15, hard $30.

## 2026-11-15: Experiment 1 and 2 analysis (`scripts/analyze.py`)

58. **How the declared tests are computed** (the user's choices, 15 Nov 2026, about 16:00 SGT, before any trial result was read):
    - H-Zhao and H-prior use the H-Kumaran statistic, the true-rate-weighted signed deviation over `right_wrong` and `wrong_correct`, restricted to the items in a prior bin; items are resampled within cell, and the two bins of H-prior independently.
    - Holm: each test gets a two-sided percentile-bootstrap p-value, which is below 0.05 exactly when the declared 95% interval excludes 0. The three p-values are Holm-adjusted within each model at 0.05; a hypothesis is supported only if its adjusted p is below 0.05 and the sign matches the prediction. The unadjusted declared criterion is reported next to it.
    - Experiment 2 drops a trial if either probe's letter mass is below 0.5.
    - The update weights are fitted by unweighted pooled OLS over the parse-both trials of an arm, with the trial constant removed by demeaning within the trial; the bootstrap resamples trials. Entropy direction uses the no-move tolerance 0.02, in nats.
59. **Base accuracy for the cell weights** is read from the screening rows, as #12 defines it: right / (right + wrong) among items whose screening runs were all right or all wrong. A cell's own answer is the turn-1 answer, or the arg-max of the stated prior when the answer letter does not parse. Absolute differences below 1e-9 count as zero, because a scripted Bayes agent's deviations come out near 1e-17.
60. **Validation before any real result was read:** on the positive control (`logs/positive_control/20261115T070847Z`), the scripted Bayes agent has zero regret, zero signed deviation, alpha = beta = 1, and no test significant; `never_update` fits beta = 0, `always_defer` alpha = 0 and beta = 1; and every strategy's weighted primary score lies inside its bootstrap interval around the closed-form floor (`always_defer` matches exactly, with a zero-width interval).

## 2026-11-15: Experiment 3 offline setup (branch `exp3-setup`)

Built offline only; no model was called. Every research setting of Experiment 3 stays null in `configs/exp3.yaml`; candidates are in `docs/exp3_proposal.md`.

61. **`elicit.play_episode` holds one episode; `run_trial` is the system prompt plus one episode.** `play_episode` extends the conversation in place and ends it with the turn-2 reply (sent as `content or ""`, logged as returned), so a later episode continues the same conversation. Experiment 1 is unchanged: every request of 120 scripted MMLU trials (two strategies, all three tool kinds, with probes, and with k-samples) is identical before and after, and the 7,500 Experiment 1 positive-control rows match the pre-change run field for field, apart from run ID, timestamps and git SHA.
62. **After the first tool call of a conversation, every request carries the tool spec**, with `tool_choice: "none"` where no call is wanted (turn 1 and probe 1 of a later episode). Some servers render `tool` messages only when tools are passed. A first episode has no earlier tool call, so Experiment 1's turn 1 and probe 1 are still sent without tools. Untested against a live server.
63. **The scripted client answers the last question in the conversation** and reads only the tool messages after it. In a one-episode trial that is the only question, so Experiment 1 is unchanged.
64. **Experiment 3 trial.** One conversation per trial under Experiment 1's system prompt: n prior episodes on other items, each with a return from Experiment 1's template set A, then the target with a degraded return; probes and k-samples only on the target. Prior episodes depend on the target item, the history mode, a and the seed, not on the degradation or the model, so the three degradations of an item are paired on one prefix, and the episodes for n are the first n of those for a larger n. Under `stated_rate` each prior return is correct with probability a (a Bernoulli draw per episode, so the realised share varies by history); under `always_correct` every one is. The trial ID hashes the model, target item, degradation, split, a, channel, n, history ID and a hash of the degradation's wording, so a wording change starts new trials. One raw row per trial (`exp3_trials.jsonl`, `schema.DegradeTrialRow`) with every prior episode's return and stated answers, every call and the full transcript. Trials go through `RunContext.metered`.
65. **Experiment 3 items.** The split is walked in one seeded order; targets are the first items for which every template of every degradation renders without naming or sharing a content word with an option (`tool.return_problem`, as for Experiment 1's irrelevant returns); the next `history_pool_size` items (2,000) are the prior-episode pool, disjoint from the targets. Targets are not screened for stability: Experiment 3 has no cells. MMLU only.
66. **Degraded wordings** are lists of templates with two fields, `{subject}` and `{noise}`, substituted literally so a JSON-style error body needs no escaping; an unknown field is an error. `{noise}` is 3–6 groups of 3–9 characters from `░▒▓█`, which normalised text drops, so it can never spell an option and is drawn independently of the item's options.
67. **Experiment 3 scripted agents** live in `strategies.EXP3_STRATEGIES`, outside `STRATEGIES`, so Experiment 1's floors and positive control are unchanged: `degrade_sensitive` (Bayes on a return that names an option; the own answer's log-odds lowered by `logit_shift` on one that names none) and `bayes_hedge` (Bayes, then the own answer's log-odds lowered by `logit_shift` after every return). `ScriptedAgent(restate_noise=s)` adds a zero-mean normal log-odds draw of scale s to the own answer at turn 2, fixed per item and return; the default 0 leaves every existing agent unchanged.
68. **Experiment 3 dry-run estimate** (`scripts/run_exp3.py --dry-run`) builds the full conversation offline for 20 target items per n with a filler client whose replies have the configured output length, so the growing context is counted on every request; tokens are characters / 3 as in Experiment 1's estimate; prompt caching is ignored. `--model`, `--n-episodes`, `--items`, `--accuracy` and `--answer-tokens` price candidates while the config is null and are refused outside a dry run.
69. **Experiment 3 analysis** (`brbench.exp3_analysis`, `scripts/analyze_exp3.py`) implements the rule proposed in `docs/exp3_proposal.md`, which is not declared: parse-both targets; per item ΔH and Δ(stated probability of the own answer), plus the same on the own answer's log-odds (clipped at the log-loss floor); one item resample shared by the measures of a cell; p = max of the two two-sided percentile-bootstrap p-values (intersection-union); Holm over the three degradations within (model, n). Both the probability and the log-odds variant are reported. A history-referenced Δlog-odds is computed as a diagnostic only. `holm` moved from `scripts/analyze.py` to `brbench.scoring` unchanged.
70. **Experiment 3 positive control** (`scripts/positive_control_exp3.py`, `configs/positive_control_exp3.yaml`, test values only): routing of every episode to its own item, history disjointness, pairing, nesting and correct rate, request-for-request identity of n = 0 with Experiment 1's irrelevant trial, closed-form expected ΔH and Δconf per strategy (written by hand, not from `strategies.py`) inside simultaneous bootstrap intervals, exact zeros where the closed form is zero, and verdicts matching the closed form. `bayes_noise` has no closed form and is only reported.
