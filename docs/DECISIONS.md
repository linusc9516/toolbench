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
