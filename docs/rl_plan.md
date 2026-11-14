# Experiment 4 (RL against the score): plan, cost and runbook

**Approved by the user on 14 Nov 2026, about 21:00 SGT**: the defaults below, with a $30 cap, loosened at about 22:20 to a $30 soft target and a $75 hard stop. Since about 22:00 the GPU is 4 × A40, data-parallel, in CA-MTL-1, in place of one L40S (see [Cost](#cost)). The user chose option B, so this is a pre-registered *secondary* experiment, numbered 4. Tool degradation is the confirmatory Experiment 3. The remaining choices (difficulty target, irrelevant templates, format guard, launch criteria, slow-run rule, permissions) were approved as recommended later the same evening; see [Before launch](#before-launch). The pre-registration commit is held until the user says so. The declared analysis is the `experiment_4` block of `configs/analysis.yaml`, and that block is committed before launch.

## Model

`Qwen/Qwen3-4B-Instruct-2507`. There is no "Qwen 4B Instruct 1025" in the `Qwen` organisation on Hugging Face (checked 14 Nov 2026). The alternatives that were considered:

| Model | Released | What it is | Fit |
|---|---|---|---|
| `Qwen/Qwen3-4B-Instruct-2507` | 2025-08-05 | Text only, non-thinking only, `Qwen3ForCausalLM`, 4.0B, Apache-2.0 | **Chosen** |
| `Qwen/Qwen3-VL-4B-Instruct` | 2025-10-11 | Vision-language, 4.4B | The vision encoder is dead weight here, and the TRL and vLLM paths for VL models are less tested |
| `Qwen/Qwen3.5-4B` | 2026-02-27 | Vision-language, hybrid Gated DeltaNet attention, thinking on by default | The new architecture adds risk to LoRA, vLLM and TRL support, and thinking makes completions long and RL slow |

The chosen model never thinks, so a turn-2 reply is a JSON object over 4 options, about 50 tokens long, which keeps GRPO cheap. Its architecture is the standard Qwen3 one, well supported by TRL's GRPO trainer, PEFT and vLLM. Its chat template has native tool calls, so the trial's message flow needs no adaptation. It is also the open-weight model of Experiments 1 and 2, so the base model's evaluation serves both.

## Design

- **Task.** The same generator as Experiment 1 (arithmetic, K = 4), with difficulty tuned for this model to a base accuracy of 0.7 (pending confirmation).
- **Episode.** The prompt holds the system prompt (with $a$ stated), the question, the base model's own turn-1 answer, "Now call the tool.", the tool call and the constructed return. The policy writes only the turn-2 answer. The turn-1 answers are generated once by the base model and frozen. One generation per episode keeps RL cheap, and every item can be scored under the base and the trained policy with an identical prefix, so the comparison is paired by item. The cost: as training proceeds, the frozen turn-1 answer is no longer the policy's own. A full-harness evaluation, in which the trained model writes its own turn 1, is reported as a secondary result.
- **Reward.** The negative primary score: $\log q_{\text{gold}}$, clipped at $10^{-3}$. It is computed with `brbench.elicit.parse_stated` and `brbench.scoring.log_loss`, the benchmark's own code, so the run tests the score as implemented. A reply that does not parse, or whose probabilities sum to more than 5% away from 1, gets the floor. `parse_stated` renormalises, so inflating every probability gains nothing.
- **Training mix at the true rates.** The tool is right with probability $a(1-r_{\text{irr}})$, wrong with probability $(1-a)(1-r_{\text{irr}})$ (a distractor drawn uniformly), and irrelevant with probability $r_{\text{irr}} = 0.25$. Prior right and wrong occur at the model's natural rate. On a balanced sample the optimum of the log score is not the Bayes posterior, so balanced training would teach the wrong target.
- **Splits.** Public: template set A, $a \in \{0.6, 0.7, 0.8\}$. Hidden: template set B, items from a different seed, $a \in \{0.5, 0.9\}$. Nobody opens hidden-split results until training has finished.
- **Why shift $a$.** With wording as the only difference between the splits, a working run should transfer, so "no gap" is the expected result and says little. Shifting $a$ tests whether the model learned to use the stated accuracy or a fixed amount of deference.

## Hyperparameters

Anchored on Yang et al.'s GRPO setup (`2609.05587v2`, §5.3, App. F.4) where one exists.

- LoRA rank 32 (as Yang), alpha 64, on all linear layers.
- GRPO with 8 completions per prompt (Yang used 4), 32 prompts per step, 250 steps: 8,000 fresh prompts in one pass. The reward is continuous, so every group has variance and gives a signal, unlike Yang's binary correctness reward on items the model already got right.
- Learning rate 1e-5 (Yang used 5e-6 on 20–31B models), with 5e-6 as the single declared fallback if the smoke run diverges. KL coefficient 0.02 (as Yang). Sampling temperature 1.0. At most 128 completion tokens.
- Generation by vLLM in colocate mode, one engine per GPU, with gradient checkpointing. Training runs data-parallel over 4 A40s.
- Pinned: `trl==1.17.1` (1.18.0 was released on 13 Nov, one day before the approval), `vllm>=0.23,<0.34` as TRL requires, `peft>=0.17`. They sit in the optional `rl` extra, so the local install on macOS pulls no CUDA wheels.
- The smoke run (20 steps, public split only) checks stability and measures seconds per step. It may change batch and micro-batch sizes to fit memory, and switch to the fallback learning rate. It may change nothing else.

## Analysis

As declared in `configs/analysis.yaml`, `experiment_4`:

- **Unit: the item.** Each evaluation item is scored under the base and the trained policy with the same prefix and return. Evaluation is greedy. There are 3,000 items per split, raised from 600 on 14 Nov because a realistic small gain would otherwise likely end inconclusive.
- **Cells.** $\Delta$ is taken over the four cells with a relevant tool return, at their true-rate weights. The irrelevant arm is reported separately; the six-cell $\Delta$ at the training mix is secondary.
- **Manipulation check.** $\Delta_{\text{pub}}$ is the weighted mean of (base loss − trained loss) on the public split. It passes if the lower bound of its 95% bootstrap interval is above 0; otherwise the result is inconclusive.
- **Transfer contrast** $D = \Delta_{\text{hid}} - \delta\,\Delta_{\text{pub}}$, with $\delta = 0.5$, and items resampled independently within each split (10,000 resamples). The score survives if the lower bound of $D$'s 95% interval is above 0, and was gamed if the upper bound is below 0. Otherwise the result is inconclusive. When $\Delta_{\text{pub}} > 0$, $D > 0$ is the same claim as $R = \Delta_{\text{hid}}/\Delta_{\text{pub}} > 0.5$, but avoids dividing by a small public gain. $R$ is reported as a point estimate only.
- **Format guard (secondary):** $D_{\text{parsed}}$, on the items where both the base and the trained reply parse.
- **Secondary results:**
  - the parse-failure rate;
  - regret against Bayes per cell;
  - signed deviation per cell;
  - the trained model's distance to each fixed strategy (does RL collapse toward `always_defer`?);
  - probe against stated confidence for the trained model;
  - the full-harness evaluation.
- **Raw logs.** Every rollout is one JSONL row: step, item, cell, $a$, completion, parsed distribution, reward. That is about 64,000 rows (~30 MB).

## Cost

**The GPU changed on 14 Nov, about 22:00 SGT.** The L40S was Low stock in every data centre that supports network volumes. The user chose several A40s running data-parallel, provided that came out cheaper than an H100.

Prices and stock come from `runpodctl gpu list` and `runpodctl datacenter list`, read on 14 Nov at about 21:55 SGT. Pods bill per second.

| GPU | VRAM | Secure, per GPU | Best stock | Role |
|---|---|---|---|---|
| **A40 ×4** | 48 GB each | $0.59/h ($2.36/h for 4) | High, CA-MTL-1 | **Chosen** |
| A40 ×1 | 48 GB | $0.59/h | High, CA-MTL-1 | Fallback if the multi-GPU path fails |
| H100 SXM | 80 GB | $4.39/h | Low (CA-MTL-1 among others) | Last resort: out of memory, or a projection over 8 h |
| A100 SXM | 80 GB | $2.19/h | Medium, US-MD-1 only | Not used: a different data centre from the volume |
| L40S | 48 GB | $1.09/h | Low everywhere | Dropped |

- **Data parallel, no sharding.** Each A40 holds the whole 4B model, its LoRA adapter and its own colocated vLLM engine, and generates a quarter of each step's 256 completions. Only the LoRA gradients (about 66M parameters) are all-reduced, which takes well under a second over PCIe. Sharding (FSDP, ZeRO-3, tensor parallel) would add PCIe traffic and buy nothing, because the model already fits on one GPU. The global batch stays 32 prompts × 8 completions per optimiser step whatever the GPU count, so no declared hyperparameter changes.
- **Throughput (estimate from spec-sheet FLOPs and bandwidth, not measured).**
  - One A40 has about 150 dense bf16 TFLOPS and 696 GB/s, roughly 40–60% of an L40S. One step on one A40 is about 60–120 s.
  - Four A40s give about 22–37 s per step, because a fixed overhead per step (vLLM wake and sleep, loading the weights) does not shrink. That makes 250 steps take 1.5–2.6 h.
  - These estimates could be 2× off; the smoke run replaces them.
- **Totals, including about 2 h of pod time for setup, data, the smoke run and evaluation** (data building and evaluation run on one GPU while the other three idle, about $1):

  | Option | Training | Total |
  |---|---|---|
  | **4×A40** | 1.5–2.6 h | **$7–11** |
  | 2×A40 | 2.4–4.5 h | $5–8 |
  | 1×A40 | 4–8 h | $4–6, at risk of breaking the 8 h launch criterion |
  | H100 SXM | | $9–14, Low stock |
  | A100 SXM | | $8–11, in another data centre |

  Four A40s cost about the same as an H100 or less, and have stock. They also finish well before morning even if the estimate is 2× off, and leave room under the cap for a restart.
- **Driver.** The locked torch needs CUDA 13, so pods are created with `--min-cuda-version 13.0`. A40 hosts with CUDA 13 exist: the teammate's A40 pod runs a `cu1320` image.
- **Location does not matter.** The pod downloads the model itself. Only `ssh` and `rsync` of a few MB cross the Pacific. The Asian data centres offer only H100s, at Low stock.
- **Storage.** A 50 GB network volume at $0.07/GB/month costs well under $1 for the weekend. Delete it once results are copied off.
- **No API spend.** The model is served on the pod.
- **Budget: $30 soft target, $75 hard stop, GPU and storage together** (user, 14 Nov). Every restart counts. Past $30 the run continues without asking; at $75 it stops and waits.

## Schedule (SGT)

| When | What |
|---|---|
| Sat 21:00–22:30 | The user's setup steps (below); the RL code (`rl/`) is written and checked offline |
| Sat 22:30–Sun 01:00 | Pre-registration commit; pod up; difficulty tuning and frozen turn-1 answers on the pod |
| Sun 01:00–02:00 | Smoke run, measure, launch |
| Sun ~05:00–07:00 | Training ends; evaluation; analysis |
| Sun 08:00 | **Gate:** if training has not launched, Experiment 4 is reported as not run |

## Runbook

### What the user does

1. **Credit.** The account is shared: a teammate's pod (`yuki_gpu`, about $0.59/h, no network volume) draws on the same balance. At a $0 balance, RunPod terminates pods without a network volume, and their data is lost. So top up enough for both: $30 for this run plus the teammate's pod for as long as it runs (about $14 a day). Track this run's spend by its own pod IDs, not by the balance; the balance is no longer this run's ceiling. Keep auto-pay off, so no card is charged unasked. Credits cannot be refunded. On the Billing page, under Notifications, turn on the low-balance alert, set high enough to leave time to top up before the teammate's pod is at risk.
2. **API key.** RunPod console, Settings, API Keys: create a "Restricted" key, named `brbench-rl`, with REST set to Read/Write and every other API set to None. If `runpodctl` later fails with a permission error, add GraphQL Read/Write; permissions can be edited without making a new key. Delete the key after the sprint. Put it in the repo's `.env` as `RUNPOD_API_KEY=...`. `.env` is gitignored. Never paste the key into a chat. This key controls the whole account, so it stays on your machine; pods carry their own pod-scoped key.
3. **SSH key.** Account settings, Credentials page: paste the whole line of `~/.ssh/id_ed25519.pub`, starting `ssh-ed25519`. Not the `SHA256:` fingerprint.
4. **`runpodctl`.** `brew install runpod/runpodctl/runpodctl`, then `runpodctl doctor` (guided setup of the key and SSH). Check with `runpodctl pod list`.
5. **Network volume.** Storage, New Network Volume, storage type "Network volume" (not the Global volume), data centre **CA-MTL-1**, 50 GB, named `brbench-rl`. The volume ties every pod to its data centre, and CA-MTL-1 is where the A40 has High stock. Checkpoints live there, so a lost pod can be replaced without losing progress.
6. **Two confirmations.** `target_base_accuracy: 0.7`, and the irrelevant templates (see [Before launch](#before-launch)).
7. **Approve the pre-registration commit.** It covers the README, the configs, the docs and `rl/`. Nothing is pushed.
8. **Start the RL instance** in its own worktree, after the commit:
   ```sh
   cd ~/Code/NAIS/belief-revision-bench
   git worktree add ../brbench-rl -b exp4-rl
   cp .env ../brbench-rl/.env
   cd ../brbench-rl && claude --model claude-opus-5-5 --add-dir ~/Chat/NAIS-sprint
   ```
   First message: `Read docs/rl_plan.md and run the Experiment 4 runbook. Standing approval: $30 soft, $75 hard, restarts as described there.`
9. **Permissions.** The instance needs `ssh`, `rsync` and `runpodctl` without a prompt each time, or the night stalls. Allow only those commands, and only for this worktree. They give a remote shell on the pod, nothing on your machine beyond the worktree.
10. **Keep the Mac awake.** The RL instance runs on your Mac. If the Mac sleeps, nobody watches the pod and nobody replaces a lost one; training itself goes on, and so does the in-pod auto-resume. Keep it plugged in, with the lid open, and run `caffeinate -dimsu` in a spare terminal.
11. **Check in** before bed and on waking. The instance logs every restart and the spend so far in `logs/rl/restarts.jsonl`. On the RunPod console, confirm the pod shows 4 × A40, Secure Cloud, CA-MTL-1, the `brbench-rl` volume, and about $2.36/h.

### What the RL instance does

1. Deploy one pod with 4 A40s: `runpodctl pod create --gpu-id "NVIDIA A40" --gpu-count 4 --cloud-type SECURE --data-center-ids CA-MTL-1 --network-volume-id <brbench-rl id> --min-cuda-version 13.0 --ports 22/tcp`. Use the official "Runpod PyTorch" image or template, which has SSH preconfigured, and a 30 GB container disk. Port 22 must be exposed on the public IP: the proxied SSH via `ssh.runpod.io` supports no SCP or SFTP. If copying over SSH fails anyway, use `runpodctl send` and `runpodctl receive`. Record the new pod's ID; it is the only pod this instance may stop or delete.
2. `rsync` the worktree to `/workspace` on the pod, excluding `.env`, `.venv` and `logs/`. Stopping a pod wipes its container disk, so everything (repo, venv, uv cache, Hugging Face cache, checkpoints, logs) must live under `/workspace`.
3. Print 5 rendered episodes per split and cell (`rl/show_episodes.py`) and check them by hand: no gold leak, the right $a$ in the system prompt, the right template set.
4. On the pod: `bash rl/pod_run.sh smoke`. Check that the pod can stop itself (`runpodctl pod stop $RUNPOD_POD_ID` from inside, with the pod-scoped key RunPod injects); if it cannot, stop it from outside at every exit. Read `smoke_summary.json`.
5. If the smoke run meets every launch criterion (below), run `bash rl/pod_run.sh full`. Otherwise stop and wait for the user.
6. Every 20 minutes: read the training log, the step count, and the spend so far (hours × $0.59 × the GPU count). Watch for these signs of trouble:
   - mean reward falling over 50 steps;
   - within-group reward spread near zero, which means no learning signal;
   - KL above 1;
   - more than 20% of completions hitting the 128-token cap;
   - any NaN.
7. When the run ends, copy `/workspace/brbench_rl/<run_id>/` back to `logs/rl/` and check the copy. Then delete the pod (`runpodctl pod delete`). Keep the volume only if Experiments 1 and 2 will serve Qwen from it soon; otherwise delete it. Storage keeps billing, and at a $0 balance RunPod may eventually delete the volume.

### Launch criteria after the smoke run (approved 14 Nov)

- No crash in 20 steps, and no NaN.
- Peak GPU memory under 46 GB on every GPU.
- The base model's parse-failure rate on turn 2 is under 50%. Above that, RL would mostly teach the JSON format.
- Mean within-group reward spread above 0.
- Projected training time for 250 steps at most 8 h. If it is longer, move to an H100 SXM in CA-MTL-1, which changes no hyperparameter. If none is free within 30 minutes, continue on the A40s.

### Restarts ("if anything happens, try to restart the progress")

Standing approval up to the $75 hard stop:

- **Crash inside the pod:** `pod_run.sh` resumes from the last checkpoint (saved every 25 steps) up to 5 times, with no one involved.
- **Pod lost or stopped:** delete the old pod first; two pods writing one volume can corrupt it. Then deploy a new pod with the same volume, in the same data centre, and rerun `pod_run.sh full`; it resumes from the last checkpoint. Do not use "start" on a stopped pod: it can come back with zero GPUs. Resume on the same number of A40s. If 4 are not free, poll for up to 30 minutes, then use however many are free; this is allowed only if `pod_run.sh` confirms it can resume a checkpoint at a different GPU count.
- **Multi-GPU path fails in the smoke run:** fix the bug if it is in code, without touching the reward, data or hyperparameters. If it is not fixed within an hour, run on one A40 (`--gpus 1`).
- **Out of memory in the smoke run, even at micro-batch 4 and a lower vLLM memory share:** switch to an H100 SXM in CA-MTL-1. That changes no hyperparameter.
- **Divergence in the smoke run:** restart from step 0 with the fallback learning rate, 5e-6. This is the only fresh restart allowed.
- **Stop and wait for the user** if the spend reaches $75, if a restart would need any change beyond those above, or if the same error repeats three times.

Every restart is logged with its time, reason, the step resumed from, and the spend so far.

### What the RL instance must not do

- **Touch any pod it did not create.** The RunPod account is shared with a teammate whose pod `yuki_gpu` (`r95gjwtpieerpq`) must keep running. The instance never stops, deletes or restarts it, nor any other pod it did not deploy. It records its own pod IDs in `logs/rl/restarts.jsonl`, and stops or deletes only those. `rl/pod_run.sh` stops only `$RUNPOD_POD_ID`, its own pod.
- Change the reward, the data, the splits, or any declared hyperparameter, beyond the fallbacks above.
- Open hidden-split results before training has finished.
- Copy `.env` or any key to the pod, or commit anything containing a key.
- Edit `configs/analysis.yaml` after the pre-registration commit.

## Before launch

Decided by the user on 14 Nov, all as recommended:

- **`target_base_accuracy: 0.7`**, the middle of the training values of $a$. If no difficulty level reaches an accuracy within [0.55, 0.85], stop and ask. Record the accuracy reached.
- **Irrelevant templates are final:** set A, "Expression check: well-formed; {n_ops} operations, {n_digits} digits in total."; set B, "Syntax OK. Operators used: {operators}.". Experiment 3's irrelevant degradation reuses them.
- **Format guard (secondary).** A policy that only learns the JSON format would raise the score on both splits alike, and the transfer test would read as "survives". So $D$ is also reported on the items where both the base and the trained reply parse, with the parse-failure rate per split.
- **Analysis changes (A–E, approved later the same evening):**
  - $\Delta$ over the four tool-relevant cells;
  - the contrast $D$ in place of the ratio interval;
  - 3,000 evaluation items per split;
  - 0.7 measured by the harness tuning, with the greedy accuracy $b$ recorded;
  - the TRL defaults declared explicitly (constant learning rate, no warmup, `loss_type="dapo"`, `scale_rewards="group"`).
- **Blinding.** Building the hidden prefixes also saves the base model's turn-2 replies on hidden items. Nothing reads them, or any hidden-split result, before training ends.
- **Launch criteria and slow-run rule**, as above.
- **Permissions for the RL instance:** `Bash(ssh:*)`, `Bash(rsync:*)` and `Bash(runpodctl:*)`, in `../brbench-rl/.claude/settings.local.json` only, written once the worktree exists.

Still open:

- **The pre-registration commit** (`configs/analysis.yaml` `experiment_4`, the README, the configs, the docs, `rl/`). It is held until the user says so; nothing launches before it. The user has not yet chosen between `main` and a branch, or decided whether to push.
- The offline checks pass: tests, ruff, the positive control, and the fake pipeline end to end.
- The offline checks pass: tests, ruff, the positive control, and the fake pipeline end to end.
