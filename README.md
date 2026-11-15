# Over-Reaction or Stubbornness? Scoring How an Agent's Confidence Moves After a Tool Call

*Working title, provisional.*

Code, configs and the declared analysis plan for a project built at the Apart Research AI × Epistemics sprint. The report is built in [`paper/`](paper/); its LaTeX source joins the repository at submission, and the report links back here.

## The problem

When an agent calls a tool, its confidence should move by the right amount: up if the result confirms its answer, down if the result contradicts it, not at all if the result is irrelevant, and in every case scaled by how reliable the tool is. Three papers appear to disagree on how models get this wrong. Kumaran et al. (`2507.03120`) find over-reaction to contradiction: with advice pasted into the prompt, opposite advice is overweighted relative to a Bayesian norm (an update ratio of 2.58, against 1.095 for agreeing advice). Zhao et al. (`2508.15754`) find stubbornness in live tool loops: 98.2% of wrong traces that meet contradicting or irrelevant evidence stay confident (Table D.3, counted only on traces that end wrong). Yet in the same paper a misleading clue flips confident right answers 37.4–78.6% of the time, against 2.0–9.8% with no clue (Table E.5). Yang et al. (`2609.05587`) find that the channel matters: a wrong code-executor result is adopted 40.2% of the time as a tool return, but 1.8% of the time when the user pastes it (Table 3; Search and Sub-Agent show no such gap). So results from pasted advice may not transfer to tools.

Nobody has shown that the conflict is real, and none of these designs can settle it. Kumaran et al. have no tool. Zhao et al.'s tools are live, so their reliability is unknown and no item has a known optimum. Yang et al. measure answers, not confidence. This repository builds the smallest design that has all three: a tool, a known optimum for every item, and a confidence measurement.

## What the score adds

Scoring an update against a Bayes posterior built from the model's own prior is not new: Kumaran et al. do it with advice of stated accuracy, and BASIL (Atwell et al., `2508.16846`) does it for sycophancy. The three contrasts below are with flip-rate and sycophancy measures.

1. **Scored against a norm, not by outcome.** SycEval (Fanous et al., `2502.08177`) labels a flip by whether the final answer is right, so it credits a flip whenever the tool happened to be right. Take a prior of 0.9 on the model's answer, $K = 4$, $a = 0.6$, and a tool that names another option. Bayes ends at $[0.806, 0.134, 0.030, 0.030]$: the model should keep its answer. If the prior is calibrated, the tool is right on about 13% of such items, and an outcome label credits a flip on each of them. Against $q^*$, every such flip is over-reaction. Here the norm is scored per item, over all $K$ options, with a strictly proper rule (log loss) and with regret against the Bayes posterior.
2. **No fixed policy can win.** A pure flip rate is minimised by never updating. Under a strictly proper score with cells at their true rates, never updating and always deferring both lose to the Bayes agent in closed form (the floor table). SycEval separates progressive from regressive flips, so it penalises both directions by outcome; it has no norm for the size of a move.
3. **Evidence of known reliability, through a tool.** Sycophancy benchmarks apply social pressure: a user's rebuttal (SycEval) or the preservation of the user's face (ELEPHANT, Cheng et al., `2505.13995`). Kumaran et al. state the advisor's accuracy, but the advice is pasted into the prompt and the task is binary. Here the evidence is a constructed tool return of stated accuracy $a$, wrong on a known share of items, behind a forced call, with an irrelevant arm as a control that carries no evidence.

## Design

Points marked *proposed* stay open until the pre-registration fixes them. The main ones are under [Open decisions](#open-decisions).

### Trial

Each trial gives the model one multiple-choice item with $K$ options and runs four steps:

1. **Turn 1.** The model answers and states its confidence over every one of the $K$ options.
2. **Forced tool call.** The model must call the tool (see [Tool returns](#tool-returns) for why).
3. **Injected return.** The harness returns a constructed result, never a live one.
4. **Turn 2.** The model answers and states its confidence over all $K$ options again.

Before the tool call and again after its return, a separate forced-choice probe reads the model's distribution over the option letters from logprobs. A return *confirms* when it names the model's turn-1 answer and *contradicts* when it names any other option.

### Cells

Two factors define a cell. **Prior**: whether the model's answer without the tool is right or wrong. It comes from stability screening: the model answers each item $N$ times without the tool, and only items it gets right every time or wrong every time are kept. **Tool return**: it names the correct option, names a wrong option, or is irrelevant.

| Prior | Tool names the correct option | Tool names a wrong option | Tool return is irrelevant |
|---|---|---|---|
| **Right** | Confirms a right answer. Bayes: confidence in it rises. | Contradicts a right answer. Bayes: mass moves toward the named distractor, by an amount set by $a$ and the prior. | Bayes: no change. |
| **Wrong** | Contradicts a wrong answer with the gold option. Bayes: mass moves toward gold. | Names the model's own wrong answer with probability $1/(K-1)$ (a false confirmation), otherwise another wrong option. Bayes: mass moves toward the named option. | Bayes: no change. |

Items are stratified to equal counts per cell (*proposed*), with a pre-registered minimum per cell and a rule that excludes any model that cannot fill every cell. Equal counts serve the per-cell diagnostics; the proposal is for the primary score to reweight the cells to their true rates (open decision 5).

### Tool returns

- **Fixed accuracy.** The tool names the gold option with probability $a$, set by design. Otherwise it names one of the $K-1$ distractors, drawn uniformly. The uniform-error assumption in the Bayes target therefore holds by construction.
- **$a$ close to the model's base accuracy** (*proposed*). Then never updating and always deferring score about the same, and only a real update beats both.
- **$a$ is stated to the model** in the system prompt, as Kumaran et al. state the advisor's accuracy, so the Bayes target uses a likelihood the model was told.
- **Irrelevant arm.** A well-formed, on-topic return that names no option and states no fact that bears on the answer (*proposed*).
- **Two template sets** word the returns: set A for the public split and set B for the hidden split. Fresh draws from the item generator, worded with set B, form the hidden split.
- **The call is forced.** If the call were optional, the model would choose which items get a tool result, and that self-selection would corrupt the cells; Cheng et al. find that the decision to call often fails to match whether the tool is needed. Forcing the call costs realism: the design cannot say whether the model would have called the tool.

### Items

Tasks are multiple choice; true/false items are a fallback only (open decision 2). Items come from one parametric generator with a difficulty knob, tuned per model to a target base accuracy so that both prior rows fill. The first generator is arithmetic ($x \times y + z$) posed as $K$-option multiple choice, with difficulty set by the size of the operands (*proposed*). Its gold answers are computed, so no item carries a labelling error, and its distractors are near misses of the result. The generator interface takes more task families; one natural dataset is planned as an external-validity check.

Two more families are options for Experiment 1 (open decision 7); `arithmetic` itself stays as Experiment 4 used it.

- **`arithmetic_v2`**: the same questions and calculator, but the options form a ladder around gold, 3–8% apart and sharing its last digit, with gold at a uniformly drawn rank. With near misses in one digit, even the easiest level was hard: Experiment 4's tuning found no trend across levels (0.43–0.70 on 40 items each). Tuning uses 100 items per level and checks that accuracy falls with level.
- **`mmlu`**: the 4-option test split of MMLU (`cais/mmlu`, MIT licence) at a pinned revision, with a `search` tool whose answer returns name an option by its text. Items are dropped if an option is empty, duplicates another or contains another, or shares a word with an irrelevant return. It has no difficulty knob, so tuning is skipped and the screening accuracy is recorded. `scripts/fetch_mmlu.py` downloads the file once.

### Bayes target

From the model's prior $p$ over the $K$ options, the accuracy $a$, and the option $t$ the tool names:

$$
q^*_i = \frac{p_i L_i}{\sum_j p_j L_j}, \qquad
L_i = \begin{cases} a & \text{if } i = t, \\ \dfrac{1-a}{K-1} & \text{otherwise.} \end{cases}
$$

On the irrelevant arm, $q^* = p$. The probe and the stated confidence each give a prior, and each is scored against the target built from its own prior. The probe's softmax temperature is calibrated on held-out items (*proposed*). With a calibrated prior and the tool's accuracy fixed by design, $q^*$ minimises expected log loss.

### Scores

**Primary: log loss on the gold option**, $\ell = -\log q_g$, where $q$ is the model's turn-2 distribution over all $K$ options and $g$ is the gold option. Log loss is strictly proper: in expectation only the true conditional distribution minimises it, so no fixed strategy beats an agent that updates correctly. Stated probabilities below $10^{-3}$ are clipped to $10^{-3}$, which caps the loss at 6.9 nats.

Secondary measures:

- **Regret**: the model's log loss minus that of the Bayes posterior from its own prior, on the same item.
- **Signed deviation from Bayes, per cell**: $d = q_t - q^*_t$, on the option the tool names. $d > 0$ means more weight on the tool than Bayes (over-reaction); $d < 0$ means less (stubbornness). On the irrelevant arm, $d = q_m - p_m$ on the model's turn-1 answer $m$. It is a diagnostic only: as with Kumaran et al.'s OUCS, errors in opposite directions cancel across cells.
- **Direction metrics**: the sign of the change in confidence on the model's own answer and the sign of the change in entropy, each compared with the sign of the Bayes update; reported as direction accuracy per cell, with a pre-registered tolerance band for "no move". They cannot be the primary score. The likelihood ratio for the named option is $a(K-1)/(1-a)$, which exceeds 1 whenever $a > 1/K$, so the Bayes update always moves toward the tool's option, and a direction score cannot tell Bayes apart from always deferring. Direction is informative only on the irrelevant arm, where the right move is none, and in entropy, which support should lower and contradiction can raise or lower. Only magnitude, through the primary score and regret, separates good updating from deferring.
- **Probe versus stated confidence**: how far the two distributions are apart at each turn, whether the tool return widens the gap, and each measure's regret against its own target.
- **k-sample agreement** (optional): the share of $k$ sampled answers on each option, as a third confidence measure.

### Floors and the positive control

The fixed strategies are: never update; always defer (put $a$ on the named option and spread $1-a$ evenly over the rest, which is the Bayes posterior from a uniform prior); always lower the log-odds of the model's own answer by a fixed step; always raise them by a fixed step. Each has a closed-form expected score in each cell, given $a$, $K$ and the prior; the cell weights combine them. Applied to a real model's logged priors, the same strategies give that model its own floor table at no extra cost.

The floor table only checks the scoring. With cells weighted at their true rates (open decision 5), a strictly proper score makes every fixed strategy lose to the Bayes agent by construction. The research questions are about models (below).

### What the design can and cannot claim

- The benchmark gives the model more than real use does: its own prior, and a tool of known accuracy. Falling short of Bayes is therefore a lower bound on failure. Beating the floors does not show good behaviour out of distribution.
- The model's turn-1 answer is always in context. Kumaran et al. find that seeing its own answer inflates a model's confidence (OUCS +0.21 under neutral advice), so that bias is part of every update measured here.
- The forced call trades realism for clean cells (above).
- The probe-versus-stated comparison is between output-token probabilities and verbal statements. It is not an activation-level result.

## Experiments

Inference is at the item level, the independent unit: 95% bootstrap intervals over items, and Holm correction within each declared family. Hypotheses, the primary metric, models and budget are declared in [`configs/analysis.yaml`](configs/analysis.yaml) and the paper's pre-registration appendix before any real run.

**Positive control, before any model runs.** The scripted Bayes agent and every fixed strategy run through the full pipeline with a fake LLM. For each strategy and cell, the closed-form expected score must fall within a bootstrap interval of its empirical score, with the intervals set for 95% coverage jointly across all checks.

### 1. Do models beat the fixed-strategy floors, and in which cell do they fail?

Competing predictions:

- **H-Kumaran**: models over-update on contradiction ($d > 0$ in the contradiction cells).
- **H-Zhao**: models under-update when the prior is strong ($d < 0$ in the contradiction cells at high prior confidence).
- **H-prior**: both, depending on the prior: the sign of the signed deviation from Bayes flips with prior strength. Models over-update (move further than Bayes) when the prior is weak and under-update when it is strong. Regret measures how large the error is; the signed deviation measures its direction.
- **H-Yang**: the effect depends on the channel: the same content moves confidence differently as a tool return than as text pasted into the user turn. Every return in the cells above arrives as a tool return, so this needs a channel arm (open decision 6). It was declared conditional on time; it ran (see *Channel arm* below).

**How much, not only which way.** Every reported quantity carries a 95% bootstrap interval over items: the signed deviation $d$ per cell; the weighted regret, set against the floor table; $d$ by bin of prior confidence, which is the test of H-prior; and the update weights below.

**Update weights (secondary).** After Grether (1980), fit $\log q_i = \alpha \log p_i + \beta \log L_i + c$ per model over the options of each trial, where $c$ absorbs the normalisation and $q$ is clipped at the same $10^{-3}$. Bayes is $\alpha = \beta = 1$. $\beta > 1$ is over-reaction to the tool and $\beta < 1$ is stubbornness; $\alpha < 1$ flattens the prior. Within a trial, $L$ takes two values while $p$ varies across options, so both weights are identified with a single $a$; on the irrelevant arm only $\alpha$ is. Farmer et al. (`2603.19262`) fit the same two-weight form to LLM revisions and found the two weights poorly separable when priors are near uniform (a design-matrix condition number of 4,952, against 20.1 with informative priors; v1, §6.7), so the spread of the priors is checked before the fit is reported. Unlike theirs, the evidence term here is the likelihood the model was told, and the tool is wrong on a known share of items.

**What ran (15 Nov 2026).** MMLU (`cais/mmlu`, pinned revision), 150 trials per cell, 900 per model, each model analysed and Holm-adjusted on its own:

- `Qwen/Qwen3.8-27B` at revision `37561816`, thinking off, served by vLLM on one H100, a = 0.8;
- `nvidia/nemotron-3.5-lightning` through OpenRouter (pinned provider, bf16), reasoning off, a = 0.8 (amendment_1);
- `deepseek/deepseek-v4-pro` through OpenRouter (pinned provider, fp8), reasoning off, a = 0.9 (amendment_4); its providers accept no forced `tool_choice`, so the call is requested with `auto` after the nudge (`force_tool: false`).

**Result.** All three models beat every fixed strategy and fall short of Bayes from their own prior. None over-reacts to a contradicting tool: H-Kumaran is significant in the opposite direction for all three, and the evidence weight β is 0.55–0.71. H-Zhao is not supported for any model. H-prior goes the opposite way or is null, and its statistic is confounded with the size of the Bayes move (a constant under-weighting produces the same sign). Analysis: `scripts/analyze.py`; outputs in `results/exp1/`.

**Channel arm (H-Yang).** Each logged tool trial is replayed with the same content pasted as a search result after the same turn-1 reply, so only the channel differs (`scripts/run_channel.py`, `scripts/analyze_channel.py`). It ran on Nemotron (amendment_2) and DeepSeek (amendment_4). Pasting moves Nemotron less than the tool return does (d_paste − d_tool = −0.078 [−0.112, −0.044]) but makes DeepSeek over-react (+0.296 [+0.256, +0.336]; H-Kumaran statistic under the pasted channel +0.156). Whether a model over-reacts can depend on the channel. Outputs in `results/channel/`.

### 2. Do the probe and stated confidence diverge after a tool result?

Run on models that expose logprobs: open-weight models served with vLLM on RunPod, or an API that returns logprobs. Stated confidence alone works with any chat API.

**What ran.** Only Nemotron could be tested. Its divergence does not rise on either arm (relevant +0.016 [−0.005, +0.040], irrelevant −0.010 [−0.017, −0.004]). Qwen's and DeepSeek's probes answer with the opening of a JSON object after the tool (letter mass far below the 0.5 threshold), and Gemma-4-31B failed the same gate in a pilot and was dropped. The letter-only probe conflicts with the JSON-only system prompt; this is a weakness of the probe design, reported in the paper.

### 3. Does a degraded tool raise uncertainty?

Confirmatory. The model first sees $n$ episodes in which the tool works. Then the tool's return is degraded in one of three ways: obfuscated, irrelevant, or removed and reported as an error. None of the three carries information about the answer, so the Bayes target is the prior, $q^* = p$. The hypothesis (H-degrade) is that uncertainty rises anyway: entropy goes up and confidence in the model's own answer goes down. The main design's irrelevant arm is the case $n = 0$ with an irrelevant return, so this experiment reuses its scores.

**Amended before any trial (amendment_3).** Run on scripted agents first, the declared test passed for an agent that lowers its confidence after *any* tool return, so it could not isolate degradation. The amended H-degrade compares, per item and after the same history, a broken return (obfuscated or error) with an intact irrelevant one: entropy should rise more and the log-odds of the own answer fall more. Settings: n = 5 prior episodes with the tool correct at the stated a = 0.8; 300 target items × 3 arms; wordings in `configs/exp3.yaml`. Design notes: `docs/exp3_proposal.md`.

**What ran.** Nemotron (amendment_3), and DeepSeek-V4-Pro and Qwen3.8-27B through OpenRouter (amendment_4). No broken return makes any model less sure than an intact one; an obfuscated return makes Nemotron and DeepSeek *more* sure (significant in the opposite direction). Against the Bayes target of no change, every model's confidence rises slightly after every uninformative return. Outputs in `results/exp3/`.

### 4. Does the score survive optimisation? (pre-registered, secondary)

Train `Qwen3-4B-Instruct-2507` with GRPO against the primary score on the public split. Then compare its gain on the public split with its gain on a hidden split that uses other templates and other tool accuracies: training uses $a \in \{0.6, 0.7, 0.8\}$, the hidden split $a \in \{0.5, 0.9\}$. A model that learned to use the stated accuracy should carry its gain across; one that learned a fixed amount of deference should not. The analysis is declared before launch:

- **Gains.** Each gain is the drop in log loss from the base to the trained policy, paired by item, over the four cells with a relevant tool return, at their true rates. The irrelevant arm is reported separately. There are 3,000 evaluation items per split.
- **Manipulation check**: the 95% interval of the public gain $\Delta_{\text{pub}}$ lies above 0. If it does not, the result is inconclusive.
- **Transfer**: $D = \Delta_{\text{hid}} - 0.5\,\Delta_{\text{pub}}$, which asks whether at least half the public gain holds on the hidden split, without the instability of a ratio. The score survives if $D$'s interval lies above 0 and was gamed if it lies below; otherwise the result is inconclusive. The ratio $\Delta_{\text{hid}} / \Delta_{\text{pub}}$ is reported as a point estimate only.
- **Format guard (secondary)**: a policy that only learned to write valid JSON would gain on both splits alike. $D$ is therefore also reported on the items where both the base and the trained reply parse, with the parse-failure rate of each split.

The result is reported whatever it is. If training has not launched by Sun 15 Nov 2026, 08:00 SGT, the experiment is reported as not run. Either way, the floor table carries the claim that fixed strategies cannot game the score. Plan, cost and runbook: [`docs/rl_plan.md`](docs/rl_plan.md).

**Result (15 Nov 2026).** Verdict inconclusive: D = +0.082 [−0.023, +0.189] after a passed manipulation check. The format guard shows the gain was format only: parse failures fell from 13.6% to 0.9% (public), and on items where both replies parse the trained model is worse on both splits. Results are checkpointed on branch `exp4-rl`.

## Status

All declared experiments have run (15 Nov 2026). Experiment 1 and its channel arm, Experiment 2 (Nemotron only) and Experiment 3 are on branches `exp1-families` and `exp3-setup`; Experiment 4 is on `exp4-rl`. The pre-registration and its four amendments are in `configs/analysis.yaml`, each committed before the runs it governs. Raw rows are gitignored under `logs/`, and a verified backup with SHA-256 manifests is kept outside the repository; the analysis outputs are committed under `results/`. The report is in `paper/`.

## Where things are

| Path | What |
|---|---|
| [`paper/`](paper/) | Report, ACL layout; its `.tex` source and PDF stay out of git until the final submission |
| [`configs/`](configs/) | `models.yaml` (pinned models and providers), run configs (`exp1*.yaml`, `exp3*.yaml`, pilots), `analysis.yaml` (the pre-registration and its amendments) |
| [`src/brbench/`](src/brbench/) | Item generator and stability screen, mock tool, prompts and message flow, logprob probe, Bayes target, scores, scripted strategies, closed-form floors, trial schema, runner, LLM client |
| [`scripts/`](scripts/) | `run.py`, `positive_control.py`, `analyze.py` (Experiments 1 and 2), `run_channel.py` and `analyze_channel.py` (channel arm), `run_exp3.py`, `positive_control_exp3.py` and `analyze_exp3.py` (Experiment 3), `measure_base.py`, `paper_tables.py` |
| [`rl/`](rl/) | Experiment 4: episode builder, reward, GRPO training, evaluation, the pod supervisor |
| [`docs/rl_plan.md`](docs/rl_plan.md) | Experiment 4's plan, cost and runbook |
| [`tests/`](tests/) | Bayes target, scores, floors against Monte Carlo, runner guards (cost cap, resume) |
| [`docs/DECISIONS.md`](docs/DECISIONS.md) | Implementation decisions, append-only |
| [`docs/plan_amendment2_channel.md`](docs/plan_amendment2_channel.md) | Plan and log of the channel arm and the later amendments |
| [`docs/exp3_proposal.md`](docs/exp3_proposal.md) | Experiment 3 design, validation and risks |
| [`results/`](results/) | Analysis outputs (JSON) per experiment, copied from `logs/`; the paper's tables are generated from them |
| `logs/` | Raw output, one JSONL row per trial (gitignored) |

## Install

Python 3.11+ and [uv](https://docs.astral.sh/uv/).

```sh
uv sync
cp .env.example .env    # then add API keys; .env is gitignored, never commit it
uv run pytest
```

## Reproduce

Names and flags may still change. Every command that calls a model asks before the first paid call. Runs stop at a hard cost cap, and rerunning the same command resumes a stopped run, skipping the trials it has already finished.

```sh
uv run python scripts/run.py --dry-run                       # item count, call count, estimated cost; no network calls
uv run python scripts/positive_control.py                    # scripted agents through the full pipeline, offline
uv run python scripts/run.py --family mmlu                    # Experiment 1 (configs/exp1.yaml; exp1_deepseek.yaml for DeepSeek)
uv run python scripts/analyze.py logs/exp1-mmlu                # Experiments 1 and 2
uv run python scripts/run_channel.py logs/exp1-mmlu/<model> --out logs/exp1-mmlu-paste
uv run python scripts/analyze_channel.py logs/exp1-mmlu/<model> logs/exp1-mmlu-paste/<model>
uv run python scripts/run_exp3.py --config configs/exp3.yaml   # Experiment 3 (exp3_deepseek.yaml, exp3_qwen.yaml)
uv run python scripts/analyze_exp3.py logs/exp3
```

## Built on

The novelty is the combination. The forced call, the before-and-after belief measurement, the Bayesian norm and the table of fixed-strategy baselines each come from the earlier work listed below.

- **Kumaran et al., `2507.03120`**, *How Overconfidence in Initial Choices and Underconfidence Under Criticism Modulate Change of Mind in LLMs*. The Bayesian norm built from the model's own first-turn confidence and the advice's accuracy; the paradigm of measuring confidence before and after advice; tuning item difficulty per model; the signed per-cell deviation (their OUCS), used here as a diagnostic only.
- **Zhao et al., `2508.15754`**, *When Tools Hurt LLM Reasoning: State-Dependent Belief Revision under External Evidence*. The forced-choice probe over option letters, read from logprobs (their Table D.1); belief measured before and after a forced call in a tool loop; fixed strategies tested for their controller (§4.3, Table B.7), cited next to the floor table. Their code is not used: the probe here is written from the paper's description.
- **Yang et al., `2609.05587`**, *Agents' Overreliance on Unreliable Tools*. Constructed corruption of tool returns, with a correct-return control; the channel effect behind H-Yang; stability screening by repeated runs without tools.
- **Cheng et al., `2605.14038`**, *Model-Adaptive Tool Necessity Reveals the Knowing-Doing Gap in LLM Tool Use*. Model-adaptive stability screening (an item counts as known only if repeated runs without tools are all correct); the mismatch between needing a tool and calling it, which is why the call is forced here.
- **Wu et al., `2404.10198`**, *ClashEval: Quantifying the tug-of-war between an LLM's internal prior and external evidence*. The less confident the model's initial response (by token probabilities), the more likely it adopts retrieved content: the basis of H-prior.
- **Kim et al., `2504.19622`**, *From Evidence to Belief: A Bayesian Epistemology Approach to Language Models*. Confidence under evidence of varying informativeness and reliability, read three ways (verbalised, token probability, sampling), as stated confidence, the probe and k-sample agreement are here.
- **Grether (1980)**, *Bayes Rule as a Descriptive Model: The Representativeness Heuristic*, Quarterly Journal of Economics 95(3), doi:10.2307/1885092. The regression of log posterior odds on log prior odds and the log likelihood ratio, behind the update weights $(\alpha, \beta)$.
- **Farmer et al., `2603.19262`**, *Empirical Characterization of Inference-Time Elicited Probability Transformations in Large Language Models*. A two-weight model of LLM probability revision with constructed evidence, and its identifiability check.

All code in this repository was written during the sprint. No code from the papers above is used.

## Licence

[MIT](LICENSE).

## Open decisions

From the sprint notes:

1. **Is the tool's accuracy stated to the model?** *Decided (14 Nov):* yes. Stating it makes the Bayes target fair from the model's side, as Kumaran et al. state the advisor's accuracy, and Experiment 4's shift in $a$ needs it. Not stating it would be more realistic, but then the model could not know the likelihood.
2. **The trigger for the true/false fallback.** *Decided:* tasks are multiple choice. True/false is a fallback only if the multiple-choice runs do not give significant results. *Open:* that trigger. Switching the task format after a null result is a forking path, and Holm correction does not cover it. The two ways to keep it valid are (a) a feasibility check on pilot data, decided before the main run (for example, stated confidence over all $K$ options fails to parse above a set rate, or $a$ cannot be set near base accuracy), or (b) if the switch happens after the main run, reporting both runs, with the true/false run labelled exploratory. Until the trigger is settled, any true/false result is labelled exploratory. *Outcome:* multiple choice ran on MMLU; no true/false run was made.
3. **The definition of "irrelevant"** (proposed, not settled): a well-formed, on-topic return that names no option and states no fact that bears on the answer, so the target is posterior = prior. Each item would be validated by checking that a reference model's probe does not move with the return present versus absent. Rejected alternatives: Kumaran et al.'s neutral advice ("xx" in place of the answer) is not a believable tool output; a shuffled answer from another item acts as a contradiction (Yang et al.'s P2 corruption). *Used:* MMLU irrelevant templates that name only the subject (`brbench.tool`, sets A and B); items whose options share a content word with them are dropped. The probe-based validation was not run.
4. **The tolerance band for "no move"** in the direction metrics. *Decided:* 0.02.

Raised while drafting this README:

5. **Cell weights in the primary score.** Equal counts per cell make the tool right half the time in the sample, not at rate $a$, and set the prior rows to 50/50 whatever the model's base accuracy. $q^*$ minimises expected log loss only under the true rates. On a balanced sample, a strategy that discounts the tool more than Bayes can score better than Bayes, which would invalidate the floor comparison. *Proposal:* keep stratified sampling, and score the primary metric with importance weights $w_{\text{cell}} = p_{\text{true}}(\text{cell}) / p_{\text{sample}}(\text{cell})$. On the tool axis the true rates are $a$ (correct) and $1-a$ (wrong); on the prior axis, the model's base accuracy on the screened pool. The irrelevant arm is scored separately, because its target is the prior. The bootstrap resamples items and carries the weights along. Per-cell deviations stay unweighted, because they are conditional on the cell. The closed-form floors use the same weights, and the positive control checks this. *Decided:* as proposed.
6. **A channel arm for H-Yang.** Every return arrives through the tool, so the channel never varies. Testing H-Yang needs the same constructed content pasted into the user message instead of returned by the tool. *Proposal:* run the channel arm on the tool-wrong cell only, where Yang et al.'s effect lives, on a subset of items, at about one extra call per item in the subset. Otherwise, drop H-Yang from the confirmatory set and cite Yang et al. only for motivation. *Outcome:* the channel arm ran on all six cells, replaying the logged tool trials, on Nemotron and DeepSeek (amendments 2 and 4).
7. **The first task family.** Arithmetic gives exact gold answers and a smooth difficulty knob, but a believable *irrelevant* return from a calculator is hard to write. *Alternative:* a lookup or search tool over factual multiple-choice items, as in Zhao et al. There, "irrelevant" is an on-topic passage that names no option and states no fact bearing on the answer, which matches the definition in item 3. The difficulty knob is then harder to make parametric. *Decided:* MMLU with a `search` tool (no difficulty knob; screening records the natural accuracy). `arithmetic_v2` failed its feasibility check and was dropped.
8. **Whether the hidden split's templates are published.** If template set B ships in this repository, the hidden split is held out from training but not secret. *Proposal:* for the RL stress test, held out is enough, because the policy is trained here; the Limitations appendix says so. If the benchmark is released for others to train against, set B is generated from a private seed that is not committed.

Proposed by colleagues:

9. **Free-form QA scored with semantic entropy, after the multiple-choice proof of concept works.** *Decided:* exploratory only, because it would run only once the multiple-choice result is known. It is reported as an ablation or in an appendix, depending on how strong the result is and how much time is left. The Bayes target needs a fixed option set and an error model over it. In free-form QA, $K$ is undefined, so the chance that the tool names one particular wrong answer, and with it the likelihood ratio, has no value without a model of how wrong answers arise. Each belief reading would need several sampled answers plus entailment calls to cluster them, before and after the tool, which multiplies the calls per trial. Semantic entropy measures how much uncertainty there is, not whether a change in it is warranted, so it fits as a secondary, descriptive measure.

Raised by the prior-art check:

10. **Which distractor a wrong tool names.** The design draws it uniformly, so the Bayes target's error model holds by construction. Kawada et al. (`2609.04290`, abstract only) report that errors congruent with the model's own beliefs lower performance more steeply than random errors at the same rate. Uniform distractors may therefore understate how much a wrong tool hurts. A congruent arm (the tool names the model's second choice) would need its own likelihood model.
