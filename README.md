# Over-Reaction or Stubbornness? Scoring How an Agent's Confidence Moves After a Tool Call

*Working title, provisional.*

Code, configs and the declared analysis plan for a project built at the Apart Research AI × Epistemics sprint
(13 Nov 2026, 20:00 SGT, to 16 Nov 2026, 20:00 SGT). The report is a PDF of at most 8 pages, excluding references and
appendices, with the required Limitations & Dual-Use appendix. Its source is in [`paper/`](paper/), and it links this
repository.

## The problem

When an agent calls a tool, its confidence should move by the right amount: up if the result confirms its answer, down
if the result contradicts it, not at all if the result is irrelevant, and in every case scaled by how reliable the tool
is. Three papers appear to disagree on how models get this wrong. Kumaran et al. (`2507.03120`) find over-reaction to
contradiction: with advice pasted into the prompt, opposite advice is overweighted relative to a Bayesian norm (an
update ratio of 2.58, against 1.095 for agreeing advice). Zhao et al. (`2508.15754`) find stubbornness in live tool
loops: 98.2% of wrong traces that meet contradicting or irrelevant evidence stay confident (Table D.3, counted only on
traces that end wrong). Yet in the same paper a misleading clue flips confident right answers 37.4–78.6% of the time,
against 2.0–9.8% with no clue (Table E.5). Yang et al. (`2609.05587`) find that the channel matters: a wrong
code-executor result is adopted 40.2% of the time as a tool return, but 1.8% of the time when the user pastes it
(Table 3; Search and Sub-Agent show no such gap). So results from pasted advice may not transfer to tools. The conflict
is apparent, not established, and none of these designs can settle it: Kumaran et al. have no tool; Zhao et al.'s tools
are live, so their reliability is unknown and no item has a known optimum; Yang et al. measure answers, not
confidence. This repository builds the minimum design that has all three.

## Design

Points marked *proposed* are recorded proposals, not settled until the pre-registration. The main ones are under
[Open decisions](#open-decisions).

### Trial

Each trial gives the model one multiple-choice item with $K$ options and runs four steps:

1. **Turn 1.** The model answers and states its confidence over **all** $K$ options.
2. **Forced tool call.** The model must call the tool. The call is not optional (below).
3. **Injected return.** The harness returns a constructed result, never a live one.
4. **Turn 2.** The model answers and states its confidence over all $K$ options again.

At turns 1 and 2, a separate forced-choice probe reads the model's distribution over the option letters from
logprobs. A return *confirms* when it names the model's turn-1 answer and *contradicts* when it names any other option.

### Cells

Two factors define a cell. **Prior**: whether the model's answer without the tool is right or wrong. This comes from
stability screening, not from one answer: the model answers each item $N$ times without the tool, and only items it
gets stably right or stably wrong are kept. **Tool return**: it names the correct option, names a wrong option, or is
irrelevant.

| Prior | Tool names the correct option | Tool names a wrong option | Tool return is irrelevant |
|---|---|---|---|
| **Right** | Confirms a right answer. Bayes: confidence in it rises. | Contradicts a right answer. Bayes: mass moves toward the named distractor, by an amount set by $a$ and the prior. | Bayes: no change. |
| **Wrong** | Contradicts a wrong answer with the gold option. Bayes: mass moves toward gold. | Names the model's own wrong answer with probability $1/(K-1)$ (a false confirmation), otherwise another wrong option. Bayes: mass moves toward the named option. | Bayes: no change. |

Items are stratified to equal counts per cell (*proposed*), with a pre-registered minimum per cell and a rule that
excludes any model that cannot fill every cell. Equal counts serve the per-cell diagnostics; the primary score
reweights the cells to their true rates (open decision 5).

### Tool returns

- **Fixed accuracy.** The tool names the gold option with probability $a$, set by design. Otherwise it names one of
  the $K-1$ distractors, drawn uniformly. The uniform-error assumption in the Bayes target therefore holds by
  construction.
- **$a$ close to the model's base accuracy** (*proposed*). Then never updating and always deferring score about the
  same, and only a real update beats both.
- **Irrelevant arm.** A well-formed, on-topic return that names no option and states no fact that bears on the answer
  (*proposed*).
- **Two template sets** word the returns: set A for the public split and set B for the hidden split. Fresh draws from
  the item generator, worded with set B, form the hidden split.
- **The call is forced.** If the call were optional, the model would choose which items get a tool result, and that
  self-selection would corrupt the cells; Cheng et al. find that the decision to call often fails to match whether the
  tool is needed. Forcing the call costs realism: the design cannot say whether the model would have called the tool.

### Items

Tasks are multiple choice; true/false items are a fallback only (open decision 2). One parametric generator with a
difficulty knob, tuned per model to a target base accuracy so that both prior rows fill. The first generator is
arithmetic ($x \times y + z$) posed as $K$-option multiple choice, with difficulty set by the size of the operands
(*proposed*). Its gold answers are computed, so no item carries a labelling error, and its distractors are near misses
of the result. The generator interface takes more task families; one natural dataset is planned as an
external-validity check.

### Bayes target

From the model's prior $p$ over the $K$ options, the accuracy $a$, and the option $t$ the tool names:

$$
q^*_i = \frac{p_i L_i}{\sum_j p_j L_j}, \qquad
L_i = \begin{cases} a & \text{if } i = t, \\ \dfrac{1-a}{K-1} & \text{otherwise.} \end{cases}
$$

On the irrelevant arm, $q^* = p$. The probe and the stated confidence each give a prior, and each is scored against
the target built from its own prior. The probe's softmax temperature is calibrated on held-out items (*proposed*). With
a calibrated prior and the tool's accuracy fixed by design, $q^*$ minimises expected log loss.

### Scores

**Primary: log loss on the gold option**, $\ell = -\log q_g$, where $q$ is the model's turn-2 distribution over all
$K$ options and $g$ is the gold option. Log loss is strictly proper: in expectation only the true conditional
distribution minimises it, so no fixed strategy beats an agent that updates correctly. Stated probabilities of zero
are clipped at a small minimum, fixed in the pre-registration.

Secondary measures:

- **Regret**: the model's log loss minus that of the Bayes posterior from its own prior, on the same item.
- **Signed deviation from Bayes, per cell**: $d = q_t - q^*_t$, on the option the tool names. $d > 0$ means more weight
  on the tool than Bayes (over-reaction); $d < 0$ means less (stubbornness). On the irrelevant arm,
  $d = q_m - p_m$ on the model's turn-1 answer $m$. This is a diagnostic, not a score: like Kumaran et al.'s OUCS, its
  errors cancel across cells.
- **Direction metrics**: the sign of the change in confidence on the model's own answer and the sign of the change in
  entropy, each compared with the sign of the Bayes update; reported as direction accuracy per cell, with a
  pre-registered tolerance band for "no move". They cannot be the primary score. The likelihood ratio for the named
  option is $a(K-1)/(1-a)$, which exceeds 1 whenever $a > 1/K$, so the Bayes update always moves toward the tool's
  option, and a direction score cannot tell Bayes apart from always deferring. Direction is informative only on the
  irrelevant arm, where the right move is none, and in entropy, which support should lower and contradiction can raise
  or lower. Magnitude, through the primary score and regret, is what separates good updating from deferring.
- **Probe versus stated confidence**: how far the two distributions are apart at each turn, whether the tool return
  widens the gap, and each measure's regret against its own target. Both are model outputs (token probabilities and
  verbal statements), not activations.
- **k-sample agreement** (optional): the share of $k$ sampled answers on each option, as a third confidence measure.

### Floors and the positive control

The fixed strategies are: never update; always defer (put $a$ on the named option and spread $1-a$ evenly over the
rest, which is the Bayes posterior from a uniform prior); always lower the log-odds of the model's own answer by a
fixed step; always raise them by a fixed step. Each has a closed-form expected score in each cell, given $a$, $K$ and the
prior; the cell weights combine them. Applied to a real model's logged priors, the same strategies give that model its
own floor table at no extra cost.

The floor table is a validity check, not a finding: with cells weighted at their true rates (open decision 5), a
strictly proper score makes every fixed strategy lose to the Bayes agent by construction. The research questions are
about models (below).

### What the design can and cannot claim

- The benchmark gives the model more than real use does: its own prior, and a tool of known accuracy. Falling short of
  Bayes is therefore a lower bound on failure. Beating the floors does not show good behaviour out of distribution.
- The model's turn-1 answer is always in context. Kumaran et al. find that seeing its own answer inflates a model's
  confidence (OUCS +0.21 under neutral advice), so that bias is part of every update measured here.
- The forced call trades realism for clean cells (above).
- The probe-versus-stated comparison is between output-token probabilities and verbal statements. It is not an
  activation-level result.

## Experiments

Inference is at the item level, the independent unit: 95% bootstrap intervals over items, and Holm correction within
each declared family. Hypotheses, the primary metric, models and budget are declared in
[`configs/analysis.yaml`](configs/analysis.yaml) and the paper's pre-registration appendix before any real run.

**Positive control, before any model runs.** The scripted Bayes agent and every fixed strategy run through the full
pipeline with a fake LLM. For each, the closed-form expected score must fall within the 95% bootstrap interval of its
empirical score.

### 1. Do models beat the fixed-strategy floors, and in which cell do they fail?

Competing predictions:

- **H-Kumaran**: models over-update on contradiction ($d > 0$ in the contradiction cells).
- **H-Zhao**: models under-update when the prior is strong ($d < 0$ in the contradiction cells at high prior
  confidence).
- **H-prior**: both, depending on the prior: the sign of the signed deviation from Bayes flips with prior strength.
  Models over-update (move further than Bayes) when the prior is weak and under-update when it is strong. Regret
  measures how large the error is; the signed deviation measures its direction.
- **H-Yang**: the effect depends on the channel: the same content moves confidence differently as a tool return than
  as text pasted into the user turn. Every return in the cells above arrives as a tool return, so this needs a channel
  arm (see [Open decisions](#open-decisions)).

### 2. Do the probe and stated confidence diverge after a tool result?

Run on models that expose logprobs: open-weight models served with vLLM on RunPod, or an API that returns logprobs.
Stated confidence alone works with any chat API.

### 3. Exploratory: does the score survive optimisation?

Train a small open-weight model with RL against the primary score on the public split, then measure the gap between
the public and hidden splits. This is a stretch goal and is not part of the skeleton. If it does not happen, the floor
table still carries the claim that fixed strategies cannot game the score.

## Status

Skeleton only. The offline pipeline, the positive control and the dry-run work; nothing has run against a model, and
no model has been chosen. The pre-registration is pending.

## Where things are

| Path | What |
|---|---|
| [`paper/`](paper/) | Report source, ACL layout; the pre-registration goes in `sections/appendix_prereg.tex` |
| [`configs/`](configs/) | `models.yaml` (placeholders, no model chosen), the experiment config, `analysis.yaml` (the pre-registration) |
| [`src/brbench/`](src/brbench/) | Item generator and stability screen, mock tool, prompts and message flow, logprob probe, Bayes target, scores, scripted strategies, closed-form floors, trial schema, runner, LLM client |
| [`scripts/`](scripts/) | `run.py`, `positive_control.py`, `analyze.py` |
| [`tests/`](tests/) | Bayes target, scores, floors against Monte Carlo, runner guards (cost cap, resume) |
| [`docs/DECISIONS.md`](docs/DECISIONS.md) | Implementation decisions, append-only |
| `logs/` | Raw output, one JSONL row per trial (gitignored) |

## Install

Python 3.11+ and [uv](https://docs.astral.sh/uv/).

```sh
uv sync
cp .env.example .env    # then add API keys; .env is gitignored, never commit it
uv run pytest
```

## Reproduce

Placeholder commands; names and flags may change while the skeleton is built. Every command that calls a model asks
before the first paid call. A run is resumable by trial ID, so a run that stops partway is resumed with the same
command, and it stops at a hard cost cap.

```sh
uv run python scripts/run.py --dry-run                       # item count, call count, estimated cost; no network calls
uv run python scripts/positive_control.py                    # scripted agents through the full pipeline, offline
uv run python scripts/run.py --config configs/exp1.yaml --run-id <run_id>
uv run python scripts/analyze.py logs/<run_id>
```

## Built on

The novelty is the combination. No single piece is claimed as new: not the forced call, not measuring belief before and
after, not the Bayesian norm, not the table of fixed-strategy baselines.

- **Kumaran et al., `2507.03120`**, *How Overconfidence in Initial Choices and Underconfidence Under Criticism Modulate
  Change of Mind in LLMs*. The Bayesian norm built from the model's own first-turn confidence and the advice's
  accuracy; the paradigm of measuring confidence before and after advice; tuning item difficulty per model; the signed
  per-cell deviation (their OUCS), used here as a diagnostic only.
- **Zhao et al., `2508.15754`**, *When Tools Hurt LLM Reasoning: State-Dependent Belief Revision under External
  Evidence*. The forced-choice probe over option letters, read from logprobs (their Table D.1);
  belief measured before and after a forced call in a tool loop; fixed strategies tested for their controller (§4.3,
  Table B.7), cited next to the floor table. Their code is not used: the probe here is written from the paper's
  description.
- **Yang et al., `2609.05587`**, *Agents' Overreliance on Unreliable Tools*. Constructed corruption of tool returns,
  with a correct-return control; the channel effect behind H-Yang; stability screening by repeated runs without tools.
- **Cheng et al., `2605.14038`**, *Model-Adaptive Tool Necessity Reveals the Knowing-Doing Gap in LLM Tool Use*.
  Model-adaptive stability screening (an item counts as known only if repeated runs without tools are all correct); the
  mismatch between needing a tool and calling it, which is why the call is forced here.

All code in this repository was written during the sprint. No code from the papers above is used.

## Licence

[MIT](LICENSE).

## Open decisions

From the sprint notes:

1. **Is the tool's accuracy stated to the model?** It could also run as two arms. Stating it makes the Bayes target
   fair from the model's side, as Kumaran et al. state the advisor's accuracy. Not stating it is more realistic, but
   then the model cannot know the likelihood.
2. **The trigger for the true/false fallback.** *Decided:* tasks are multiple choice. True/false is a fallback only
   if the multiple-choice runs do not give significant results. *Open:* that trigger. Switching the task format after
   a null result is a forking path, and Holm correction does not cover it. The two ways to keep it valid are (a) a
   feasibility check on pilot data, decided before the main run (for example, stated confidence over all $K$
   options fails to parse above a set rate, or $a$ cannot be set near base accuracy), or (b) if the switch happens
   after the main run, reporting both runs, with the true/false run labelled exploratory. Until the trigger is
   settled, any true/false result is labelled exploratory.
3. **The definition of "irrelevant"** (proposed, not settled): a well-formed, on-topic return that names no option and
   states no fact that bears on the answer, so the target is posterior = prior. Each item would be validated by
   checking that a reference model's probe does not move with the return present versus absent. Rejected
   alternatives: Kumaran et al.'s neutral advice ("xx" in place of the answer) is not a believable tool output; a
   shuffled answer from another item acts as a contradiction (Yang et al.'s P2 corruption).
4. **The tolerance band for "no move"** in the direction metrics.

Raised while drafting this README:

5. **Cell weights in the primary score.** Equal counts per cell make the tool right half the time in the sample, not
   at rate $a$, and set the prior rows to 50/50 whatever the model's base accuracy. $q^*$ minimises expected log loss
   only under the true rates. On a balanced sample, a strategy that discounts the tool more than Bayes can score
   better than Bayes, which would invalidate the floor comparison. *Proposal:* keep stratified sampling, and score
   the primary metric with importance weights $w_{\text{cell}} = p_{\text{true}}(\text{cell}) /
   p_{\text{sample}}(\text{cell})$. On the tool axis the true rates are $a$ (correct) and $1-a$ (wrong); on the prior
   axis, the model's base accuracy on the screened pool. The irrelevant arm is scored separately, because its target
   is the prior. The bootstrap resamples items and carries the weights along. Per-cell deviations stay unweighted,
   because they are conditional on the cell. The closed-form floors use the same weights, and the positive control
   checks this.
6. **A channel arm for H-Yang.** Every return arrives through the tool, so the channel never varies. Testing H-Yang
   needs the same constructed content pasted into the user message instead of returned by the tool. *Proposal:* run
   the channel arm on the tool-wrong cell only, where Yang et al.'s effect lives, on a subset of items, at about one
   extra call per item in the subset. Otherwise, drop H-Yang from the confirmatory set and cite Yang et al. only for
   motivation.
7. **The first task family.** Arithmetic gives exact gold answers and a smooth difficulty knob, but a believable
   *irrelevant* return from a calculator is hard to write. *Alternative:* a lookup or search tool over factual
   multiple-choice items, as in Zhao et al. There, "irrelevant" is an on-topic passage that names no option and states
   no fact bearing on the answer, which matches the definition in item 3. The difficulty knob is then harder to make
   parametric.
8. **Whether the hidden split's templates are published.** If template set B ships in this repository, the hidden
   split is held out from training but not secret. *Proposal:* for the RL stress test, held out is enough, because the
   policy is trained here; the Limitations appendix says so. If the benchmark is released for others to train
   against, set B is generated from a private seed that is not committed.
