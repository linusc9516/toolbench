# Over-Reaction or Stubbornness? Scoring How an Agent's Confidence Moves After a Tool Call

Code, data and pre-registration for a project from the Apart Research AI × Epistemics sprint (November 2026). Report: [`paper/main.pdf`](paper/main.pdf).

## Question

When a tool of known reliability contradicts an agent, does the agent over-react or hold on? Earlier work disagrees: Kumaran et al. (`2507.03120`) find over-reaction to pasted advice, Zhao et al. (`2508.15754`) find stubbornness in tool loops, and Yang et al. (`2609.05587`) find that the channel matters. None of these designs has a tool, a known optimum and a confidence measurement together.

## Design

A model answers a 4-option MMLU item with a probability for every option, a forced tool call returns a constructed result that is right with a stated probability $a$, and the model answers again. The target is the Bayes posterior from the model's own stated prior:

$$
q^*_i = \frac{p_i L_i}{\sum_j p_j L_j}, \qquad L_i = \begin{cases} a & i = t \\ \frac{1-a}{K-1} & \text{otherwise} \end{cases}
$$

- **Cells.** The prior answer is right or wrong (from five-run stability screening); the tool names the correct option, a wrong one, or returns something irrelevant (Bayes: no change).
- **Primary score.** Log loss on the gold option, cells weighted to their true rates, so that with a calibrated prior no fixed strategy beats Bayes.
- **Secondary.** Regret against Bayes; signed deviation $d = q_t - q^*_t$ on the named option; update weights $\alpha, \beta$ from $\log q_i = \alpha \log p_i + \beta \log L_i + c$ (Bayes: $\alpha = \beta = 1$).
- **Positive control.** Scripted Bayes and fixed-strategy agents run through the full pipeline offline before any model.
- **Statistics.** The item is the independent unit: 95% bootstrap intervals over items, Holm correction within model.

## Results

Three models (Qwen3.8-27B, Nemotron-3.5-Lightning, DeepSeek-V4-Pro), 900 trials each. Pre-registration and its four amendments: [`configs/analysis.yaml`](configs/analysis.yaml).

| Experiment | Finding |
|---|---|
| 1. Updating through a tool | No model over-reacts to contradiction; all move less than Bayes, by three to ten times what coarse reporting explains (β 0.52–0.65 on replies off the 0.05 grid). All beat every fixed strategy; none matches Bayes. |
| Delivery arm (H-Yang) | The same evidence pasted into a user message makes DeepSeek over-react and Nemotron move even less. |
| 2. Probe vs stated confidence | Measurable for Nemotron only; no rise in divergence after the tool. |
| 3. Broken tool after five working calls | No broken return detectably raises uncertainty; an obfuscated return makes two of three models more sure. |
| 4. RL stress test (Qwen3-4B, GRPO) | Inconclusive; training improved the score only through output format. |

Outputs: [`results/`](results/) (Experiments 1–3, JSON) and `logs/rl/exp4_rl/` (Experiment 4). Raw per-trial rows for Experiments 1–3 are available from the author.

## Layout

| Path | Contents |
|---|---|
| [`paper/`](paper/) | `main.pdf`, `main.tex`, Figure 1 and generated tables |
| [`configs/`](configs/) | Pinned models (`models.yaml`), run configs, pre-registration (`analysis.yaml`) |
| [`src/brbench/`](src/brbench/) | Items and screening, mock tool, prompts, probe, Bayes target, scores, scripted strategies, floors, runner |
| [`scripts/`](scripts/) | Run, positive control, analysis and paper-table scripts per experiment |
| [`rl/`](rl/) | Experiment 4: episodes, reward, GRPO training, evaluation |
| [`tests/`](tests/) | Bayes target, scores, floors against Monte Carlo, runner guards |
| [`docs/`](docs/) | Implementation decisions (`DECISIONS.md`) and experiment plans |

## Reproduce

Python 3.11+ and [uv](https://docs.astral.sh/uv/). Commands that call a model ask before the first paid call, stop at a hard cost cap, and resume where they stopped.

```sh
uv sync
cp .env.example .env                                         # add API keys; never commit .env
uv run pytest
uv run python scripts/positive_control.py                    # offline, scripted agents
uv run python scripts/run.py --dry-run                       # cost estimate, no network calls
uv run python scripts/run.py --family mmlu                    # Experiment 1 (configs/exp1*.yaml)
uv run python scripts/analyze.py logs/exp1-mmlu                # Experiments 1 and 2
uv run python scripts/run_channel.py logs/exp1-mmlu/<model> --out logs/exp1-mmlu-paste
uv run python scripts/analyze_channel.py logs/exp1-mmlu/<model> logs/exp1-mmlu-paste/<model>
uv run python scripts/run_exp3.py --config configs/exp3.yaml   # Experiment 3
uv run python scripts/analyze_exp3.py logs/exp3
```

## Built on

Kumaran et al. (`2507.03120`): the Bayesian norm from the model's own prior and the before-and-after paradigm. Zhao et al. (`2508.15754`): the forced-choice logprob probe, written here from the paper's description. Yang et al. (`2609.05587`): constructed tool corruption and the channel effect. Cheng et al. (`2605.14038`): stability screening and the reason for a forced call. Wu et al. (`2404.10198`): the basis of H-prior. Kim et al. (`2504.19622`): reading confidence several ways. Grether (1980) and Farmer et al. (`2603.19262`): the update-weight model and its identifiability check.

All code was written during the sprint; no code from these papers is used.

## Licence

[MIT](LICENSE).
