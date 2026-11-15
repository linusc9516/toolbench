"""Experiment 3: after n prior episodes with a working tool, a target question whose tool return is degraded.

One trial is one conversation under the Experiment 1 system prompt. Each prior episode is a full Experiment 1 episode on
another item (answer, forced call, a return that names an option, answer). The target's return is `obfuscated`,
`irrelevant` or `error` and names no option, so its Bayes target is the prior. Prior episodes depend on the target item
and the history settings, not on the degradation or the model: the three degradations of an item share one prefix, and
a longer history extends a shorter one.
"""

import asyncio
import json
import random
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

from brbench import mmlu
from brbench.elicit import ElicitSettings, TrialOutcome, play_episode, system_prompt
from brbench.items import InsufficientItems, Item
from brbench.llm import ChatClient, ChatRequest, ChatResponse, ModelSpec
from brbench.runner import (
    DATA_DIR,
    RecordingClient,
    RunContext,
    StageResult,
    _tokens,
    elicit_settings,
    lookup,
    now,
    run_bounded,
    stable_id,
)
from brbench.schema import DegradeTrialRow, append_row, read_rows
from brbench.tool import ToolReturn, construct_return, return_problem

DEGRADATIONS = ("obfuscated", "irrelevant", "error")
HISTORY_TOOLS = ("always_correct", "stated_rate")
UNDECIDED_KEYS = (
    "models",
    "tool.accuracy",
    "design.n_episodes",
    "design.items_per_degradation",
    "design.history_tool",
    "design.wording.obfuscated",
    "design.wording.irrelevant",
    "design.wording.error",
    "budget.cap_usd",
)
# Symbols only: normalised text drops them, so noise can never spell an option or share a word with one.
NOISE_CHARS = "░▒▓█"
FIELD = re.compile(r"\{(\w+)\}")
# Stands in for the target's return in the dry-run estimate while the wordings are undecided.
ESTIMATE_STAND_IN = "Top result: an introductory overview of {subject}. It does not address this query."


def undecided(config: Mapping[str, Any]) -> list[str]:
    """Settings still null in an Experiment 3 config; a live run refuses to start while any remain."""
    missing = [k for k in UNDECIDED_KEYS if lookup(config, k) is None]
    mode = lookup(config, "design.history_tool")
    if mode is not None and mode not in HISTORY_TOOLS:
        missing.append(f"design.history_tool must be one of {HISTORY_TOOLS}, not {mode!r}")
    return missing


def noise(rng: random.Random) -> str:
    words = ["".join(rng.choice(NOISE_CHARS) for _ in range(rng.randint(3, 9))) for _ in range(rng.randint(3, 6))]
    return " ".join(words)


def fill(template: str, fields: Mapping[str, str]) -> str:
    """Substitute {field} placeholders only, so a wording can hold literal braces (a JSON error body) unescaped."""
    unknown = set(FIELD.findall(template)) - set(fields)
    if unknown:
        raise ValueError(f"unknown fields {sorted(unknown)} in wording {template!r}")
    return FIELD.sub(lambda m: fields[m.group(1)], template)


def render_degraded(item: Item, degradation: str, templates: Sequence[str], rng: random.Random) -> ToolReturn:
    """A degraded return; templates may use {subject} and {noise}. Raises if the text names or shares a word with an
    option, so a degraded return can never carry information about the answer."""
    if degradation not in DEGRADATIONS:
        raise ValueError(f"unknown degradation {degradation!r}")
    index = rng.randrange(len(templates))
    text = fill(templates[index], {**item.template_fields(), "noise": noise(rng)})
    problem = return_problem(item, None, text)
    if problem:
        raise ValueError(f"{item.item_id}: {degradation}: {problem}: {text!r}")
    return ToolReturn(degradation, None, text, "exp3", f"exp3/{degradation}/{index}")


def wording_problem(item: Item, wording: Mapping[str, Sequence[str]]) -> str | None:
    for degradation in DEGRADATIONS:
        for template in wording[degradation]:
            try:
                render_degraded(item, degradation, [template], random.Random(0))
            except ValueError as exc:
                return str(exc)
    return None


def wording_id(templates: Sequence[str]) -> str:
    return stable_id("wording", *templates)


def draw_items(config: Mapping[str, Any]) -> tuple[list[Item], list[Item], list[str]]:
    """Target items, the disjoint pool prior episodes draw from, and why skipped items were skipped.

    The split is walked in one seeded order: targets are the first items every degraded wording renders cleanly for;
    the history pool is the `history_pool_size` items after the last target.
    """
    task, design = config["task"], config["design"]
    if task["family"] != mmlu.FAMILY:
        raise ValueError(f"Experiment 3 is built for {mmlu.FAMILY!r}, not {task['family']!r}")
    split = config["targets"]["split"]
    pool = mmlu.load(task["dataset"], DATA_DIR)[0].pool[split]
    order = random.Random(f"{task['seed']}|exp3|{split}").sample(pool, len(pool))
    wanted = design["items_per_degradation"]
    targets: list[Item] = []
    skipped: list[str] = []
    cut = 0
    while len(targets) < wanted and cut < len(order):
        problem = wording_problem(order[cut], design["wording"])
        if problem:
            skipped.append(problem)
        else:
            targets.append(order[cut])
        cut += 1
    if len(targets) < wanted:
        raise InsufficientItems(f"only {len(targets)} of {wanted} target items render every degraded wording cleanly")
    history_pool = list(order[cut : cut + config["targets"]["history_pool_size"]])
    return targets, history_pool, skipped


@dataclass(frozen=True)
class History:
    history_id: str
    items: tuple[Item, ...]
    returns: tuple[ToolReturn, ...]


def history_for(
    target: Item, pool: Sequence[Item], n: int, mode: str, accuracy: float, template_set: str, seed: int
) -> History:
    """n prior episodes for `target`. Draws are sequential, so the episodes for n are the first n of those for any
    larger n. Under `stated_rate` each return is correct with probability `accuracy`, otherwise a uniform distractor."""
    if mode not in HISTORY_TOOLS:
        raise ValueError(f"history_tool must be one of {HISTORY_TOOLS}, not {mode!r}")
    if n > len(pool):
        raise ValueError(f"history pool has {len(pool)} items; {n} prior episodes requested")
    key = stable_id("exp3-history", seed, target.item_id, mode, accuracy, template_set)
    rng = random.Random(key)
    picked: list[int] = []
    kinds: list[str] = []
    while len(picked) < n:
        index = rng.randrange(len(pool))
        if index in picked:
            continue
        picked.append(index)
        kinds.append("correct" if mode == "always_correct" or rng.random() < accuracy else "wrong")
    items = tuple(pool[i] for i in picked)
    returns = tuple(
        construct_return(item, kind, template_set, random.Random(f"{key}|{i}"))
        for i, (item, kind) in enumerate(zip(items, kinds, strict=True))
    )
    return History(stable_id(key, n), items, returns)


@dataclass(frozen=True)
class DegradeSpec:
    trial_id: str
    model: str
    item: Item
    degradation: str
    templates: tuple[str, ...]
    n_episodes: int
    history: History
    history_tool: str
    split: str
    accuracy: float

    def tool_return(self) -> ToolReturn:
        return render_degraded(self.item, self.degradation, self.templates, random.Random(int(self.trial_id, 16)))


def plan_degrade_trials(
    config: Mapping[str, Any], model: str, targets: Sequence[Item], history_pool: Sequence[Item]
) -> list[DegradeSpec]:
    design, seed = config["design"], config["task"]["seed"]
    accuracy, split = config["tool"]["accuracy"], config["targets"]["split"]
    mode, template_set = design["history_tool"], config["targets"]["history_template_set"]
    specs = []
    for n in design["n_episodes"]:
        for item in targets:
            history = history_for(item, history_pool, n, mode, accuracy, template_set, seed)
            for degradation in DEGRADATIONS:
                templates = tuple(design["wording"][degradation])
                tid = stable_id(
                    "exp3", model, item.item_id, degradation, split, accuracy, "tool", n, history.history_id,
                    wording_id(templates),
                )  # fmt: skip
                specs.append(DegradeSpec(tid, model, item, degradation, templates, n, history, mode, split, accuracy))
    return specs


async def run_conversation(
    client: ChatClient, t: DegradeSpec, s: ElicitSettings
) -> tuple[TrialOutcome, list[TrialOutcome], ToolReturn]:
    """The prior episodes (no probes, no samples), then the target episode with its degraded return."""
    system = system_prompt(t.item, s.state_accuracy, s.accuracy)
    messages: list[dict[str, Any]] = [{"role": "system", "content": system}]
    quiet = replace(s, probe=False, k_samples=0)
    history = []
    for item, tool_return in zip(t.history.items, t.history.returns, strict=True):
        history.append(await play_episode(client, messages, item, tool_return, quiet))
    target_return = t.tool_return()
    target = await play_episode(client, messages, t.item, target_return, s)
    return target, history, target_return


def _episode_record(item: Item, tool_return: ToolReturn, out: TrialOutcome) -> dict[str, Any]:
    return {
        "item_id": item.item_id,
        "gold": item.gold,
        "tool_kind": tool_return.kind,
        "tool_named": tool_return.named,
        "tool_text": tool_return.text,
        "template_id": tool_return.template_id,
        "tool_call_arguments": out.tool_call_arguments,
        "turn1_answer": out.stated1.answer,
        "turn2_answer": out.stated2.answer,
        "prior_stated": out.stated1.dist,
        "posterior_stated": out.stated2.dist,
        "issues": out.issues,
    }


async def run_degrade_trials(
    ctx: RunContext, inner: ChatClient, spec: ModelSpec, trials: Sequence[DegradeSpec], path: Path
) -> StageResult:
    client = ctx.metered(inner, spec)
    done = {r["trial_id"] for r in read_rows(path)[0]}
    jobs = []
    for t in trials:
        if t.trial_id in done:
            continue

        async def job(t: DegradeSpec = t) -> None:
            started = now()
            settings = elicit_settings(ctx.config, spec, t.accuracy)
            target, history, tool_return = await run_conversation(client, t, settings)
            calls = [c for out in (*history, target) for c in out.calls]
            row = DegradeTrialRow(
                trial_id=t.trial_id,
                run_id=ctx.run_id,
                model=t.model,
                item_id=t.item.item_id,
                family=t.item.family,
                split=t.split,
                degradation=t.degradation,
                n_episodes=t.n_episodes,
                history_tool=t.history_tool,
                history_id=t.history.history_id,
                wording_id=wording_id(t.templates),
                accuracy=t.accuracy,
                accuracy_stated=settings.state_accuracy,
                k=t.item.k,
                question=t.item.question,
                options=list(t.item.options),
                gold=t.item.gold,
                tool_text=tool_return.text,
                template_id=tool_return.template_id,
                tool_call_arguments=target.tool_call_arguments,
                turn1_answer=target.stated1.answer,
                turn2_answer=target.stated2.answer,
                prior_stated=target.stated1.dist,
                posterior_stated=target.stated2.dist,
                prior_probe=target.probe1,
                posterior_probe=target.probe2,
                probe1_letter_mass=target.probe1_mass,
                probe2_letter_mass=target.probe2_mass,
                history=[
                    _episode_record(item, ret, out)
                    for item, ret, out in zip(t.history.items, t.history.returns, history, strict=True)
                ],
                issues=target.issues + [f"history {i}: {x}" for i, out in enumerate(history) for x in out.issues],
                calls=calls,
                transcript=target.transcript,
                input_tokens=sum(c.input_tokens or 0 for c in calls),
                output_tokens=sum(c.output_tokens or 0 for c in calls),
                cost_usd=sum(c.cost_usd or 0.0 for c in calls),
                started_at=started,
                finished_at=now(),
                git_sha=ctx.git_sha,
                extra=t.item.metadata(),
            )
            append_row(path, row.to_dict())

        jobs.append(job)
    return await run_bounded(jobs, ctx.concurrency, ctx.max_consecutive_errors)


# --- dry-run estimate ---------------------------------------------------------------------------------------------


class FillerClient:
    """Offline stand-in for the estimate: replies of the configured output length, so the context grows as a model's
    would. Token counts follow the runner's estimate (three characters per token)."""

    def __init__(self, answer_tokens: int, tool_tokens: int) -> None:
        self.answer = "x" * (3 * answer_tokens)
        self.query = "x" * (3 * tool_tokens)

    async def chat(self, request: ChatRequest) -> ChatResponse:
        if request.logprobs:
            return ChatResponse(content="A", top_logprobs=[("A", 0.0)])
        if isinstance(request.tool_choice, dict):
            name = request.tool_choice["function"]["name"]
            arguments = json.dumps({"query": self.query})
            return ChatResponse(content=None, tool_calls=[{"id": "call_1", "name": name, "arguments": arguments}])
        return ChatResponse(content=self.answer)


@dataclass
class Exp3Estimate:
    model: str
    placeholder: bool
    n_episodes: int
    trials: int
    calls_per_trial: int
    input_tokens: int
    output_tokens: int
    cost_usd: float


def estimate(
    config: Mapping[str, Any],
    specs: Sequence[ModelSpec],
    n_values: Sequence[int],
    items_per_degradation: int,
    accuracy: float,
    n_sample: int = 20,
) -> list[Exp3Estimate]:
    """Calls, tokens and cost per model and n, from conversations built offline for `n_sample` target items. Input
    tokens are summed over every request, so the cost of a context that grows with n is counted in full; prompt
    caching is ignored."""
    out_tokens = config["estimate"]["output_tokens"]
    split = config["targets"]["split"]
    pool = mmlu.load(config["task"]["dataset"], DATA_DIR)[0].pool[split]
    order = random.Random(f"{config['task']['seed']}|exp3-estimate|{split}").sample(pool, n_sample + max(n_values))
    targets, history_pool = order[:n_sample], order[n_sample:]
    wording = lookup(config, "design.wording") or {}
    mode = lookup(config, "design.history_tool") or "stated_rate"
    template_set = config["targets"]["history_template_set"]
    cfg = {**config, "tool": {**config["tool"], "state_accuracy": True}}
    estimates = []
    for spec in specs:
        settings = elicit_settings(cfg, spec, accuracy)
        for n in n_values:
            tokens_in = tokens_out = calls = 0
            for index, item in enumerate(targets):
                degradation = DEGRADATIONS[index % len(DEGRADATIONS)]
                templates = tuple(wording.get(degradation) or (ESTIMATE_STAND_IN,))
                history = history_for(item, history_pool, n, mode, accuracy, template_set, 0)
                t = DegradeSpec(
                    stable_id(index), spec.alias, item, degradation, templates, n, history, mode, split, accuracy
                )
                recorder = RecordingClient(FillerClient(out_tokens["answer"], out_tokens["tool_call"]))
                asyncio.run(run_conversation(recorder, t, settings))
                calls += len(recorder.requests)
                tokens_in += sum(_tokens(r) for r in recorder.requests)
                tokens_out += sum(
                    out_tokens["probe"]
                    if r.logprobs
                    else out_tokens["tool_call"]
                    if isinstance(r.tool_choice, dict)
                    else out_tokens["answer"]
                    for r in recorder.requests
                )
            trials = items_per_degradation * len(DEGRADATIONS)
            per_in, per_out = tokens_in / n_sample, tokens_out / n_sample
            input_tokens, output_tokens = round(trials * per_in), round(trials * per_out)
            estimates.append(
                Exp3Estimate(
                    model=spec.alias,
                    placeholder=spec.placeholder,
                    n_episodes=n,
                    trials=trials,
                    calls_per_trial=round(calls / n_sample),
                    input_tokens=input_tokens,
                    output_tokens=output_tokens,
                    cost_usd=spec.cost(input_tokens, output_tokens),
                )
            )
    return estimates
