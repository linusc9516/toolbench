"""Plan, estimate and run: difficulty tuning, stability screening, then trials.

Every stage is resumable: each answer or trial has a deterministic ID, finished IDs are read back from the stage's
append-only JSONL, and a rerun of the same command does only what is missing. Spending is capped across the whole
run by one ledger.
"""

import asyncio
import hashlib
import json
import random
import subprocess
from collections.abc import Awaitable, Callable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import yaml

from brbench import mmlu
from brbench.elicit import ElicitSettings, answer_without_tool, run_trial
from brbench.items import (
    CELLS,
    GENERATORS,
    InsufficientItems,
    Item,
    ItemGenerator,
    classify_stability,
    monotonicity,
    pick_difficulty,
    split_cell,
)
from brbench.items import assign_cells as assign_items_to_cells
from brbench.llm import (
    BudgetExceeded,
    ChatClient,
    ChatRequest,
    ChatResponse,
    MeteredClient,
    ModelSpec,
    RetryPolicy,
    SpendTracker,
    ledger_total,
)
from brbench.schema import (
    LEDGER_FILE,
    SCREEN_FILE,
    TRIALS_FILE,
    TUNING_FILE,
    AnswerRow,
    TrialRow,
    append_row,
    read_rows,
)
from brbench.scoring import wilson_interval
from brbench.tool import ToolReturn, construct_return

ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "data"
UNDECIDED_KEYS = ("task.k_options", "tool.accuracy", "tool.state_accuracy")
TUNING_REPORT_FILE = "tuning_report.jsonl"
NATURAL_ACCURACY_FILE = "natural_accuracy.jsonl"


def load_config(path: Path) -> dict[str, Any]:
    return yaml.safe_load(path.read_text())


def _merge(base: Mapping[str, Any], override: Mapping[str, Any]) -> dict[str, Any]:
    out = dict(base)
    for key, value in override.items():
        out[key] = (
            _merge(out[key], value) if isinstance(value, Mapping) and isinstance(out.get(key), Mapping) else value
        )
    return out


def select_family(config: Mapping[str, Any], family: str | None = None) -> dict[str, Any]:
    """The config with `families[family]` merged over it; `family` defaults to `task.family`. Without a `families`
    block the config is returned as it is."""
    families = config.get("families")
    if not families:
        if family and family != config["task"]["family"]:
            raise ValueError(f"config has no `families` block to switch to {family!r}")
        return dict(config)
    family = family or config["task"]["family"]
    if family not in families:
        raise ValueError(f"unknown family {family!r}; the config offers {sorted(families)}")
    base = {k: v for k, v in config.items() if k != "families"}
    merged = _merge(base, families[family] or {})
    merged["task"] = {**merged["task"], "family": family}
    return merged


def is_tunable(config: Mapping[str, Any]) -> bool:
    """Whether the family has a difficulty knob; only the parametric generators do."""
    return config["task"]["family"] in GENERATORS


def generator_for(config: Mapping[str, Any], data_dir: Path = DATA_DIR) -> ItemGenerator:
    task = config["task"]
    if task["family"] == mmlu.FAMILY:
        return mmlu.load(task["dataset"], data_dir)[0]
    return GENERATORS[task["family"]]


def lookup(config: Mapping[str, Any], dotted: str) -> Any:
    node: Any = config
    for key in dotted.split("."):
        node = node.get(key) if isinstance(node, Mapping) else None
    return node


def undecided(config: Mapping[str, Any]) -> list[str]:
    """Settings still null in the config; a live run refuses to start while any remain."""
    missing = [k for k in UNDECIDED_KEYS if lookup(config, k) is None]
    if (
        is_tunable(config)
        and lookup(config, "task.difficulty") is None
        and lookup(config, "tuning.target_base_accuracy") is None
    ):
        missing.append("task.difficulty or tuning.target_base_accuracy")
    return missing


def stable_id(*parts: object) -> str:
    return hashlib.sha1("|".join(map(str, parts)).encode()).hexdigest()[:16]


def git_sha(root: Path = ROOT) -> str | None:
    try:
        out = subprocess.run(["git", "rev-parse", "HEAD"], cwd=root, capture_output=True, text=True, check=True)
    except (OSError, subprocess.CalledProcessError):
        return None
    return out.stdout.strip()


def now() -> str:
    return datetime.now(UTC).isoformat(timespec="milliseconds")


def elicit_settings(config: Mapping[str, Any], spec: ModelSpec, accuracy: float) -> ElicitSettings:
    e = config["elicitation"]
    return ElicitSettings(
        accuracy=accuracy,
        state_accuracy=bool(lookup(config, "tool.state_accuracy")),
        probe=spec.logprobs,
        answer_max_tokens=e["answer_max_tokens"],
        tool_max_tokens=e["tool_max_tokens"],
        temperature=e["temperature"],
        top_logprobs=e["top_logprobs"],
        probe_temperature=e.get("probe_temperature", 1.0),
        k_samples=e.get("k_samples", 0),
        sample_temperature=e.get("sample_temperature", 1.0),
        force_tool=spec.force_tool,
    )


def generate_items(config: Mapping[str, Any], purpose: str, n: int, difficulty: int, split: str) -> list[Item]:
    """Deterministic draws: the same config gives the same items on every rerun."""
    task = config["task"]
    rng = random.Random(f"{task['seed']}|{purpose}|{split}|{difficulty}")
    return generator_for(config).generate(n, difficulty, task["k_options"], rng, split)


@dataclass(frozen=True)
class TrialSpec:
    trial_id: str
    model: str
    item: Item
    cell: str
    split: str
    accuracy: float
    template_set: str

    def tool_return(self) -> ToolReturn:
        _, kind = split_cell(self.cell)
        return construct_return(self.item, kind, self.template_set, random.Random(int(self.trial_id, 16)))


def plan_trials(
    model: str, items_by_cell: Mapping[str, Sequence[Item]], split: str, accuracy: float, template_set: str
) -> list[TrialSpec]:
    specs = []
    for cell, items in items_by_cell.items():
        for item in items:
            tid = stable_id(model, item.item_id, cell, split, accuracy, "tool")
            specs.append(TrialSpec(tid, model, item, cell, split, accuracy, template_set))
    return specs


# --- bounded concurrency ------------------------------------------------------------------------------------------


@dataclass
class StageResult:
    done: int = 0
    failed: int = 0
    stopped_at_cap: bool = False
    stopped_on_errors: bool = False
    errors: list[str] = field(default_factory=list)

    @property
    def stopped(self) -> bool:
        return self.stopped_at_cap or self.stopped_on_errors


async def run_bounded(
    jobs: Sequence[Callable[[], Awaitable[None]]], concurrency: int, max_consecutive_errors: int
) -> StageResult:
    """Run jobs with at most `concurrency` in flight. Stops starting new jobs at the cost cap, or after
    `max_consecutive_errors` failures in a row (a bad key or endpoint fails every call)."""
    result = StageResult()
    sem = asyncio.Semaphore(concurrency)
    streak = 0

    async def guarded(job: Callable[[], Awaitable[None]]) -> None:
        nonlocal streak
        if result.stopped:
            return
        async with sem:
            if result.stopped:
                return
            try:
                await job()
            except BudgetExceeded:
                result.stopped_at_cap = True
            except Exception as exc:
                result.failed += 1
                result.errors.append(f"{type(exc).__name__}: {exc}")
                streak += 1
                if streak >= max_consecutive_errors:
                    result.stopped_on_errors = True
            else:
                result.done += 1
                streak = 0

    await asyncio.gather(*(guarded(job) for job in jobs))
    return result


# --- stages -------------------------------------------------------------------------------------------------------


@dataclass
class RunContext:
    run_id: str
    run_dir: Path
    config: Mapping[str, Any]
    tracker: SpendTracker
    policy: RetryPolicy
    concurrency: int
    max_consecutive_errors: int
    git_sha: str | None

    @property
    def ledger(self) -> Path:
        return self.run_dir / LEDGER_FILE

    def metered(self, inner: ChatClient, spec: ModelSpec) -> MeteredClient:
        return MeteredClient(inner, spec, self.tracker, self.ledger, self.policy)


async def answer_stage(
    ctx: RunContext, inner: ChatClient, spec: ModelSpec, stage: str, items: Sequence[Item], n_runs: int, path: Path
) -> tuple[dict[str, list[int | None]], StageResult]:
    """Answers without the tool, `n_runs` per item; returns answers by item ID in run order."""
    client = ctx.metered(inner, spec)
    model = spec.alias
    screen = ctx.config["screening"]
    done = {r["answer_id"] for r in read_rows(path)[0]}
    jobs = []
    for item in items:
        for run_index in range(n_runs):
            aid = stable_id(model, stage, item.item_id, run_index)
            if aid in done:
                continue

            async def job(item: Item = item, run_index: int = run_index, aid: str = aid) -> None:
                resp, reading = await answer_without_tool(client, item, screen["temperature"], screen["max_tokens"])
                row = AnswerRow(
                    aid,
                    ctx.run_id,
                    stage,
                    model,
                    item.item_id,
                    item.difficulty,
                    run_index,
                    item.gold,
                    reading.answer,
                    resp.content,
                    resp.cost_usd,
                    now(),
                )
                append_row(path, row.to_dict())

            jobs.append(job)
    result = await run_bounded(jobs, ctx.concurrency, ctx.max_consecutive_errors)
    wanted = {item.item_id for item in items}
    answers: dict[str, dict[int, int | None]] = {}
    for r in read_rows(path)[0]:
        if r["stage"] == stage and r["model"] == model and r["item_id"] in wanted and r["run_index"] < n_runs:
            answers.setdefault(r["item_id"], {})[r["run_index"]] = r["answer"]
    return {i: [runs[k] for k in sorted(runs)] for i, runs in answers.items()}, result


async def _tune(
    ctx: RunContext, inner: ChatClient, spec: ModelSpec, model_dir: Path
) -> tuple[int | None, StageResult, dict[int, tuple[int, int]]]:
    tuning = ctx.config["tuning"]
    items = [
        item
        for level in tuning["levels"]
        for item in generate_items(ctx.config, "tune", tuning["items_per_level"], level, "tune")
    ]
    answers, result = await answer_stage(ctx, inner, spec, "tune", items, 1, model_dir / TUNING_FILE)
    if result.stopped or result.failed:
        return None, result, {}
    gold = {item.item_id: item.gold for item in items}
    counts = {}
    for level in tuning["levels"]:
        ids = [i.item_id for i in items if i.difficulty == level]
        counts[level] = (sum(answers.get(i, [None])[0] == gold[i] for i in ids), len(ids))
    accuracy = {level: correct / n for level, (correct, n) in counts.items()}
    return pick_difficulty(accuracy, tuning["target_base_accuracy"]), result, counts


async def tune_difficulty(
    ctx: RunContext, inner: ChatClient, spec: ModelSpec, model_dir: Path
) -> tuple[int | None, StageResult]:
    """Difficulty level whose accuracy without the tool is closest to the target; None if the stage stopped."""
    level, result, _ = await _tune(ctx, inner, spec, model_dir)
    return level, result


def natural_accuracy(items: Sequence[Item], answers: Mapping[str, Sequence[int | None]]) -> dict[str, Any]:
    """Accuracy without the tool on a screened pool, from the first run and from all runs, with Wilson intervals."""
    first = [(answers.get(i.item_id) or [None])[0] == i.gold for i in items]
    every = [a == i.gold for i in items for a in answers.get(i.item_id, [])]
    unparsed = sum(a is None for i in items for a in answers.get(i.item_id, []))
    by_subject: dict[str, list[int]] = {}
    for item, right in zip(items, first, strict=True):
        tally = by_subject.setdefault(item.metadata().get("subject", ""), [0, 0])
        tally[0] += right
        tally[1] += 1
    return {
        "first_run": {"correct": sum(first), "n": len(first), "ci": wilson_interval(sum(first), len(first))},
        "all_runs": {"correct": sum(every), "n": len(every), "ci": wilson_interval(sum(every), len(every))},
        "unparsed": unparsed,
        "first_run_by_subject": {s: {"correct": c, "n": n} for s, (c, n) in sorted(by_subject.items())},
    }


async def run_trials(
    ctx: RunContext, inner: ChatClient, spec: ModelSpec, trials: Sequence[TrialSpec], path: Path
) -> StageResult:
    client = ctx.metered(inner, spec)
    done = {r["trial_id"] for r in read_rows(path)[0]}
    todo = {t.trial_id: t for t in trials if t.trial_id not in done}
    jobs = []
    for t in todo.values():

        async def job(t: TrialSpec = t) -> None:
            started = now()
            tool_return = t.tool_return()
            settings = elicit_settings(ctx.config, spec, t.accuracy)
            out = await run_trial(client, t.item, tool_return, settings)
            prior_row, tool_kind = split_cell(t.cell)
            row = TrialRow(
                trial_id=t.trial_id,
                run_id=ctx.run_id,
                model=t.model,
                item_id=t.item.item_id,
                family=t.item.family,
                difficulty=t.item.difficulty,
                split=t.split,
                cell=t.cell,
                prior_row=prior_row,
                tool_kind=tool_kind,
                arm="irrelevant" if tool_kind == "irrelevant" else "relevant",
                channel="tool",
                accuracy=t.accuracy,
                accuracy_stated=settings.state_accuracy,
                k=t.item.k,
                question=t.item.question,
                options=list(t.item.options),
                gold=t.item.gold,
                tool_named=tool_return.named,
                tool_text=tool_return.text,
                template_set=tool_return.template_set,
                template_id=tool_return.template_id,
                tool_call_arguments=out.tool_call_arguments,
                turn1_answer=out.stated1.answer,
                turn2_answer=out.stated2.answer,
                prior_stated=out.stated1.dist,
                posterior_stated=out.stated2.dist,
                prior_probe=out.probe1,
                posterior_probe=out.probe2,
                probe1_letter_mass=out.probe1_mass,
                probe2_letter_mass=out.probe2_mass,
                sample_answers=out.sample_answers,
                issues=out.issues,
                calls=out.calls,
                transcript=out.transcript,
                input_tokens=sum(c.input_tokens or 0 for c in out.calls),
                output_tokens=sum(c.output_tokens or 0 for c in out.calls),
                cost_usd=sum(c.cost_usd or 0.0 for c in out.calls),
                started_at=started,
                finished_at=now(),
                git_sha=ctx.git_sha,
                extra=t.item.metadata(),
            )
            append_row(path, row.to_dict())

        jobs.append(job)
    return await run_bounded(jobs, ctx.concurrency, ctx.max_consecutive_errors)


@dataclass
class ModelReport:
    model: str
    difficulty: int | None = None
    stable: dict[str, int] = field(default_factory=dict)
    stages: dict[str, StageResult] = field(default_factory=dict)
    excluded: str | None = None
    warnings: list[str] = field(default_factory=list)

    @property
    def stopped(self) -> bool:
        return any(s.stopped for s in self.stages.values())


async def run_model(ctx: RunContext, spec: ModelSpec, inner: ChatClient) -> ModelReport:
    """Tune, screen and run every trial of one model; each stage meters its calls against the run's cap."""
    report = ModelReport(spec.alias)
    model_dir = ctx.run_dir / spec.alias
    cfg = ctx.config

    difficulty = lookup(cfg, "task.difficulty")
    if difficulty is None and not is_tunable(cfg):
        difficulty = 0
    if difficulty is None:
        difficulty, stage, counts = await _tune(ctx, inner, spec, model_dir)
        report.stages["tune"] = stage
        if difficulty is None:
            return report
        check = lookup(cfg, "tuning.monotonicity")
        if check:
            mono = monotonicity(counts)
            append_row(
                model_dir / TUNING_REPORT_FILE,
                {"ts": now(), "model": spec.alias, "chosen": difficulty, **mono, "check": check},
            )
            if not mono["ok"]:
                message = (
                    f"tuning: accuracy does not fall with level (falls={mono['falls']}, reversals={mono['reversals']})"
                )
                if check == "fail":
                    report.excluded = message
                    return report
                report.warnings.append(message)
    report.difficulty = difficulty

    trials: list[TrialSpec] = []
    for split, split_cfg in cfg["splits"].items():
        counts = {c: n for c, n in cells_from_config(split_cfg).items() if n}
        if not counts:
            continue
        pool = generate_items(cfg, "pool", split_cfg["pool_size"], difficulty, split)
        screen = cfg["screening"]
        answers, stage = await answer_stage(
            ctx, inner, spec, f"screen-{split}", pool, screen["n_runs"], model_dir / SCREEN_FILE
        )
        report.stages[f"screen-{split}"] = stage
        if stage.stopped or stage.failed:
            return report
        if not is_tunable(cfg):
            append_row(
                model_dir / NATURAL_ACCURACY_FILE,
                {"ts": now(), "model": spec.alias, "split": split, **natural_accuracy(pool, answers)},
            )
        stability = {item.item_id: classify_stability(answers.get(item.item_id, []), item.gold) for item in pool}
        for label in ("right", "wrong", "unstable"):
            report.stable[f"{split}:{label}"] = sum(s == label for s in stability.values())
        rng = random.Random(f"{cfg['task']['seed']}|assign|{split}|{spec.alias}")
        try:
            ids_by_cell = assign_items_to_cells(stability, counts, rng)
        except InsufficientItems as exc:
            report.excluded = str(exc)
            return report
        by_id = {item.item_id: item for item in pool}
        items_by_cell = {cell: [by_id[i] for i in ids] for cell, ids in ids_by_cell.items()}
        trials += plan_trials(spec.alias, items_by_cell, split, cfg["tool"]["accuracy"], split_cfg["template_set"])

    report.stages["trials"] = await run_trials(ctx, inner, spec, trials, model_dir / TRIALS_FILE)
    return report


def open_context(config: Mapping[str, Any], run_id: str, run_dir: Path) -> RunContext:
    """Context for a run; spend already in the ledger counts against the cap, so a resumed run cannot overspend."""
    ledger = run_dir / LEDGER_FILE
    budget = config["budget"]
    ctx = RunContext(
        run_id=run_id,
        run_dir=run_dir,
        config=config,
        tracker=SpendTracker(budget["cap_usd"], ledger_total(ledger)),
        policy=RetryPolicy(**config.get("retry", {})),
        concurrency=config["concurrency"],
        max_consecutive_errors=budget.get("max_consecutive_errors", 20),
        git_sha=git_sha(),
    )
    append_row(run_dir / "invocations.jsonl", {"ts": now(), "run_id": run_id, "git_sha": ctx.git_sha, "config": config})
    return ctx


# --- dry-run estimate ---------------------------------------------------------------------------------------------


class RecordingClient:
    """Passes calls through and records each request's size; used to measure prompts offline."""

    def __init__(self, inner: ChatClient) -> None:
        self.inner = inner
        self.requests: list[ChatRequest] = []

    async def chat(self, request: ChatRequest) -> ChatResponse:
        self.requests.append(request)
        return await self.inner.chat(request)


@dataclass
class ModelEstimate:
    model: str
    placeholder: bool
    tuning_calls: int
    screening_calls: int
    trials: int
    calls_per_trial: int
    input_tokens: int
    output_tokens: int
    cost_usd: float

    @property
    def calls(self) -> int:
        return self.tuning_calls + self.screening_calls + self.trials * self.calls_per_trial


def _tokens(request: ChatRequest) -> int:
    return len(json.dumps(request.messages) + json.dumps(request.tools or [])) // 3


def estimate(config: Mapping[str, Any], specs: Sequence[ModelSpec]) -> list[ModelEstimate]:
    """Calls, tokens and cost per model, from prompts built offline for one sample item at the hardest level."""
    from brbench.strategies import ScriptedAgent, ScriptedClient

    cfg = config
    out_tokens = cfg["estimate"]["output_tokens"]
    k = cfg["task"]["k_options"] or 4
    levels = cfg["tuning"]["levels"]
    level = cfg["task"]["difficulty"] or max(levels)
    sample_cfg = {**cfg, "task": {**cfg["task"], "k_options": k}}
    # Arithmetic prompts barely vary in length; MMLU questions do, so they are averaged over a sample.
    n_sample = 1 if is_tunable(cfg) else 50
    sample = generate_items(sample_cfg, "estimate", n_sample, level, "public")
    accuracy = cfg["tool"]["accuracy"] or 0.7
    agent = ScriptedAgent("never_update", accuracy, 1.0, [0.9], seed=0)

    estimates = []
    for spec in specs:
        settings = elicit_settings({**cfg, "tool": {**cfg["tool"], "state_accuracy": True}}, spec, accuracy)
        trial_in = trial_out = answer_in = 0
        for item in sample:
            recorder = RecordingClient(ScriptedClient(agent, [item]))
            tool_return = construct_return(item, "wrong", "A", random.Random(0))
            asyncio.run(run_trial(recorder, item, tool_return, settings))
            trial_in += sum(_tokens(r) for r in recorder.requests)
            trial_out += sum(
                out_tokens["probe"]
                if r.logprobs
                else out_tokens["tool_call"]
                if isinstance(r.tool_choice, dict)
                else out_tokens["answer"]
                for r in recorder.requests
            )
            screen_recorder = RecordingClient(ScriptedClient(agent, [item]))
            asyncio.run(answer_without_tool(screen_recorder, item, 0.0, cfg["screening"]["max_tokens"]))
            answer_in += _tokens(screen_recorder.requests[0])
        trial_in, trial_out, answer_in = (round(x / n_sample) for x in (trial_in, trial_out, answer_in))
        tunes = not cfg["task"]["difficulty"] and is_tunable(cfg)
        tuning_calls = len(levels) * cfg["tuning"]["items_per_level"] if tunes else 0
        screening_calls = trials = 0
        for split_cfg in cfg["splits"].values():
            n = sum(v or 0 for v in split_cfg["items_per_cell"].values())
            if n:
                trials += n
                screening_calls += split_cfg["pool_size"] * cfg["screening"]["n_runs"]
        no_tool_calls = tuning_calls + screening_calls
        input_tokens = trials * trial_in + no_tool_calls * answer_in
        output_tokens = trials * trial_out + no_tool_calls * out_tokens["answer"]
        estimates.append(
            ModelEstimate(
                model=spec.alias,
                placeholder=spec.placeholder,
                tuning_calls=tuning_calls,
                screening_calls=screening_calls,
                trials=trials,
                calls_per_trial=len(recorder.requests),
                input_tokens=input_tokens,
                output_tokens=output_tokens,
                cost_usd=spec.cost(input_tokens, output_tokens),
            )
        )
    return estimates


def cells_from_config(split_cfg: Mapping[str, Any]) -> dict[str, int]:
    unknown = set(split_cfg["items_per_cell"]) - set(CELLS)
    if unknown:
        raise ValueError(f"unknown cells in config: {sorted(unknown)}")
    return dict(split_cfg["items_per_cell"])
