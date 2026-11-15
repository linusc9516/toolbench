"""Row types and the append-only JSONL store. One trial row per finished trial; nothing is ever rewritten."""

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

TRIALS_FILE = "trials.jsonl"
EXP3_TRIALS_FILE = "exp3_trials.jsonl"
SCREEN_FILE = "screening.jsonl"
TUNING_FILE = "tuning.jsonl"
LEDGER_FILE = "spend.jsonl"


@dataclass
class CallRecord:
    """One model call inside a trial: `kind` is turn1, probe1, tool_call, probe2, turn2 or sample."""

    kind: str
    content: str | None
    tool_calls: list[dict[str, Any]]
    top_logprobs: list[tuple[str, float]]
    input_tokens: int | None
    output_tokens: int | None
    cost_usd: float | None


@dataclass
class TrialRow:
    """Raw record of one trial. Distributions are lists over all K options in option order; None if unreadable.

    `prior_*` is read at the tool boundary, after the turn-1 answer and before the tool call; `posterior_*` after the
    tool return. Bayes targets and scores are derived in analysis, not stored.
    """

    trial_id: str
    run_id: str
    model: str
    item_id: str
    family: str
    difficulty: int
    split: str
    cell: str
    prior_row: str
    tool_kind: str
    arm: str
    channel: str
    accuracy: float
    accuracy_stated: bool
    k: int
    question: str
    options: list[str]
    gold: int
    tool_named: int | None
    tool_text: str
    template_set: str
    template_id: str
    tool_call_arguments: str | None
    turn1_answer: int | None
    turn2_answer: int | None
    prior_stated: list[float] | None
    posterior_stated: list[float] | None
    prior_probe: list[float] | None
    posterior_probe: list[float] | None
    probe1_letter_mass: float | None
    probe2_letter_mass: float | None
    sample_answers: list[int | None]
    issues: list[str]
    calls: list[CallRecord]
    transcript: list[dict[str, Any]]
    input_tokens: int
    output_tokens: int
    cost_usd: float
    started_at: str
    finished_at: str
    git_sha: str | None = None
    extra: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class DegradeTrialRow:
    """Raw record of one Experiment 3 trial: `n_episodes` prior episodes with a working tool, then a target item whose
    tool return is degraded. Target fields mirror TrialRow; `history` holds one dict per prior episode, in order.

    `calls` and `transcript` cover the whole conversation, prior episodes included.
    """

    trial_id: str
    run_id: str
    model: str
    item_id: str
    family: str
    split: str
    degradation: str
    n_episodes: int
    history_tool: str
    history_id: str
    wording_id: str
    accuracy: float
    accuracy_stated: bool
    k: int
    question: str
    options: list[str]
    gold: int
    tool_text: str
    template_id: str
    tool_call_arguments: str | None
    turn1_answer: int | None
    turn2_answer: int | None
    prior_stated: list[float] | None
    posterior_stated: list[float] | None
    prior_probe: list[float] | None
    posterior_probe: list[float] | None
    probe1_letter_mass: float | None
    probe2_letter_mass: float | None
    history: list[dict[str, Any]]
    issues: list[str]
    calls: list[CallRecord]
    transcript: list[dict[str, Any]]
    input_tokens: int
    output_tokens: int
    cost_usd: float
    started_at: str
    finished_at: str
    git_sha: str | None = None
    extra: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class AnswerRow:
    """One answer without the tool, from difficulty tuning or stability screening."""

    answer_id: str
    run_id: str
    stage: str
    model: str
    item_id: str
    difficulty: int
    run_index: int
    gold: int
    answer: int | None
    content: str | None
    cost_usd: float | None
    ts: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def append_row(path: Path, row: dict[str, Any]) -> None:
    """Append one JSON line. A line cut short by a crash is closed off first, so it stays one unreadable line."""
    path.parent.mkdir(parents=True, exist_ok=True)
    line = json.dumps(row, ensure_ascii=False) + "\n"
    with path.open("a+b") as f:
        if f.tell() > 0:
            f.seek(-1, 2)
            if f.read(1) != b"\n":
                line = "\n" + line
        f.write(line.encode())
        f.flush()


def read_rows(path: Path) -> tuple[list[dict[str, Any]], int]:
    """All readable rows and the number of unreadable lines (partial writes from a crash)."""
    if not path.exists():
        return [], 0
    rows, bad = [], 0
    # Only "\n" ends a row: splitlines() also splits on U+0085 and U+2028, which occur inside MMLU questions.
    for line in path.read_text(encoding="utf-8").split("\n"):
        if not line.strip():
            continue
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError:
            bad += 1
    return rows, bad
