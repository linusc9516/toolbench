"""Risk: an unattended overnight run overspends, or a resumed run duplicates or drops trials, and nobody notices."""

import asyncio
import random
from collections import Counter
from pathlib import Path

from brbench.items import ArithmeticGenerator
from brbench.llm import ModelSpec, RetryPolicy, SpendTracker, ledger_total
from brbench.runner import RunContext, plan_trials, run_trials
from brbench.schema import LEDGER_FILE, TRIALS_FILE, read_rows
from brbench.strategies import ScriptedAgent, ScriptedClient

CONFIG = {
    "tool": {"accuracy": 0.7, "state_accuracy": True},
    "elicitation": {"temperature": 0.0, "answer_max_tokens": 200, "tool_max_tokens": 100, "top_logprobs": 20},
}
SPEC = ModelSpec("priced", "scripted", "scripted", None, None, True, 1000.0, 1000.0, False)
N_TRIALS = 24


def context(run_dir: Path, cap: float) -> RunContext:
    return RunContext(
        run_id="guard",
        run_dir=run_dir,
        config=CONFIG,
        tracker=SpendTracker(cap, ledger_total(run_dir / LEDGER_FILE)),
        policy=RetryPolicy(max_retries=0),
        concurrency=4,
        max_consecutive_errors=5,
        git_sha=None,
    )


def setup() -> tuple[list, ScriptedClient]:
    items = ArithmeticGenerator().generate(N_TRIALS, 2, 4, random.Random(3), "public")
    trials = plan_trials(SPEC.alias, {"right_wrong": items}, "public", 0.7, "A")
    client = ScriptedClient(ScriptedAgent("bayes", 0.7, 1.0, [0.8], seed=1), items)
    return trials, client


def test_cost_cap_stops_the_run_and_holds_across_a_resume(tmp_path: Path) -> None:
    trials, client = setup()
    cap = 15.0
    first = asyncio.run(run_trials(context(tmp_path, cap), client, SPEC, trials, tmp_path / TRIALS_FILE))
    rows, _ = read_rows(tmp_path / TRIALS_FILE)
    assert first.stopped_at_cap
    assert 0 < len(rows) < N_TRIALS
    assert ledger_total(tmp_path / LEDGER_FILE) <= cap

    second = asyncio.run(run_trials(context(tmp_path, cap), client, SPEC, trials, tmp_path / TRIALS_FILE))
    assert second.stopped_at_cap
    assert ledger_total(tmp_path / LEDGER_FILE) <= cap


def test_resume_after_a_crash_neither_duplicates_nor_drops_trials(tmp_path: Path) -> None:
    trials, client = setup()
    path = tmp_path / TRIALS_FILE
    asyncio.run(run_trials(context(tmp_path, 15.0), client, SPEC, trials, path))
    with path.open("a") as f:
        f.write('{"trial_id": "cut short by a cr')  # a crash mid-write leaves a partial line

    final = asyncio.run(run_trials(context(tmp_path, 1e9), client, SPEC, trials, path))
    rows, bad = read_rows(path)
    assert not final.stopped and final.failed == 0
    assert bad == 1
    counts = Counter(r["trial_id"] for r in rows)
    assert set(counts) == {t.trial_id for t in trials}
    assert max(counts.values()) == 1
