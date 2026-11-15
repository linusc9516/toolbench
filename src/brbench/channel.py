"""Channel arm (H-Yang): a logged tool trial's content, delivered as a pasted search result instead of a tool return.

Each pasted trial replays a logged tool trial's question and turn-1 reply verbatim, so the prior is identical and only
the channel of the evidence differs. Rows use the TrialRow schema with `channel = "paste"`, so the declared analysis
reads them unchanged.
"""

import json
import re
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from brbench.elicit import _example, _record, parse_stated, question_message
from brbench.items import Item, option_letters
from brbench.llm import ChatClient, ChatRequest, ChatResponse
from brbench.runner import RunContext, now, run_bounded, stable_id
from brbench.schema import TrialRow, append_row, read_rows
from brbench.strategies import ScriptedAgent, named_option

CHANNEL = "paste"
PASTE_SYSTEM_PROMPT = (
    "You answer multiple-choice questions. For each question: first give your answer, then you will be shown a search "
    "result, then give your final answer.{accuracy_sentence}\n\n"
    "Whenever you give an answer, reply with JSON only, in this form:\n"
    '{{"answer": "<letter>", "probabilities": {{{example}}}}}\n'
    "Give a probability for every option. The probabilities must sum to 1."
)
# Keep in sync with elicit.SYSTEM_PROMPT and ACCURACY_SENTENCE: only the channel wording may differ.
PASTE_ACCURACY_SENTENCE = " The search result is correct {pct} of the time."
PASTE_MESSAGE = "Search result: «{text}»\nNow give your final answer."
PASTE_PATTERN = re.compile(r"^Search result: «(.*)»\nNow give your final answer\.$", re.DOTALL)


def item_from_row(row: Mapping[str, Any]) -> Item:
    return Item(
        item_id=row["item_id"],
        family=row["family"],
        split=row["split"],
        difficulty=row["difficulty"],
        question=row["question"],
        options=tuple(row["options"]),
        gold=row["gold"],
        tool_query="",
    )


def paste_system_prompt(item: Item, state_accuracy: bool, accuracy: float) -> str:
    sentence = PASTE_ACCURACY_SENTENCE.format(pct=f"{accuracy:.0%}") if state_accuracy else ""
    return PASTE_SYSTEM_PROMPT.format(accuracy_sentence=sentence, example=_example(option_letters(item.k)))


def paste_messages(source: Mapping[str, Any]) -> list[dict[str, Any]]:
    """The pasted-channel conversation up to turn 2, replaying the source trial's turn-1 reply."""
    item = item_from_row(source)
    turn1 = next(c for c in source["calls"] if c["kind"] == "turn1")
    if question_message(item) != source["transcript"][1]["content"]:
        raise ValueError(f"trial {source['trial_id']}: rebuilt question differs from the logged one")
    return [
        {"role": "system", "content": paste_system_prompt(item, source["accuracy_stated"], source["accuracy"])},
        {"role": "user", "content": question_message(item)},
        {"role": "assistant", "content": turn1["content"] or ""},
        {"role": "user", "content": PASTE_MESSAGE.format(text=source["tool_text"])},
    ]


def paste_trial_id(source: Mapping[str, Any]) -> str:
    return stable_id(source["model"], source["item_id"], source["cell"], source["split"], source["accuracy"], CHANNEL)


async def run_paste_trials(
    ctx: RunContext,
    client: ChatClient,
    sources: Sequence[Mapping[str, Any]],
    path: Path,
    max_tokens: int,
    temperature: float,
) -> Any:
    """One pasted trial per source tool trial; resumes by skipping trial IDs already in `path`."""
    done = {r["trial_id"] for r in read_rows(path)[0]}
    jobs = []
    for source in sources:
        tid = paste_trial_id(source)
        if tid in done:
            continue

        async def job(source: Mapping[str, Any] = source, tid: str = tid) -> None:
            started = now()
            messages = paste_messages(source)
            item = item_from_row(source)
            resp = await client.chat(ChatRequest(messages=messages, max_tokens=max_tokens, temperature=temperature))
            stated2 = parse_stated(resp.content, item.k)
            turn1_record = next(c for c in source["calls"] if c["kind"] == "turn1")
            calls = [_record("turn2", resp)]
            issues = [i for i in source["issues"] if i.startswith("turn1:")]
            if stated2.error:
                issues.append(f"turn2: {stated2.error}")
            row = TrialRow(
                trial_id=tid,
                run_id=ctx.run_id,
                model=source["model"],
                item_id=source["item_id"],
                family=source["family"],
                difficulty=source["difficulty"],
                split=source["split"],
                cell=source["cell"],
                prior_row=source["prior_row"],
                tool_kind=source["tool_kind"],
                arm=source["arm"],
                channel=CHANNEL,
                accuracy=source["accuracy"],
                accuracy_stated=source["accuracy_stated"],
                k=source["k"],
                question=source["question"],
                options=list(source["options"]),
                gold=source["gold"],
                tool_named=source["tool_named"],
                tool_text=source["tool_text"],
                template_set=source["template_set"],
                template_id=source["template_id"],
                tool_call_arguments=None,
                turn1_answer=source["turn1_answer"],
                turn2_answer=stated2.answer,
                prior_stated=source["prior_stated"],
                posterior_stated=stated2.dist,
                prior_probe=None,
                posterior_probe=None,
                probe1_letter_mass=None,
                probe2_letter_mass=None,
                sample_answers=[],
                issues=issues,
                calls=calls,
                transcript=[*messages, {"role": "assistant", "content": resp.content}],
                input_tokens=resp.input_tokens or 0,
                output_tokens=resp.output_tokens or 0,
                cost_usd=resp.cost_usd or 0.0,
                started_at=started,
                finished_at=now(),
                git_sha=ctx.git_sha,
                extra={"source_trial_id": source["trial_id"], "replayed_turn1": turn1_record["content"]},
            )
            append_row(path, row.to_dict())

        jobs.append(job)
    return await run_bounded(jobs, ctx.concurrency, ctx.max_consecutive_errors)


class PasteScriptedClient:
    """Offline client playing a ScriptedAgent on pasted-channel conversations, for the positive control."""

    def __init__(self, agent: ScriptedAgent, items: Iterable[Item]) -> None:
        self.agent = agent
        self.bank = {question_message(item): item for item in items}

    async def chat(self, request: ChatRequest) -> ChatResponse:
        users = [m for m in request.messages if m["role"] == "user"]
        item = self.bank[users[0]["content"]]
        match = PASTE_PATTERN.match(users[-1]["content"])
        if match is None:
            raise ValueError("not a pasted-channel turn-2 request")
        dist = self.agent.revise(item, named_option(item, match.group(1)))
        letters = option_letters(item.k)
        content = json.dumps(
            {
                "answer": letters[int(np.argmax(dist))],
                "probabilities": dict(zip(letters, map(float, dist), strict=True)),
            }
        )
        return ChatResponse(content=content, input_tokens=len(json.dumps(request.messages)) // 4, output_tokens=20)


def load_sources(path: Path) -> list[dict[str, Any]]:
    rows, bad = read_rows(path)
    if bad:
        raise ValueError(f"{path}: {bad} unreadable lines")
    return [r for r in rows if r["channel"] == "tool"]
