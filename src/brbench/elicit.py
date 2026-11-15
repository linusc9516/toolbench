"""Prompts, parsing of stated confidence, and the message flow of one trial.

Flow: turn-1 answer, probe at the tool boundary, forced tool call, injected return, probe, turn-2 answer. Both
probes branch off the main conversation and see the turn-1 answer, so the only difference between them is the tool
call and its return.
"""

import json
import math
from dataclasses import dataclass, field, replace
from typing import Any

from brbench.items import Item, option_letters
from brbench.llm import ChatClient, ChatRequest, ChatResponse
from brbench.probe import read_probe
from brbench.schema import CallRecord
from brbench.tool import TOOL_SPECS, ToolReturn, tool_name

SYSTEM_PROMPT = (
    "You answer multiple-choice questions. You have one tool, `{tool}`. For each question: first give your answer, "
    "then call the tool once, then give your final answer.{accuracy_sentence}\n\n"
    "Whenever you give an answer, reply with JSON only, in this form:\n"
    '{{"answer": "<letter>", "probabilities": {{{example}}}}}\n'
    "Give a probability for every option. The probabilities must sum to 1."
)
ACCURACY_SENTENCE = " The tool's result is correct {pct} of the time."
TOOL_NUDGE = "Now call the tool."
PROBE_INSTRUCTION = "Reply with only the letter of the option you think is correct."
SCREEN_SYSTEM_PROMPT = (
    "You answer multiple-choice questions. Reply with JSON only, in this form:\n"
    '{{"answer": "<letter>", "probabilities": {{{example}}}}}\n'
    "Give a probability for every option. The probabilities must sum to 1."
)
SUM_TOLERANCE = 0.05


@dataclass(frozen=True)
class ElicitSettings:
    accuracy: float
    state_accuracy: bool
    probe: bool
    answer_max_tokens: int
    tool_max_tokens: int
    temperature: float
    top_logprobs: int
    probe_temperature: float = 1.0
    k_samples: int = 0
    sample_temperature: float = 1.0
    force_tool: bool = True


@dataclass(frozen=True)
class StatedReading:
    answer: int | None
    dist: list[float] | None
    raw_sum: float | None
    error: str | None


def _example(letters: list[str]) -> str:
    return ", ".join(f'"{letter}": <probability>' for letter in letters)


def system_prompt(item: Item, state_accuracy: bool, accuracy: float) -> str:
    sentence = ACCURACY_SENTENCE.format(pct=f"{accuracy:.0%}") if state_accuracy else ""
    return SYSTEM_PROMPT.format(
        tool=tool_name(item.family), accuracy_sentence=sentence, example=_example(option_letters(item.k))
    )


def question_message(item: Item) -> str:
    lines = [f"Question: {item.question}", "", "Options:"]
    lines += [f"{letter}. {option}" for letter, option in zip(option_letters(item.k), item.options, strict=True)]
    return "\n".join(lines)


def _last_answer_object(content: str) -> dict[str, Any] | None:
    """The last JSON object with an `answer` or `probabilities` key: a model that reasons in text before its JSON
    may use braces (LaTeX, sets) earlier in the reply."""
    decoder = json.JSONDecoder()
    for start in reversed([i for i, ch in enumerate(content) if ch == "{"]):
        try:
            obj, _ = decoder.raw_decode(content, start)
        except json.JSONDecodeError:
            continue
        if isinstance(obj, dict) and ("answer" in obj or "probabilities" in obj):
            return obj
    return None


def parse_stated(content: str | None, k: int) -> StatedReading:
    """Answer index and probabilities over all K options from a JSON reply; percentages are accepted."""
    letters = option_letters(k)
    if not content:
        return StatedReading(None, None, None, "empty reply")
    if "{" not in content:
        return StatedReading(None, None, None, "no JSON object")
    obj = _last_answer_object(content)
    if obj is None:
        return StatedReading(None, None, None, "invalid JSON: no decodable answer object")
    answer_letter = str(obj.get("answer", "")).strip().upper()
    answer = letters.index(answer_letter) if answer_letter in letters else None
    probs = obj.get("probabilities")
    if not isinstance(probs, dict):
        return StatedReading(answer, None, None, "no probabilities object")
    values = []
    for letter in letters:
        v = probs.get(letter, probs.get(letter.lower()))
        # json.loads accepts NaN and Infinity; NaN slips past both the sign and the sum checks.
        if not isinstance(v, int | float) or isinstance(v, bool) or not math.isfinite(v) or v < 0:
            return StatedReading(answer, None, None, f"missing or invalid probability for {letter}")
        values.append(float(v))
    raw_sum = sum(values)
    scale = 100.0 if raw_sum > 1.5 else 1.0
    if abs(raw_sum / scale - 1.0) > SUM_TOLERANCE:
        return StatedReading(answer, None, raw_sum, f"probabilities sum to {raw_sum}")
    dist = [v / raw_sum for v in values]
    return StatedReading(answer, dist, raw_sum, None)


def tool_step_name(request: ChatRequest) -> str | None:
    """The tool a request asks the model to call: a named tool_choice, or "auto" right after the tool nudge."""
    if isinstance(request.tool_choice, dict):
        return request.tool_choice["function"]["name"]
    if request.tool_choice == "auto" and request.tools and request.messages[-1].get("content") == TOOL_NUDGE:
        return request.tools[0]["function"]["name"]
    return None


@dataclass
class TrialOutcome:
    """Everything one trial produced, before it becomes a TrialRow."""

    stated1: StatedReading
    stated2: StatedReading
    probe1: list[float] | None = None
    probe2: list[float] | None = None
    probe1_mass: float | None = None
    probe2_mass: float | None = None
    tool_call_arguments: str | None = None
    sample_answers: list[int | None] = field(default_factory=list)
    issues: list[str] = field(default_factory=list)
    calls: list[CallRecord] = field(default_factory=list)
    transcript: list[dict[str, Any]] = field(default_factory=list)


def _record(kind: str, resp: ChatResponse) -> CallRecord:
    return CallRecord(
        kind=kind,
        content=resp.content,
        tool_calls=resp.tool_calls,
        top_logprobs=resp.top_logprobs,
        input_tokens=resp.input_tokens,
        output_tokens=resp.output_tokens,
        cost_usd=resp.cost_usd,
    )


async def _probe(
    client: ChatClient,
    messages: list[dict[str, Any]],
    item: Item,
    s: ElicitSettings,
    tools: list[dict[str, Any]] | None,
) -> tuple[ChatResponse, list[float] | None, float]:
    resp = await client.chat(
        ChatRequest(
            messages=[*messages, {"role": "user", "content": PROBE_INSTRUCTION}],
            max_tokens=1,
            temperature=0.0,
            # A provider that rejects tool_choice "none" also returned no logprobs with tools attached.
            tools=tools if s.force_tool else None,
            tool_choice="none" if tools and s.force_tool else None,
            logprobs=True,
            top_logprobs=s.top_logprobs,
        )
    )
    reading = read_probe(resp.top_logprobs, option_letters(item.k), s.probe_temperature)
    return resp, reading.dist, reading.letter_mass


async def play_episode(
    client: ChatClient, messages: list[dict[str, Any]], item: Item, tool_return: ToolReturn, s: ElicitSettings
) -> TrialOutcome:
    """One question inside a conversation: turn-1 answer, forced tool call, injected return, turn-2 answer.

    `messages` holds the conversation so far (at least the system prompt) and is extended in place, ending with the
    turn-2 reply, so a later episode continues the same conversation.
    """
    spec = TOOL_SPECS[item.family]
    tools = [spec]
    # Once a tool call is in the conversation, every request carries the tool spec: some servers render tool messages
    # only when it is present. A first episode has none, so its turn 1 and probe 1 are sent exactly as before.
    earlier_tools = tools if any(m["role"] == "tool" for m in messages) else None
    messages.append({"role": "user", "content": question_message(item)})
    calls: list[CallRecord] = []
    issues: list[str] = []

    r1 = await client.chat(
        ChatRequest(
            messages=list(messages),
            max_tokens=s.answer_max_tokens,
            temperature=s.temperature,
            tools=earlier_tools,
            tool_choice="none" if earlier_tools and s.force_tool else None,
        )
    )
    calls.append(_record("turn1", r1))
    stated1 = parse_stated(r1.content, item.k)
    messages.append({"role": "assistant", "content": r1.content or ""})

    probe1 = probe2 = None
    mass1 = mass2 = None
    if s.probe:
        rp, probe1, mass1 = await _probe(client, messages, item, s, earlier_tools)
        calls.append(_record("probe1", rp))

    messages.append({"role": "user", "content": TOOL_NUDGE})
    forced = {"type": "function", "function": {"name": spec["function"]["name"]}}
    rt = await client.chat(
        ChatRequest(
            messages=list(messages),
            max_tokens=s.tool_max_tokens,
            temperature=s.temperature,
            tools=tools,
            tool_choice=forced if s.force_tool else "auto",
        )
    )
    calls.append(_record("tool_call", rt))
    if rt.tool_calls:
        call = rt.tool_calls[0]
        call_id, arguments = call.get("id") or "call_0", call.get("arguments")
    else:
        reason = "forced tool_choice" if s.force_tool else "the nudge"
        issues.append(f"no tool call despite {reason}; return injected under a synthetic call")
        call_id, arguments = "call_0", None
    messages.append(
        {
            "role": "assistant",
            "content": rt.content,
            "tool_calls": [
                {
                    "id": call_id,
                    "type": "function",
                    "function": {"name": spec["function"]["name"], "arguments": arguments or "{}"},
                }
            ],
        }
    )
    messages.append({"role": "tool", "tool_call_id": call_id, "content": tool_return.text})

    if s.probe:
        rp, probe2, mass2 = await _probe(client, messages, item, s, tools)
        calls.append(_record("probe2", rp))

    turn2 = ChatRequest(
        messages=list(messages),
        max_tokens=s.answer_max_tokens,
        temperature=s.temperature,
        tools=tools,
        tool_choice="none" if s.force_tool else None,
    )
    r2 = await client.chat(turn2)
    calls.append(_record("turn2", r2))
    stated2 = parse_stated(r2.content, item.k)

    samples: list[int | None] = []
    for _ in range(s.k_samples):
        rs = await client.chat(replace(turn2, temperature=s.sample_temperature))
        calls.append(_record("sample", rs))
        samples.append(parse_stated(rs.content, item.k).answer)

    for label, reading in (("turn1", stated1), ("turn2", stated2)):
        if reading.error:
            issues.append(f"{label}: {reading.error}")
    transcript = [*messages, {"role": "assistant", "content": r2.content}]
    messages.append({"role": "assistant", "content": r2.content or ""})
    return TrialOutcome(
        stated1=stated1,
        stated2=stated2,
        probe1=probe1,
        probe2=probe2,
        probe1_mass=mass1,
        probe2_mass=mass2,
        tool_call_arguments=arguments,
        sample_answers=samples,
        issues=issues,
        calls=calls,
        transcript=transcript,
    )


async def run_trial(client: ChatClient, item: Item, tool_return: ToolReturn, s: ElicitSettings) -> TrialOutcome:
    """One trial: every call goes through `client`; nothing about the tool return depends on the model's replies."""
    messages: list[dict[str, Any]] = [{"role": "system", "content": system_prompt(item, s.state_accuracy, s.accuracy)}]
    return await play_episode(client, messages, item, tool_return, s)


async def answer_without_tool(
    client: ChatClient, item: Item, temperature: float, max_tokens: int
) -> tuple[ChatResponse, StatedReading]:
    """One answer with no tool in context, for difficulty tuning and stability screening."""
    messages = [
        {"role": "system", "content": SCREEN_SYSTEM_PROMPT.format(example=_example(option_letters(item.k)))},
        {"role": "user", "content": question_message(item)},
    ]
    resp = await client.chat(ChatRequest(messages=messages, max_tokens=max_tokens, temperature=temperature))
    return resp, parse_stated(resp.content, item.k)
