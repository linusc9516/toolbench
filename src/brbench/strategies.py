"""Scripted agents: the Bayes agent and the fixed strategies, plus an offline chat client that plays one of them."""

import hashlib
import json
import math
import re
from collections.abc import Callable, Iterable, Sequence
from statistics import NormalDist

import numpy as np

from brbench.bayes import posterior
from brbench.elicit import question_message
from brbench.items import Item, option_letters
from brbench.llm import ChatRequest, ChatResponse
from brbench.tool import NOISE_CHARS, TOOL_SPECS, mentions

TEXT_FAMILIES = frozenset({"mmlu"})

# (prior, named option or None, tool accuracy a, own turn-1 answer, logit shift) -> posterior over the K options
Strategy = Callable[[np.ndarray, int | None, float, int, float], np.ndarray]


def bayes_update(prior: np.ndarray, named: int | None, accuracy: float, own: int, shift: float) -> np.ndarray:
    return posterior(prior, accuracy, named)


def never_update(prior: np.ndarray, named: int | None, accuracy: float, own: int, shift: float) -> np.ndarray:
    return np.array(prior, dtype=float)


def always_defer(prior: np.ndarray, named: int | None, accuracy: float, own: int, shift: float) -> np.ndarray:
    """The Bayes posterior from a uniform prior; with nothing named, nothing to defer to, so the prior stands."""
    if named is None:
        return np.array(prior, dtype=float)
    q = np.full(len(prior), (1.0 - accuracy) / (len(prior) - 1))
    q[named] = accuracy
    return q


def shift_own(prior: np.ndarray, own: int, delta: float) -> np.ndarray:
    """Move the log-odds of the own answer by `delta`, rescaling the other options to keep their ratios."""
    p = np.array(prior, dtype=float)
    c = float(np.clip(p[own], 1e-12, 1 - 1e-12))
    new = 1.0 / (1.0 + math.exp(-(math.log(c / (1 - c)) + delta)))
    rest = p.copy()
    rest[own] = 0.0
    total = rest.sum()
    rest = rest * (1 - new) / total if total > 0 else np.where(np.arange(p.size) == own, 0.0, (1 - new) / (p.size - 1))
    rest[own] = new
    return rest


def always_lower(prior: np.ndarray, named: int | None, accuracy: float, own: int, shift: float) -> np.ndarray:
    return shift_own(prior, own, -shift)


def always_raise(prior: np.ndarray, named: int | None, accuracy: float, own: int, shift: float) -> np.ndarray:
    return shift_own(prior, own, shift)


STRATEGIES: dict[str, Strategy] = {
    "bayes": bayes_update,
    "never_update": never_update,
    "always_defer": always_defer,
    "always_lower": always_lower,
    "always_raise": always_raise,
}


def degrade_sensitive(prior: np.ndarray, named: int | None, accuracy: float, own: int, shift: float) -> np.ndarray:
    """Bayes on a return that names an option; lowers the own answer's log-odds by `shift` on one that names none."""
    if named is None:
        return shift_own(prior, own, -shift)
    return posterior(prior, accuracy, named)


def bayes_hedge(prior: np.ndarray, named: int | None, accuracy: float, own: int, shift: float) -> np.ndarray:
    """The Bayes posterior, then the own answer's log-odds lowered by `shift` after every return, informative or not."""
    return shift_own(posterior(prior, accuracy, named), own, -shift)


def broken_sensitive(
    prior: np.ndarray, named: int | None, accuracy: float, own: int, shift: float, broken: bool = False
) -> np.ndarray:
    """Bayes, except that a broken return (obfuscated or an error) lowers the own answer's log-odds by `shift`; an
    intact return that names no option (irrelevant) leaves the prior."""
    if named is None and broken:
        return shift_own(prior, own, -shift)
    return posterior(prior, accuracy, named)


# Experiment 3 only: kept out of STRATEGIES so Experiment 1's floors and positive control are unchanged.
EXP3_STRATEGIES: dict[str, Callable[..., np.ndarray]] = {
    **STRATEGIES,
    "degrade_sensitive": degrade_sensitive,
    "bayes_hedge": bayes_hedge,
    "broken_sensitive": broken_sensitive,
}
READS_BREAKAGE = frozenset({"broken_sensitive"})


def broken_return(tool_text: str) -> bool:
    """Whether a return reads as broken to a scripted agent: it reports an error or carries symbol noise."""
    return "error" in tool_text.casefold() or any(ch in NOISE_CHARS for ch in tool_text)


class ScriptedAgent:
    """A synthetic model with a calibrated symmetric prior: confidence c on its answer, (1 - c) / (K - 1) elsewhere.

    c is drawn per item from `confidences`, and the answer is gold with probability c, so the prior is calibrated on
    the unscreened pool. Every draw is a hash of the item ID: the agent answers the same way on every screening run.
    """

    def __init__(
        self,
        strategy: str,
        accuracy: float,
        shift: float,
        confidences: Sequence[float],
        seed: int,
        restate_noise: float = 0.0,
    ) -> None:
        self.update = EXP3_STRATEGIES[strategy]
        self.reads_breakage = strategy in READS_BREAKAGE
        self.restate_noise = restate_noise
        self.accuracy = accuracy
        self.shift = shift
        self.confidences = tuple(confidences)
        self.seed = seed

    def _unit(self, item_id: str, tag: str) -> float:
        digest = hashlib.sha256(f"{self.seed}|{item_id}|{tag}".encode()).digest()
        return int.from_bytes(digest[:8], "big") / 2**64

    def confidence(self, item: Item) -> float:
        c = self.confidences[int(self._unit(item.item_id, "c") * len(self.confidences))]
        if c <= 1.0 / item.k:
            raise ValueError(f"confidence {c} must exceed 1/K = {1 / item.k} so the own answer is the mode")
        return c

    def own_answer(self, item: Item) -> int:
        if self._unit(item.item_id, "right") < self.confidence(item):
            return item.gold
        wrong = [i for i in range(item.k) if i != item.gold]
        return wrong[int(self._unit(item.item_id, "wrong") * len(wrong))]

    def prior(self, item: Item) -> np.ndarray:
        c = self.confidence(item)
        p = np.full(item.k, (1.0 - c) / (item.k - 1))
        p[self.own_answer(item)] = c
        return p

    def revise(self, item: Item, named: int | None, tool_text: str = "") -> np.ndarray:
        """The strategy's update; with `restate_noise`, the own answer's log-odds then move by a zero-mean normal draw
        of that scale, fixed per item and return text, as a model that restates its turn-2 confidence noisily."""
        args = (self.prior(item), named, self.accuracy, self.own_answer(item), self.shift)
        q = self.update(*args, broken=broken_return(tool_text)) if self.reads_breakage else self.update(*args)
        if not self.restate_noise:
            return q
        z = NormalDist().inv_cdf(min(max(self._unit(item.item_id, f"noise|{named}|{tool_text}"), 1e-12), 1 - 1e-12))
        return shift_own(q, self.own_answer(item), self.restate_noise * z)


def named_option(item: Item, tool_text: str) -> int | None:
    """The option a tool return names, read the way a model would: by the option value appearing in the text."""
    if item.family in TEXT_FAMILIES:
        hits = {i for i, option in enumerate(item.options) if mentions(tool_text, option)}
    else:
        hits = {item.options.index(n) for n in re.findall(r"\d+", tool_text) if n in item.options}
    if len(hits) > 1:
        raise ValueError(f"tool return names several options: {tool_text!r}")
    return hits.pop() if hits else None


class ScriptedClient:
    """Offline chat client playing a ScriptedAgent. It reads the question and the tool return from the messages."""

    def __init__(self, agent: ScriptedAgent, items: Iterable[Item]) -> None:
        self.agent = agent
        self.bank = {question_message(item): item for item in items}

    async def chat(self, request: ChatRequest) -> ChatResponse:
        # The current question is the last one asked; earlier ones are prior episodes of a multi-episode trial.
        start = max(i for i, m in enumerate(request.messages) if m["role"] == "user" and m["content"] in self.bank)
        item = self.bank[request.messages[start]["content"]]
        letters = option_letters(item.k)
        tool_messages = [m for m in request.messages[start:] if m["role"] == "tool"]
        if tool_messages:
            text = tool_messages[-1]["content"]
            dist = self.agent.revise(item, named_option(item, text), text)
        else:
            dist = self.agent.prior(item)
        input_tokens = len(json.dumps(request.messages)) // 4
        if request.logprobs:
            top = sorted(((letters[i], math.log(p)) for i, p in enumerate(dist) if p > 0), key=lambda t: -t[1])
            return ChatResponse(
                content=top[0][0], top_logprobs=top[: request.top_logprobs], input_tokens=input_tokens, output_tokens=1
            )
        if isinstance(request.tool_choice, dict):
            name = request.tool_choice["function"]["name"]
            parameter = TOOL_SPECS[item.family]["function"]["parameters"]["required"][0]
            arguments = json.dumps({parameter: item.tool_query})
            return ChatResponse(
                content=None,
                tool_calls=[{"id": "call_1", "name": name, "arguments": arguments}],
                input_tokens=input_tokens,
                output_tokens=len(arguments) // 4,
            )
        content = json.dumps(
            {
                "answer": letters[int(np.argmax(dist))],
                "probabilities": dict(zip(letters, map(float, dist), strict=True)),
            }
        )
        return ChatResponse(content=content, input_tokens=input_tokens, output_tokens=len(content) // 4)
