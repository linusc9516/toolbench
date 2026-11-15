"""Chat client for OpenAI-compatible endpoints, retry with back-off, and a spend meter with a hard cap."""

import asyncio
import json
import os
import random
import time
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Protocol

import yaml

from brbench.schema import append_row, read_rows

PLACEHOLDER = "TODO"


class BudgetExceeded(RuntimeError):
    """The next call could take spending past the run's cap; the run stops."""


class TransientError(RuntimeError):
    """A failure worth retrying (rate limit, timeout, 5xx)."""

    def __init__(self, message: str, retry_after: float | None = None) -> None:
        super().__init__(message)
        self.retry_after = retry_after


@dataclass(frozen=True)
class ModelSpec:
    """One entry of configs/models.yaml; prices in USD per million tokens."""

    alias: str
    provider: str
    model_id: str
    base_url: str | None
    api_key_env: str | None
    logprobs: bool
    price_in_per_mtok: float
    price_out_per_mtok: float
    placeholder: bool
    revision: str | None = None
    extra_body: dict[str, Any] | None = None
    # False where no provider accepts a named tool_choice: the call is then requested with "auto" after the nudge.
    force_tool: bool = True

    def cost(self, input_tokens: int, output_tokens: int) -> float:
        return (input_tokens * self.price_in_per_mtok + output_tokens * self.price_out_per_mtok) / 1e6


def load_models(path: Path) -> dict[str, ModelSpec]:
    """Model specs by alias; an entry with any TODO field is a placeholder and can never be called."""
    raw = yaml.safe_load(path.read_text())["models"]
    specs = {}
    for alias, entry in raw.items():
        specs[alias] = ModelSpec(
            alias=alias,
            provider=entry.get("provider", "openai_compatible"),
            model_id=str(entry.get("model_id", PLACEHOLDER)),
            base_url=entry.get("base_url"),
            api_key_env=entry.get("api_key_env"),
            logprobs=bool(entry.get("logprobs", False)),
            price_in_per_mtok=float(entry.get("price_in_per_mtok", 0.0)),
            price_out_per_mtok=float(entry.get("price_out_per_mtok", 0.0)),
            placeholder=bool(entry.get("placeholder", False)) or PLACEHOLDER in json.dumps(entry),
            revision=entry.get("revision"),
            extra_body=entry.get("extra_body"),
            force_tool=bool(entry.get("force_tool", True)),
        )
    return specs


@dataclass(frozen=True)
class ChatRequest:
    messages: list[dict[str, Any]]
    max_tokens: int
    temperature: float
    tools: list[dict[str, Any]] | None = None
    tool_choice: str | dict[str, Any] | None = None
    logprobs: bool = False
    top_logprobs: int = 0
    seed: int | None = None


@dataclass(frozen=True)
class ChatResponse:
    """`top_logprobs` holds (token, logprob) pairs for the first generated token only."""

    content: str | None
    tool_calls: list[dict[str, Any]] = field(default_factory=list)
    top_logprobs: list[tuple[str, float]] = field(default_factory=list)
    input_tokens: int | None = None
    output_tokens: int | None = None
    cost_usd: float | None = None


class ChatClient(Protocol):
    async def chat(self, request: ChatRequest) -> ChatResponse: ...


@dataclass(frozen=True)
class RetryPolicy:
    max_retries: int = 6
    base_delay: float = 2.0
    max_delay: float = 120.0


def _transient(exc: BaseException) -> tuple[bool, float | None]:
    if isinstance(exc, TransientError):
        return True, exc.retry_after
    import openai

    if isinstance(
        exc, openai.RateLimitError | openai.APITimeoutError | openai.APIConnectionError | openai.InternalServerError
    ):
        header = getattr(getattr(exc, "response", None), "headers", {}) or {}
        try:
            return True, float(header.get("retry-after")) if header.get("retry-after") else None
        except ValueError:
            return True, None
    return False, None


async def with_retries(
    call: Callable[[], Awaitable[ChatResponse]],
    policy: RetryPolicy,
    sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
) -> ChatResponse:
    """Run `call`, retrying transient failures with jittered exponential back-off or the server's Retry-After."""
    for attempt in range(policy.max_retries + 1):
        try:
            return await call()
        except Exception as exc:
            transient, retry_after = _transient(exc)
            if not transient or attempt == policy.max_retries:
                raise
            delay = retry_after or min(policy.max_delay, policy.base_delay * 2**attempt) * random.uniform(0.5, 1.5)
            await sleep(delay)
    raise AssertionError("unreachable")


class OpenAICompatClient:
    """One model behind an OpenAI-compatible endpoint: vLLM on RunPod, or a hosted API."""

    def __init__(self, spec: ModelSpec, timeout: float = 120.0) -> None:
        if spec.placeholder:
            raise ValueError(f"model {spec.alias} is a placeholder in configs/models.yaml; choose a model first")
        from openai import AsyncOpenAI

        api_key = os.environ.get(spec.api_key_env or "", "")
        if not api_key:
            raise ValueError(f"environment variable {spec.api_key_env} is not set (see .env.example)")
        self.spec = spec
        self._client = AsyncOpenAI(base_url=spec.base_url, api_key=api_key, max_retries=0, timeout=timeout)

    async def chat(self, request: ChatRequest) -> ChatResponse:
        kwargs: dict[str, Any] = {
            "model": self.spec.model_id,
            "messages": request.messages,
            "max_tokens": request.max_tokens,
            "temperature": request.temperature,
        }
        if request.tools is not None:
            kwargs["tools"] = request.tools
        if request.tool_choice is not None:
            kwargs["tool_choice"] = request.tool_choice
        if request.logprobs:
            kwargs["logprobs"] = True
            kwargs["top_logprobs"] = request.top_logprobs
        if request.seed is not None:
            kwargs["seed"] = request.seed
        if self.spec.extra_body:
            kwargs["extra_body"] = self.spec.extra_body
        resp = await self._client.chat.completions.create(**kwargs)
        choice = resp.choices[0]
        tool_calls = [
            {"id": tc.id, "name": tc.function.name, "arguments": tc.function.arguments}
            for tc in (choice.message.tool_calls or [])
        ]
        top: list[tuple[str, float]] = []
        if request.logprobs and choice.logprobs and choice.logprobs.content:
            top = [(t.token, t.logprob) for t in choice.logprobs.content[0].top_logprobs]
        usage = resp.usage
        return ChatResponse(
            content=choice.message.content,
            tool_calls=tool_calls,
            top_logprobs=top,
            input_tokens=usage.prompt_tokens if usage else None,
            output_tokens=usage.completion_tokens if usage else None,
        )


class SpendTracker:
    """Committed spend plus reservations for calls in flight; a reservation that would pass the cap is refused."""

    def __init__(self, cap_usd: float, spent_usd: float = 0.0) -> None:
        self.cap_usd = cap_usd
        self.spent_usd = spent_usd
        self.reserved_usd = 0.0

    def reserve(self, usd: float) -> None:
        if self.spent_usd + self.reserved_usd + usd > self.cap_usd:
            raise BudgetExceeded(
                f"cap ${self.cap_usd:.2f}: spent ${self.spent_usd:.4f}, in flight ${self.reserved_usd:.4f}, "
                f"next call up to ${usd:.4f}"
            )
        self.reserved_usd += usd

    def settle(self, reserved: float, actual: float) -> None:
        self.reserved_usd -= reserved
        self.spent_usd += actual


def max_input_tokens(request: ChatRequest) -> int:
    # Two characters per token over-counts English and still covers digit-per-token tokenizers on numeric items.
    text = json.dumps(request.messages) + json.dumps(request.tools or [])
    return len(text) // 2 + 64


class MeteredClient:
    """Wraps a client: reserves the worst-case cost before each call, logs actual cost to an append-only ledger."""

    def __init__(
        self,
        inner: ChatClient,
        spec: ModelSpec,
        tracker: SpendTracker,
        ledger: Path,
        policy: RetryPolicy,
        sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
    ) -> None:
        self.inner = inner
        self.spec = spec
        self.tracker = tracker
        self.ledger = ledger
        self.policy = policy
        self.sleep = sleep

    async def chat(self, request: ChatRequest) -> ChatResponse:
        worst = self.spec.cost(max_input_tokens(request), request.max_tokens)
        self.tracker.reserve(worst)
        actual = worst
        try:
            resp = await with_retries(lambda: self.inner.chat(request), self.policy, self.sleep)
            if resp.input_tokens is not None and resp.output_tokens is not None:
                actual = self.spec.cost(resp.input_tokens, resp.output_tokens)
        except BaseException:
            actual = 0.0
            raise
        finally:
            self.tracker.settle(worst, actual)
            append_row(self.ledger, {"ts": time.time(), "model": self.spec.alias, "cost_usd": actual})
        return replace(resp, cost_usd=actual)


def ledger_total(ledger: Path) -> float:
    """Total USD recorded in a spend ledger; zero if it does not exist yet."""
    rows, _ = read_rows(ledger)
    return float(sum(r["cost_usd"] for r in rows))
