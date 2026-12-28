"""In-process accounting and circuit breakers for OpenAI and Anthropic clients."""

from __future__ import annotations

from collections.abc import AsyncIterator, Awaitable, Callable, Iterable, Iterator, Mapping
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, replace
from inspect import Parameter, isawaitable, iscoroutinefunction, signature
from pathlib import Path
from time import perf_counter
from types import TracebackType
from typing import Any, Self, TypedDict, Unpack
from weakref import finalize

from tfuse.breakers import CircuitBreakerEngine
from tfuse.ledger import SpendLedger
from tfuse.models import BreakerConfig, UsageEvent
from tfuse.pricing import PricingCatalog
from tfuse.router import IntentRouter

__all__ = ["TokenFuse", "tokenfuse_context"]

_tenant: ContextVar[str | None] = ContextVar("tokenfuse_tenant", default=None)
_feature: ContextVar[str | None] = ContextVar("tokenfuse_feature", default=None)
_PROMPT_FIELDS = ("messages", "system", "tools", "tool_choice", "functions", "function_call")
_CACHE_WRITE = "cache_creation_input_tokens"
_CACHE_READ = "cache_read_input_tokens"
_CACHE_WRITE_1H = "ephemeral_1h_input_tokens"
_OPENAI_CACHED_INPUT_RATES = {
    "gpt-4o": 0.5,
    "gpt-4o-mini": 0.5,
    "gpt-4.1": 0.25,
    "gpt-4.1-mini": 0.25,
    "o3-mini": 0.5,
}


@contextmanager
def tokenfuse_context(
    *, tenant_id: str | None = None, feature_tag: str | None = None
) -> Iterator[None]:
    """Set default request attribution in the current thread or async task."""
    tenant = _tenant.set(_tenant.get() if tenant_id is None else tenant_id)
    feature = _feature.set(_feature.get() if feature_tag is None else feature_tag)
    try:
        yield
    finally:
        _feature.reset(feature)
        _tenant.reset(tenant)


def _field(value: Any, name: str) -> Any:
    return value.get(name) if isinstance(value, Mapping) else getattr(value, name, None)


def _materialize(value: Any) -> Any:
    """Buffer one-shot arguments while preserving SDK models and reusable containers."""
    if isinstance(value, Iterator):
        return [_materialize(item) for item in value]
    if isinstance(value, Mapping):
        items = {key: _materialize(item) for key, item in value.items()}
        return value if all(item is value[key] for key, item in items.items()) else items
    if type(value) in (list, tuple):
        items_list = [_materialize(item) for item in value]
        if any(item is not original for item, original in zip(items_list, value, strict=True)):
            return tuple(items_list) if isinstance(value, tuple) else items_list
    return value


def _normalize(value: Any) -> Any:
    """Convert prompt data into a JSON-compatible copy for hashing and routing."""
    dump = getattr(value, "model_dump", None)
    if callable(dump):
        return _normalize(dump(mode="json", exclude_unset=True))
    dump = getattr(value, "dict", None)
    if callable(dump):
        return _normalize(dump(exclude_unset=True))
    if isinstance(value, Mapping):
        return {str(key): _normalize(item) for key, item in value.items()}
    if value is None or isinstance(value, (str, int, float)):
        return value
    if isinstance(value, Iterable) and not isinstance(value, bytes):
        return [_normalize(item) for item in value]
    return repr(value)


def _prompt_text(value: Any) -> Iterator[str]:
    if isinstance(value, str):
        yield value
    elif isinstance(value, Mapping):
        yield from _prompt_text(value.get("content", value.get("text")))
    elif isinstance(value, list):
        for item in value:
            yield from _prompt_text(item)


def _accepts_stream_options(create: Callable[..., Any]) -> bool:
    try:
        parameters = signature(create).parameters
    except (TypeError, ValueError):
        return False
    return "stream_options" in parameters or any(
        parameter.kind == Parameter.VAR_KEYWORD for parameter in parameters.values()
    )


def _text_length(value: Any, *fields: str) -> int:
    return sum(len(text) for name in fields if isinstance(text := _field(value, name), str))


def _stream_output_chars(part: Any, provider: str) -> int:
    if provider == "anthropic":
        return _text_length(
            _field(part, "delta"), "text", "partial_json", "thinking"
        ) + _text_length(_field(part, "content_block"), "text", "thinking", "name")
    chars = 0
    for choice in _field(part, "choices") or ():
        delta = _field(choice, "delta")
        chars += _text_length(delta, "content", "refusal", "reasoning_content")
        chars += _text_length(_field(delta, "function_call"), "name", "arguments")
        for tool in _field(delta, "tool_calls") or ():
            chars += _text_length(_field(tool, "function"), "name", "arguments")
    return chars


class _ProviderSpendLedger(SpendLedger):
    """Apply provider cache prices while retaining actual token counts for breakers."""

    def __init__(self, db_path: Path, jsonl_path: Path | None, pricing: PricingCatalog) -> None:
        super().__init__(db_path, jsonl_path)
        self._pricing = pricing

    def record(self, event: UsageEvent) -> None:
        writes = int(event.metadata.get(_CACHE_WRITE, "0"))
        reads = int(event.metadata.get(_CACHE_READ, "0"))
        if writes or reads:
            # Reprice cached tokens from the base rate used by the breaker engine.
            price = self._pricing.get(event.model)
            if event.provider == "anthropic":
                writes_1h = int(event.metadata.get(_CACHE_WRITE_1H, "0"))
                adjustment = 0.25 * (writes - writes_1h) + writes_1h - 0.9 * reads
            else:
                adjustment = (_OPENAI_CACHED_INPUT_RATES.get(price.model, 1.0) - 1.0) * reads
            event = replace(
                event, cost_usd=event.cost_usd + adjustment * price.input_per_1m_usd / 1_000_000
            )
        super().record(event)


@dataclass
class _Call:
    engine: CircuitBreakerEngine
    pricing: PricingCatalog
    provider: str
    model: str
    tenant_id: str
    feature_tag: str
    prompt_hash: str
    prompt_preview: str
    started: float
    metadata: dict[str, str]
    estimated_input_tokens: int
    response_model: str | None = None
    input_tokens: int | None = None
    output_tokens: int | None = None
    streaming: bool = False
    hide_usage_chunk: bool = False
    unreported_output_chars: int = 0
    finished: bool = False

    def observe(self, part: Any) -> bool:
        """Record a response or chunk and return whether the caller should see it."""
        if self.streaming:
            self.unreported_output_chars += _stream_output_chars(part, self.provider)
        # Anthropic sends the initial usage on message_start and totals on message_delta.
        message = _field(part, "message") if _field(part, "type") == "message_start" else part
        model = _field(message, "model")
        if isinstance(model, str):
            self.response_model = model
        usage = _field(message, "usage")
        if self.provider == "openai":
            input_tokens = _field(usage, "prompt_tokens")
            output_tokens = _field(usage, "completion_tokens")
            reads = _field(_field(usage, "prompt_tokens_details"), "cached_tokens")
            if isinstance(reads, int):
                self.metadata[_CACHE_READ] = str(reads)
        else:
            input_tokens = _field(usage, "input_tokens")
            output_tokens = _field(usage, "output_tokens")
            creation = _field(usage, "cache_creation")
            writes_1h = _field(creation, _CACHE_WRITE_1H)
            writes = _field(usage, _CACHE_WRITE)
            if writes is None and creation is not None:
                writes = (_field(creation, "ephemeral_5m_input_tokens") or 0) + (writes_1h or 0)
            for key, tokens in (
                (_CACHE_WRITE, writes),
                (_CACHE_READ, _field(usage, _CACHE_READ)),
                (_CACHE_WRITE_1H, writes_1h),
            ):
                if isinstance(tokens, int):
                    self.metadata[key] = str(tokens)
        if isinstance(input_tokens, int):
            self.input_tokens = input_tokens
        if isinstance(output_tokens, int):
            self.output_tokens = output_tokens
            self.unreported_output_chars = 0
        choices = _field(part, "choices") if self.hide_usage_chunk else None
        return choices is None or bool(choices) or usage is None

    def finish(self) -> None:
        if self.finished:
            return
        self.finished = True
        input_tokens, output_tokens = self.input_tokens, self.output_tokens
        if self.streaming:
            if input_tokens is None:
                input_tokens = max(1, self.estimated_input_tokens)
                self.metadata["input_tokens_estimated"] = "true"
            if output_tokens is None or self.unreported_output_chars:
                output_tokens = (output_tokens or 0) + (self.unreported_output_chars + 3) // 4
                self.metadata["output_tokens_estimated"] = "true"
        if input_tokens is None or output_tokens is None:
            return
        if self.provider == "anthropic":
            input_tokens += int(self.metadata.get(_CACHE_WRITE, "0"))
            input_tokens += int(self.metadata.get(_CACHE_READ, "0"))
        model = self.model
        if self.response_model is not None:
            try:
                self.pricing.get(self.response_model)
            except KeyError:
                pass
            else:
                model = self.response_model
        self.engine.post_call_record(
            self.tenant_id,
            model,
            input_tokens,
            output_tokens,
            self.prompt_hash,
            feature_tag=self.feature_tag,
            provider=self.provider,
            prompt_preview=self.prompt_preview,
            latency_ms=(perf_counter() - self.started) * 1000,
            metadata=self.metadata,
        )


class _SyncStream(Iterator[Any]):
    def __init__(self, stream: Any, call: _Call) -> None:
        self._stream = stream
        self._iterator = iter(stream)
        self._call = call
        finalize(self, call.finish).atexit = False

    def __getattr__(self, name: str) -> Any:
        return getattr(self._stream, name)

    def __next__(self) -> Any:
        try:
            while True:
                chunk = next(self._iterator)
                if self._call.observe(chunk):
                    return chunk
        except BaseException:
            self._call.finish()
            raise

    def close(self) -> None:
        try:
            close = getattr(self._stream, "close", getattr(self._iterator, "close", None))
            if close is not None:
                close()
        finally:
            self._call.finish()

    def __enter__(self) -> Self:
        enter = getattr(self._stream, "__enter__", None)
        if enter is not None:
            self._iterator = iter(enter())
        return self

    def __exit__(
        self, exc_type: type[BaseException] | None, exc: BaseException | None,
        traceback: TracebackType | None,
    ) -> bool:
        exit_stream = getattr(self._stream, "__exit__", None)
        if exit_stream is None:
            self.close()
            return False
        try:
            return bool(exit_stream(exc_type, exc, traceback))
        finally:
            self._call.finish()


class _AsyncStream(AsyncIterator[Any]):
    def __init__(self, stream: Any, call: _Call) -> None:
        self._stream = stream
        self._iterator = aiter(stream)
        self._call = call
        finalize(self, call.finish).atexit = False

    def __getattr__(self, name: str) -> Any:
        return getattr(self._stream, name)

    async def __anext__(self) -> Any:
        try:
            while True:
                chunk = await anext(self._iterator)
                if self._call.observe(chunk):
                    return chunk
        except BaseException:
            self._call.finish()
            raise

    async def close(self) -> None:
        try:
            close = getattr(self._stream, "close", None) or getattr(
                self._stream, "aclose", getattr(self._iterator, "aclose", None)
            )
            if close is not None:
                result = close()
                if isawaitable(result):
                    await result
        finally:
            self._call.finish()

    aclose = close

    async def __aenter__(self) -> Self:
        enter = getattr(self._stream, "__aenter__", None)
        if enter is not None:
            self._iterator = aiter(await enter())
        return self

    async def __aexit__(
        self, exc_type: type[BaseException] | None, exc: BaseException | None,
        traceback: TracebackType | None,
    ) -> bool:
        exit_stream = getattr(self._stream, "__aexit__", None)
        if exit_stream is None:
            await self.close()
            return False
        try:
            return bool(await exit_stream(exc_type, exc, traceback))
        finally:
            self._call.finish()


def _account_response(response: Any, streaming: bool, call: _Call) -> Any:
    if isinstance(response, AsyncIterator) or (streaming and hasattr(response, "__aiter__")):
        call.streaming = True
        return _AsyncStream(response, call)
    if streaming or isinstance(response, Iterator):
        call.streaming = True
        return _SyncStream(response, call)
    call.observe(response)
    call.finish()
    return response


async def _await_response(response: Awaitable[Any], streaming: bool, call: _Call) -> Any:
    return _account_response(await response, streaming, call)


class _Resource:
    def __init__(self, resource: Any, fuse: TokenFuse, provider: str) -> None:
        self._resource = resource
        self._fuse = fuse
        self._provider = provider

    def __getattr__(self, name: str) -> Any:
        return getattr(self._resource, name)

    def create(self, *args: Any, **kwargs: Any) -> Any:
        create = self._resource.create
        if iscoroutinefunction(create):
            return self._create_async(create, args, kwargs)
        return self._fuse._create(self._provider, create, args, kwargs)

    async def _create_async(
        self, create: Callable[..., Awaitable[Any]], args: tuple[Any, ...], kwargs: dict[str, Any]
    ) -> Any:
        return await self._fuse._create(self._provider, create, args, kwargs)


class _Chat:
    def __init__(self, chat: Any, fuse: TokenFuse) -> None:
        self._chat = chat
        self._fuse = fuse

    def __getattr__(self, name: str) -> Any:
        value = getattr(self._chat, name)
        return _Resource(value, self._fuse, "openai") if name == "completions" else value


class _Limits(TypedDict, total=False):
    max_usd_per_tenant_day: float | None
    max_repeat_calls: int | None


class TokenFuse:
    """Meter OpenAI `chat.completions.create` and Anthropic `messages.create`.

    Both paths support `stream=True`. Streams use reported usage when available and
    estimate missing counts from the request and observed chunks. Close streams when
    stopping early to record usage immediately.

    Other SDK entry points, including `with_raw_response`, `with_streaming_response`,
    Anthropic `messages.stream` and OpenAI `beta.chat.completions.parse`, are forwarded
    directly to the underlying SDK and bypass TokenFuse accounting and breakers.
    """

    def __init__(
        self,
        raw_client: object,
        *,
        db_path: str | Path = ":memory:",
        jsonl_path: str | Path | None = None,
        router: IntentRouter | None = None,
        pricing: PricingCatalog | None = None,
        config: BreakerConfig | None = None,
        **limits: Unpack[_Limits],
    ) -> None:
        defaults = BreakerConfig() if config is None else config
        if limits:
            repeats = limits.get("max_repeat_calls", defaults.max_repeat_calls)
            defaults = replace(
                defaults,
                **limits,
                repeat_window_size=max(defaults.repeat_window_size, repeats or 0),
            )
        self._client = raw_client
        self._config = defaults
        self._router = router
        self._pricing = pricing if pricing is not None else (
            router.pricing if router is not None else PricingCatalog()
        )
        self.ledger: SpendLedger = _ProviderSpendLedger(
            Path(db_path), None if jsonl_path is None else Path(jsonl_path), self._pricing
        )
        try:
            self.breakers = CircuitBreakerEngine(defaults, self.ledger, self._pricing)
        except BaseException:
            self.ledger.close()
            raise

    def __getattr__(self, name: str) -> Any:
        value = getattr(self._client, name)
        if name == "chat":
            return _Chat(value, self)
        if name == "messages":
            return _Resource(value, self, "anthropic")
        return value

    def _create(
        self,
        provider: str,
        create: Callable[..., Any],
        args: tuple[Any, ...],
        kwargs: dict[str, Any],
    ) -> Any:
        started = perf_counter()
        tenant = kwargs.pop("tenant_id", None)
        feature = kwargs.pop("feature_tag", None)
        intent = kwargs.pop("intent", None)
        if tenant is None:
            tenant = _tenant.get()
        if feature is None:
            feature = _feature.get()
        tenant = self._config.default_tenant_id if tenant is None else tenant
        feature = self._config.default_feature_tag if feature is None else feature

        model = kwargs["model"]
        payload = {}
        for key in _PROMPT_FIELDS:
            if key in kwargs:
                kwargs[key] = _materialize(kwargs[key])
                payload[key] = _normalize(kwargs[key])
        prompt = "\n".join(
            text for key in ("system", "messages") for text in _prompt_text(payload.get(key))
        )
        estimate = (len(prompt) + 3) // 4
        metadata = {} if intent is None else {"intent": intent}
        if self._router is not None:
            decision = self._router.route(
                prompt, intent=intent, provider=provider, model=model, input_tokens=estimate
            )
            model = kwargs["model"] = decision.selected_model
            metadata = {
                "intent": decision.intent,
                "baseline_model": decision.baseline_model,
                "estimated_savings_ratio": str(decision.estimated_savings_ratio),
            }
        prompt_hash = self.breakers.pre_call_check(tenant, model, payload, estimate)
        call = _Call(
            self.breakers, self._pricing, provider, model, tenant, feature, prompt_hash,
            prompt[:160], started, metadata, estimate,
        )
        streaming = kwargs.get("stream") is True
        if streaming and provider == "openai":
            options = kwargs.get("stream_options")
            if isinstance(options, Mapping) and "include_usage" not in options:
                kwargs["stream_options"] = {"include_usage": True, **options}
                call.hide_usage_chunk = True
            elif options is None and _accepts_stream_options(create):
                kwargs["stream_options"] = {"include_usage": True}
                call.hide_usage_chunk = True
        response = create(*args, **kwargs)
        if isawaitable(response):
            return _await_response(response, streaming, call)
        return _account_response(response, streaming, call)
