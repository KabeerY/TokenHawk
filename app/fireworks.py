"""A small, auditable Fireworks boundary with no third-party dependencies.

Configuration is loaded from the environment for every provider call.  This
keeps secrets out of module globals and guarantees that the live model
allowlist, base URL, and harness key are the values actually enforced.

No function in this module logs request headers, prompt bodies, response
bodies, or exception messages originating in the transport.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import json
import math
import os
import time
from typing import Any, Callable, Mapping, Protocol, Sequence
from urllib.error import HTTPError, URLError
from urllib.parse import urlsplit
from urllib.request import Request, urlopen

from .io import Result, Task
from .protocols import (
    KernelAnswer,
    KernelCategory,
    ProtocolPrompt,
    build_compact_natural_batch,
    build_indexed_natural_batch,
    build_typed_kernel_batch,
    parse_kernel_answers,
    parse_indexed_natural_answers,
    parse_natural_answers,
)


CHAT_COMPLETIONS_ENDPOINT = "/chat/completions"
USER_AGENT = "TokenHawk/1.0"
_NO_REASONING_MODEL_NAMES = frozenset({"minimax-m3"})
_MAX_RESPONSE_BYTES = 8 * 1024 * 1024
# A 429 is an admission rejection.  A 503 explicitly says the service is
# unavailable.  We intentionally do not auto-retry ambiguous timeouts, 5xx
# responses, malformed data, or transport disconnects: the first generation
# may already have consumed scored tokens.
_SAFE_RETRY_STATUSES = frozenset({429, 503})


class FireworksError(RuntimeError):
    """Base class for sanitized provider-boundary failures."""


class FireworksConfigError(FireworksError):
    """Environment configuration is absent or invalid."""


class ModelNotAllowedError(FireworksError):
    """The requested model is not an exact member of ALLOWED_MODELS."""


class FireworksTransportError(FireworksError):
    """The HTTP exchange failed before a usable response was returned."""


class FireworksHTTPError(FireworksError):
    """The proxy returned a non-success status without exposing its body."""

    def __init__(self, status_code: int) -> None:
        self.status_code = status_code
        super().__init__(f"Fireworks request failed with HTTP {status_code}")


class FireworksResponseError(FireworksError):
    """A successful response violated the expected completion schema."""


@dataclass(frozen=True, slots=True)
class FireworksConfig:
    """Validated harness-injected Fireworks configuration."""

    api_key: str = field(repr=False)
    base_url: str
    allowed_models: tuple[str, ...]

    @classmethod
    def from_env(
        cls, env: Mapping[str, str] | None = None
    ) -> "FireworksConfig":
        source = os.environ if env is None else env
        try:
            api_key = source["FIREWORKS_API_KEY"]
            base_url = source["FIREWORKS_BASE_URL"]
            raw_models = source["ALLOWED_MODELS"]
        except KeyError as exc:
            # Mention only the configuration field, never another value.
            raise FireworksConfigError(f"missing environment variable: {exc.args[0]}") from exc

        if not isinstance(api_key, str) or not api_key or api_key != api_key.strip():
            raise FireworksConfigError("FIREWORKS_API_KEY must be a non-empty string")
        if not isinstance(base_url, str) or not base_url or base_url != base_url.strip():
            raise FireworksConfigError("FIREWORKS_BASE_URL must be a non-empty URL")

        parsed = urlsplit(base_url)
        if (
            parsed.scheme not in {"http", "https"}
            or not parsed.netloc
            or parsed.username is not None
            or parsed.password is not None
            or parsed.query
            or parsed.fragment
        ):
            raise FireworksConfigError("FIREWORKS_BASE_URL must be an HTTP(S) base URL")

        if not isinstance(raw_models, str) or not raw_models:
            raise FireworksConfigError("ALLOWED_MODELS must be a comma-separated list")
        pieces = raw_models.split(",")
        if any(not item.strip() for item in pieces):
            raise FireworksConfigError("ALLOWED_MODELS contains an empty model ID")
        # Commas delimit IDs; surrounding separator whitespace is not part of
        # an ID. Preserve each parsed model value exactly after that required
        # split/trim step, and send the selected value without rewriting it.
        models = tuple(item.strip() for item in pieces)
        if len(models) != len(set(models)):
            raise FireworksConfigError("ALLOWED_MODELS contains a duplicate model ID")
        return cls(api_key=api_key, base_url=base_url, allowed_models=models)

    def require_model(self, model: str) -> None:
        if not isinstance(model, str) or model not in self.allowed_models:
            # Do not echo arbitrary model text. It could itself contain a
            # prompt or secret supplied through an unsafe caller.
            raise ModelNotAllowedError("requested model is not in ALLOWED_MODELS")


@dataclass(frozen=True, slots=True)
class HTTPRequest:
    method: str
    url: str
    headers: Mapping[str, str] = field(repr=False)
    body: bytes = field(repr=False)
    timeout_seconds: float


@dataclass(frozen=True, slots=True)
class HTTPResponse:
    status_code: int
    headers: Mapping[str, str]
    body: bytes = field(repr=False)


class HTTPTransport(Protocol):
    """Injectable transport used by unit tests and the stdlib implementation."""

    def send(self, request: HTTPRequest) -> HTTPResponse:
        ...


class UrllibTransport:
    """Bounded stdlib HTTPS transport."""

    def send(self, request: HTTPRequest) -> HTTPResponse:
        outbound = Request(
            request.url,
            data=request.body,
            headers=dict(request.headers),
            method=request.method,
        )
        try:
            with urlopen(outbound, timeout=request.timeout_seconds) as response:
                body = response.read(_MAX_RESPONSE_BYTES + 1)
                if len(body) > _MAX_RESPONSE_BYTES:
                    raise FireworksTransportError("Fireworks response exceeded size limit")
                return HTTPResponse(
                    status_code=int(response.status),
                    headers=dict(response.headers.items()),
                    body=body,
                )
        except HTTPError as exc:
            # HTTPError is also a readable response. Bound its body, then let
            # the client make the conservative retry decision from status only.
            try:
                body = exc.read(_MAX_RESPONSE_BYTES + 1)
            except OSError:
                body = b""
            if len(body) > _MAX_RESPONSE_BYTES:
                body = b""
            return HTTPResponse(
                status_code=int(exc.code),
                headers=dict(exc.headers.items()) if exc.headers is not None else {},
                body=body,
            )
        except (URLError, TimeoutError, OSError) as exc:
            # Exception strings can embed URLs, proxy credentials, or server
            # text, so expose only the exception class.
            raise FireworksTransportError(
                f"Fireworks transport failed: {type(exc).__name__}"
            ) from None


@dataclass(frozen=True, slots=True)
class RetryPolicy:
    """Small, intentionally conservative retry budget."""

    max_retries: int = 1
    base_delay_seconds: float = 0.25
    max_delay_seconds: float = 2.0

    def __post_init__(self) -> None:
        if isinstance(self.max_retries, bool) or not isinstance(self.max_retries, int):
            raise ValueError("max_retries must be an integer")
        if not 0 <= self.max_retries <= 2:
            raise ValueError("max_retries must be between 0 and 2")
        for name, value in (
            ("base_delay_seconds", self.base_delay_seconds),
            ("max_delay_seconds", self.max_delay_seconds),
        ):
            if not isinstance(value, (int, float)) or isinstance(value, bool):
                raise ValueError(f"{name} must be numeric")
            if not math.isfinite(float(value)) or value < 0:
                raise ValueError(f"{name} must be finite and non-negative")
        if self.base_delay_seconds > self.max_delay_seconds:
            raise ValueError("base_delay_seconds cannot exceed max_delay_seconds")


@dataclass(frozen=True, slots=True)
class TokenUsage:
    prompt_tokens: int
    completion_tokens: int
    total_tokens: int


@dataclass(frozen=True, slots=True)
class ChatCompletion:
    text: str
    usage: TokenUsage
    finish_reason: str | None
    response_id: str | None


@dataclass(frozen=True, slots=True)
class NaturalBatchCompletion:
    results: tuple[Result, ...]
    usage: TokenUsage
    finish_reason: str | None


@dataclass(frozen=True, slots=True)
class KernelBatchCompletion:
    answers: tuple[KernelAnswer, ...]
    usage: TokenUsage
    finish_reason: str | None


def _nonnegative_token(value: Any, name: str, *, required: bool) -> int | None:
    if value is None and not required:
        return None
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise FireworksResponseError(f"usage.{name} must be a non-negative integer")
    return value


def parse_usage(payload: Any) -> TokenUsage:
    """Parse provider-reported prompt, completion, and total token counts."""

    if not isinstance(payload, dict):
        raise FireworksResponseError("response usage must be an object")
    prompt = _nonnegative_token(payload.get("prompt_tokens"), "prompt_tokens", required=True)
    completion = _nonnegative_token(
        payload.get("completion_tokens"), "completion_tokens", required=True
    )
    total = _nonnegative_token(payload.get("total_tokens"), "total_tokens", required=False)
    assert prompt is not None and completion is not None
    if total is None:
        total = prompt + completion
    if total < prompt + completion:
        raise FireworksResponseError(
            "usage.total_tokens cannot be less than prompt plus completion tokens"
        )
    return TokenUsage(prompt, completion, total)


def _completion_text(content: Any) -> str:
    if isinstance(content, str) and content.strip():
        return content
    # Some OpenAI-compatible endpoints return content parts. Accept only text
    # parts; refusing tool/image data avoids silently losing answer material.
    if isinstance(content, list) and content:
        parts: list[str] = []
        for part in content:
            if not isinstance(part, dict) or part.get("type") not in {"text", "output_text"}:
                raise FireworksResponseError("completion contains unsupported content parts")
            text = part.get("text")
            if not isinstance(text, str):
                raise FireworksResponseError("completion text part must be a string")
            parts.append(text)
        joined = "".join(parts)
        if joined.strip():
            return joined
    raise FireworksResponseError("completion content must be a non-empty string")


def parse_chat_completion(body: bytes) -> ChatCompletion:
    try:
        payload = json.loads(body.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise FireworksResponseError("Fireworks response is not valid UTF-8 JSON") from exc
    if not isinstance(payload, dict):
        raise FireworksResponseError("Fireworks response root must be an object")
    choices = payload.get("choices")
    if not isinstance(choices, list) or len(choices) != 1:
        raise FireworksResponseError("Fireworks response must contain exactly one choice")
    choice = choices[0]
    if not isinstance(choice, dict):
        raise FireworksResponseError("Fireworks response choice must be an object")
    message = choice.get("message")
    if not isinstance(message, dict):
        raise FireworksResponseError("Fireworks response choice is missing a message")
    text = _completion_text(message.get("content"))
    finish_reason = choice.get("finish_reason")
    if finish_reason is not None and not isinstance(finish_reason, str):
        raise FireworksResponseError("finish_reason must be a string or null")
    response_id = payload.get("id")
    if response_id is not None and not isinstance(response_id, str):
        raise FireworksResponseError("response id must be a string or null")
    return ChatCompletion(
        text=text,
        usage=parse_usage(payload.get("usage")),
        finish_reason=finish_reason,
        response_id=response_id,
    )


def _validate_messages(messages: Sequence[Mapping[str, str]]) -> list[dict[str, str]]:
    if isinstance(messages, (str, bytes, bytearray)) or not isinstance(messages, Sequence):
        raise FireworksError("messages must be a sequence")
    if not messages:
        raise FireworksError("at least one message is required")
    checked: list[dict[str, str]] = []
    for index, message in enumerate(messages):
        if not isinstance(message, Mapping) or set(message) != {"role", "content"}:
            raise FireworksError(f"messages[{index}] must contain role and content")
        role = message["role"]
        content = message["content"]
        if role not in {"system", "user", "assistant"}:
            raise FireworksError(f"messages[{index}] has an unsupported role")
        if not isinstance(content, str) or not content:
            raise FireworksError(f"messages[{index}].content must be non-empty")
        # Copy without stripping or normalizing content.
        checked.append({"role": role, "content": content})
    return checked


def _retry_after(headers: Mapping[str, str], fallback: float, cap: float) -> float:
    raw: str | None = None
    for key, value in headers.items():
        if key.lower() == "retry-after":
            raw = value
            break
    if raw is not None:
        try:
            value = float(raw)
        except (TypeError, ValueError):
            value = fallback
        if math.isfinite(value) and value >= 0:
            return min(value, cap)
    return min(fallback, cap)


def _reasoning_effort(model: str) -> str | None:
    """Return the measured low-token reasoning policy for an allowed model.

    The request still uses the exact model string supplied by
    ``ALLOWED_MODELS``.  Only its final path component selects provider
    options, so account-qualified and harness-qualified IDs behave alike.
    """

    model_name = model.rsplit("/", 1)[-1]
    if model_name in _NO_REASONING_MODEL_NAMES:
        return "none"
    return None


class FireworksClient:
    """OpenAI-compatible chat client enforcing the harness boundary."""

    def __init__(
        self,
        *,
        transport: HTTPTransport | None = None,
        env: Mapping[str, str] | None = None,
        retry_policy: RetryPolicy | None = None,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        self._transport = UrllibTransport() if transport is None else transport
        # Keep the mapping itself, not a snapshot. Mutable test/runtime mappings
        # are reread on every call; env=None rereads os.environ every call.
        self._env = env
        self._retry = RetryPolicy() if retry_policy is None else retry_policy
        self._sleep = sleep

    def _config(self) -> FireworksConfig:
        return FireworksConfig.from_env(self._env)

    def complete(
        self,
        *,
        model: str,
        messages: Sequence[Mapping[str, str]],
        max_tokens: int,
        response_format: Mapping[str, Any] | None = None,
        temperature: float = 0.0,
        timeout_seconds: float = 60.0,
    ) -> ChatCompletion:
        """Make one bounded chat completion and return sanitized structured data."""

        config = self._config()
        config.require_model(model)
        if isinstance(max_tokens, bool) or not isinstance(max_tokens, int) or max_tokens <= 0:
            raise FireworksError("max_tokens must be a positive integer")
        if max_tokens > 8192:
            raise FireworksError("max_tokens cannot exceed 8192")
        if (
            not isinstance(timeout_seconds, (int, float))
            or isinstance(timeout_seconds, bool)
            or not math.isfinite(float(timeout_seconds))
            or not 0.1 <= timeout_seconds <= 180.0
        ):
            raise FireworksError("timeout_seconds must be between 0.1 and 180")
        if (
            not isinstance(temperature, (int, float))
            or isinstance(temperature, bool)
            or not math.isfinite(float(temperature))
            or not 0 <= temperature <= 2
        ):
            raise FireworksError("temperature must be between 0 and 2")

        payload: dict[str, Any] = {
            "model": model,
            "messages": _validate_messages(messages),
            "max_tokens": max_tokens,
            "temperature": temperature,
        }
        reasoning_effort = _reasoning_effort(model)
        if reasoning_effort is not None:
            # MiniMax M3 supports per-request thinking control.  Its default
            # consumed the entire short-answer completion budget during the
            # live compatibility probe, so the production path explicitly
            # requests answer-only generation.
            payload["reasoning_effort"] = reasoning_effort
        if response_format is not None:
            if not isinstance(response_format, Mapping) or not response_format:
                raise FireworksError("response_format must be a non-empty mapping")
            payload["response_format"] = response_format
        try:
            body = json.dumps(
                payload,
                ensure_ascii=False,
                separators=(",", ":"),
                allow_nan=False,
            ).encode("utf-8")
        except (TypeError, ValueError) as exc:
            raise FireworksError("request payload must be JSON-serializable") from exc

        request = HTTPRequest(
            method="POST",
            url=config.base_url.rstrip("/") + CHAT_COMPLETIONS_ENDPOINT,
            headers={
                "Authorization": f"Bearer {config.api_key}",
                "Content-Type": "application/json",
                "Accept": "application/json",
                # Fireworks' edge currently rejects urllib's implicit
                # ``Python-urllib/<version>`` user agent with HTTP 403 even
                # when the same authenticated request is otherwise valid.
                # An explicit stable product identifier is conventional HTTP
                # metadata and contains no host, account, prompt, or secret.
                "User-Agent": USER_AGENT,
            },
            body=body,
            timeout_seconds=float(timeout_seconds),
        )

        for attempt in range(self._retry.max_retries + 1):
            # Transport exceptions are intentionally not retried because a
            # disconnect can happen after the provider accepted/generates a
            # scored request. Only explicit admission/unavailable statuses are.
            try:
                response = self._transport.send(request)
            except Exception as exc:
                # An injected/custom transport may not sanitize its own
                # exception. Never let arbitrary exception messages cross the
                # Fireworks boundary.
                raise FireworksTransportError(
                    f"Fireworks transport failed: {type(exc).__name__}"
                ) from None
            if (
                not isinstance(response, HTTPResponse)
                or isinstance(response.status_code, bool)
                or not isinstance(response.status_code, int)
                or not 100 <= response.status_code <= 599
            ):
                raise FireworksTransportError("Fireworks transport returned an invalid response")
            if 200 <= response.status_code < 300:
                return parse_chat_completion(response.body)
            if (
                response.status_code not in _SAFE_RETRY_STATUSES
                or attempt >= self._retry.max_retries
            ):
                raise FireworksHTTPError(response.status_code)
            fallback = self._retry.base_delay_seconds * (2**attempt)
            delay = _retry_after(
                response.headers,
                fallback,
                self._retry.max_delay_seconds,
            )
            if delay:
                self._sleep(delay)

        raise AssertionError("retry loop must return or raise")

    def complete_protocol(
        self,
        *,
        model: str,
        prompt: ProtocolPrompt,
        timeout_seconds: float = 60.0,
    ) -> ChatCompletion:
        if not isinstance(prompt, ProtocolPrompt):
            raise FireworksError("prompt must be a ProtocolPrompt")
        return self.complete(
            model=model,
            messages=prompt.messages,
            max_tokens=prompt.max_tokens,
            response_format=prompt.response_format,
            timeout_seconds=timeout_seconds,
        )

    def solve_natural_batch(
        self,
        *,
        model: str,
        tasks: Sequence[Task],
        max_tokens: int = 1024,
        response_format: Mapping[str, Any] | None = None,
        timeout_seconds: float = 60.0,
    ) -> NaturalBatchCompletion:
        prompt = build_compact_natural_batch(
            tasks,
            max_tokens=max_tokens,
            response_format=response_format,
        )
        completion = self.complete_protocol(
            model=model,
            prompt=prompt,
            timeout_seconds=timeout_seconds,
        )
        return NaturalBatchCompletion(
            results=parse_natural_answers(completion.text, prompt.expected_task_ids),
            usage=completion.usage,
            finish_reason=completion.finish_reason,
        )

    def solve_kernel_batch(
        self,
        *,
        model: str,
        tasks: Sequence[Task],
        category: KernelCategory | str,
        max_tokens: int = 768,
        response_format: Mapping[str, Any] | None = None,
        timeout_seconds: float = 60.0,
    ) -> KernelBatchCompletion:
        prompt = build_typed_kernel_batch(
            tasks,
            category,
            max_tokens=max_tokens,
            response_format=response_format,
        )
        completion = self.complete_protocol(
            model=model,
            prompt=prompt,
            timeout_seconds=timeout_seconds,
        )
        assert prompt.category is not None
        return KernelBatchCompletion(
            answers=parse_kernel_answers(
                completion.text,
                prompt.expected_task_ids,
                prompt.category,
            ),
            usage=completion.usage,
            finish_reason=completion.finish_reason,
        )

    def solve_indexed_batch(
        self,
        *,
        model: str,
        tasks: Sequence[Task],
        max_tokens: int = 1024,
        response_format: Mapping[str, Any] | None = None,
        timeout_seconds: float = 60.0,
    ) -> NaturalBatchCompletion:
        prompt = build_indexed_natural_batch(
            tasks,
            max_tokens=max_tokens,
            response_format=response_format,
        )
        completion = self.complete_protocol(
            model=model,
            prompt=prompt,
            timeout_seconds=timeout_seconds,
        )
        return NaturalBatchCompletion(
            results=parse_indexed_natural_answers(
                completion.text, prompt.expected_task_ids
            ),
            usage=completion.usage,
            finish_reason=completion.finish_reason,
        )


__all__ = [
    "CHAT_COMPLETIONS_ENDPOINT",
    "ChatCompletion",
    "FireworksClient",
    "FireworksConfig",
    "FireworksConfigError",
    "FireworksError",
    "FireworksHTTPError",
    "FireworksResponseError",
    "FireworksTransportError",
    "HTTPRequest",
    "HTTPResponse",
    "HTTPTransport",
    "KernelBatchCompletion",
    "ModelNotAllowedError",
    "NaturalBatchCompletion",
    "RetryPolicy",
    "TokenUsage",
    "USER_AGENT",
    "UrllibTransport",
    "parse_chat_completion",
    "parse_usage",
]
