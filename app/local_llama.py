"""Local llama.cpp HTTP boundary and optional server lifecycle."""

from __future__ import annotations

from dataclasses import dataclass
import json
import math
import os
from pathlib import Path
import subprocess
import time
from typing import Any, Callable, Mapping, Protocol
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

from .classify import Category
from .renderers import render_sentiment


class LocalModelError(RuntimeError):
    """Raised when local inference is unavailable or malformed."""


class JsonTransport(Protocol):
    def post_json(
        self,
        url: str,
        payload: Mapping[str, Any],
        *,
        timeout: float,
    ) -> Mapping[str, Any]: ...


class UrllibJsonTransport:
    def post_json(
        self,
        url: str,
        payload: Mapping[str, Any],
        *,
        timeout: float,
    ) -> Mapping[str, Any]:
        request = Request(
            url,
            data=json.dumps(payload, separators=(",", ":")).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urlopen(request, timeout=timeout) as response:
                data = response.read()
        except (HTTPError, URLError, TimeoutError, OSError) as exc:
            raise LocalModelError(type(exc).__name__) from exc
        try:
            decoded = json.loads(data)
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise LocalModelError("invalid local JSON response") from exc
        if not isinstance(decoded, dict):
            raise LocalModelError("local response must be an object")
        return decoded


@dataclass(frozen=True, slots=True)
class LocalGeneration:
    content: str
    prompt_tokens: int
    completion_tokens: int
    finish_reason: str


def _finite_float(
    source: Mapping[str, str], name: str, default: float, minimum: float, maximum: float
) -> float:
    raw = source.get(name, "").strip()
    if not raw:
        return default
    try:
        value = float(raw)
    except ValueError as exc:
        raise ValueError(f"{name} must be numeric") from exc
    if not math.isfinite(value) or not minimum <= value <= maximum:
        raise ValueError(f"{name} must be between {minimum} and {maximum}")
    return value


def _integer(
    source: Mapping[str, str], name: str, default: int, minimum: int, maximum: int
) -> int:
    raw = source.get(name, "").strip()
    if not raw:
        return default
    try:
        value = int(raw)
    except ValueError as exc:
        raise ValueError(f"{name} must be an integer") from exc
    if not minimum <= value <= maximum:
        raise ValueError(f"{name} must be between {minimum} and {maximum}")
    return value


def _boolean(source: Mapping[str, str], name: str, default: bool) -> bool:
    raw = source.get(name, "").strip().casefold()
    if not raw:
        return default
    if raw in {"1", "true", "yes", "on"}:
        return True
    if raw in {"0", "false", "no", "off"}:
        return False
    raise ValueError(f"{name} must be a boolean")


def _lora_scales(
    source: Mapping[str, str],
) -> tuple[tuple[Category, float], ...]:
    raw = source.get("TOKENHAWK_LOCAL_LORA_SCALES", "").strip()
    if not raw:
        return ()
    aliases = {category.name.casefold(): category for category in Category}
    aliases.update({category.value.casefold(): category for category in Category})
    parsed: dict[Category, float] = {}
    for item in raw.split(","):
        entry = item.strip()
        if not entry or entry.count("=") != 1:
            raise ValueError(
                "TOKENHAWK_LOCAL_LORA_SCALES must use category=scale entries"
            )
        name, raw_scale = (part.strip() for part in entry.split("=", 1))
        category = aliases.get(name.casefold())
        if category is None:
            raise ValueError(f"unknown LoRA scale category: {name!r}")
        if category in parsed:
            raise ValueError(f"duplicate LoRA scale category: {name!r}")
        try:
            scale = float(raw_scale)
        except ValueError as exc:
            raise ValueError(f"invalid LoRA scale for {name!r}") from exc
        if not math.isfinite(scale) or not 0.0 <= scale <= 2.0:
            raise ValueError(f"LoRA scale for {name!r} must be between 0 and 2")
        parsed[category] = scale
    return tuple(
        (category, parsed[category])
        for category in Category
        if category in parsed
    )


@dataclass(frozen=True, slots=True)
class LocalSamplingConfig:
    temperature: float = 0.0
    top_p: float = 1.0
    top_k: int = 20
    presence_penalty: float = 0.0
    seed: int = 1
    enable_thinking: bool = False
    lora_adapter_id: int = 0
    lora_scales: tuple[tuple[Category, float], ...] = ()

    @classmethod
    def from_env(
        cls, env: Mapping[str, str] | None = None
    ) -> "LocalSamplingConfig":
        source = os.environ if env is None else env
        return cls(
            temperature=_finite_float(
                source, "TOKENHAWK_LOCAL_TEMPERATURE", 0.0, 0.0, 2.0
            ),
            top_p=_finite_float(source, "TOKENHAWK_LOCAL_TOP_P", 1.0, 0.01, 1.0),
            top_k=_integer(source, "TOKENHAWK_LOCAL_TOP_K", 20, 0, 1000),
            presence_penalty=_finite_float(
                source, "TOKENHAWK_LOCAL_PRESENCE_PENALTY", 0.0, -2.0, 2.0
            ),
            seed=_integer(
                source, "TOKENHAWK_LOCAL_SEED", 1, -1, 2_147_483_647
            ),
            enable_thinking=_boolean(
                source, "TOKENHAWK_LOCAL_ENABLE_THINKING", False
            ),
            lora_adapter_id=_integer(
                source, "TOKENHAWK_LOCAL_LORA_ADAPTER_ID", 0, 0, 65_535
            ),
            lora_scales=_lora_scales(source),
        )


_SYSTEM_PROMPTS = {
    Category.FACTUAL: "Answer accurately and concisely. Cover every requested distinction or part.",
    Category.MATH: "Solve carefully. Give the final value, units, and only the calculation needed to verify it.",
    Category.SENTIMENT: (
        "Classify sentiment. Return JSON only with l as Positive, Negative, Neutral, or Mixed; "
        "p as positive evidence, n as negative evidence, and u as neutral/context evidence. "
        "Include every relevant polarity and keep evidence concise."
    ),
    Category.SUMMARY: "Preserve the important meaning and obey every exact sentence, bullet, and word constraint.",
    Category.NER: "Extract every named entity requested, preserve exact spans, use only the requested entity types, and add no commentary.",
    Category.DEBUG: "Briefly identify the bug, then give the complete corrected implementation unless the task requests code only. Preserve the signature and edge cases.",
    Category.LOGIC: "Satisfy every constraint. Return the requested assignment or conclusion with a minimal verification.",
    Category.CODE: (
        "Return one minimal executable implementation only. Preserve the requested signature "
        "and implement every stated edge case exactly. Do not invent type checks, exceptions, "
        "restrictions, docstrings, or commentary. Before answering, verify the code against each "
        "explicit requirement in the prompt, especially inclusive/exclusive boundaries, "
        "adjacency, tie-breaks, duplicates, and empty inputs."
    ),
}

_OUTPUT_CAPS = {
    Category.FACTUAL: 180,
    Category.MATH: 160,
    Category.SENTIMENT: 80,
    Category.SUMMARY: 220,
    Category.NER: 160,
    Category.DEBUG: 320,
    Category.LOGIC: 180,
    Category.CODE: 420,
}


_SENTIMENT_SCHEMA = {
    "type": "json_schema",
    "schema": {
        "type": "object",
        "properties": {
            "l": {
                "type": "string",
                "enum": ["Positive", "Negative", "Neutral", "Mixed"],
            },
            "p": {"type": "array", "items": {"type": "string"}},
            "n": {"type": "array", "items": {"type": "string"}},
            "u": {"type": "array", "items": {"type": "string"}},
        },
        "required": ["l", "p", "n", "u"],
        "additionalProperties": False,
    },
}


def _evidence_list(value: object, field: str) -> tuple[str, ...]:
    # Some llama.cpp/model combinations honor the object grammar but emit a
    # scalar for a schema-declared array. Accepting one string is lossless and
    # keeps the local protocol robust; every other shape fails closed.
    if (
        value is None
        or value is False
        or value == 0
        or (isinstance(value, str) and value in {"", "0"})
    ):
        return ()
    if isinstance(value, str):
        return (value,)
    if not isinstance(value, list) or any(
        not isinstance(item, str) or not item.strip() for item in value
    ):
        raise LocalModelError(f"invalid sentiment field: {field}")
    return tuple(value)


def _render_sentiment_kernel(content: str) -> str:
    candidate = content.strip()
    if candidate.startswith("```json") and candidate.endswith("```"):
        candidate = candidate[7:-3].strip()
    try:
        payload = json.loads(candidate)
    except json.JSONDecodeError as exc:
        raise LocalModelError("invalid sentiment kernel JSON") from exc
    if not isinstance(payload, dict) or set(payload) != {"l", "p", "n", "u"}:
        raise LocalModelError("invalid sentiment kernel fields")
    label = payload["l"]
    if label not in {"Positive", "Negative", "Neutral", "Mixed"}:
        raise LocalModelError("invalid sentiment label")
    # Track 1 asks for Positive/Negative/Neutral. The organizer explicitly
    # accepts Positive for balanced reviews, while the fine-tune sometimes
    # emits its internal Mixed label. Normalize that label at the free local
    # boundary without dropping either evidence side.
    visible_label = "Positive" if label == "Mixed" else label
    try:
        return render_sentiment(
            visible_label,
            positive=_evidence_list(payload["p"], "p"),
            negative=_evidence_list(payload["n"], "n"),
            neutral=_evidence_list(payload["u"], "u"),
        )
    except ValueError as exc:
        raise LocalModelError("sentiment kernel could not be rendered") from exc


class LlamaClient:
    def __init__(
        self,
        base_url: str = "http://127.0.0.1:8080",
        *,
        model: str = "local",
        timeout_seconds: float = 90.0,
        temperature: float = 0.0,
        top_p: float = 1.0,
        top_k: int = 20,
        presence_penalty: float = 0.0,
        seed: int = 1,
        enable_thinking: bool = False,
        lora_adapter_id: int = 0,
        lora_scales: Mapping[Category, float] | None = None,
        transport: JsonTransport | None = None,
    ) -> None:
        if timeout_seconds <= 0:
            raise ValueError("timeout_seconds must be positive")
        if not 0 <= temperature <= 2 or not 0 < top_p <= 1:
            raise ValueError("invalid local sampling parameters")
        if top_k < 0 or not -2 <= presence_penalty <= 2:
            raise ValueError("invalid local sampling parameters")
        if type(lora_adapter_id) is not int or not 0 <= lora_adapter_id <= 65_535:
            raise ValueError("invalid local LoRA adapter id")
        validated_scales: dict[Category, float] = {}
        for category, raw_scale in (lora_scales or {}).items():
            if not isinstance(category, Category) or isinstance(raw_scale, bool):
                raise ValueError("invalid local LoRA scale mapping")
            try:
                scale = float(raw_scale)
            except (TypeError, ValueError) as exc:
                raise ValueError("invalid local LoRA scale mapping") from exc
            if not math.isfinite(scale) or not 0.0 <= scale <= 2.0:
                raise ValueError("local LoRA scales must be between 0 and 2")
            validated_scales[category] = scale
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.timeout_seconds = timeout_seconds
        self.temperature = temperature
        self.top_p = top_p
        self.top_k = top_k
        self.presence_penalty = presence_penalty
        self.seed = seed
        self.enable_thinking = bool(enable_thinking)
        self.lora_adapter_id = lora_adapter_id
        self.lora_scales = validated_scales
        self.transport = UrllibJsonTransport() if transport is None else transport

    def generate(
        self,
        prompt: str,
        category: Category,
        *,
        max_tokens: int | None = None,
    ) -> LocalGeneration:
        cap = _OUTPUT_CAPS[category] if max_tokens is None else max_tokens
        if not 1 <= cap <= 2048:
            raise ValueError("max_tokens outside safe range")
        payload = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": _SYSTEM_PROMPTS[category]},
                {"role": "user", "content": prompt},
            ],
            "temperature": self.temperature,
            "top_p": self.top_p,
            "top_k": self.top_k,
            "presence_penalty": self.presence_penalty,
            "seed": self.seed,
            "chat_template_kwargs": {"enable_thinking": self.enable_thinking},
            "max_tokens": cap,
            "stream": False,
        }
        if category is Category.SENTIMENT:
            payload["response_format"] = _SENTIMENT_SCHEMA
        lora_scale = self.lora_scales.get(category)
        if lora_scale is not None:
            payload["lora"] = [{"id": self.lora_adapter_id, "scale": lora_scale}]
        response = self.transport.post_json(
            f"{self.base_url}/v1/chat/completions",
            payload,
            timeout=self.timeout_seconds,
        )
        try:
            choice = response["choices"][0]
            content = choice["message"]["content"]
            finish_reason = str(choice.get("finish_reason", ""))
            usage = response.get("usage", {})
            prompt_tokens = int(usage.get("prompt_tokens", 0))
            completion_tokens = int(usage.get("completion_tokens", 0))
        except (KeyError, IndexError, TypeError, ValueError) as exc:
            raise LocalModelError("malformed local completion") from exc
        if not isinstance(content, str) or not content.strip():
            raise LocalModelError("empty local completion")
        visible_content = (
            _render_sentiment_kernel(content)
            if category is Category.SENTIMENT
            else content.strip()
        )
        return LocalGeneration(
            content=visible_content,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            finish_reason=finish_reason,
        )


@dataclass(frozen=True, slots=True)
class LlamaServerConfig:
    binary: Path
    model: Path
    host: str = "127.0.0.1"
    port: int = 8080
    threads: int = 2
    context_size: int = 4096
    startup_seconds: float = 90.0
    lora_adapter: Path | None = None

    @classmethod
    def from_env(cls, env: Mapping[str, str] | None = None) -> "LlamaServerConfig":
        source = os.environ if env is None else env
        lora_adapter = source.get("TOKENHAWK_LOCAL_LORA_PATH", "").strip()
        return cls(
            binary=Path(source.get("TOKENHAWK_LLAMA_SERVER", "/opt/tokenhawk/bin/llama-server")),
            model=Path(source.get("TOKENHAWK_LOCAL_MODEL_PATH", "/opt/tokenhawk/models/model.gguf")),
            host=source.get("TOKENHAWK_LOCAL_HOST", "127.0.0.1"),
            port=int(source.get("TOKENHAWK_LOCAL_PORT", "8080")),
            threads=int(source.get("TOKENHAWK_LOCAL_THREADS", "2")),
            context_size=int(source.get("TOKENHAWK_LOCAL_CONTEXT", "4096")),
            startup_seconds=float(source.get("TOKENHAWK_LOCAL_STARTUP_SECONDS", "90")),
            lora_adapter=Path(lora_adapter) if lora_adapter else None,
        )

    def command(self) -> tuple[str, ...]:
        if self.threads < 1 or self.context_size < 512 or not 1 <= self.port <= 65535:
            raise ValueError("invalid local server configuration")
        command = (
            str(self.binary),
            "-m",
            str(self.model),
            "--host",
            self.host,
            "--port",
            str(self.port),
            "-t",
            str(self.threads),
            "-c",
            str(self.context_size),
            "-np",
            "1",
            "--log-disable",
        )
        if self.lora_adapter is None:
            return command
        # Load the adapter inactive so measured request-level scales decide
        # which categories use it. Untrusted tasks keep the base weights.
        return command + (
            "--lora",
            str(self.lora_adapter),
            "--lora-init-without-apply",
        )


class LlamaServerProcess:
    def __init__(
        self,
        config: LlamaServerConfig,
        *,
        health_check: Callable[[str, float], bool] | None = None,
    ) -> None:
        self.config = config
        self.process: subprocess.Popen[bytes] | None = None
        self._health_check = _llama_health_ready if health_check is None else health_check

    @property
    def base_url(self) -> str:
        return f"http://{self.config.host}:{self.config.port}"

    def start(self) -> None:
        if self.process is not None:
            raise RuntimeError("local server already started")
        if not self.config.binary.is_file():
            raise LocalModelError("llama-server binary missing")
        if not self.config.model.is_file():
            raise LocalModelError("local model missing")
        if (
            self.config.lora_adapter is not None
            and not self.config.lora_adapter.is_file()
        ):
            raise LocalModelError("local LoRA adapter missing")
        self.process = subprocess.Popen(
            self.config.command(),
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            close_fds=True,
        )
        deadline = time.monotonic() + self.config.startup_seconds
        while time.monotonic() < deadline:
            if self.process.poll() is not None:
                raise LocalModelError("llama-server exited during startup")
            if self._health_check(self.base_url, 0.5):
                return
            time.sleep(0.1)
        self.stop()
        raise LocalModelError("llama-server startup timed out")

    def stop(self) -> None:
        process, self.process = self.process, None
        if process is None or process.poll() is not None:
            return
        process.terminate()
        try:
            process.wait(timeout=5)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait(timeout=2)

    def __enter__(self) -> "LlamaServerProcess":
        self.start()
        return self

    def __exit__(self, exc_type: object, exc: object, traceback: object) -> None:
        self.stop()


def _llama_health_ready(base_url: str, timeout_seconds: float) -> bool:
    """Return true only after llama.cpp reports that model loading completed."""

    request = Request(base_url.rstrip("/") + "/health", method="GET")
    try:
        with urlopen(request, timeout=timeout_seconds) as response:
            if int(response.status) != 200:
                return False
            data = response.read(1025)
            if len(data) > 1024:
                return False
    except (HTTPError, URLError, TimeoutError, OSError):
        return False
    try:
        payload = json.loads(data)
    except (UnicodeDecodeError, json.JSONDecodeError):
        return False
    return isinstance(payload, dict) and payload.get("status") == "ok"
