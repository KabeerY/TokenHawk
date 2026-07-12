from __future__ import annotations

from pathlib import Path

import pytest

from app.classify import Category
from app.local_llama import (
    LlamaClient,
    LlamaServerConfig,
    LocalModelError,
    LocalSamplingConfig,
)


class FakeTransport:
    def __init__(self, response):
        self.response = response
        self.calls = []

    def post_json(self, url, payload, *, timeout):
        self.calls.append((url, payload, timeout))
        return self.response


def test_client_uses_category_prompt_and_bounded_generation():
    transport = FakeTransport(
        {
            "choices": [
                {
                    "message": {
                        "content": '{"l":"Mixed","p":["works"],"n":["late"],"u":[]}'
                    },
                    "finish_reason": "stop",
                }
            ],
            "usage": {"prompt_tokens": 20, "completion_tokens": 5},
        }
    )
    client = LlamaClient("http://local/", transport=transport)
    result = client.generate("review", Category.SENTIMENT)
    assert result.content.startswith("Mixed")
    url, payload, timeout = transport.calls[0]
    assert url == "http://local/v1/chat/completions"
    assert payload["max_tokens"] == 80
    assert payload["temperature"] == 0
    assert payload["top_k"] == 20
    assert payload["seed"] == 1
    assert payload["chat_template_kwargs"] == {"enable_thinking": False}
    assert payload["response_format"]["type"] == "json_schema"
    assert timeout == 90


def test_client_sampling_is_explicit_and_configurable():
    transport = FakeTransport(
        {
            "choices": [{"message": {"content": "answer"}, "finish_reason": "stop"}],
            "usage": {},
        }
    )
    client = LlamaClient(
        transport=transport,
        temperature=1.0,
        top_p=0.95,
        top_k=10,
        presence_penalty=1.5,
        seed=7,
        enable_thinking=True,
    )
    client.generate("q", Category.FACTUAL)
    payload = transport.calls[0][1]
    assert payload["temperature"] == 1.0
    assert payload["top_p"] == 0.95
    assert payload["top_k"] == 10
    assert payload["presence_penalty"] == 1.5
    assert payload["seed"] == 7
    assert payload["chat_template_kwargs"] == {"enable_thinking": True}


def test_code_prompt_forbids_invented_behavior_and_requires_edge_case_review():
    transport = FakeTransport(
        {
            "choices": [
                {
                    "message": {"content": "def f(values):\n    return values"},
                    "finish_reason": "stop",
                }
            ],
            "usage": {},
        }
    )
    LlamaClient(transport=transport).generate(
        "Write Python function f(values).", Category.CODE
    )
    system_prompt = transport.calls[0][1]["messages"][0]["content"]
    assert "minimal executable implementation" in system_prompt
    assert "Do not invent" in system_prompt
    assert "each explicit requirement" in system_prompt


def test_sampling_config_is_environment_driven_and_strict():
    config = LocalSamplingConfig.from_env(
        {
            "TOKENHAWK_LOCAL_TEMPERATURE": "1",
            "TOKENHAWK_LOCAL_TOP_P": "0.9",
            "TOKENHAWK_LOCAL_TOP_K": "12",
            "TOKENHAWK_LOCAL_PRESENCE_PENALTY": "1.5",
            "TOKENHAWK_LOCAL_SEED": "9",
            "TOKENHAWK_LOCAL_ENABLE_THINKING": "false",
        }
    )
    assert config == LocalSamplingConfig(1.0, 0.9, 12, 1.5, 9, False)
    with pytest.raises(ValueError):
        LocalSamplingConfig.from_env({"TOKENHAWK_LOCAL_TOP_P": "0"})


def test_client_rejects_empty_or_malformed_completion():
    client = LlamaClient(transport=FakeTransport({"choices": []}))
    with pytest.raises(LocalModelError):
        client.generate("x", Category.FACTUAL)


def test_sentiment_kernel_accepts_lossless_scalar_evidence_and_renders_reason():
    transport = FakeTransport(
        {
            "choices": [
                {
                    "message": {
                        "content": (
                            '{"l":"Positive","p":"support solved it quickly",'
                            '"n":"","u":""}'
                        )
                    },
                    "finish_reason": "stop",
                }
            ],
            "usage": {},
        }
    )
    result = LlamaClient(transport=transport).generate("review", Category.SENTIMENT)
    assert result.content == "Positive — positive evidence: support solved it quickly."


@pytest.mark.parametrize("empty", [0, None, False, "0", ""])
def test_sentiment_kernel_normalizes_only_explicit_empty_sentinels(empty):
    transport = FakeTransport(
        {
            "choices": [
                {
                    "message": {
                        "content": __import__("json").dumps(
                            {
                                "l": "Neutral",
                                "p": empty,
                                "n": empty,
                                "u": "the report states three boxes",
                            }
                        )
                    },
                    "finish_reason": "stop",
                }
            ],
            "usage": {},
        }
    )
    result = LlamaClient(transport=transport).generate("review", Category.SENTIMENT)
    assert result.content == (
        "Neutral — neutral evidence: the report states three boxes."
    )


def test_sentiment_kernel_fails_closed_on_missing_evidence():
    transport = FakeTransport(
        {
            "choices": [
                {
                    "message": {
                        "content": '{"l":"Positive","p":[],"n":[],"u":[]}'
                    },
                    "finish_reason": "stop",
                }
            ],
            "usage": {},
        }
    )
    with pytest.raises(LocalModelError):
        LlamaClient(transport=transport).generate("review", Category.SENTIMENT)


def test_server_command_is_resource_bounded_and_has_no_prompt_logs(tmp_path):
    config = LlamaServerConfig(
        binary=tmp_path / "llama-server",
        model=tmp_path / "model.gguf",
        threads=2,
        context_size=4096,
    )
    command = config.command()
    assert command[command.index("-t") + 1] == "2"
    assert command[command.index("-c") + 1] == "4096"
    assert "--log-disable" in command


def test_invalid_server_config_is_rejected():
    with pytest.raises(ValueError):
        LlamaServerConfig(Path("x"), Path("y"), threads=0).command()
