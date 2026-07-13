from __future__ import annotations

from pathlib import Path

import pytest

from app.classify import Category
from app.local_llama import (
    LlamaClient,
    LlamaServerConfig,
    LlamaServerProcess,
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
    assert result.content.startswith("Positive")
    assert "positive evidence: works" in result.content
    assert "negative evidence: late" in result.content
    url, payload, timeout = transport.calls[0]
    assert url == "http://local/v1/chat/completions"
    assert payload["max_tokens"] == 80
    assert payload["temperature"] == 0
    assert payload["top_k"] == 20
    assert payload["seed"] == 1
    assert payload["chat_template_kwargs"] == {"enable_thinking": False}
    assert payload["response_format"]["type"] == "json_schema"
    assert "lora" not in payload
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


def test_plain_sentiment_mode_avoids_schema_and_returns_model_text():
    transport = FakeTransport(
        {
            "choices": [
                {
                    "message": {
                        "content": "Positive. Support resolved the complaint quickly."
                    },
                    "finish_reason": "stop",
                }
            ],
            "usage": {},
        }
    )
    result = LlamaClient(
        transport=transport,
        structured_sentiment=False,
    ).generate("review", Category.SENTIMENT)
    payload = transport.calls[0][1]
    assert "response_format" not in payload
    assert "Positive, Negative, or Neutral" in payload["messages"][0]["content"]
    assert result.content == "Positive — Support resolved the complaint quickly."


def test_plain_sentiment_mode_normalizes_mixed_to_allowed_positive_label():
    transport = FakeTransport(
        {
            "choices": [
                {
                    "message": {
                        "content": "Mixed: shipping was late, but the item works."
                    },
                    "finish_reason": "stop",
                }
            ],
            "usage": {},
        }
    )
    result = LlamaClient(
        transport=transport,
        structured_sentiment=False,
    ).generate("review", Category.SENTIMENT)
    assert result.content == (
        "Positive — shipping was late, but the item works."
    )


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
            "TOKENHAWK_LOCAL_STRUCTURED_SENTIMENT": "false",
        }
    )
    assert config == LocalSamplingConfig(
        temperature=1.0,
        top_p=0.9,
        top_k=12,
        presence_penalty=1.5,
        seed=9,
        enable_thinking=False,
        structured_sentiment=False,
    )
    with pytest.raises(ValueError):
        LocalSamplingConfig.from_env({"TOKENHAWK_LOCAL_TOP_P": "0"})


def test_lora_scales_are_environment_driven_and_category_specific():
    sampling = LocalSamplingConfig.from_env(
        {
            "TOKENHAWK_LOCAL_LORA_ADAPTER_ID": "3",
            "TOKENHAWK_LOCAL_LORA_SCALES": (
                "factual=0.75,code_generation=1.25,NER=0"
            ),
        }
    )
    assert sampling.lora_adapter_id == 3
    assert dict(sampling.lora_scales) == {
        Category.FACTUAL: 0.75,
        Category.NER: 0.0,
        Category.CODE: 1.25,
    }
    transport = FakeTransport(
        {
            "choices": [{"message": {"content": "answer"}, "finish_reason": "stop"}],
            "usage": {},
        }
    )
    client = LlamaClient(
        transport=transport,
        lora_adapter_id=sampling.lora_adapter_id,
        lora_scales=dict(sampling.lora_scales),
    )
    client.generate("fact", Category.FACTUAL)
    client.generate("summary", Category.SUMMARY)
    client.generate("code", Category.CODE)
    assert transport.calls[0][1]["lora"] == [{"id": 3, "scale": 0.75}]
    assert "lora" not in transport.calls[1][1]
    assert transport.calls[2][1]["lora"] == [{"id": 3, "scale": 1.25}]


@pytest.mark.parametrize(
    "env",
    [
        {"TOKENHAWK_LOCAL_LORA_ADAPTER_ID": "-1"},
        {"TOKENHAWK_LOCAL_LORA_SCALES": "unknown=1"},
        {"TOKENHAWK_LOCAL_LORA_SCALES": "factual=1,factual_knowledge=1"},
        {"TOKENHAWK_LOCAL_LORA_SCALES": "factual=nan"},
        {"TOKENHAWK_LOCAL_LORA_SCALES": "factual=2.01"},
        {"TOKENHAWK_LOCAL_LORA_SCALES": "factual"},
    ],
)
def test_lora_environment_rejects_unsafe_values(env):
    with pytest.raises(ValueError):
        LocalSamplingConfig.from_env(env)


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
    binary = tmp_path / "llama-server"
    model = tmp_path / "model.gguf"
    config = LlamaServerConfig(
        binary=binary,
        model=model,
        threads=2,
        context_size=4096,
    )
    command = config.command()
    assert command == (
        str(binary),
        "-m",
        str(model),
        "--host",
        "127.0.0.1",
        "--port",
        "8080",
        "-t",
        "2",
        "-c",
        "4096",
        "-np",
        "1",
        "--log-disable",
    )
    assert command[command.index("-t") + 1] == "2"
    assert command[command.index("-c") + 1] == "4096"
    assert "--log-disable" in command
    assert "--lora" not in command
    assert "--lora-init-without-apply" not in command


def test_server_tuning_knobs_are_environment_driven_and_typed():
    config = LlamaServerConfig.from_env(
        {
            "TOKENHAWK_LOCAL_BATCH_SIZE": "128",
            "TOKENHAWK_LOCAL_UBATCH_SIZE": "64",
            "TOKENHAWK_LOCAL_CACHE_TYPE_K": " Q8_0 ",
            "TOKENHAWK_LOCAL_CACHE_TYPE_V": "f16",
            "TOKENHAWK_LOCAL_FLASH_ATTENTION": "AUTO",
            "TOKENHAWK_LOCAL_MMAP": "false",
        }
    )
    assert config.batch_size == 128
    assert config.ubatch_size == 64
    assert config.cache_type_k == "q8_0"
    assert config.cache_type_v == "f16"
    assert config.flash_attention == "auto"
    assert config.mmap is False
    command = config.command()
    assert command[command.index("-b") + 1] == "128"
    assert command[command.index("-ub") + 1] == "64"
    assert command[command.index("--cache-type-k") + 1] == "q8_0"
    assert command[command.index("--cache-type-v") + 1] == "f16"
    assert command[command.index("--flash-attn") + 1] == "auto"
    assert "--no-mmap" in command
    assert "--mmap" not in command
    assert command[-1] == "--log-disable"


def test_server_explicit_mmap_true_emits_positive_flag():
    config = LlamaServerConfig.from_env({"TOKENHAWK_LOCAL_MMAP": "true"})
    command = config.command()
    assert "--mmap" in command
    assert "--no-mmap" not in command


@pytest.mark.parametrize(
    "env",
    [
        {"TOKENHAWK_LOCAL_BATCH_SIZE": "0"},
        {"TOKENHAWK_LOCAL_BATCH_SIZE": "8193"},
        {"TOKENHAWK_LOCAL_BATCH_SIZE": "1.5"},
        {"TOKENHAWK_LOCAL_UBATCH_SIZE": "0"},
        {"TOKENHAWK_LOCAL_CACHE_TYPE_K": "q2_k"},
        {"TOKENHAWK_LOCAL_CACHE_TYPE_V": "yes"},
        {"TOKENHAWK_LOCAL_FLASH_ATTENTION": "true"},
        {"TOKENHAWK_LOCAL_MMAP": "sometimes"},
    ],
)
def test_server_tuning_environment_rejects_invalid_values(env):
    with pytest.raises(ValueError):
        LlamaServerConfig.from_env(env)


def test_server_rejects_ubatch_larger_than_batch():
    config = LlamaServerConfig.from_env(
        {
            "TOKENHAWK_LOCAL_BATCH_SIZE": "64",
            "TOKENHAWK_LOCAL_UBATCH_SIZE": "128",
        }
    )
    with pytest.raises(ValueError, match="ubatch_size cannot exceed batch_size"):
        config.command()


def test_server_adapter_is_optional_inactive_and_environment_driven(tmp_path):
    adapter = tmp_path / "adapter.gguf"
    config = LlamaServerConfig.from_env(
        {"TOKENHAWK_LOCAL_LORA_PATH": f"  {adapter}  "}
    )
    assert config.lora_adapter == adapter
    assert config.command()[-3:] == (
        "--lora",
        str(adapter),
        "--lora-init-without-apply",
    )

    without_adapter = LlamaServerConfig.from_env(
        {"TOKENHAWK_LOCAL_LORA_PATH": "   "}
    )
    assert without_adapter.lora_adapter is None
    assert "--lora" not in without_adapter.command()


def test_server_rejects_missing_configured_adapter_before_launch(tmp_path):
    binary = tmp_path / "llama-server"
    model = tmp_path / "model.gguf"
    binary.touch()
    model.touch()
    process = LlamaServerProcess(
        LlamaServerConfig(
            binary=binary,
            model=model,
            lora_adapter=tmp_path / "missing-adapter.gguf",
        )
    )
    with pytest.raises(LocalModelError, match="LoRA adapter missing"):
        process.start()
    assert process.process is None


def test_invalid_server_config_is_rejected():
    with pytest.raises(ValueError):
        LlamaServerConfig(Path("x"), Path("y"), threads=0).command()
