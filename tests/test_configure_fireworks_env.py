from __future__ import annotations

import os
from pathlib import Path
import shlex

import pytest

from scripts.configure_fireworks_env import write_env_file


def test_secure_env_writer_quotes_values_and_uses_owner_only_permissions(
    tmp_path: Path,
):
    destination = tmp_path / ".env.local"
    write_env_file(
        destination,
        api_key="key-with-$-and-'quote",
        base_url="https://api.fireworks.ai/inference/v1",
        models=("accounts/example/model-a", "accounts/example/model-b"),
    )
    values = {}
    for line in destination.read_text(encoding="utf-8").splitlines():
        name, raw = line.split("=", 1)
        values[name] = shlex.split(raw)[0]
    assert values == {
        "FIREWORKS_API_KEY": "key-with-$-and-'quote",
        "FIREWORKS_BASE_URL": "https://api.fireworks.ai/inference/v1",
        "ALLOWED_MODELS": "accounts/example/model-a,accounts/example/model-b",
    }
    assert os.stat(destination).st_mode & 0o777 == 0o600


@pytest.mark.parametrize(
    "kwargs",
    [
        {"api_key": "", "base_url": "https://example.test/v1", "models": ("m",)},
        {"api_key": "key", "base_url": "http://example.test/v1", "models": ("m",)},
        {"api_key": "key", "base_url": "https://example.test/v1", "models": ()},
        {
            "api_key": "key",
            "base_url": "https://example.test/v1",
            "models": ("same", "same"),
        },
    ],
)
def test_secure_env_writer_rejects_invalid_configuration(tmp_path: Path, kwargs):
    with pytest.raises(ValueError):
        write_env_file(tmp_path / ".env.local", **kwargs)
