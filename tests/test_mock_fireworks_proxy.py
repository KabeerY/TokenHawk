from __future__ import annotations

import pytest

from scripts.mock_fireworks_proxy import _request_shape


def test_mock_proxy_recognizes_natural_and_indexed_without_retaining_prompts():
    natural = {
        "model": "mock/model",
        "messages": [{"role": "user", "content": 'T={"a":"secret prompt"}'}],
    }
    indexed = {
        "model": "mock/model",
        "messages": [{"role": "user", "content": 'T=["one","two"]'}],
    }
    assert _request_shape(natural) == ("natural", ("a",), 1, "mock/model")
    assert _request_shape(indexed) == ("indexed", (), 2, "mock/model")


@pytest.mark.parametrize(
    "payload",
    [
        {},
        {"model": "m", "messages": []},
        {"model": "m", "messages": [{"content": "not-T"}]},
        {"model": "m", "messages": [{"content": "T=[]"}]},
    ],
)
def test_mock_proxy_rejects_malformed_requests(payload):
    with pytest.raises((ValueError, TypeError)):
        _request_shape(payload)
