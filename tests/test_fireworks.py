from __future__ import annotations

from collections import deque
import json
import unittest

from app.fireworks import (
    FireworksClient,
    FireworksConfig,
    FireworksConfigError,
    FireworksHTTPError,
    FireworksResponseError,
    FireworksTransportError,
    HTTPRequest,
    HTTPResponse,
    ModelNotAllowedError,
    RetryPolicy,
    TokenUsage,
    parse_chat_completion,
    parse_usage,
)
from app.io import Result, Task
from app.protocols import KernelCategory


def response(content: str, *, prompt: int = 10, completion: int = 4) -> HTTPResponse:
    return HTTPResponse(
        status_code=200,
        headers={"Content-Type": "application/json"},
        body=json.dumps(
            {
                "id": "safe-response-id",
                "choices": [
                    {
                        "message": {"role": "assistant", "content": content},
                        "finish_reason": "stop",
                    }
                ],
                "usage": {
                    "prompt_tokens": prompt,
                    "completion_tokens": completion,
                    "total_tokens": prompt + completion,
                },
            }
        ).encode(),
    )


class FakeTransport:
    def __init__(self, *items: HTTPResponse | BaseException) -> None:
        self.items = deque(items)
        self.requests: list[HTTPRequest] = []

    def send(self, request: HTTPRequest) -> HTTPResponse:
        self.requests.append(request)
        item = self.items.popleft()
        if isinstance(item, BaseException):
            raise item
        return item


def environment() -> dict[str, str]:
    return {
        "FIREWORKS_API_KEY": "top-secret-key",
        "FIREWORKS_BASE_URL": "https://judge.example/inference/v1///",
        "ALLOWED_MODELS": "accounts/team/models/general,accounts/team/models/code",
    }


class ConfigurationTests(unittest.TestCase):
    def test_configuration_hides_key_and_enforces_exact_allowlist(self) -> None:
        config = FireworksConfig.from_env(environment())
        self.assertNotIn("top-secret-key", repr(config))
        self.assertEqual(
            config.allowed_models,
            ("accounts/team/models/general", "accounts/team/models/code"),
        )
        spaced = FireworksConfig.from_env(
            {**environment(), "ALLOWED_MODELS": "  model-a, model-b  "}
        )
        self.assertEqual(spaced.allowed_models, ("model-a", "model-b"))
        config.require_model("accounts/team/models/general")
        for model in (
            "general",
            "accounts/team/models/general-extra",
            "Accounts/team/models/general",
            "accounts/team/models/general ",
        ):
            with self.subTest(model=model):
                with self.assertRaises(ModelNotAllowedError):
                    config.require_model(model)

    def test_rejects_missing_malformed_or_duplicate_configuration(self) -> None:
        invalid = [
            {},
            {**environment(), "FIREWORKS_API_KEY": " secret"},
            {**environment(), "FIREWORKS_BASE_URL": "judge.example/v1"},
            {**environment(), "FIREWORKS_BASE_URL": "https://user:pass@judge.example/v1"},
            {**environment(), "FIREWORKS_BASE_URL": "https://judge.example/v1?q=secret"},
            {**environment(), "ALLOWED_MODELS": "a,,b"},
            {**environment(), "ALLOWED_MODELS": "a,a"},
        ]
        for env in invalid:
            with self.subTest(env_keys=sorted(env)):
                with self.assertRaises(FireworksConfigError):
                    FireworksConfig.from_env(env)

    def test_client_rereads_environment_at_each_call(self) -> None:
        env = environment()
        fake = FakeTransport(response("first"), response("second"))
        client = FireworksClient(transport=fake, env=env, retry_policy=RetryPolicy(0))
        client.complete(
            model="accounts/team/models/general",
            messages=[{"role": "user", "content": "one"}],
            max_tokens=10,
        )
        env["FIREWORKS_API_KEY"] = "rotated-secret-key"
        env["FIREWORKS_BASE_URL"] = "https://new.example/proxy/"
        env["ALLOWED_MODELS"] = "new-model"
        client.complete(
            model="new-model",
            messages=[{"role": "user", "content": "two"}],
            max_tokens=10,
        )
        self.assertEqual(fake.requests[0].headers["Authorization"], "Bearer top-secret-key")
        self.assertEqual(fake.requests[1].headers["Authorization"], "Bearer rotated-secret-key")
        self.assertEqual(fake.requests[0].headers["User-Agent"], "TokenHawk/1.0")
        self.assertEqual(fake.requests[1].headers["User-Agent"], "TokenHawk/1.0")
        self.assertEqual(fake.requests[1].url, "https://new.example/proxy/chat/completions")


class RequestBoundaryTests(unittest.TestCase):
    def test_url_payload_grammar_and_task_text_are_forwarded_losslessly(self) -> None:
        prompt = "  line one\nline two ✓ and ```code```  "
        fake = FakeTransport(response('{"odd/id":"answer"}'))
        client = FireworksClient(
            transport=fake,
            env=environment(),
            retry_policy=RetryPolicy(0),
        )
        grammar = {"type": "grammar", "grammar": 'root ::= "{}"'}
        result = client.solve_natural_batch(
            model="accounts/team/models/general",
            tasks=[Task("odd/id", prompt)],
            max_tokens=55,
            response_format=grammar,
        )

        self.assertEqual(result.results, (Result("odd/id", "answer"),))
        request = fake.requests[0]
        self.assertEqual(
            request.url,
            "https://judge.example/inference/v1/chat/completions",
        )
        body = json.loads(request.body)
        self.assertEqual(body["response_format"], grammar)
        self.assertEqual(body["max_tokens"], 55)
        self.assertEqual(json.loads(body["messages"][1]["content"][2:]), {"odd/id": prompt})

    def test_minimax_m3_disables_reasoning_without_rewriting_model_id(self) -> None:
        model = "organizer/runtime/minimax-m3"
        env = {**environment(), "ALLOWED_MODELS": model}
        fake = FakeTransport(response("answer"))
        client = FireworksClient(
            transport=fake,
            env=env,
            retry_policy=RetryPolicy(0),
        )

        client.complete(
            model=model,
            messages=[{"role": "user", "content": "question"}],
            max_tokens=32,
        )

        body = json.loads(fake.requests[0].body)
        self.assertEqual(body["model"], model)
        self.assertEqual(body["reasoning_effort"], "none")

    def test_disallowed_model_is_rejected_before_transport(self) -> None:
        fake = FakeTransport(response("never used"))
        client = FireworksClient(transport=fake, env=environment())
        with self.assertRaises(ModelNotAllowedError):
            client.complete(
                model="accounts/team/models/general/quantized",
                messages=[{"role": "user", "content": "secret prompt"}],
                max_tokens=10,
            )
        self.assertEqual(fake.requests, [])

    def test_request_object_repr_does_not_expose_key_or_body(self) -> None:
        fake = FakeTransport(response("ok"))
        client = FireworksClient(transport=fake, env=environment(), retry_policy=RetryPolicy(0))
        client.complete(
            model="accounts/team/models/general",
            messages=[{"role": "user", "content": "private prompt"}],
            max_tokens=10,
        )
        # If this assertion fails, mark HTTPRequest header/body fields repr=False.
        rendered = repr(fake.requests[0])
        self.assertNotIn("top-secret-key", rendered)
        self.assertNotIn("private prompt", rendered)

    def test_kernel_request_and_response_are_typed(self) -> None:
        fake = FakeTransport(
            response('{"s":{"l":"Mixed","p":["works"],"n":["late"]}}')
        )
        client = FireworksClient(transport=fake, env=environment(), retry_policy=RetryPolicy(0))
        result = client.solve_kernel_batch(
            model="accounts/team/models/general",
            tasks=[Task("s", "Classify this balanced review")],
            category=KernelCategory.SENTIMENT,
        )
        self.assertEqual(result.answers[0].payload["l"], "Mixed")
        self.assertEqual(result.usage, TokenUsage(10, 4, 14))

    def test_indexed_request_omits_task_ids_and_restores_them_locally(self) -> None:
        fake = FakeTransport(response('["answer one","answer two"]'))
        client = FireworksClient(
            transport=fake, env=environment(), retry_policy=RetryPolicy(0)
        )
        tasks = [Task("private-long-id-one", "question one"), Task("id-two", "question two")]
        result = client.solve_indexed_batch(
            model="accounts/team/models/general", tasks=tasks
        )
        self.assertEqual(
            result.results,
            (Result("private-long-id-one", "answer one"), Result("id-two", "answer two")),
        )
        body = json.loads(fake.requests[0].body)
        user = body["messages"][1]["content"]
        self.assertEqual(json.loads(user[2:]), ["question one", "question two"])
        self.assertNotIn("private-long-id-one", user)
        self.assertIn("never group entities", body["messages"][0]["content"])


class RetryTests(unittest.TestCase):
    def test_retries_only_explicit_safe_transient_status_and_caps_delay(self) -> None:
        fake = FakeTransport(
            HTTPResponse(429, {"Retry-After": "999"}, b'{"error":"do not expose"}'),
            response("done"),
        )
        sleeps: list[float] = []
        client = FireworksClient(
            transport=fake,
            env=environment(),
            retry_policy=RetryPolicy(
                max_retries=1,
                base_delay_seconds=0.25,
                max_delay_seconds=0.5,
            ),
            sleep=sleeps.append,
        )
        completion = client.complete(
            model="accounts/team/models/general",
            messages=[{"role": "user", "content": "q"}],
            max_tokens=10,
        )
        self.assertEqual(completion.text, "done")
        self.assertEqual(len(fake.requests), 2)
        self.assertEqual(sleeps, [0.5])

    def test_does_not_retry_ambiguous_500_or_transport_failure(self) -> None:
        fake_500 = FakeTransport(HTTPResponse(500, {}, b"secret server body"), response("unused"))
        client = FireworksClient(transport=fake_500, env=environment())
        with self.assertRaisesRegex(FireworksHTTPError, "HTTP 500") as caught:
            client.complete(
                model="accounts/team/models/general",
                messages=[{"role": "user", "content": "q"}],
                max_tokens=10,
            )
        self.assertEqual(len(fake_500.requests), 1)
        self.assertNotIn("secret server body", str(caught.exception))

        fake_timeout = FakeTransport(FireworksTransportError("sanitized"), response("unused"))
        client = FireworksClient(transport=fake_timeout, env=environment())
        with self.assertRaises(FireworksTransportError):
            client.complete(
                model="accounts/team/models/general",
                messages=[{"role": "user", "content": "q"}],
                max_tokens=10,
            )
        self.assertEqual(len(fake_timeout.requests), 1)

    def test_retry_policy_is_bounded(self) -> None:
        for retries in (-1, 3, True):
            with self.subTest(retries=retries):
                with self.assertRaises(ValueError):
                    RetryPolicy(max_retries=retries)  # type: ignore[arg-type]


class ResponseParsingTests(unittest.TestCase):
    def test_parses_usage_and_defaults_missing_total_to_sum(self) -> None:
        self.assertEqual(
            parse_usage({"prompt_tokens": 7, "completion_tokens": 3}),
            TokenUsage(7, 3, 10),
        )
        self.assertEqual(
            parse_usage(
                {"prompt_tokens": 7, "completion_tokens": 3, "total_tokens": 11}
            ),
            TokenUsage(7, 3, 11),
        )

    def test_rejects_invalid_usage(self) -> None:
        invalid = [
            None,
            {},
            {"prompt_tokens": True, "completion_tokens": 1},
            {"prompt_tokens": -1, "completion_tokens": 1},
            {"prompt_tokens": 5, "completion_tokens": 3, "total_tokens": 7},
        ]
        for value in invalid:
            with self.subTest(value=value):
                with self.assertRaises(FireworksResponseError):
                    parse_usage(value)

    def test_parses_content_parts_without_exposing_provider_payload(self) -> None:
        body = json.dumps(
            {
                "choices": [
                    {
                        "message": {
                            "content": [
                                {"type": "text", "text": "part one"},
                                {"type": "output_text", "text": " part two"},
                            ]
                        },
                        "finish_reason": None,
                    }
                ],
                "usage": {"prompt_tokens": 1, "completion_tokens": 2, "total_tokens": 3},
            }
        ).encode()
        self.assertEqual(parse_chat_completion(body).text, "part one part two")

    def test_rejects_malformed_or_ambiguous_completion(self) -> None:
        invalid_bodies = [
            b"not-json",
            b"[]",
            json.dumps({"choices": [], "usage": {}}).encode(),
            json.dumps(
                {
                    "choices": [
                        {"message": {"content": "a"}},
                        {"message": {"content": "b"}},
                    ],
                    "usage": {"prompt_tokens": 1, "completion_tokens": 1},
                }
            ).encode(),
        ]
        for body in invalid_bodies:
            with self.subTest(body=body):
                with self.assertRaises(FireworksResponseError):
                    parse_chat_completion(body)


if __name__ == "__main__":
    unittest.main()
