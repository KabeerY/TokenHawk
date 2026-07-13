from __future__ import annotations

import io
import time
import unittest

from app.classify import Category
from app.fireworks import (
    FireworksConfig,
    KernelBatchCompletion,
    NaturalBatchCompletion,
    TokenUsage,
)
from app.io import Result, Task
from app.local_llama import LocalGeneration
from app.providers import BatchProviderContext, SafeFallbackProvider
from app.protocols import KernelAnswer, KernelCategory
from app.strategy import (
    DeterministicAttempt,
    DeterministicBatchProvider,
    HybridBatchProvider,
    IndexedRemoteBatchProvider,
    KernelRemoteBatchProvider,
    LocalBatchProvider,
    RemoteBatchProvider,
    RemoteProtocol,
    ResponseMode,
    StrategyConfig,
    StrategyError,
    StrategyMode,
    build_provider,
    select_allowed_model,
)
from app.telemetry import Telemetry


def context(seconds: float = 100.0) -> BatchProviderContext:
    return BatchProviderContext(2, time.monotonic() + seconds)


class FakeFireworksClient:
    def __init__(self, answers: dict[str, str], *, finish_reason: str = "stop") -> None:
        self.answers = answers
        self.finish_reason = finish_reason
        self.calls: list[dict[str, object]] = []

    def solve_natural_batch(self, **kwargs: object) -> NaturalBatchCompletion:
        self.calls.append(kwargs)
        tasks = kwargs["tasks"]
        assert isinstance(tasks, (list, tuple))
        return NaturalBatchCompletion(
            tuple(Result(task.task_id, self.answers[task.task_id]) for task in tasks),
            TokenUsage(11, 7, 18),
            self.finish_reason,
        )

    def solve_indexed_batch(self, **kwargs: object) -> NaturalBatchCompletion:
        return self.solve_natural_batch(**kwargs)


class FakeLocalClient:
    def __init__(self, answers: dict[str, LocalGeneration]) -> None:
        self.answers = answers
        self.prompts: list[str] = []

    def generate(
        self,
        prompt: str,
        category: Category,
        *,
        max_tokens: int | None = None,
    ) -> LocalGeneration:
        del category, max_tokens
        self.prompts.append(prompt)
        return self.answers[prompt]


class RepairLocalClient(FakeLocalClient):
    def __init__(self, generation: LocalGeneration) -> None:
        super().__init__({})
        self.generation = generation

    def generate(
        self,
        prompt: str,
        category: Category,
        *,
        max_tokens: int | None = None,
    ) -> LocalGeneration:
        del category, max_tokens
        self.prompts.append(prompt)
        return self.generation


class FakeKernelClient:
    def __init__(self) -> None:
        self.calls: list[dict[str, object]] = []

    def solve_kernel_batch(self, **kwargs: object) -> KernelBatchCompletion:
        self.calls.append(kwargs)
        tasks = kwargs["tasks"]
        category = kwargs["category"]
        assert isinstance(tasks, tuple)
        if category is KernelCategory.SENTIMENT:
            payloads = [
                KernelAnswer(task.task_id, category, {"l": "Positive", "p": ["excellent"], "n": []})
                for task in tasks
            ]
        elif category is KernelCategory.FACTUAL:
            payloads = [
                KernelAnswer(task.task_id, category, {"f": ["RAM is working memory"], "r": "It is volatile"})
                for task in tasks
            ]
        else:
            raise AssertionError(category)
        return KernelBatchCompletion(tuple(payloads), TokenUsage(5, 3, 8), "stop")


class FakeRuntime:
    def __init__(self, client: FakeLocalClient, *, fail: bool = False) -> None:
        self.client = client
        self.fail = fail
        self.entered = 0
        self.exited = 0

    def __enter__(self) -> FakeLocalClient:
        self.entered += 1
        if self.fail:
            raise RuntimeError("local secret prompt")
        return self.client

    def __exit__(self, exc_type: object, exc: object, traceback: object) -> None:
        self.exited += 1


class FakeRemote:
    name = "fake_remote"

    def __init__(self, answers: dict[str, str], *, fail: bool = False) -> None:
        self.answers = answers
        self.fail = fail
        self.calls: list[tuple[str, ...]] = []

    def answer_batch(self, tasks: tuple[Task, ...], context: BatchProviderContext) -> tuple[Result, ...]:
        del context
        self.calls.append(tuple(task.task_id for task in tasks))
        if self.fail:
            raise RuntimeError("remote secret prompt")
        return tuple(Result(task.task_id, self.answers[task.task_id]) for task in tasks)


class StrategyConfigurationTests(unittest.TestCase):
    def test_env_parsing_and_category_aliases(self) -> None:
        config = StrategyConfig.from_env(
            {
                "TOKENHAWK_MODE": "hybrid",
                "TOKENHAWK_RESPONSE_MODE": "json_object",
                "TOKENHAWK_LOCAL_TRUST": "math, sentiment_classification",
                "TOKENHAWK_REMOTE_PROTOCOL": "kernel",
                "TOKENHAWK_MODEL_PREFERENCES": "mini,max",
                "TOKENHAWK_REMOTE_MAX_TOKENS": "500",
            }
        )
        self.assertEqual(config.mode, StrategyMode.HYBRID)
        self.assertEqual(config.response_mode, ResponseMode.JSON_OBJECT)
        self.assertEqual(config.remote_protocol, RemoteProtocol.KERNEL)
        self.assertEqual(
            config.local_trusted_categories,
            frozenset({Category.MATH, Category.SENTIMENT}),
        )
        self.assertEqual(config.model_preferences, ("mini", "max"))
        self.assertEqual(config.remote_max_tokens, 500)

    def test_rejects_unknown_mode_category_and_bad_caps(self) -> None:
        for env in (
            {"TOKENHAWK_MODE": "magic"},
            {"TOKENHAWK_LOCAL_TRUST": "made_up"},
            {"TOKENHAWK_REMOTE_MAX_TOKENS": "0"},
            {"TOKENHAWK_REMOTE_TIMEOUT_SECONDS": "nan"},
            {"TOKENHAWK_REMOTE_PROTOCOL": "alien"},
        ):
            with self.subTest(env=env), self.assertRaises(StrategyError):
                StrategyConfig.from_env(env)

    def test_factory_rejects_non_loopback_local_server(self) -> None:
        with self.assertRaises(StrategyError):
            build_provider(
                env={
                    "TOKENHAWK_MODE": "local",
                    "TOKENHAWK_LOCAL_BASE_URL": "https://external.example/v1",
                },
                telemetry=Telemetry(io.StringIO()),
            )

    def test_model_selection_never_leaves_allowlist(self) -> None:
        config = FireworksConfig.from_env(
            {
                "FIREWORKS_API_KEY": "key",
                "FIREWORKS_BASE_URL": "https://example.test/v1",
                "ALLOWED_MODELS": (
                    "org/beta-general-preview,org/alpha-code,org/beta-general"
                ),
            }
        )
        self.assertEqual(
            select_allowed_model(config, preferences=("preview",)),
            "org/beta-general-preview",
        )
        self.assertEqual(
            select_allowed_model(config, preferences=("beta-general",)),
            "org/beta-general",
        )
        self.assertEqual(
            select_allowed_model(config), "org/beta-general-preview"
        )
        with self.assertRaises(Exception):
            select_allowed_model(config, exact="org/not-allowed")


class ProviderTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tasks = (
            Task("s", "Classify the sentiment as Positive or Negative: excellent"),
            Task("f", "What is RAM?"),
        )

    def test_remote_batch_forwards_one_call_and_emits_usage(self) -> None:
        fake = FakeFireworksClient({"s": "Positive — excellent.", "f": "Memory."})
        stream = io.StringIO()
        provider = RemoteBatchProvider(
            fake,  # type: ignore[arg-type]
            model="allowed/model",
            max_tokens=1000,
            timeout_seconds=50,
            response_mode=ResponseMode.JSON_OBJECT,
            telemetry=Telemetry(stream),
        )
        results = provider.answer_batch(self.tasks, context())
        self.assertEqual([item.task_id for item in results], ["s", "f"])
        self.assertEqual(len(fake.calls), 1)
        self.assertEqual(fake.calls[0]["response_format"], {"type": "json_object"})
        self.assertIn('"total_tokens":18', stream.getvalue())

    def test_remote_batch_rejects_length_limited_json_after_recording_usage(self) -> None:
        fake = FakeFireworksClient({"s": "a", "f": "b"}, finish_reason="length")
        stream = io.StringIO()
        provider = RemoteBatchProvider(
            fake,  # type: ignore[arg-type]
            model="allowed/model",
            max_tokens=1000,
            timeout_seconds=50,
            telemetry=Telemetry(stream),
        )
        with self.assertRaises(RuntimeError):
            provider.answer_batch(self.tasks, context())
        self.assertIn('"total_tokens":18', stream.getvalue())

    def test_indexed_provider_compiles_exact_summary_contract_losslessly(self) -> None:
        task = Task(
            "u",
            "Summarize in exactly two numbered points, each no longer than 18 words: text",
        )
        fake = FakeFireworksClient({"u": "1. First point.\n2. Second point."})
        provider = IndexedRemoteBatchProvider(
            fake,  # type: ignore[arg-type]
            model="allowed/model",
            max_tokens=1000,
            timeout_seconds=50,
            telemetry=Telemetry(io.StringIO()),
        )

        provider.answer_batch((task,), context())

        sent = fake.calls[0]["tasks"]
        self.assertIsInstance(sent, tuple)
        compiled = sent[0]
        self.assertTrue(compiled.prompt.startswith(task.prompt))
        self.assertIn("exactly 2 numbered lines", compiled.prompt)
        self.assertIn("at most 18 words in each numbered item", compiled.prompt)
        self.assertIn("never print word-count annotations", compiled.prompt)

    def test_indexed_provider_never_spends_a_second_remote_summary_call(self) -> None:
        task = Task("u", "Summarize in exactly one sentence: Source material here.")
        fake = FakeFireworksClient({"u": "First sentence. Second sentence."})
        stream = io.StringIO()
        provider = IndexedRemoteBatchProvider(
            fake,  # type: ignore[arg-type]
            model="allowed/model",
            max_tokens=1000,
            timeout_seconds=50,
            telemetry=Telemetry(stream),
        )

        results = provider.answer_batch((task,), context())

        self.assertEqual(results, (Result("u", "First sentence. Second sentence."),))
        self.assertEqual(len(fake.calls), 1)
        self.assertNotIn("summary_repair", stream.getvalue())

    def test_indexed_provider_repairs_omitted_named_forum_after_decoding(self) -> None:
        task = Task(
            "n",
            "Extract every named entity and label it PERSON, ORGANIZATION, "
            "LOCATION, or DATE: 'Priya attended the Nairobi Climate Forum in Nairobi.'",
        )
        fake = FakeFireworksClient({"n": "PERSON: Priya; LOCATION: Nairobi"})
        provider = IndexedRemoteBatchProvider(
            fake,  # type: ignore[arg-type]
            model="allowed/model",
            max_tokens=1000,
            timeout_seconds=50,
            telemetry=Telemetry(io.StringIO()),
        )

        results = provider.answer_batch((task,), context())

        self.assertEqual(
            results,
            (
                Result(
                    "n",
                    "PERSON: Priya; LOCATION: Nairobi; "
                    "ORGANIZATION: Nairobi Climate Forum",
                ),
            ),
        )
        self.assertEqual(len(fake.calls), 1)

    def test_kernel_provider_groups_categories_and_renders_in_input_order(self) -> None:
        fake = FakeKernelClient()
        provider = KernelRemoteBatchProvider(
            fake,  # type: ignore[arg-type]
            model="allowed/model",
            max_tokens=1000,
            timeout_seconds=50,
            response_mode=ResponseMode.JSON_OBJECT,
            telemetry=Telemetry(io.StringIO()),
        )
        results = provider.answer_batch(self.tasks, context())
        self.assertEqual([result.task_id for result in results], ["s", "f"])
        self.assertTrue(results[0].answer.startswith("Positive"))
        self.assertIn("RAM is working memory", results[1].answer)
        self.assertEqual(len(fake.calls), 2)
        self.assertTrue(
            all(call["response_format"] == {"type": "json_object"} for call in fake.calls)
        )

    def test_hybrid_accepts_only_calibrated_surface_safe_local_category(self) -> None:
        local = FakeLocalClient(
            {
                self.tasks[0].prompt: LocalGeneration(
                    "Positive — the review says excellent.", 20, 8, "stop"
                ),
                self.tasks[1].prompt: LocalGeneration("RAM is memory.", 10, 5, "stop"),
            }
        )
        runtime = FakeRuntime(local)
        remote = FakeRemote({"f": "RAM is volatile working memory."})
        provider = HybridBatchProvider(
            local_runtime=runtime,
            remote=remote,
            trusted_categories=frozenset({Category.SENTIMENT}),
            min_remote_seconds=1,
            telemetry=Telemetry(io.StringIO()),
        )
        results = provider.answer_batch(self.tasks, context())
        answers = {result.task_id: result.answer for result in results}
        self.assertTrue(answers["s"].startswith("Positive"))
        self.assertEqual(answers["f"], "RAM is volatile working memory.")
        self.assertEqual(remote.calls, [("f",)])
        self.assertEqual(runtime.entered, 1)
        self.assertEqual(runtime.exited, 1)

    def test_hybrid_escalates_ambiguous_neutral_sentiment_with_both_polarities(self) -> None:
        task = Task(
            "s",
            "Classify the sentiment as Positive, Negative, or Neutral: "
            "The headphones look sturdy, but disconnect daily and support ignores me.",
        )
        local = FakeLocalClient(
            {
                task.prompt: LocalGeneration(
                    "Neutral — positive evidence: sturdy appearance; negative evidence: "
                    "daily disconnections and ignored support.",
                    30,
                    20,
                    "stop",
                )
            }
        )
        remote = FakeRemote({"s": "Negative — repeated failures outweigh appearance."})
        provider = HybridBatchProvider(
            local_runtime=FakeRuntime(local),
            remote=remote,
            trusted_categories=frozenset({Category.SENTIMENT}),
            min_remote_seconds=1,
            telemetry=Telemetry(io.StringIO()),
        )

        results = provider.answer_batch((task,), context())

        self.assertEqual(
            results,
            (Result("s", "Negative — repeated failures outweigh appearance."),),
        )
        self.assertEqual(remote.calls, [("s",)])

    def test_hybrid_accepts_measured_mixed_label_with_both_polarities(self) -> None:
        task = Task(
            "s",
            "Classify the sentiment as Positive, Negative, or Neutral and give a "
            "one-sentence reason: The item works perfectly, but delivery was late.",
        )
        answer = (
            "Mixed — positive evidence: the item works perfectly; negative evidence: "
            "delivery was late."
        )
        local = FakeLocalClient(
            {task.prompt: LocalGeneration(answer, 30, 20, "stop")}
        )
        remote = FakeRemote({"s": "remote answer"})
        provider = HybridBatchProvider(
            local_runtime=FakeRuntime(local),
            remote=remote,
            trusted_categories=frozenset({Category.SENTIMENT}),
            min_remote_seconds=1,
            telemetry=Telemetry(io.StringIO()),
        )

        results = provider.answer_batch((task,), context())

        self.assertEqual(results, (Result("s", answer),))
        self.assertEqual(remote.calls, [])

    def test_hybrid_escalates_incoherent_sentiment_evidence_polarity(self) -> None:
        task = Task(
            "s",
            "Classify sentiment: The headphones look sturdy, but disconnect daily.",
        )
        answer = (
            "Negative — positive evidence: they disconnect daily; negative evidence: "
            "support ignored messages."
        )
        local = FakeLocalClient(
            {task.prompt: LocalGeneration(answer, 30, 20, "stop")}
        )
        remote = FakeRemote({"s": "Negative — sturdy, but unreliable."})
        provider = HybridBatchProvider(
            local_runtime=FakeRuntime(local),
            remote=remote,
            trusted_categories=frozenset({Category.SENTIMENT}),
            min_remote_seconds=1,
            telemetry=Telemetry(io.StringIO()),
        )

        results = provider.answer_batch((task,), context())

        self.assertEqual(
            results,
            (Result("s", "Negative — sturdy, but unreliable."),),
        )
        self.assertEqual(remote.calls, [("s",)])

    def test_hybrid_does_not_start_local_runtime_for_untrusted_categories(self) -> None:
        factual = (Task("f", "What is RAM?"),)
        runtime = FakeRuntime(FakeLocalClient({}))
        remote = FakeRemote({"f": "RAM is volatile working memory."})
        provider = HybridBatchProvider(
            local_runtime=runtime,
            remote=remote,
            trusted_categories=frozenset({Category.CODE}),
            min_remote_seconds=1,
            telemetry=Telemetry(io.StringIO()),
        )
        results = provider.answer_batch(factual, context())
        self.assertEqual(results[0].answer, "RAM is volatile working memory.")
        self.assertEqual(runtime.entered, 0)

    def test_hybrid_repairs_invalid_remote_summary_with_free_local_model(self) -> None:
        task = Task(
            "u",
            "Summarize in exactly four words and exactly one sentence: Source material here.",
        )
        local = RepairLocalClient(
            LocalGeneration("One corrected sentence.", 20, 4, "stop")
        )
        runtime = FakeRuntime(local)
        remote = FakeRemote({"u": "First sentence. Second sentence."})
        stream = io.StringIO()
        provider = HybridBatchProvider(
            local_runtime=runtime,
            remote=remote,
            trusted_categories=frozenset(),
            min_remote_seconds=1,
            telemetry=Telemetry(stream),
        )

        results = provider.answer_batch((task,), context())

        self.assertEqual(results, (Result("u", "One corrected sentence overall."),))
        self.assertEqual(remote.calls, [("u",)])
        self.assertEqual(runtime.entered, 1)
        self.assertIn("FORMAT REPAIR REQUIRED", local.prompts[0])
        self.assertIn("FAILED DRAFT", local.prompts[0])
        self.assertIn('"local_summary_repair_finished"', stream.getvalue())

    def test_hybrid_splits_one_adversative_clause_without_starting_local_model(self) -> None:
        task = Task(
            "u",
            "Summarize in exactly three sentences and no more than 20 words: Source material here.",
        )
        runtime = FakeRuntime(FakeLocalClient({}))
        remote = FakeRemote(
            {"u": "The change helps, but risks remain. Teams adapt carefully."}
        )
        provider = HybridBatchProvider(
            local_runtime=runtime,
            remote=remote,
            trusted_categories=frozenset(),
            min_remote_seconds=1,
            telemetry=Telemetry(io.StringIO()),
        )

        results = provider.answer_batch((task,), context())

        self.assertEqual(
            results,
            (Result("u", "The change helps. Risks remain. Teams adapt carefully."),),
        )
        self.assertEqual(runtime.entered, 0)

    def test_hybrid_removes_only_safe_modifier_from_barely_overlong_list_item(self) -> None:
        task = Task(
            "u",
            "Summarize in exactly two numbered points, each no longer than four words: Source material here.",
        )
        runtime = FakeRuntime(FakeLocalClient({}))
        remote = FakeRemote(
            {"u": "1. Major urban trees cool cities.\n2. Roots damage old pipes."}
        )
        provider = HybridBatchProvider(
            local_runtime=runtime,
            remote=remote,
            trusted_categories=frozenset(),
            min_remote_seconds=1,
            telemetry=Telemetry(io.StringIO()),
        )

        results = provider.answer_batch((task,), context())

        self.assertEqual(
            results,
            (Result("u", "1. Urban trees cool cities.\n2. Roots damage old pipes."),),
        )
        self.assertEqual(runtime.entered, 0)

    def test_hybrid_keeps_local_backup_when_remote_fails(self) -> None:
        sentiment_tasks = (
            Task("s1", "Classify sentiment as Positive, Negative, or Neutral: one"),
            Task("s2", "Classify sentiment as Positive, Negative, or Neutral: two"),
        )
        local = FakeLocalClient(
            {
                task.prompt: LocalGeneration(f"local-{task.task_id}", 1, 1, "stop")
                for task in sentiment_tasks
            }
        )
        provider = HybridBatchProvider(
            local_runtime=FakeRuntime(local),
            remote=FakeRemote({}, fail=True),
            trusted_categories=frozenset({Category.SENTIMENT}),
            min_remote_seconds=1,
            telemetry=Telemetry(io.StringIO()),
        )
        results = provider.answer_batch(sentiment_tasks, context())
        self.assertEqual(
            {result.task_id: result.answer for result in results},
            {"s1": "local-s1", "s2": "local-s2"},
        )

    def test_hybrid_escalates_local_code_without_an_explicit_function_name(self) -> None:
        task = Task(
            "c",
            "Write a Python function that returns the second-largest distinct value.",
        )
        local_answer = "def second_largest(values):\n    return sorted(set(values))[-2]"
        local = FakeLocalClient(
            {task.prompt: LocalGeneration(local_answer, 10, 8, "stop")}
        )
        remote = FakeRemote({"c": "remote code"})
        provider = HybridBatchProvider(
            local_runtime=FakeRuntime(local),
            remote=remote,
            trusted_categories=frozenset({Category.CODE}),
            min_remote_seconds=1,
            telemetry=Telemetry(io.StringIO()),
        )
        results = provider.answer_batch((task,), context())
        self.assertEqual(results[0].answer, "remote code")
        self.assertEqual(remote.calls, [("c",)])

    def test_hybrid_certifies_and_accepts_adjacent_interval_code_repair(self) -> None:
        task = Task(
            "c",
            "Write a Python function merge_ranges(intervals) for unsorted inclusive "
            "integer intervals [start, end]. Merge intervals that overlap or touch "
            "at adjacent integers, and return sorted [start, end] lists. Return [] "
            "for empty input.",
        )
        overlap_only = """def merge_ranges(intervals):
    if not intervals:
        return []
    intervals.sort()
    result = [intervals[0]]
    for i in range(1, len(intervals)):
        prev = result[-1]
        curr = intervals[i]
        if curr[0] <= prev[1]:
            prev[1] = max(prev[1], curr[1])
        else:
            result.append(curr)
    return result"""
        local = FakeLocalClient(
            {task.prompt: LocalGeneration(overlap_only, 20, 30, "stop")}
        )
        remote = FakeRemote({"c": "remote code"})
        stream = io.StringIO()
        provider = HybridBatchProvider(
            local_runtime=FakeRuntime(local),
            remote=remote,
            trusted_categories=frozenset({Category.CODE}),
            min_remote_seconds=1,
            telemetry=Telemetry(stream),
        )

        results = provider.answer_batch((task,), context())

        self.assertEqual(remote.calls, [])
        self.assertIn("curr[0] <= prev[1] + 1", results[0].answer)
        self.assertIn('"certified_repair":true', stream.getvalue())

    def test_certified_deterministic_answer_skips_local_and_remote(self) -> None:
        def deterministic(task: Task) -> DeterministicAttempt | None:
            if task.task_id == "s":
                return DeterministicAttempt(
                    "Positive — excellent.",
                    Category.SENTIMENT,
                    True,
                    ("rule",),
                    "test proof",
                )
            return None

        local = FakeLocalClient(
            {self.tasks[1].prompt: LocalGeneration("local-f", 1, 1, "stop")}
        )
        remote = FakeRemote({"f": "remote-f"})
        provider = HybridBatchProvider(
            local_runtime=FakeRuntime(local),
            remote=remote,
            deterministic=deterministic,
            min_remote_seconds=1,
            telemetry=Telemetry(io.StringIO()),
        )
        answers = {
            result.task_id: result.answer
            for result in provider.answer_batch(self.tasks, context())
        }
        self.assertEqual(answers, {"s": "Positive — excellent.", "f": "remote-f"})
        self.assertEqual(remote.calls, [("f",)])


class LocalBatchProviderTests(unittest.TestCase):
    def test_recomputes_one_model_supplied_arithmetic_expression(self) -> None:
        task = Task(
            "m",
            "A town has 20,000 residents and grows by 4% one year and 3% the "
            "next. What is the final population?",
        )
        local = FakeLocalClient(
            {
                task.prompt: LocalGeneration(
                    "$20000 \\times (1 + 0.04) \\times (1 + 0.03) = 21200$\n"
                    "Final population: 21200 residents",
                    30,
                    30,
                    "stop",
                )
            }
        )
        provider = LocalBatchProvider(
            FakeRuntime(local),
            deterministic=None,
            telemetry=Telemetry(io.StringIO()),
        )

        results = provider.answer_batch((task,), context())

        self.assertEqual(len(results), 1)
        self.assertIn("21424 residents", results[0].answer)
        self.assertNotIn("21200", results[0].answer)

    def test_compiles_and_repairs_small_exact_summary_shortfall(self) -> None:
        task = Task(
            "u",
            "Summarize the passage in exactly 25 words and one sentence: "
            "Families can plan meals, store food, and reuse leftovers to save "
            "money and resources.",
        )
        local = RepairLocalClient(
            LocalGeneration(
                "Reducing household food waste through planning, proper storage, "
                "and utilizing leftovers lowers grocery bills and minimizes "
                "environmental impact by avoiding resource waste.",
                30,
                22,
                "stop",
            )
        )
        provider = LocalBatchProvider(
            FakeRuntime(local),
            deterministic=None,
            telemetry=Telemetry(io.StringIO()),
        )

        results = provider.answer_batch((task,), context())

        self.assertEqual(len(results), 1)
        self.assertEqual(len(results[0].answer.rstrip(".").split()), 25)
        self.assertIn("MANDATORY OUTPUT CONTRACT", local.prompts[0])

    def test_retries_objectively_invalid_exact_summary_locally(self) -> None:
        task = Task(
            "u",
            "Summarize the passage in exactly 25 words and one sentence: "
            "Families can plan meals, store food, and reuse leftovers to save "
            "money and resources.",
        )

        class ExactSummaryRepairClient(FakeLocalClient):
            def __init__(self) -> None:
                super().__init__({})

            def generate(
                self,
                prompt: str,
                category: Category,
                *,
                max_tokens: int | None = None,
            ) -> LocalGeneration:
                del category, max_tokens
                self.prompts.append(prompt)
                if "FORMAT REPAIR REQUIRED" in prompt:
                    return LocalGeneration(
                        "Households reduce food waste by planning meals, storing "
                        "ingredients properly, and reusing leftovers, saving money "
                        "while protecting valuable natural resources in practical "
                        "daily life overall.",
                        30,
                        25,
                        "stop",
                    )
                return LocalGeneration(
                    "Planning meals, storing food, and reusing leftovers reduces "
                    "waste while saving household money and natural resources.",
                    30,
                    17,
                    "stop",
                )

        local = ExactSummaryRepairClient()
        provider = LocalBatchProvider(
            FakeRuntime(local),
            deterministic=None,
            telemetry=Telemetry(io.StringIO()),
        )

        results = provider.answer_batch((task,), context())

        self.assertEqual(len(results), 1)
        self.assertEqual(len(results[0].answer.rstrip(".").split()), 25)
        self.assertEqual(len(local.prompts), 2)
        self.assertIn("FORMAT REPAIR REQUIRED", local.prompts[1])


class FactoryTests(unittest.TestCase):
    def test_auto_without_models_uses_safe_deterministic_subset(self) -> None:
        provider = build_provider(env={}, telemetry=Telemetry(io.StringIO()))
        self.assertIsInstance(provider, DeterministicBatchProvider)

    def test_explicit_fallback_remains_available(self) -> None:
        provider = build_provider(
            env={"TOKENHAWK_MODE": "fallback"},
            telemetry=Telemetry(io.StringIO()),
        )
        self.assertIsInstance(provider, SafeFallbackProvider)

    def test_explicit_remote_requires_harness_environment(self) -> None:
        with self.assertRaises(StrategyError):
            build_provider(
                env={"TOKENHAWK_MODE": "remote"},
                telemetry=Telemetry(io.StringIO()),
            )

    def test_loopback_server_enables_local_mode_without_bundled_files(self) -> None:
        provider = build_provider(
            env={
                "TOKENHAWK_MODE": "local",
                "TOKENHAWK_LOCAL_BASE_URL": "http://127.0.0.1:18080",
            },
            telemetry=Telemetry(io.StringIO()),
        )
        from app.strategy import LocalBatchProvider

        self.assertIsInstance(provider, LocalBatchProvider)

    def test_remote_factory_uses_exact_allowed_model(self) -> None:
        env = {
            "TOKENHAWK_MODE": "remote",
            "TOKENHAWK_MODEL_PREFERENCES": "second",
            "FIREWORKS_API_KEY": "key",
            "FIREWORKS_BASE_URL": "https://judge.example/v1",
            "ALLOWED_MODELS": "org/first,org/second",
        }
        fake = FakeFireworksClient({})
        provider = build_provider(
            env=env,
            telemetry=Telemetry(io.StringIO()),
            fireworks_client=fake,  # type: ignore[arg-type]
        )
        self.assertIsInstance(provider, RemoteBatchProvider)
        self.assertEqual(provider.model, "org/second")

    def test_kernel_factory_selects_typed_provider(self) -> None:
        env = {
            "TOKENHAWK_MODE": "remote",
            "TOKENHAWK_REMOTE_PROTOCOL": "kernel",
            "FIREWORKS_API_KEY": "key",
            "FIREWORKS_BASE_URL": "https://judge.example/v1",
            "ALLOWED_MODELS": "org/model",
        }
        provider = build_provider(
            env=env,
            telemetry=Telemetry(io.StringIO()),
            fireworks_client=FakeFireworksClient({}),  # type: ignore[arg-type]
        )
        self.assertIsInstance(provider, KernelRemoteBatchProvider)

    def test_indexed_factory_selects_ordered_array_provider(self) -> None:
        env = {
            "TOKENHAWK_MODE": "remote",
            "TOKENHAWK_REMOTE_PROTOCOL": "indexed",
            "FIREWORKS_API_KEY": "key",
            "FIREWORKS_BASE_URL": "https://judge.example/v1",
            "ALLOWED_MODELS": "org/model",
        }
        provider = build_provider(
            env=env,
            telemetry=Telemetry(io.StringIO()),
            fireworks_client=FakeFireworksClient({}),  # type: ignore[arg-type]
        )
        self.assertIsInstance(provider, IndexedRemoteBatchProvider)


if __name__ == "__main__":
    unittest.main()
