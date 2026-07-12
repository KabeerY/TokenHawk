from __future__ import annotations

from collections import deque
import json
from pathlib import Path

import pytest

from app.fireworks import (
    FireworksClient,
    HTTPRequest,
    HTTPResponse,
    RetryPolicy,
)
from eval.schema import (
    ConceptRequirement,
    DatasetSplit,
    EvalTask,
    Rubric,
    TaskCategory,
)
from experiments.budget import BudgetLedger
from experiments.remote import (
    RemoteExperimentConfig,
    RemoteExperimentError,
    RemoteVariant,
    load_remote_eval_tasks,
    run_remote_experiment,
)


MODEL = "accounts/team/models/general"
ENV = {
    "FIREWORKS_API_KEY": "API_KEY_SECRET_SENTINEL",
    "FIREWORKS_BASE_URL": "https://judge.example/proxy/v1",
    "ALLOWED_MODELS": MODEL,
}


class FakeTransport:
    def __init__(self, *responses: HTTPResponse | BaseException) -> None:
        self.responses = deque(responses)
        self.requests: list[HTTPRequest] = []

    def send(self, request: HTTPRequest) -> HTTPResponse:
        self.requests.append(request)
        item = self.responses.popleft()
        if isinstance(item, BaseException):
            raise item
        return item


def provider_response(
    content: str,
    *,
    prompt_tokens: int = 7,
    completion_tokens: int = 3,
    total_tokens: int | None = None,
    finish_reason: str = "stop",
) -> HTTPResponse:
    total = prompt_tokens + completion_tokens if total_tokens is None else total_tokens
    return HTTPResponse(
        status_code=200,
        headers={"Content-Type": "application/json"},
        body=json.dumps(
            {
                "choices": [
                    {
                        "message": {"role": "assistant", "content": content},
                        "finish_reason": finish_reason,
                    }
                ],
                "usage": {
                    "prompt_tokens": prompt_tokens,
                    "completion_tokens": completion_tokens,
                    "total_tokens": total,
                },
            }
        ).encode("utf-8"),
    )


def make_task(
    task_id: str,
    category: TaskCategory,
    *,
    split: DatasetSplit = DatasetSplit.DEV,
    prompt: str | None = None,
    gold: str = "correct",
) -> EvalTask:
    return EvalTask(
        task_id=task_id,
        prompt=prompt or f"PROMPT_SECRET_SENTINEL {task_id}",
        category=category,
        split=split,
        family_id=f"family-{task_id}",
        rubric=Rubric(
            concepts=(ConceptRequirement("correctness", ("correct",)),)
        ),
        gold_answer=gold,
    )


def tasks() -> tuple[EvalTask, ...]:
    return (
        make_task("f1", TaskCategory.FACTUAL),
        make_task("m1", TaskCategory.MATH),
    )


def client_for(transport: FakeTransport) -> FireworksClient:
    return FireworksClient(
        transport=transport,
        env=ENV,
        retry_policy=RetryPolicy(max_retries=0),
    )


def config(variant: RemoteVariant, **overrides: object) -> RemoteExperimentConfig:
    values: dict[str, object] = {
        "experiment_name": "E-remote-test",
        "model": MODEL,
        "variant": variant,
        "max_calls": 8,
        "max_total_tokens": 20_000,
        "max_tokens_per_call": 256,
    }
    values.update(overrides)
    return RemoteExperimentConfig(**values)  # type: ignore[arg-type]


def test_natural_all_task_batch_is_one_budgeted_call_and_keeps_provider_total(tmp_path):
    transport = FakeTransport(
        provider_response(
            json.dumps({"f1": "correct", "m1": "correct"}),
            total_tokens=12,
        )
    )
    ledger = BudgetLedger(tmp_path / "ledger.jsonl")

    artifact = run_remote_experiment(
        tasks(),
        client=client_for(transport),
        ledger=ledger,
        config=config(RemoteVariant.NATURAL_ALL),
    )

    remote = artifact["remote_experiment"]
    assert len(transport.requests) == 1
    assert remote["usage"] == {
        "calls": 1,
        "successful_calls": 1,
        "failed_calls": 0,
        "prompt_tokens": 7,
        "completion_tokens": 3,
        "total_tokens": 12,
    }
    # The global ledger charges the provider-reported total, including any
    # extra reasoning/cached accounting beyond prompt plus completion.
    assert ledger.usage().total_tokens == 12
    assert artifact["coverage"]["rate"] == 1.0
    assert artifact["overall"]["accuracy"] == 1.0
    assert remote["calls"][0]["category"] is None
    assert len(artifact["tasks"]) == 2
    assert all(
        "prompt" not in record and "answer" not in record
        for record in artifact["tasks"]
    )


def test_indexed_all_task_batch_omits_task_ids_from_wire_and_restores_order(tmp_path):
    transport = FakeTransport(provider_response('["correct","correct"]'))
    artifact = run_remote_experiment(
        tasks(),
        client=client_for(transport),
        ledger=BudgetLedger(tmp_path / "ledger.jsonl"),
        config=config(RemoteVariant.INDEXED_ALL),
    )
    body = json.loads(transport.requests[0].body)
    user = body["messages"][1]["content"]
    assert json.loads(user[2:]) == [task.prompt for task in tasks()]
    assert artifact["coverage"]["rate"] == 1.0
    assert artifact["overall"]["accuracy"] == 1.0


def test_length_limited_completion_is_charged_but_never_accepted(tmp_path):
    transport = FakeTransport(
        provider_response(
            json.dumps({"f1": "correct", "m1": "correct"}),
            total_tokens=12,
            finish_reason="length",
        )
    )
    ledger = BudgetLedger(tmp_path / "ledger.jsonl")
    artifact = run_remote_experiment(
        tasks(),
        client=client_for(transport),
        ledger=ledger,
        config=config(RemoteVariant.NATURAL_ALL),
    )
    remote = artifact["remote_experiment"]
    assert remote["usage"]["total_tokens"] == 12
    assert remote["usage"]["failed_calls"] == 1
    assert remote["call_failures"]["by_error_type"] == {
        "RemoteExperimentError": 1
    }
    assert artifact["coverage"]["rate"] == 0.0
    assert ledger.usage().total_tokens == 12


def test_http_failure_records_only_safe_status_code(tmp_path):
    transport = FakeTransport(
        HTTPResponse(
            status_code=403,
            headers={"Content-Type": "application/json"},
            body=b'{"error":"PROMPT_OR_SECRET_MUST_NOT_SURVIVE"}',
        )
    )
    artifact = run_remote_experiment(
        tasks(),
        client=client_for(transport),
        ledger=BudgetLedger(tmp_path / "ledger.jsonl"),
        config=config(RemoteVariant.NATURAL_ALL),
    )
    remote = artifact["remote_experiment"]
    assert remote["call_failures"]["by_error_type"] == {
        "FireworksHTTPError:403": 1
    }
    assert "PROMPT_OR_SECRET" not in json.dumps(artifact)


def test_natural_same_category_batches_make_one_call_per_category(tmp_path):
    transport = FakeTransport(
        provider_response('{"f1":"correct"}'),
        provider_response('{"m1":"correct"}'),
    )
    artifact = run_remote_experiment(
        tasks(),
        client=client_for(transport),
        ledger=BudgetLedger(tmp_path / "ledger.jsonl"),
        config=config(RemoteVariant.NATURAL_BY_CATEGORY),
    )

    remote = artifact["remote_experiment"]
    assert len(transport.requests) == 2
    assert remote["usage"]["calls"] == 2
    assert [call["category"] for call in remote["calls"]] == [
        TaskCategory.FACTUAL.value,
        TaskCategory.MATH.value,
    ]
    assert artifact["coverage"]["rate"] == 1.0


def test_typed_kernel_batches_parse_render_and_grade_locally(tmp_path):
    transport = FakeTransport(
        provider_response('{"f1":{"f":["correct"],"r":""}}'),
        provider_response('{"m1":{"a":"correct","w":"1+1=2"}}'),
    )
    artifact = run_remote_experiment(
        tasks(),
        client=client_for(transport),
        ledger=BudgetLedger(tmp_path / "ledger.jsonl"),
        config=config(RemoteVariant.KERNEL_BY_CATEGORY),
    )

    remote = artifact["remote_experiment"]
    assert remote["usage"]["successful_calls"] == 2
    assert remote["parser_failures"]["count"] == 0
    assert artifact["coverage"]["rate"] == 1.0
    assert artifact["overall"]["accuracy"] == 1.0


def test_parser_failure_records_provider_usage_and_sanitizes_artifact(tmp_path):
    secret_response = "RESPONSE_SECRET_SENTINEL"
    transport = FakeTransport(provider_response(secret_response))
    ledger = BudgetLedger(tmp_path / "ledger.jsonl")
    unsafe_tasks = (
        make_task(
            "f1",
            TaskCategory.FACTUAL,
            gold="ANSWER_SECRET_SENTINEL",
        ),
    )

    artifact = run_remote_experiment(
        unsafe_tasks,
        client=client_for(transport),
        ledger=ledger,
        config=config(RemoteVariant.NATURAL_ALL),
    )

    remote = artifact["remote_experiment"]
    assert remote["usage"]["failed_calls"] == 1
    assert remote["usage"]["prompt_tokens"] == 7
    assert remote["usage"]["completion_tokens"] == 3
    assert remote["parser_failures"] == {
        "count": 1,
        "affected_task_count": 1,
        "by_stage": {"parse": 1},
        "by_error_type": {"ProtocolError": 1},
    }
    ledger_event = json.loads((tmp_path / "ledger.jsonl").read_text(encoding="utf-8"))
    assert ledger_event["success"] is False
    assert ledger_event["prompt_tokens"] == 7
    serialized = json.dumps(artifact)
    for sentinel in (
        "PROMPT_SECRET_SENTINEL",
        "ANSWER_SECRET_SENTINEL",
        "RESPONSE_SECRET_SENTINEL",
        "API_KEY_SECRET_SENTINEL",
    ):
        assert sentinel not in serialized


def test_transport_failure_records_zero_usage_and_false_success(tmp_path):
    transport = FakeTransport(OSError("TRANSPORT_SECRET_SENTINEL"))
    ledger = BudgetLedger(tmp_path / "ledger.jsonl")
    artifact = run_remote_experiment(
        (tasks()[0],),
        client=client_for(transport),
        ledger=ledger,
        config=config(RemoteVariant.NATURAL_ALL),
    )

    remote = artifact["remote_experiment"]
    assert len(transport.requests) == 1
    assert remote["usage"]["calls"] == 1
    assert remote["usage"]["total_tokens"] == 0
    assert remote["call_failures"]["count"] == 1
    event = json.loads((tmp_path / "ledger.jsonl").read_text(encoding="utf-8"))
    assert event["success"] is False
    assert event["prompt_tokens"] == event["completion_tokens"] == 0
    assert "TRANSPORT_SECRET_SENTINEL" not in json.dumps(artifact)


def test_per_run_call_cap_blocks_before_second_transport(tmp_path):
    transport = FakeTransport(provider_response('{"f1":"correct"}'))
    ledger = BudgetLedger(tmp_path / "ledger.jsonl")
    artifact = run_remote_experiment(
        tasks(),
        client=client_for(transport),
        ledger=ledger,
        config=config(RemoteVariant.NATURAL_BY_CATEGORY, max_calls=1),
    )

    remote = artifact["remote_experiment"]
    assert len(transport.requests) == 1
    assert ledger.usage().calls == 1
    assert remote["budget"]["blocked_type"] == "BudgetExceeded"
    assert artifact["coverage"]["answered_count"] == 1


def test_global_ledger_cap_is_checked_before_transport(tmp_path):
    ledger = BudgetLedger(tmp_path / "ledger.jsonl", max_calls=1)
    ledger.record_call(
        experiment="prior",
        model=MODEL,
        prompt_tokens=0,
        completion_tokens=0,
        success=False,
    )
    transport = FakeTransport()
    artifact = run_remote_experiment(
        (tasks()[0],),
        client=client_for(transport),
        ledger=ledger,
        config=config(RemoteVariant.NATURAL_ALL),
    )

    assert transport.requests == []
    assert ledger.usage().calls == 1
    assert artifact["remote_experiment"]["budget"]["blocked_type"] == "BudgetExceeded"


def _write_dataset(path: Path, eval_tasks: tuple[EvalTask, ...]) -> None:
    path.write_text(
        json.dumps({"schema_version": 1, "tasks": [task.to_dict() for task in eval_tasks]}),
        encoding="utf-8",
    )


def test_loader_split_guardrails(tmp_path):
    with pytest.raises(RemoteExperimentError, match="blind"):
        load_remote_eval_tasks(tmp_path / "definitely-blind.json")

    hidden = tmp_path / "hidden.json"
    _write_dataset(
        hidden,
        (make_task("x", TaskCategory.FACTUAL, split=DatasetSplit.BLIND),),
    )
    with pytest.raises(RemoteExperimentError):
        load_remote_eval_tasks(hidden)

    train = tmp_path / "train.json"
    _write_dataset(
        train,
        (make_task("x", TaskCategory.FACTUAL, split=DatasetSplit.TRAIN),),
    )
    with pytest.raises(RemoteExperimentError):
        load_remote_eval_tasks(train)

    public = tmp_path / "public.json"
    public_tasks = (
        make_task("x", TaskCategory.FACTUAL, split=DatasetSplit.RETIRED),
    )
    _write_dataset(public, public_tasks)
    assert load_remote_eval_tasks(public) == public_tasks


def test_refuses_global_ledgers_that_weaken_fixed_caps(tmp_path):
    with pytest.raises(RemoteExperimentError):
        run_remote_experiment(
            (tasks()[0],),
            client=client_for(FakeTransport()),
            ledger=BudgetLedger(tmp_path / "ledger.jsonl", max_calls=49),
            config=config(RemoteVariant.NATURAL_ALL),
        )
