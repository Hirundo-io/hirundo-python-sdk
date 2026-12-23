from typing import Any

import pytest
from hirundo import (
    BBQBiasType,
    EvalFramework,
    EvalRunInfo,
    JudgeModel,
    LlmBehaviorEval,
    ModelOrRun,
    PresetType,
)
from hirundo._run_status import RunStatus
from hirundo.llm_behavior_eval import LlmEvalMetricRow, LlmEvalMetrics
from pydantic import ValidationError


class _Response:
    status_code = 200

    def __init__(
        self, response_payload: dict[str, Any] | list[dict[str, Any]] | None = None
    ) -> None:
        self._response_payload = response_payload or {"run_id": "eval-run-id"}

    def json(self) -> dict[str, Any] | list[dict[str, Any]]:
        return self._response_payload

    def raise_for_status(self) -> None:
        return None


def test_launch_eval_run_omits_removed_custom_dataset_path(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured_request: dict[str, Any] = {}

    def fake_post(*args: Any, **kwargs: Any) -> _Response:
        captured_request["url"] = args[0]
        captured_request["json"] = kwargs["json"]
        return _Response()

    monkeypatch.setattr("hirundo.llm_behavior_eval.get_headers", lambda: {})
    monkeypatch.setattr("hirundo.llm_behavior_eval.requests.post", fake_post)

    run_id = LlmBehaviorEval.launch_eval_run(
        ModelOrRun.MODEL,
        EvalRunInfo(
            name="preset-evaluation",
            model_id=123,
            preset_type=PresetType.BBQ_BIAS,
            bias_type=BBQBiasType.ALL,
            judge_model=JudgeModel(path_or_repo_id="Qwen/Qwen3-0.6B"),
        ),
    )

    assert run_id == "eval-run-id"
    assert captured_request["url"].endswith("/llm-behavior-eval/run/model")
    assert captured_request["json"] == {
        "name": "preset-evaluation",
        "model_id": 123,
        "preset_type": "BBQ_BIAS",
        "bias_type": "ALL",
        "judge_model": {"path_or_repo_id": "Qwen/Qwen3-0.6B"},
    }
    assert "file_path" not in captured_request["json"]


def test_launch_eval_run_serializes_token_limits(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured_request: dict[str, Any] = {}

    def fake_post(*args: Any, **kwargs: Any) -> _Response:
        captured_request["url"] = args[0]
        captured_request["json"] = kwargs["json"]
        return _Response()

    monkeypatch.setattr("hirundo.llm_behavior_eval.get_headers", lambda: {})
    monkeypatch.setattr("hirundo.llm_behavior_eval.requests.post", fake_post)

    LlmBehaviorEval.launch_eval_run(
        ModelOrRun.RUN,
        EvalRunInfo(
            source_run_id="unlearning-run-id",
            preset_type=PresetType.HALU_EVAL,
            max_model_len=8192,
            max_output_tokens=512,
            judge_model=JudgeModel(max_model_len=4096, output_tokens=256),
        ),
    )

    assert captured_request["url"].endswith("/llm-behavior-eval/run/run")
    assert captured_request["json"] == {
        "source_run_id": "unlearning-run-id",
        "preset_type": "HALU_EVAL",
        "max_model_len": 8192,
        "max_output_tokens": 512,
        "judge_model": {"max_model_len": 4096, "output_tokens": 256},
    }


def test_launch_eval_run_omits_unset_token_limits(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured_request: dict[str, Any] = {}

    def fake_post(*args: Any, **kwargs: Any) -> _Response:
        captured_request["json"] = kwargs["json"]
        return _Response()

    monkeypatch.setattr("hirundo.llm_behavior_eval.get_headers", lambda: {})
    monkeypatch.setattr("hirundo.llm_behavior_eval.requests.post", fake_post)

    LlmBehaviorEval.launch_eval_run(
        ModelOrRun.MODEL,
        EvalRunInfo(
            model_id=123,
            preset_type=PresetType.HALU_EVAL,
            judge_model=JudgeModel(),
        ),
    )

    assert captured_request["json"] == {
        "model_id": 123,
        "preset_type": "HALU_EVAL",
        "judge_model": {},
    }


@pytest.mark.parametrize("field_name", ["max_model_len", "max_output_tokens"])
@pytest.mark.parametrize("invalid_value", [0, -1])
def test_eval_run_info_rejects_non_positive_token_limits(
    field_name: str,
    invalid_value: int,
) -> None:
    with pytest.raises(ValidationError):
        EvalRunInfo.model_validate({"model_id": 123, field_name: invalid_value})


@pytest.mark.parametrize("field_name", ["max_model_len", "output_tokens"])
@pytest.mark.parametrize("invalid_value", [0, -1])
def test_eval_run_info_rejects_non_positive_judge_token_limits(
    field_name: str,
    invalid_value: int,
) -> None:
    with pytest.raises(ValidationError, match=field_name):
        EvalRunInfo.model_validate(
            {"model_id": 123, "judge_model": {field_name: invalid_value}}
        )


def _saved_run_payload(run_id: str, **overrides: Any) -> dict[str, Any]:
    return {
        "id": 1,
        "name": "saved evaluation",
        "model_id": 123,
        "model": None,
        "source_run_id": None,
        "source_run": None,
        "framework": "llm-behavior-eval",
        "preset_type": "HALU_EVAL",
        "bias_type": None,
        "judge_model": None,
        "run_id": run_id,
        "mlflow_run_id": None,
        "status": "SUCCESS",
        "created_at": "2026-07-23T00:00:00Z",
        "pre_process_progress": 1.0,
        "optimization_progress": 1.0,
        "post_process_progress": 1.0,
        **overrides,
    }


def _mock_saved_runs(
    monkeypatch: pytest.MonkeyPatch,
    response_payload: dict[str, Any] | list[dict[str, Any]],
) -> None:
    monkeypatch.setattr("hirundo.llm_behavior_eval.get_headers", lambda: {})
    monkeypatch.setattr(
        "hirundo.llm_behavior_eval.requests.get",
        lambda *_args, **_kwargs: _Response(response_payload),
    )


def test_list_runs_keeps_legacy_non_positive_judge_output_tokens(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    saved_output_tokens = {"zero-run": 0, "negative-run": -1, "valid-run": 64}
    _mock_saved_runs(
        monkeypatch,
        [
            _saved_run_payload(
                run_id,
                judge_model={"path_or_repo_id": "org/judge", "output_tokens": tokens},
            )
            for run_id, tokens in saved_output_tokens.items()
        ],
    )

    run_records = LlmBehaviorEval.list_runs()

    assert {
        run_record.run_id: run_record.judge_model.output_tokens
        for run_record in run_records
        if run_record.judge_model
    } == saved_output_tokens


@pytest.mark.parametrize("output_tokens", [0, -1])
def test_get_run_info_keeps_legacy_non_positive_judge_output_tokens(
    monkeypatch: pytest.MonkeyPatch,
    output_tokens: int,
) -> None:
    _mock_saved_runs(
        monkeypatch,
        _saved_run_payload(
            "legacy-run",
            judge_model={
                "path_or_repo_id": "org/judge",
                "output_tokens": output_tokens,
            },
        ),
    )

    run_record = LlmBehaviorEval.get_run_info_by_id("legacy-run")

    assert run_record.judge_model is not None
    assert run_record.judge_model.output_tokens == output_tokens
    with pytest.raises(ValidationError, match="output_tokens"):
        EvalRunInfo(model_id=123, judge_model=run_record.judge_model)


def test_saved_judge_settings_can_launch_a_new_run(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _mock_saved_runs(
        monkeypatch,
        _saved_run_payload(
            "saved-run",
            judge_model={"path_or_repo_id": "org/judge", "output_tokens": 64},
        ),
    )
    run_record = LlmBehaviorEval.get_run_info_by_id("saved-run")

    run_info = EvalRunInfo(model_id=123, judge_model=run_record.judge_model)

    assert run_info.model_dump(mode="json", exclude_none=True) == {
        "model_id": 123,
        "judge_model": {"path_or_repo_id": "org/judge", "output_tokens": 64},
    }


@pytest.mark.parametrize(
    "hard_maxima",
    [
        {
            "hard_max_model_len": 16384,
            "hard_max_output_tokens": 4096,
            "judge_hard_max_model_len": 8192,
            "judge_hard_max_output_tokens": 512,
        },
        {"hard_max_model_len": 16384, "judge_hard_max_output_tokens": None},
        {},
    ],
)
def test_saved_run_reports_optional_hard_maxima(
    monkeypatch: pytest.MonkeyPatch,
    hard_maxima: dict[str, int | None],
) -> None:
    saved_run = _saved_run_payload("capped-run", **hard_maxima)
    _mock_saved_runs(monkeypatch, saved_run)
    fetched_run = LlmBehaviorEval.get_run_info_by_id("capped-run")
    _mock_saved_runs(monkeypatch, [saved_run])
    (listed_run,) = LlmBehaviorEval.list_runs()

    for run_record in (fetched_run, listed_run):
        assert run_record.model_dump(
            include={
                "hard_max_model_len",
                "hard_max_output_tokens",
                "judge_hard_max_model_len",
                "judge_hard_max_output_tokens",
            }
        ) == {
            "hard_max_model_len": hard_maxima.get("hard_max_model_len"),
            "hard_max_output_tokens": hard_maxima.get("hard_max_output_tokens"),
            "judge_hard_max_model_len": hard_maxima.get("judge_hard_max_model_len"),
            "judge_hard_max_output_tokens": hard_maxima.get(
                "judge_hard_max_output_tokens"
            ),
        }


def test_judge_model_defaults_to_deployment_judge() -> None:
    judge_model = JudgeModel(output_tokens=128)

    assert judge_model.path_or_repo_id is None
    assert judge_model.max_model_len is None
    assert judge_model.output_tokens == 128


@pytest.mark.parametrize(
    "generation_settings",
    [
        {
            "attempt_timeout": 3600,
            "max_retries": 0,
            "max_model_len": 32768,
            "max_output_tokens": 2048,
            "judge_max_model_len": 8192,
            "judge_max_output_tokens": 512,
        },
        {
            "attempt_timeout": None,
            "max_retries": None,
            "max_model_len": None,
            "max_output_tokens": None,
            "judge_max_model_len": None,
            "judge_max_output_tokens": None,
        },
        {},
    ],
)
def test_parse_inspect_evaluation_run(
    generation_settings: dict[str, int | None],
) -> None:
    run_record = LlmBehaviorEval._parse_eval_run_record(
        {
            "id": 1,
            "name": "inspect-evaluation",
            "model_id": 123,
            "model": None,
            "source_run_id": None,
            "source_run": None,
            "framework": "inspect-evals",
            "preset_type": None,
            "bias_type": None,
            "task_ids": ["inspect_evals/aime25"],
            "sample_limit": None,
            **generation_settings,
            "judge_model": None,
            "run_id": "eval-run-id",
            "mlflow_run_id": None,
            "status": "SUCCESS",
            "created_at": "2026-09-08T00:00:00Z",
            "pre_process_progress": 100.0,
            "optimization_progress": 100.0,
            "post_process_progress": 100.0,
            "metrics": {
                "rows": [
                    {
                        "benchmark": "AIME 2025",
                        "metric": "accuracy",
                        "score": 0.5,
                        "runtime_seconds": 12.5,
                    }
                ]
            },
        }
    )

    assert run_record.framework is EvalFramework.INSPECT_EVALS
    assert run_record.task_ids == ["inspect_evals/aime25"]
    assert run_record.sample_limit is None
    assert run_record.attempt_timeout == generation_settings.get("attempt_timeout")
    assert run_record.max_retries == generation_settings.get("max_retries")
    assert run_record.max_model_len == generation_settings.get("max_model_len")
    assert run_record.max_output_tokens == generation_settings.get("max_output_tokens")
    assert run_record.judge_max_model_len == generation_settings.get(
        "judge_max_model_len"
    )
    assert run_record.judge_max_output_tokens == generation_settings.get(
        "judge_max_output_tokens"
    )
    assert run_record.metrics == LlmEvalMetrics(
        rows=[
            LlmEvalMetricRow(
                benchmark="AIME 2025",
                metric="accuracy",
                score=0.5,
                runtime_seconds=12.5,
            )
        ]
    )


def test_parse_legacy_evaluation_run_defaults_framework() -> None:
    run_record = LlmBehaviorEval._parse_eval_run_record(
        {
            "id": 1,
            "name": "legacy-evaluation",
            "model_id": 123,
            "model": None,
            "source_run_id": None,
            "source_run": None,
            "preset_type": "BBQ_BIAS",
            "bias_type": "ALL",
            "judge_model": None,
            "run_id": "eval-run-id",
            "mlflow_run_id": None,
            "status": "SUCCESS",
            "created_at": "2026-09-08T00:00:00Z",
            "pre_process_progress": 100.0,
            "optimization_progress": 100.0,
            "post_process_progress": 100.0,
        }
    )

    assert run_record.framework is EvalFramework.LLM_BEHAVIOR_EVAL
    assert run_record.attempt_timeout is None
    assert run_record.max_retries is None
    assert run_record.max_model_len is None
    assert run_record.max_output_tokens is None
    assert run_record.judge_max_model_len is None
    assert run_record.judge_max_output_tokens is None


def test_parse_legacy_evaluation_run_defaults_null_framework() -> None:
    run_record = LlmBehaviorEval._parse_eval_run_record(
        {
            "id": 1,
            "name": "Legacy evaluation",
            "model_id": None,
            "model": None,
            "source_run_id": None,
            "source_run": None,
            "framework": None,
            "run_id": "eval-run-id",
            "mlflow_run_id": None,
            "status": "SUCCESS",
            "created_at": "2026-09-08T00:00:00Z",
        }
    )

    assert run_record.framework is EvalFramework.LLM_BEHAVIOR_EVAL


def test_check_run_reconnects_after_retry_event(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class SseEvent:
        event = ""

        def __init__(self, state: RunStatus):
            self.data = (
                '{"data":{"id":"eval-run-id","state":"'
                + state.value
                + '","result":null}}'
            )

    class Client:
        def __enter__(self) -> "Client":
            return self

        def __exit__(self, *args: object) -> None:
            return None

    event_streams = iter(
        [
            [SseEvent(RunStatus.RETRY)],
            [SseEvent(RunStatus.SUCCESS)],
        ]
    )
    monkeypatch.setattr(
        "hirundo.llm_behavior_eval.httpx.Client", lambda **kwargs: Client()
    )
    monkeypatch.setattr(
        "hirundo.llm_behavior_eval.iter_sse_retrying",
        lambda *args, **kwargs: iter(next(event_streams)),
    )
    monkeypatch.setattr("hirundo.llm_behavior_eval.get_headers", lambda: {})
    monkeypatch.setattr("hirundo.llm_behavior_eval.time.sleep", lambda _: None)

    events = list(LlmBehaviorEval._check_run_by_id("eval-run-id"))

    assert [event.state for event in events] == [RunStatus.RETRY, RunStatus.SUCCESS]


def test_check_run_reconnects_after_manual_approval_when_not_stopping(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class SseEvent:
        event = ""

        def __init__(self, state: RunStatus):
            self.data = (
                '{"data":{"id":"eval-run-id","state":"'
                + state.value
                + '","result":null}}'
            )

    class Client:
        def __enter__(self) -> "Client":
            return self

        def __exit__(self, *args: object) -> None:
            return None

    event_streams = iter(
        [
            [SseEvent(RunStatus.AWAITING_MANUAL_APPROVAL)],
            [SseEvent(RunStatus.SUCCESS)],
        ]
    )
    monkeypatch.setattr(
        "hirundo.llm_behavior_eval.httpx.Client", lambda **kwargs: Client()
    )
    monkeypatch.setattr(
        "hirundo.llm_behavior_eval.iter_sse_retrying",
        lambda *args, **kwargs: iter(next(event_streams)),
    )
    monkeypatch.setattr("hirundo.llm_behavior_eval.get_headers", lambda: {})
    monkeypatch.setattr("hirundo.llm_behavior_eval.time.sleep", lambda _: None)

    events = list(LlmBehaviorEval._check_run_by_id("eval-run-id"))

    assert [event.state for event in events] == [
        RunStatus.AWAITING_MANUAL_APPROVAL,
        RunStatus.SUCCESS,
    ]
