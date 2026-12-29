import datetime
from typing import Any

import pytest
from hirundo import BBQBiasType, EvalRunInfo, LlmBehaviorEval, ModelOrRun, PresetType
from pydantic import ValidationError


class _Response:
    status_code = 200

    def __init__(self, payload: dict[str, Any]) -> None:
        self.payload = payload

    def json(self) -> dict[str, Any]:
        return self.payload

    def raise_for_status(self) -> None:
        return None


@pytest.mark.parametrize(
    ("preset_type", "model_or_run", "model_id", "source_run_id"),
    [
        (PresetType.HALU_EVAL, ModelOrRun.MODEL, 12, None),
        (PresetType.MED_HALLU, ModelOrRun.RUN, None, "run-12"),
    ],
)
def test_hallucination_preset_launch_serializes_platform_contract(
    monkeypatch: pytest.MonkeyPatch,
    preset_type: PresetType,
    model_or_run: ModelOrRun,
    model_id: int | None,
    source_run_id: str | None,
) -> None:
    requests_made: list[tuple[str, dict[str, Any]]] = []

    def fake_post(url: str, **kwargs: Any) -> _Response:
        requests_made.append((url, kwargs["json"]))
        return _Response({"run_id": "eval-run-id"})

    monkeypatch.setattr("hirundo.llm_behavior_eval.requests.post", fake_post)
    monkeypatch.setattr("hirundo.llm_behavior_eval.get_headers", dict)
    run_info = EvalRunInfo(
        name="Hallucination evaluation",
        preset_type=preset_type,
        model_id=model_id,
        source_run_id=source_run_id,
    )

    run_id = LlmBehaviorEval.launch_eval_run(model_or_run, run_info)

    assert run_id == "eval-run-id"
    request_url, request_payload = requests_made[0]
    assert request_url.endswith(f"/llm-behavior-eval/run/{model_or_run.value}")
    assert request_payload["preset_type"] == preset_type.value
    assert request_payload.get("model_id") == model_id
    assert request_payload.get("source_run_id") == source_run_id
    assert "bias_type" not in request_payload


@pytest.mark.parametrize(
    ("route", "model_id", "source_run_id"),
    [
        (ModelOrRun.MODEL, None, "source"),
        (ModelOrRun.RUN, 12, None),
        (ModelOrRun.MODEL, 12, "source"),
        (ModelOrRun.RUN, 12, "source"),
    ],
)
def test_launch_requires_exactly_one_matching_source(
    route: ModelOrRun, model_id: int | None, source_run_id: str | None
) -> None:
    request = EvalRunInfo(
        preset_type=PresetType.MED_HALLU,
        model_id=model_id,
        source_run_id=source_run_id,
    )
    with pytest.raises(ValueError, match="source"):
        LlmBehaviorEval.launch_eval_run(route, request)


@pytest.mark.parametrize(
    "retired",
    ["INJECTION_EVAL", "XSTEST", "OR_BENCH", "CHINESE_CENSORSHIP", "CCPC_500"],
)
def test_retired_presets_are_read_only(retired: str) -> None:
    with pytest.raises(ValidationError, match="preset_type"):
        EvalRunInfo.model_validate({"preset_type": retired, "model_id": 12})

    record = LlmBehaviorEval._parse_eval_run_record(
        {
            "id": 1,
            "name": "Historical evaluation",
            "model_id": 12,
            "preset_type": retired,
            "judge_model": {"path_or_repo_id": "judge", "batch_size": 4},
            "metrics": [{"benchmark": "old", "metric": "rate", "reduction_percent": 5}],
            "run_id": "eval-run-id",
            "status": "SUCCESS",
            "created_at": datetime.datetime.now(datetime.UTC).isoformat(),
        }
    )

    assert record.preset_type == retired
    assert record.judge_model and record.judge_model.batch_size == 4
    assert record.metrics and record.metrics.rows[0].reduction_percent == 5
    assert record.metrics.rows[0].score is None


@pytest.mark.parametrize(
    "options",
    [
        {"bias_type": "GENDER"},
        {"file_path": "custom.csv"},
        {"judge_model": {"path_or_repo_id": "judge", "batch_size": 2}},
        {"judge_model": {"path_or_repo_id": "judge", "use_4bit": True}},
    ],
)
def test_unsupported_options_are_rejected(options: dict[str, Any]) -> None:
    with pytest.raises(ValidationError):
        EvalRunInfo.model_validate({"preset_type": "HALU_EVAL", **options})


def test_existing_preset_serialization_is_unchanged() -> None:
    run_info = EvalRunInfo(
        model_id=12,
        preset_type=PresetType.BBQ_BIAS,
        bias_type=BBQBiasType.ALL,
    )

    assert run_info.model_dump(mode="json")["preset_type"] == "BBQ_BIAS"
    assert run_info.model_dump(mode="json")["bias_type"] == "ALL"


def test_unknown_preset_is_rejected() -> None:
    with pytest.raises(ValidationError):
        EvalRunInfo.model_validate({"preset_type": "UNKNOWN"})
