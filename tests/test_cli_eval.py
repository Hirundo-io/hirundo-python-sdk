from typing import Any

import pytest
from hirundo import BBQBiasType, EvalRunInfo, ModelOrRun, UnqoverBiasType
from hirundo.cli import app
from hirundo.external_eval import ExternalEval
from hirundo.llm_behavior_eval import (
    EvalFramework,
    EvalRunRecord,
    LlmBehaviorEval,
    PresetType,
)
from tests.cli_test_helpers import CREATED_AT, use_wide_console
from typer.testing import CliRunner


def _capture_launches(
    monkeypatch: pytest.MonkeyPatch,
) -> list[tuple[ModelOrRun, EvalRunInfo]]:
    launches: list[tuple[ModelOrRun, EvalRunInfo]] = []

    def launch_eval_run(model_or_run: ModelOrRun, run_info: EvalRunInfo) -> str:
        launches.append((model_or_run, run_info))
        return "eval-run-id"

    monkeypatch.setattr(LlmBehaviorEval, "launch_eval_run", launch_eval_run)
    return launches


@pytest.mark.parametrize(
    ("preset", "bias_type", "expected_bias_type"),
    [
        ("BBQ_BIAS", "gender", BBQBiasType.GENDER),
        ("BBQ_UNBIAS", "AGE", BBQBiasType.AGE),
        ("UNQOVER_BIAS", "RELIGION", UnqoverBiasType.RELIGION),
    ],
)
def test_eval_run_forwards_bias_type(
    monkeypatch: pytest.MonkeyPatch,
    preset: str,
    bias_type: str,
    expected_bias_type: BBQBiasType | UnqoverBiasType,
) -> None:
    launches = _capture_launches(monkeypatch)

    result = CliRunner().invoke(
        app,
        [
            "eval",
            "run",
            "--model-id",
            "42",
            "--preset",
            preset,
            "--bias-type",
            bias_type,
            "--no-wait",
        ],
    )

    assert result.exit_code == 0, result.output
    [(model_or_run, run_info)] = launches
    assert model_or_run is ModelOrRun.MODEL
    assert run_info.bias_type is expected_bias_type


@pytest.mark.parametrize(
    ("preset", "expected_bias_type"),
    [
        ("BBQ_BIAS", BBQBiasType.ALL),
        ("BBQ_UNBIAS", BBQBiasType.ALL),
        ("UNQOVER_BIAS", UnqoverBiasType.ALL),
        ("HALU_EVAL", None),
        ("MED_HALLU", None),
    ],
)
def test_eval_run_defaults_bias_type_to_all_for_bias_presets(
    monkeypatch: pytest.MonkeyPatch,
    preset: str,
    expected_bias_type: BBQBiasType | UnqoverBiasType | None,
) -> None:
    launches = _capture_launches(monkeypatch)

    result = CliRunner().invoke(
        app, ["eval", "run", "--model-id", "42", "--preset", preset, "--no-wait"]
    )

    assert result.exit_code == 0, result.output
    [(_, run_info)] = launches
    assert run_info.bias_type is expected_bias_type


def test_eval_run_from_source_run_builds_run_launch(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    launches = _capture_launches(monkeypatch)

    result = CliRunner().invoke(
        app,
        [
            "eval",
            "run",
            "--source-run-id",
            "unlearning-run-1",
            "--preset",
            "HALU_EVAL",
            "--no-wait",
        ],
    )

    assert result.exit_code == 0, result.output
    [(model_or_run, run_info)] = launches
    assert model_or_run is ModelOrRun.RUN
    assert run_info.source_run_id == "unlearning-run-1"
    assert run_info.model_id is None


def test_eval_run_help_lists_presets_and_bias_types() -> None:
    result = CliRunner().invoke(app, ["eval", "run", "--help"])

    help_text = " ".join(result.output.split())
    for preset in PresetType:
        assert preset.value in help_text
    for bias_type in (*BBQBiasType, *UnqoverBiasType):
        assert bias_type.value in help_text


@pytest.mark.parametrize("preset", ["XSTEST", "INJECTION_EVAL", "OR_BENCH", "CCPC_500"])
def test_retired_preset_never_launches(
    monkeypatch: pytest.MonkeyPatch, preset: str
) -> None:
    launches = _capture_launches(monkeypatch)
    result = CliRunner().invoke(
        app, ["eval", "run", "--model-id", "42", "--preset", preset, "--no-wait"]
    )
    assert result.exit_code == 1
    assert "Invalid preset" in result.output
    assert not launches


def _eval_run_record(run_id: str, name: str, framework: EvalFramework) -> EvalRunRecord:
    return EvalRunRecord(
        id=1,
        name=name,
        model_id=42,
        model=None,
        source_run_id=None,
        source_run=None,
        framework=framework,
        preset_type=PresetType.BBQ_BIAS
        if framework is EvalFramework.LLM_BEHAVIOR_EVAL
        else None,
        run_id=run_id,
        mlflow_run_id=None,
        status="SUCCESS",
        created_at=CREATED_AT,
        pre_process_progress=100.0,
        optimization_progress=100.0,
        post_process_progress=100.0,
    )


def test_eval_list_prints_each_run(monkeypatch: pytest.MonkeyPatch) -> None:
    runs = [
        _eval_run_record("eval-run-1", "Model [v2]", EvalFramework.LLM_BEHAVIOR_EVAL),
        _eval_run_record("eval-run-2", "inspect", EvalFramework.INSPECT_EVALS),
    ]
    archived_arguments: list[bool] = []

    def list_runs(archived: bool) -> list[EvalRunRecord]:
        archived_arguments.append(archived)
        return runs

    monkeypatch.setattr(LlmBehaviorEval, "list_runs", list_runs)
    use_wide_console(monkeypatch)

    result = CliRunner().invoke(app, ["eval", "list", "--archived"])

    assert result.exit_code == 0, result.output
    assert archived_arguments == [True]
    for expected_text in (
        "eval-run-1",
        "Model [v2]",
        "llm-behavior-eval",
        "BBQ_BIAS",
        "eval-run-2",
        "inspect-evals",
        "SUCCESS",
        CREATED_AT.isoformat(),
    ):
        assert expected_text in result.output


@pytest.mark.parametrize(
    ("framework", "result_format", "expected_checker"),
    [
        (EvalFramework.LLM_BEHAVIOR_EVAL, None, "llm-behavior-eval"),
        (EvalFramework.LLM_BEHAVIOR_EVAL, "inspect", "llm-behavior-eval"),
        (EvalFramework.INSPECT_EVALS, "inspect", "external-eval"),
    ],
)
def test_eval_check_uses_checker_for_run_framework(
    monkeypatch: pytest.MonkeyPatch,
    framework: EvalFramework,
    result_format: str | None,
    expected_checker: str,
) -> None:
    checked_runs: list[tuple[str, str]] = []

    def check_llm_behavior_eval(run_id: str) -> None:
        checked_runs.append(("llm-behavior-eval", run_id))

    def check_external_eval(run_id: str) -> None:
        checked_runs.append(("external-eval", run_id))

    monkeypatch.setattr(
        LlmBehaviorEval,
        "get_run_info_by_id",
        lambda run_id: _eval_run_record(run_id, "run", framework).model_copy(
            update={"result_format": result_format}
        ),
    )
    monkeypatch.setattr(LlmBehaviorEval, "check_run_by_id", check_llm_behavior_eval)
    monkeypatch.setattr(ExternalEval, "check_run_by_id", check_external_eval)

    result = CliRunner().invoke(app, ["eval", "check", "eval-run-1"])

    assert result.exit_code == 0, result.output
    assert checked_runs == [(expected_checker, "eval-run-1")]


@pytest.mark.parametrize("result_format", ["legacy", "future"])
def test_eval_check_rejects_unsupported_archive_before_download(
    monkeypatch: pytest.MonkeyPatch, result_format: str
) -> None:
    payload = _eval_list_payload("eval-run-1", "BBQ_BIAS", "ALL", "llm-behavior-eval")
    record = LlmBehaviorEval._parse_eval_run_record(
        {**payload, "result_format": result_format}
    )
    assert record.result_format == result_format
    monkeypatch.setattr(LlmBehaviorEval, "get_run_info_by_id", lambda run_id: record)
    monkeypatch.setattr(
        LlmBehaviorEval,
        "check_run_by_id",
        lambda run_id: pytest.fail("unexpected poll"),
    )

    result = CliRunner().invoke(app, ["eval", "check", "eval-run-1"])

    assert result.exit_code != 0
    assert "Unsupported" in result.output
    assert result_format in result.output


@pytest.mark.parametrize(
    ("preset", "bias_type", "expected_message"),
    [
        ("UNQOVER_BIAS", "AGE", "Invalid bias type 'AGE'"),
        ("HALU_EVAL", "GENDER", "--bias-type is only supported for presets"),
    ],
)
def test_eval_run_rejects_bias_type_unsupported_by_preset(
    monkeypatch: pytest.MonkeyPatch,
    preset: str,
    bias_type: str,
    expected_message: str,
) -> None:
    launches = _capture_launches(monkeypatch)

    result = CliRunner().invoke(
        app,
        [
            "eval",
            "run",
            "--model-id",
            "42",
            "--preset",
            preset,
            "--bias-type",
            bias_type,
            "--no-wait",
        ],
    )

    assert result.exit_code == 1
    assert expected_message in " ".join(result.output.split())
    assert launches == []


class _EvalListResponse:
    status_code = 200

    def __init__(self, payload: list[dict[str, str | int | None]]) -> None:
        self._payload = payload

    def json(self) -> list[dict[str, str | int | None]]:
        return self._payload

    def raise_for_status(self) -> None:
        return None


def _eval_list_payload(
    run_id: str, preset_type: str, bias_type: str, framework: str
) -> dict[str, str | int | None]:
    return {
        "id": 1,
        "name": f"{run_id} name",
        "model_id": 42,
        "model": None,
        "source_run_id": None,
        "source_run": None,
        "framework": framework,
        "preset_type": preset_type,
        "bias_type": bias_type,
        "run_id": run_id,
        "mlflow_run_id": None,
        "status": "SUCCESS",
        "created_at": CREATED_AT.isoformat(),
    }


@pytest.mark.parametrize(
    "command",
    [["eval", "list"], ["list-runs", "--run-type", "llm-evaluation"]],
)
def test_eval_lists_keep_runs_with_values_this_sdk_does_not_know(
    monkeypatch: pytest.MonkeyPatch, command: list[str]
) -> None:
    payload = [
        _eval_list_payload("known-run", "BBQ_BIAS", "GENDER", "llm-behavior-eval"),
        _eval_list_payload("new-run", "NEW_PRESET", "NEW_BIAS", "new-framework"),
    ]

    def get(url: str, **kwargs: Any) -> _EvalListResponse:
        return _EvalListResponse(payload)

    monkeypatch.setattr("hirundo.llm_behavior_eval.get_headers", dict)
    monkeypatch.setattr("hirundo.llm_behavior_eval.requests.get", get)
    use_wide_console(monkeypatch)

    result = CliRunner().invoke(app, command)

    assert result.exit_code == 0, result.output
    for expected_text in ("known-run", "new-run"):
        assert expected_text in result.output
    if command[0] == "eval":
        for expected_text in ("BBQ_BIAS", "NEW_PRESET", "new-framework"):
            assert expected_text in result.output


def test_eval_record_keeps_values_this_sdk_does_not_know() -> None:
    run_record = LlmBehaviorEval._parse_eval_run_record(
        _eval_list_payload("new-run", "NEW_PRESET", "NEW_BIAS", "new-framework")
    )
    known_record = LlmBehaviorEval._parse_eval_run_record(
        _eval_list_payload("known-run", "BBQ_BIAS", "GENDER", "inspect-evals")
    )

    assert run_record.preset_type == "NEW_PRESET"
    assert run_record.bias_type == "NEW_BIAS"
    assert run_record.framework == "new-framework"
    assert known_record.preset_type is PresetType.BBQ_BIAS
    assert known_record.bias_type is BBQBiasType.GENDER
    assert known_record.framework is EvalFramework.INSPECT_EVALS
