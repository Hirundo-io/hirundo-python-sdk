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
        ("XSTEST", None),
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
    ("framework", "expected_checker"),
    [
        (EvalFramework.LLM_BEHAVIOR_EVAL, "llm-behavior-eval"),
        (EvalFramework.INSPECT_EVALS, "external-eval"),
    ],
)
def test_eval_check_uses_checker_for_run_framework(
    monkeypatch: pytest.MonkeyPatch,
    framework: EvalFramework,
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
        lambda run_id: _eval_run_record(run_id, "run", framework),
    )
    monkeypatch.setattr(LlmBehaviorEval, "check_run_by_id", check_llm_behavior_eval)
    monkeypatch.setattr(ExternalEval, "check_run_by_id", check_external_eval)

    result = CliRunner().invoke(app, ["eval", "check", "eval-run-1"])

    assert result.exit_code == 0, result.output
    assert checked_runs == [(expected_checker, "eval-run-1")]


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
