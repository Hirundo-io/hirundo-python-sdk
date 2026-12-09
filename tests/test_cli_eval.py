import pytest
from hirundo import BBQBiasType, EvalRunInfo, ModelOrRun, UnqoverBiasType
from hirundo.cli import app
from hirundo.llm_behavior_eval import LlmBehaviorEval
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


def test_eval_run_omits_bias_type_by_default(monkeypatch: pytest.MonkeyPatch) -> None:
    launches = _capture_launches(monkeypatch)

    result = CliRunner().invoke(
        app, ["eval", "run", "--model-id", "42", "--preset", "BBQ_BIAS", "--no-wait"]
    )

    assert result.exit_code == 0, result.output
    [(_, run_info)] = launches
    assert run_info.bias_type is None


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
