import pytest
from hirundo import RunStatus
from hirundo.cli import app
from hirundo.dataset_qa import DataQARunOut, QADataset
from hirundo.unlearning_llm import LlmUnlearningRun, OutputUnlearningLlmRun
from tests.cli_test_helpers import CREATED_AT, use_wide_console
from typer.testing import CliRunner


def test_dataset_qa_list_prints_each_run(monkeypatch: pytest.MonkeyPatch) -> None:
    run = DataQARunOut(
        id=1,
        name="Dataset [v2]",
        dataset_id=7,
        run_id="qa-run-1",
        status=RunStatus.SUCCESS,
        approved=True,
        created_at=CREATED_AT,
        run_args=None,
    )
    archived_arguments: list[bool] = []

    def list_runs(archived: bool) -> list[DataQARunOut]:
        archived_arguments.append(archived)
        return [run]

    monkeypatch.setattr(QADataset, "list_runs", list_runs)
    use_wide_console(monkeypatch)

    result = CliRunner().invoke(app, ["dataset-qa", "list"])

    assert result.exit_code == 0, result.output
    assert archived_arguments == [False]
    for expected_text in (
        "Dataset [v2]",
        "qa-run-1",
        "SUCCESS",
        CREATED_AT.isoformat(),
    ):
        assert expected_text in result.output


def test_unlearning_list_prints_each_run(monkeypatch: pytest.MonkeyPatch) -> None:
    run = OutputUnlearningLlmRun.model_construct(
        name="Unlearning [v2]",
        run_id="unlearning-run-1",
        status="SUCCESS",
        created_at=CREATED_AT,
    )
    archived_arguments: list[bool] = []

    def list_runs(archived: bool) -> list[OutputUnlearningLlmRun]:
        archived_arguments.append(archived)
        return [run]

    monkeypatch.setattr(LlmUnlearningRun, "list", list_runs)
    use_wide_console(monkeypatch)

    result = CliRunner().invoke(app, ["unlearning", "list", "--archived"])

    assert result.exit_code == 0, result.output
    assert archived_arguments == [True]
    for expected_text in (
        "Unlearning [v2]",
        "unlearning-run-1",
        "SUCCESS",
        CREATED_AT.isoformat(),
    ):
        assert expected_text in result.output
