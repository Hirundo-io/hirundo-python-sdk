import json
from collections.abc import Iterator
from typing import Any
from unittest.mock import MagicMock

import httpx
import pytest
import requests
import typer
from hirundo._env import API_HOST
from hirundo._hirundo_error import HirundoError
from hirundo._http import requests as sdk_requests
from hirundo._run_status import RunStatus
from hirundo._sse_event_data import _parse_sse_payload
from hirundo.cli import _common as cli_common
from hirundo.cli import app
from hirundo.cli._common import (
    OutputFormat,
    run_payload,
    set_output_format,
)
from pydantic import BaseModel, ValidationError
from typer import _click as click
from typer.core import TyperGroup
from typer.testing import CliRunner

runner = CliRunner()


@pytest.fixture(autouse=True)
def _reset_output_format() -> Iterator[None]:
    set_output_format(OutputFormat.text)
    yield
    set_output_format(OutputFormat.text)


def _mock_sdk(monkeypatch: pytest.MonkeyPatch, target: str) -> MagicMock:
    """Replace an SDK class the CLI imports lazily with a mock and return it."""
    sdk_mock = MagicMock()
    monkeypatch.setattr(target, sdk_mock)
    return sdk_mock


def _mock_dataset_qa(monkeypatch: pytest.MonkeyPatch) -> MagicMock:
    return _mock_sdk(monkeypatch, "hirundo.dataset_qa.QADataset")


def _http_error(status_code: int, reason: str) -> requests.HTTPError:
    response = requests.Response()
    response.status_code = status_code
    response.reason = reason
    response.url = "https://api.example.test/dataset-qa/run/42"
    try:
        response.raise_for_status()
    except requests.HTTPError as http_error:
        return http_error
    raise AssertionError(f"Expected HTTP {status_code} to raise")


class TestRunPayload:
    def test_includes_cached_zip_path_when_present(self):
        results = MagicMock(cached_zip_path="cache/run.zip")
        assert run_payload("r1", results).model_dump() == {
            "run_id": "r1",
            "cached_zip_path": "cache/run.zip",
            "result": None,
        }

    def test_includes_raw_result_without_cached_zip_path(self):
        # unlearning returns a raw dict with no cached_zip_path
        assert run_payload("r1", {"iteration": 1}).model_dump() == {
            "run_id": "r1",
            "cached_zip_path": None,
            "result": {"iteration": 1},
        }

    def test_none_when_no_results(self):
        assert run_payload("r1").model_dump() == {
            "run_id": "r1",
            "cached_zip_path": None,
            "result": None,
        }


class TestJsonOutput:
    def test_run_no_wait_emits_clean_json(self, monkeypatch):
        dataset_qa_mock = _mock_dataset_qa(monkeypatch)
        dataset_qa_mock.launch_qa_run.return_value = "run-abc"
        result = runner.invoke(
            app, ["dataset-qa", "run", "42", "--no-wait", "-o", "json"]
        )
        assert result.exit_code == 0
        assert json.loads(result.stdout) == {
            "run_id": "run-abc",
            "cached_zip_path": None,
            "result": None,
        }

    def test_unlearning_bias_uses_current_behavior_model(self, monkeypatch):
        unlearning_run_mock = _mock_sdk(
            monkeypatch, "hirundo.unlearning_llm.LlmUnlearningRun"
        )
        unlearning_run_mock.launch.return_value = "run-bias"
        result = runner.invoke(
            app,
            [
                "unlearning",
                "run",
                "42",
                "--bias",
                "--no-wait",
                "-o",
                "json",
            ],
        )
        assert result.exit_code == 0
        assert json.loads(result.stdout) == {
            "run_id": "run-bias",
            "cached_zip_path": None,
            "result": None,
        }
        run_info = unlearning_run_mock.launch.call_args.args[1]
        assert run_info.target_behaviors[0].type == "BIAS"

    @pytest.mark.parametrize(
        ("behavior_flag", "expected_type"),
        [("--security", "SECURITY"), ("--refusal", "REFUSAL")],
    )
    def test_unlearning_supports_flag_behaviors(
        self, behavior_flag, expected_type, monkeypatch
    ):
        unlearning_run_mock = _mock_sdk(
            monkeypatch, "hirundo.unlearning_llm.LlmUnlearningRun"
        )
        unlearning_run_mock.launch.return_value = "run-behavior"
        result = runner.invoke(
            app,
            [
                "unlearning",
                "run",
                "42",
                behavior_flag,
                "--no-wait",
                "-o",
                "json",
            ],
        )
        assert result.exit_code == 0
        run_info = unlearning_run_mock.launch.call_args.args[1]
        assert run_info.target_behaviors[0].type == expected_type

    def test_list_emits_json_array(self, monkeypatch):
        run_record = MagicMock(
            name="dataset", run_id="r1", status="COMPLETED", run_args=None
        )
        run_record.name = "dataset"
        run_record.created_at.isoformat.return_value = "2026-05-31T00:00:00"
        dataset_qa_mock = _mock_dataset_qa(monkeypatch)
        dataset_qa_mock.list_runs.return_value = [run_record]
        result = runner.invoke(app, ["dataset-qa", "list", "-o", "json"])
        assert result.exit_code == 0
        assert json.loads(result.stdout) == [
            {
                "name": "dataset",
                "run_id": "r1",
                "status": "COMPLETED",
                "created_at": "2026-05-31T00:00:00",
                "run_args": None,
            }
        ]
        assert result.stderr == ""

    def test_list_serializes_status_enum_value(self, monkeypatch):
        run_record = MagicMock(
            name="dataset", run_id="r1", status=RunStatus.SUCCESS, run_args=None
        )
        run_record.name = "dataset"
        run_record.created_at.isoformat.return_value = "2026-05-31T00:00:00"
        dataset_qa_mock = _mock_dataset_qa(monkeypatch)
        dataset_qa_mock.list_runs.return_value = [run_record]
        result = runner.invoke(app, ["dataset-qa", "list", "-o", "json"])
        assert json.loads(result.stdout)[0]["status"] == "SUCCESS"

    def test_check_emits_clean_json(self, monkeypatch):
        check_results = MagicMock(cached_zip_path="cache/run-abc.zip")
        dataset_qa_mock = _mock_dataset_qa(monkeypatch)
        dataset_qa_mock.check_run_by_id.return_value = check_results
        result = runner.invoke(app, ["dataset-qa", "check", "run-abc", "-o", "json"])
        assert result.exit_code == 0
        assert json.loads(result.stdout) == {
            "run_id": "run-abc",
            "cached_zip_path": "cache/run-abc.zip",
            "result": None,
        }
        assert "Dataset QA Runs" not in result.stderr

    @pytest.mark.parametrize(
        "arguments",
        [
            ["unlearning", "check", "run-abc", "-o", "json"],
            ["check-run", "run-abc", "-o", "json"],
        ],
    )
    def test_unlearning_check_emits_result_as_json(self, arguments, monkeypatch):
        unlearning_result = {"metrics": {"bias_score": 0.1}, "model": "unlearned"}
        unlearning_run_mock = _mock_sdk(
            monkeypatch, "hirundo.unlearning_llm.LlmUnlearningRun"
        )
        unlearning_run_mock.check_run_by_id.return_value = unlearning_result
        result = runner.invoke(app, arguments)
        assert result.exit_code == 0, result.output
        assert json.loads(result.stdout) == {
            "run_id": "run-abc",
            "cached_zip_path": None,
            "result": unlearning_result,
        }

    @pytest.mark.parametrize(
        "check_error",
        [HirundoError("Dataset QA run failed"), httpx.ConnectError("dropped")],
    )
    def test_failed_wait_keeps_run_id_in_json_error(self, check_error, monkeypatch):
        dataset_qa_mock = _mock_dataset_qa(monkeypatch)
        dataset_qa_mock.launch_qa_run.return_value = "run-abc"
        dataset_qa_mock.check_run_by_id.side_effect = check_error
        result = runner.invoke(app, ["dataset-qa", "run", "42", "-o", "json"])
        assert result.exit_code == 1
        assert json.loads(result.stdout)["run_id"] == "run-abc"

    def test_error_before_launch_has_no_run_id(self, monkeypatch):
        dataset_qa_mock = _mock_dataset_qa(monkeypatch)
        dataset_qa_mock.launch_qa_run.return_value = "run-abc"
        runner.invoke(app, ["dataset-qa", "run", "42", "--no-wait", "-o", "json"])
        dataset_qa_mock.launch_qa_run.side_effect = HirundoError("boom")
        result = runner.invoke(app, ["dataset-qa", "run", "42", "-o", "json"])
        assert json.loads(result.stdout) == {"error": "boom"}

    def test_sdk_error_emits_json_error_and_exits_1(self, monkeypatch):
        dataset_qa_mock = _mock_dataset_qa(monkeypatch)
        dataset_qa_mock.launch_qa_run.side_effect = HirundoError("boom")
        result = runner.invoke(app, ["dataset-qa", "run", "42", "-o", "json"])
        assert result.exit_code == 1
        assert json.loads(result.stdout) == {"error": "boom"}
        assert result.stderr == ""

    def test_malformed_sse_does_not_expose_event_data(self, monkeypatch):
        sentinel = "sse-secret-credential"
        # Parse outside the CLI runner, whose streams pytest's live logging closes.
        with pytest.raises(HirundoError) as parse_error:
            _parse_sse_payload('{"data":{"token":"' + sentinel + '"}}')
        dataset_qa_mock = _mock_dataset_qa(monkeypatch)
        dataset_qa_mock.launch_qa_run.side_effect = parse_error.value
        result = runner.invoke(app, ["dataset-qa", "run", "42", "-o", "json"])
        assert result.exit_code == 1
        assert json.loads(result.stdout) == {
            "error": "Invalid SSE payload received from the API."
        }
        assert sentinel not in result.output

    @pytest.mark.parametrize(
        ("command", "option_arguments"),
        [
            ("set-api-key", ["--api-key=secret"]),
            ("change-remote", ["--api-host=https://api.hirundo.io"]),
            (
                "setup",
                [
                    "--api-key",
                    "secret",
                    "--key-storage",
                    "auto",
                    "--api-host=https://api.hirundo.io",
                ],
            ),
        ],
    )
    def test_json_preflight_accepts_supplied_options(
        self, command, option_arguments, monkeypatch
    ):
        monkeypatch.setattr("hirundo.cli._save_api_key", MagicMock(return_value=".env"))
        monkeypatch.setattr("hirundo.cli.upsert_env", MagicMock(return_value="DOTENV"))
        monkeypatch.setattr("hirundo.cli._read_env_value", MagicMock(return_value=None))
        result = runner.invoke(app, [command, *option_arguments, "-o", "json"])
        assert result.exit_code == 0, result.output
        assert set(json.loads(result.stdout).values()) == {".env"}

    def test_key_storage_value_does_not_mask_missing_key(self):
        result = runner.invoke(
            app, ["set-api-key", "--key-storage", "auto", "-o", "json"]
        )
        assert result.exit_code == 2
        assert json.loads(result.stdout) == {
            "error": "Missing required value for set-api-key in JSON mode."
        }

    def test_http_error_emits_status_and_hint_as_json(self, monkeypatch):
        dataset_qa_mock = _mock_dataset_qa(monkeypatch)
        dataset_qa_mock.launch_qa_run.side_effect = _http_error(
            404, "token=secret upstream detail"
        )
        result = runner.invoke(app, ["dataset-qa", "run", "42", "-o", "json"])
        assert result.exit_code == 1
        assert json.loads(result.stdout) == {
            "error": "HTTP request failed with status 404. Check the run ID, and "
            "that this API host offers this feature (`hirundo change-remote` "
            "switches hosts)."
        }
        assert "secret" not in result.output
        assert "api.example.test" not in result.output

    def test_http_error_emits_safe_json(self, monkeypatch):
        dataset_qa_mock = _mock_dataset_qa(monkeypatch)
        dataset_qa_mock.launch_qa_run.side_effect = requests.HTTPError(
            "token=secret upstream detail"
        )
        result = runner.invoke(app, ["dataset-qa", "run", "42", "-o", "json"])
        assert result.exit_code == 1
        assert json.loads(result.stdout) == {"error": "HTTP request failed."}
        assert "secret" not in result.output

    @pytest.mark.parametrize(
        "transport_error",
        [requests.ConnectionError, requests.Timeout, httpx.ConnectError],
    )
    def test_transport_error_emits_safe_json(self, transport_error, monkeypatch):
        dataset_qa_mock = _mock_dataset_qa(monkeypatch)
        dataset_qa_mock.launch_qa_run.side_effect = transport_error("secret detail")
        result = runner.invoke(
            app, ["dataset-qa", "run", "42", "--no-wait", "-o", "json"]
        )

        assert result.exit_code == 1
        error_message = json.loads(result.stdout)["error"]
        assert "Could not reach the Hirundo API host" in error_message
        assert "secret" not in result.stdout

    @pytest.mark.parametrize("command_group", ["dataset-qa", "unlearning", "eval"])
    def test_check_connection_error_emits_json(self, command_group, monkeypatch):
        from hirundo.llm_behavior_eval import EvalFramework, LlmBehaviorEval

        def refuse_connection(
            transport: httpx.HTTPTransport, request: httpx.Request
        ) -> httpx.Response:
            raise httpx.ConnectError("secret detail", request=request)

        def behavior_eval_run_info(run_id: str) -> Any:
            return MagicMock(
                framework=EvalFramework.LLM_BEHAVIOR_EVAL, result_format="inspect"
            )

        monkeypatch.setattr("hirundo._env.API_KEY", "test-key")
        monkeypatch.setattr(httpx.HTTPTransport, "handle_request", refuse_connection)
        monkeypatch.setattr(
            LlmBehaviorEval, "get_run_info_by_id", behavior_eval_run_info
        )

        result = runner.invoke(app, [command_group, "check", "run-abc", "-o", "json"])

        assert result.exit_code == 1, result.output
        error_message = json.loads(result.stdout)["error"]
        assert "Could not reach the Hirundo API host" in error_message
        assert "secret" not in result.stdout

    @pytest.mark.parametrize(
        ("response_body", "expected_error"),
        [
            (b'{"status": "queued"}', "No run ID returned from launch request"),
            (
                b"<html>",
                f"The Hirundo API host {API_HOST} returned a response that is not "
                "valid JSON.",
            ),
        ],
    )
    def test_invalid_launch_response_emits_json(
        self, response_body, expected_error, monkeypatch
    ):
        def launch_response(url: str, **kwargs: Any) -> requests.Response:
            response = requests.Response()
            response.status_code = 200
            response._content = response_body
            return response

        monkeypatch.setattr("hirundo._env.API_KEY", "test-key")
        monkeypatch.setattr(sdk_requests, "post", launch_response)
        result = runner.invoke(
            app, ["unlearning", "run", "42", "--security", "-o", "json"]
        )
        assert result.exit_code == 1, result.output
        assert json.loads(result.stdout) == {"error": expected_error}

    def test_invalid_config_value_emits_json(self, monkeypatch):
        save_api_host_mock = MagicMock()
        monkeypatch.setattr("hirundo.cli.upsert_env", save_api_host_mock)
        result = runner.invoke(
            app,
            [
                "setup",
                "--api-key=bad\nkey",
                "--api-host=https://api.hirundo.io",
                "-o",
                "json",
            ],
        )
        assert result.exit_code == 1
        assert json.loads(result.stdout) == {
            "error": "HIRUNDO_API_KEY must not contain line breaks or null bytes"
        }
        save_api_host_mock.assert_not_called()

    def test_pydantic_validation_error_is_not_reported_as_input_error(
        self, monkeypatch
    ):
        class Payload(BaseModel):
            count: int

        with pytest.raises(ValidationError) as validation_error:
            Payload.model_validate({"count": "secret-input"})
        dataset_qa_mock = _mock_dataset_qa(monkeypatch)
        dataset_qa_mock.launch_qa_run.side_effect = validation_error.value
        result = runner.invoke(app, ["dataset-qa", "run", "42", "-o", "json"])
        assert result.exception is validation_error.value
        assert "secret-input" not in result.stdout

    def test_validation_error_emits_json_error(self):
        result = runner.invoke(app, ["dataset-qa", "check", "bad/id", "-o", "json"])
        assert result.exit_code == 1
        assert "Invalid run ID" in json.loads(result.stdout)["error"]

    @pytest.mark.parametrize(
        "arguments",
        [
            ["dataset-qa", "run", "not-an-int", "-o", "json"],
            ["dataset-qa", "run", "-o", "json"],
        ],
    )
    def test_typer_parse_error_emits_json(self, arguments):
        result = runner.invoke(app, arguments)
        assert result.exit_code == 2
        assert "error" in json.loads(result.stdout)
        assert result.stderr == ""

    def test_missing_prompt_value_emits_json_without_prompting(self):
        result = runner.invoke(app, ["set-api-key", "-o", "json"])
        assert result.exit_code == 2
        assert json.loads(result.stdout) == {
            "error": "Missing required value for set-api-key in JSON mode."
        }
        assert "Please enter" not in result.stdout

    def test_missing_prompt_value_returns_exit_code_without_standalone_mode(
        self, capsys
    ):
        command = typer.main.get_command(app)

        exit_code = command.main(
            args=["set-api-key", "-o", "json"], standalone_mode=False
        )

        assert exit_code == 2
        assert json.loads(capsys.readouterr().out) == {
            "error": "Missing required value for set-api-key in JSON mode."
        }

    def test_malformed_json_help_uses_json_error_boundary(self, capsys, monkeypatch):
        def reject_help_arguments(*args: Any, **kwargs: Any) -> None:
            raise click.exceptions.UsageError("Malformed help arguments.")

        command = typer.main.get_command(app)
        monkeypatch.setattr(TyperGroup, "main", reject_help_arguments)
        exit_code = command.main(
            args=["dataset-qa", "run", "-o", "json", "--help"],
            standalone_mode=False,
        )

        assert exit_code == 2
        assert json.loads(capsys.readouterr().out) == {
            "error": "Malformed help arguments."
        }

    def test_json_help_is_wrapped_in_json(self):
        result = runner.invoke(app, ["dataset-qa", "run", "-o", "json", "--help"])
        assert result.exit_code == 0
        assert "Usage:" in json.loads(result.stdout)["help"]

    def test_json_help_precedes_prompt_validation(self):
        result = runner.invoke(app, ["set-api-key", "--help", "-o", "json"])
        assert result.exit_code == 0
        assert "Usage:" in json.loads(result.stdout)["help"]

    def test_root_positioned_output_option_is_not_treated_as_leaf_json(self):
        result = runner.invoke(app, ["-o", "json", "dataset-qa", "list"])
        assert result.exit_code == 2
        assert not result.stdout.lstrip().startswith("{")

    def test_json_mode_does_not_leak_into_later_text_invocation(self):
        json_result = runner.invoke(
            app, ["dataset-qa", "run", "not-an-int", "-o", "json"]
        )
        text_result = runner.invoke(app, ["dataset-qa", "check", "bad/id"])
        assert "error" in json.loads(json_result.stdout)
        assert "Invalid run ID" in text_result.stderr
        assert text_result.stdout == ""


class TestTextOutputUnaffected:
    def test_error_goes_to_stderr(self, monkeypatch):
        dataset_qa_mock = _mock_dataset_qa(monkeypatch)
        dataset_qa_mock.launch_qa_run.side_effect = HirundoError("boom [bold]")
        result = runner.invoke(app, ["dataset-qa", "run", "42"])
        assert result.exit_code == 1
        assert result.stderr == "boom [bold]\n"
        assert result.stdout == ""

    @pytest.mark.parametrize(
        "cached_zip_path",
        ["cache/run-abc.zip", f"/home/user/.cache/hirundo/{'a' * 120}/run abc.zip"],
    )
    def test_check_result_preserves_plain_stdout_contract(
        self, cached_zip_path, monkeypatch
    ):
        check_results = MagicMock(cached_zip_path=cached_zip_path)
        dataset_qa_mock = _mock_dataset_qa(monkeypatch)
        dataset_qa_mock.check_run_by_id.return_value = check_results
        result = runner.invoke(app, ["check-run", "run-abc", "-t", "dataset-qa"])
        assert result.exit_code == 0
        assert result.stdout == f"Run results saved to {cached_zip_path}\n"

    def test_success_message_on_stdout(self, monkeypatch):
        dataset_qa_mock = _mock_dataset_qa(monkeypatch)
        dataset_qa_mock.launch_qa_run.return_value = "run-abc"
        result = runner.invoke(app, ["dataset-qa", "run", "42", "--no-wait"])
        assert result.exit_code == 0
        assert "run-abc" in result.stdout
        # no JSON document in text mode
        assert "{" not in result.stdout


def test_table_cell_uses_compact_json():
    assert cli_common._cell({"model": "gpt", "temperature": 0}) == (
        '{"model":"gpt","temperature":0}'
    )


def test_human_chatter_routes_to_stderr_in_json_mode():
    set_output_format(OutputFormat.json)
    assert cli_common.is_json() is True
