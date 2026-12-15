import sys
from collections.abc import Generator
from unittest.mock import Mock

import httpx
import pytest
import requests
from hirundo import _http as sdk_http
from hirundo.cli import main
from hirundo.unlearning_llm import LlmModel
from httpx_sse import ServerSentEvent
from tests.cli_test_helpers import use_wide_console

_LLM_LIST_URL = "https://api.example.test/unlearning-llm/llm/"
_RUN_ID = "missing-run"


def _run_cli_error(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    *command: str,
) -> str:
    """Run a failing `hirundo` command through `main` and return its error line."""
    monkeypatch.setattr(sys, "argv", ["hirundo", *command])
    use_wide_console(monkeypatch)

    with pytest.raises(SystemExit) as exit_info:
        main()

    captured = capsys.readouterr()
    assert exit_info.value.code == 1, captured.out + captured.err
    assert "Traceback" not in captured.out + captured.err
    assert captured.out == ""
    error_lines = [line for line in captured.err.splitlines() if line.strip()]
    assert len(error_lines) == 1, captured.err
    return error_lines[0]


def _run_llm_list(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> str:
    """Run `hirundo llm list` through `main` and return its error line."""
    return _run_cli_error(monkeypatch, capsys, "llm", "list")


def _run_dataset_qa_check(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> str:
    """Run `hirundo dataset-qa check` through `main` and return its error line."""
    monkeypatch.setattr("hirundo._env.API_KEY", "test-key")
    monkeypatch.setattr("hirundo.dataset_qa.tqdm", _SilentProgress)
    return _run_cli_error(monkeypatch, capsys, "dataset-qa", "check", _RUN_ID)


class _SilentProgress:
    """Progress bar stand-in, so only the CLI's own messages reach stderr."""

    def __init__(self, total: float) -> None:
        self.n = 0.0

    def set_description(self, description: str) -> None:
        pass

    def refresh(self) -> None:
        pass

    def close(self) -> None:
        pass


def _make_list_raise(monkeypatch: pytest.MonkeyPatch, raised: Exception) -> None:
    def raise_error(organization_id: int | None = None) -> None:
        raise raised

    monkeypatch.setattr(LlmModel, "list", raise_error)


def _http_error(status_code: int, reason: str) -> requests.HTTPError:
    response = requests.Response()
    response.status_code = status_code
    response.reason = reason
    response.url = _LLM_LIST_URL
    try:
        response.raise_for_status()
    except requests.HTTPError as http_error:
        return http_error
    raise AssertionError(f"Expected HTTP {status_code} to raise")


def test_missing_api_key_prints_one_line(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr("hirundo._env.API_KEY", None)

    output = _run_llm_list(monkeypatch, capsys)

    assert "Hirundo API key is not configured" in output
    assert "hirundo setup" in output


def test_invalid_api_host_prints_one_line(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(
        "hirundo._env._api_host_problem",
        "API host must be a valid HTTP or HTTPS address.",
    )

    output = _run_cli_error(monkeypatch, capsys, "set-api-key", "--api-key", "secret")

    assert "API host is invalid" in output
    assert "hirundo change-remote" in output


def test_invalid_api_host_stops_unauthenticated_request_with_one_line(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(
        "hirundo._env._api_host_problem",
        "API host must be a valid HTTP or HTTPS address.",
    )
    send_request = Mock()
    monkeypatch.setattr(sdk_http._SESSION, "request", send_request)

    # `--refusal` first reads the public API config, which sends no auth headers.
    output = _run_cli_error(monkeypatch, capsys, "unlearning", "run", "1", "--refusal")

    assert "API host is invalid" in output
    send_request.assert_not_called()


@pytest.mark.parametrize(
    ("status_code", "reason", "expected_hint"),
    [
        (401, "Invalid API key", "Check your API key"),
        (403, "Forbidden", "does not have access"),
        (404, "Not Found", "Check the run ID"),
    ],
)
def test_http_error_prints_status_and_hint(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    status_code: int,
    reason: str,
    expected_hint: str,
) -> None:
    _make_list_raise(monkeypatch, _http_error(status_code, reason))

    output = _run_llm_list(monkeypatch, capsys)

    assert f"{status_code} Client Error: {reason}" in output
    assert expected_hint in output


def test_http_error_without_hint_prints_status(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    _make_list_raise(monkeypatch, _http_error(500, "Internal Server Error"))

    output = _run_llm_list(monkeypatch, capsys)

    assert "500 Server Error: Internal Server Error" in output


def test_connection_error_prints_one_line(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    _make_list_raise(monkeypatch, requests.ConnectionError("Name resolution failed"))

    output = _run_llm_list(monkeypatch, capsys)

    assert "Could not reach the Hirundo API host" in output
    assert "Name resolution failed" not in output


def test_check_connection_error_prints_one_line(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    def refuse_connection(
        transport: httpx.HTTPTransport, request: httpx.Request
    ) -> httpx.Response:
        raise httpx.ConnectError("Name or service not known", request=request)

    monkeypatch.setattr(httpx.HTTPTransport, "handle_request", refuse_connection)

    error_line = _run_dataset_qa_check(monkeypatch, capsys)

    assert "Could not reach the Hirundo API host" in error_line
    assert "Name or service not known" not in error_line


def test_check_missing_run_prints_one_line(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    def missing_run_events(
        client: httpx.Client,
        method: str,
        url: str,
        headers: dict[str, str] | None = None,
    ) -> Generator[ServerSentEvent, None, None]:
        yield ServerSentEvent(data='{"detail": "Run not found"}')

    monkeypatch.setattr("hirundo._run_checking.iter_sse_retrying", missing_run_events)

    error_line = _run_dataset_qa_check(monkeypatch, capsys)

    assert error_line == "Run not found"
