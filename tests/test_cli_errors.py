import sys

import pytest
import requests
from hirundo.cli import main
from hirundo.unlearning_llm import LlmModel
from tests.cli_test_helpers import use_wide_console

_LLM_LIST_URL = "https://api.example.test/unlearning-llm/llm/"


def _run_llm_list(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> str:
    """Run `hirundo llm list` through `main` and return its combined output."""
    monkeypatch.setattr(sys, "argv", ["hirundo", "llm", "list"])
    use_wide_console(monkeypatch)

    with pytest.raises(SystemExit) as exit_info:
        main()

    captured = capsys.readouterr()
    output = captured.out + captured.err
    assert exit_info.value.code == 1, output
    assert "Traceback" not in output
    return output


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
