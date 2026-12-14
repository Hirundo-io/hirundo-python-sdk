import os
import subprocess
import sys
from unittest.mock import Mock

import pytest
from hirundo._env import InvalidApiHostError, _normalize_api_base_url, _resolve_api_key
from hirundo._headers import get_headers


def test_environment_api_key_takes_precedence_over_keyring(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    load_keyring_mock = Mock()
    monkeypatch.setattr("hirundo._env.load_api_key_from_keyring", load_keyring_mock)

    api_key = _resolve_api_key(
        "https://api.hirundo.io",
        api_key_from_environment="environment-secret",
        legacy_api_key_from_environment=None,
    )

    assert api_key == "environment-secret"
    load_keyring_mock.assert_not_called()


def test_keyring_api_key_takes_precedence_over_configuration_file(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    load_file_mock = Mock()
    monkeypatch.setattr(
        "hirundo._env.load_api_key_from_keyring", lambda api_host: "keyring-secret"
    )
    monkeypatch.setattr("hirundo._env._get_env_with_deprecation", load_file_mock)

    api_key = _resolve_api_key(
        "https://api.hirundo.io",
        api_key_from_environment=None,
        legacy_api_key_from_environment=None,
    )

    assert api_key == "keyring-secret"
    load_file_mock.assert_not_called()


def test_configuration_file_is_used_when_keyring_is_unavailable(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    load_file_mock = Mock(return_value="file-secret")
    monkeypatch.setattr("hirundo._env.load_api_key_from_keyring", lambda api_host: None)
    monkeypatch.setattr("hirundo._env._get_env_with_deprecation", load_file_mock)

    api_key = _resolve_api_key(
        "https://api.hirundo.io",
        api_key_from_environment=None,
        legacy_api_key_from_environment=None,
    )

    assert api_key == "file-secret"
    load_file_mock.assert_called_once_with("HIRUNDO_API_KEY", "API_KEY")


def test_environment_api_host_preserves_path_prefix() -> None:
    assert _normalize_api_base_url("HTTPS://API.HIRUNDO.IO/prefix/") == (
        "https://api.hirundo.io/prefix"
    )


@pytest.mark.parametrize(
    "api_host",
    ["", "https://user:secret@api.hirundo.io", "https://api.hirundo.io:99999"],
)
@pytest.mark.parametrize("host_variable", ["HIRUNDO_API_HOST", "API_HOST"])
def test_invalid_api_host_does_not_break_import_or_cli_help(
    host_variable: str, api_host: str
) -> None:
    environment = {
        name: value
        for name, value in os.environ.items()
        if name not in {"HIRUNDO_API_HOST", "API_HOST"}
    }
    environment[host_variable] = api_host
    # Piped output on Windows defaults to cp1252, which cannot print the help epilog.
    environment["PYTHONIOENCODING"] = "utf-8"

    # A fresh interpreter, since the host is read when `hirundo._env` is imported.
    completed = subprocess.run(
        [sys.executable, "-m", "hirundo.cli", "--help"],
        capture_output=True,
        text=True,
        encoding="utf-8",
        env=environment,
        check=False,
        timeout=120,
    )

    assert completed.returncode == 0, completed.stderr
    assert "change-remote" in completed.stdout
    assert "secret" not in completed.stdout


def test_invalid_api_host_is_reported_when_an_api_request_is_made(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        "hirundo._env._api_host_problem",
        "API host must be a valid HTTP or HTTPS address.",
    )

    with pytest.raises(InvalidApiHostError, match="hirundo change-remote"):
        get_headers()
