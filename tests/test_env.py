from unittest.mock import Mock

import pytest
from hirundo._env import _normalize_api_base_url, _resolve_api_key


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
