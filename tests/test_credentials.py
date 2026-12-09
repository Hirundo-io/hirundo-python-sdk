from unittest.mock import Mock

import pytest
from hirundo._credentials import (
    KEYRING_SERVICE,
    KeyringUnavailableError,
    delete_api_key_from_keyring,
    load_api_key_from_keyring,
    normalize_api_host,
    save_api_key_to_keyring,
)

TrustedBackend = type("Keyring", (), {"priority": 5})
TrustedBackend.__module__ = "keyring.backends.macOS"
PlaintextBackend = type("PlaintextKeyring", (), {"priority": 5})
PlaintextBackend.__module__ = "keyrings.alt.file"


def test_load_api_key_from_keyring(monkeypatch: pytest.MonkeyPatch) -> None:
    backend = TrustedBackend()
    get_password_mock = Mock(return_value="secret")
    monkeypatch.setattr("hirundo._credentials.keyring.get_keyring", lambda: backend)
    monkeypatch.setattr("hirundo._credentials.keyring.get_password", get_password_mock)

    api_key = load_api_key_from_keyring("https://api.hirundo.io")

    assert api_key == "secret"
    get_password_mock.assert_called_once_with(KEYRING_SERVICE, "https://api.hirundo.io")


def test_load_api_key_returns_none_without_usable_backend(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    backend = Mock(priority=0)
    monkeypatch.setattr("hirundo._credentials.keyring.get_keyring", lambda: backend)

    assert load_api_key_from_keyring("https://api.hirundo.io") is None


def test_save_api_key_to_keyring(monkeypatch: pytest.MonkeyPatch) -> None:
    backend = TrustedBackend()
    set_password_mock = Mock()
    monkeypatch.setattr("hirundo._credentials.keyring.get_keyring", lambda: backend)
    monkeypatch.setattr("hirundo._credentials.keyring.set_password", set_password_mock)

    backend_name = save_api_key_to_keyring("https://api.hirundo.io", "secret")

    assert backend_name == "Keyring"
    set_password_mock.assert_called_once_with(
        KEYRING_SERVICE, "https://api.hirundo.io", "secret"
    )


def test_save_api_key_fails_without_usable_backend(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    backend = Mock(priority=0)
    monkeypatch.setattr("hirundo._credentials.keyring.get_keyring", lambda: backend)

    with pytest.raises(KeyringUnavailableError):
        save_api_key_to_keyring("https://api.hirundo.io", "secret")


def test_positive_priority_plaintext_backend_is_rejected(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    backend = PlaintextBackend()
    monkeypatch.setattr("hirundo._credentials.keyring.get_keyring", lambda: backend)

    with pytest.raises(KeyringUnavailableError):
        save_api_key_to_keyring("https://api.hirundo.io", "secret")


def test_api_host_is_canonicalized_for_keyring_account(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    backend = TrustedBackend()
    set_password_mock = Mock()
    monkeypatch.setattr("hirundo._credentials.keyring.get_keyring", lambda: backend)
    monkeypatch.setattr("hirundo._credentials.keyring.set_password", set_password_mock)

    save_api_key_to_keyring("HTTPS://API.HIRUNDO.IO/path/", "secret")

    set_password_mock.assert_called_once_with(
        KEYRING_SERVICE, "https://api.hirundo.io", "secret"
    )


@pytest.mark.parametrize(
    "api_host",
    [
        "https://user:secret@api.hirundo.io",
        "https://api.hirundo.io?token=secret",
        "https://api.hirundo.io#fragment",
    ],
)
def test_api_host_rejects_credential_bearing_components(api_host: str) -> None:
    with pytest.raises(ValueError):
        normalize_api_host(api_host)


def test_delete_api_key_from_keyring(monkeypatch: pytest.MonkeyPatch) -> None:
    backend = TrustedBackend()
    delete_mock = Mock()
    monkeypatch.setattr("hirundo._credentials.keyring.get_keyring", lambda: backend)
    monkeypatch.setattr("hirundo._credentials.keyring.delete_password", delete_mock)

    assert delete_api_key_from_keyring("https://api.hirundo.io/") is True

    delete_mock.assert_called_once_with(KEYRING_SERVICE, "https://api.hirundo.io")


def test_delete_skips_untrusted_backend(monkeypatch: pytest.MonkeyPatch) -> None:
    deleted_accounts: list[str] = []
    monkeypatch.setattr(
        "hirundo._credentials.keyring.get_keyring", lambda: PlaintextBackend()
    )
    monkeypatch.setattr(
        "hirundo._credentials.keyring.delete_password",
        lambda service, account: deleted_accounts.append(account),
    )

    with pytest.raises(KeyringUnavailableError):
        delete_api_key_from_keyring("https://api.hirundo.io")
    assert deleted_accounts == []


def test_delete_reports_keyring_discovery_failure(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def fail_discovery() -> None:
        raise RuntimeError("discovery failed")

    monkeypatch.setattr("hirundo._credentials.keyring.get_keyring", fail_discovery)

    with pytest.raises(KeyringUnavailableError):
        delete_api_key_from_keyring("https://api.hirundo.io")


def test_delete_keyring_preserves_backend_failure(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    backend = TrustedBackend()
    monkeypatch.setattr("hirundo._credentials.keyring.get_keyring", lambda: backend)
    monkeypatch.setattr(
        "hirundo._credentials.keyring.delete_password",
        Mock(side_effect=RuntimeError("backend failed")),
    )

    with pytest.raises(RuntimeError, match="backend failed"):
        delete_api_key_from_keyring("https://api.hirundo.io")
