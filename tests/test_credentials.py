import pytest
from hirundo._credentials import (
    KEYRING_SERVICE,
    KeyringDeleteError,
    KeyringUnavailableError,
    delete_api_key_from_keyring,
    load_api_key_from_keyring,
    normalize_api_host,
    save_api_key_to_keyring,
)
from keyring.errors import KeyringLocked, PasswordDeleteError

TrustedBackend = type("Keyring", (), {"priority": 5})
TrustedBackend.__module__ = "keyring.backends.macOS"
PlaintextBackend = type("PlaintextKeyring", (), {"priority": 5})
PlaintextBackend.__module__ = "keyrings.alt.file"
DisabledBackend = type("Keyring", (), {"priority": 0})
DisabledBackend.__module__ = "keyring.backends.macOS"


class FakeKeyring:
    """In-memory stand-in for the keyring module's password functions."""

    def __init__(self, monkeypatch: pytest.MonkeyPatch) -> None:
        self.passwords: dict[tuple[str, str], str] = {}
        self.deleted_accounts: list[str] = []
        monkeypatch.setattr(
            "hirundo._credentials.keyring.get_keyring", lambda: TrustedBackend()
        )
        monkeypatch.setattr(
            "hirundo._credentials.keyring.get_password", self.get_password
        )
        monkeypatch.setattr(
            "hirundo._credentials.keyring.set_password", self.set_password
        )
        monkeypatch.setattr(
            "hirundo._credentials.keyring.delete_password", self.delete_password
        )

    def get_password(self, service: str, account: str) -> str | None:
        return self.passwords.get((service, account))

    def set_password(self, service: str, account: str, password: str) -> None:
        self.passwords[(service, account)] = password

    def delete_password(self, service: str, account: str) -> None:
        self.deleted_accounts.append(account)
        del self.passwords[(service, account)]


@pytest.fixture
def fake_keyring(monkeypatch: pytest.MonkeyPatch) -> FakeKeyring:
    return FakeKeyring(monkeypatch)


def test_load_api_key_from_keyring(fake_keyring: FakeKeyring) -> None:
    fake_keyring.passwords[(KEYRING_SERVICE, "https://api.hirundo.io")] = "secret"

    assert load_api_key_from_keyring("https://api.hirundo.io") == "secret"


def test_load_api_key_returns_none_without_usable_backend(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        "hirundo._credentials.keyring.get_keyring", lambda: DisabledBackend()
    )

    assert load_api_key_from_keyring("https://api.hirundo.io") is None


def test_save_api_key_to_keyring(fake_keyring: FakeKeyring) -> None:
    backend_name = save_api_key_to_keyring("https://api.hirundo.io", "secret")

    assert backend_name == "Keyring"
    assert fake_keyring.passwords == {
        (KEYRING_SERVICE, "https://api.hirundo.io"): "secret"
    }


def test_save_api_key_fails_without_usable_backend(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        "hirundo._credentials.keyring.get_keyring", lambda: DisabledBackend()
    )

    with pytest.raises(KeyringUnavailableError):
        save_api_key_to_keyring("https://api.hirundo.io", "secret")


def test_positive_priority_plaintext_backend_is_rejected(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        "hirundo._credentials.keyring.get_keyring", lambda: PlaintextBackend()
    )

    with pytest.raises(KeyringUnavailableError):
        save_api_key_to_keyring("https://api.hirundo.io", "secret")


def test_api_host_is_canonicalized_for_keyring_account(
    fake_keyring: FakeKeyring,
) -> None:
    save_api_key_to_keyring("HTTPS://API.HIRUNDO.IO/path/", "secret")

    assert list(fake_keyring.passwords) == [(KEYRING_SERVICE, "https://api.hirundo.io")]


@pytest.mark.parametrize(
    ("api_host", "expected_origin"),
    [
        ("https://api.hirundo.io:443", "https://api.hirundo.io"),
        ("api.hirundo.io:443", "https://api.hirundo.io"),
        ("http://localhost:80/", "http://localhost"),
        ("https://api.hirundo.io:8443", "https://api.hirundo.io:8443"),
        ("http://localhost:443", "http://localhost:443"),
        ("https://[::1]:443", "https://[::1]"),
    ],
)
def test_api_host_drops_default_port(api_host: str, expected_origin: str) -> None:
    assert normalize_api_host(api_host) == expected_origin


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


def test_delete_api_key_from_keyring(fake_keyring: FakeKeyring) -> None:
    fake_keyring.passwords[(KEYRING_SERVICE, "https://api.hirundo.io")] = "secret"

    assert delete_api_key_from_keyring("https://api.hirundo.io/") is True

    assert fake_keyring.passwords == {}
    assert fake_keyring.deleted_accounts == ["https://api.hirundo.io"]


def test_delete_reports_missing_key_without_deleting(
    fake_keyring: FakeKeyring,
) -> None:
    assert delete_api_key_from_keyring("https://api.hirundo.io") is False

    assert fake_keyring.deleted_accounts == []


def test_delete_skips_untrusted_backend(
    fake_keyring: FakeKeyring, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(
        "hirundo._credentials.keyring.get_keyring", lambda: PlaintextBackend()
    )

    with pytest.raises(KeyringUnavailableError):
        delete_api_key_from_keyring("https://api.hirundo.io")
    assert fake_keyring.deleted_accounts == []


def test_delete_reports_keyring_discovery_failure(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def fail_discovery() -> None:
        raise RuntimeError("discovery failed")

    monkeypatch.setattr("hirundo._credentials.keyring.get_keyring", fail_discovery)

    with pytest.raises(KeyringUnavailableError):
        delete_api_key_from_keyring("https://api.hirundo.io")


def test_delete_reports_locked_keyring_as_delete_failure(
    fake_keyring: FakeKeyring, monkeypatch: pytest.MonkeyPatch
) -> None:
    def locked_get_password(service: str, account: str) -> str | None:
        raise KeyringLocked("Failed to unlock the keyring!")

    monkeypatch.setattr(
        "hirundo._credentials.keyring.get_password", locked_get_password
    )

    with pytest.raises(KeyringDeleteError):
        delete_api_key_from_keyring("https://api.hirundo.io")
    assert fake_keyring.deleted_accounts == []


def test_delete_reports_cancelled_delete_as_delete_failure(
    fake_keyring: FakeKeyring, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake_keyring.passwords[(KEYRING_SERVICE, "https://api.hirundo.io")] = "secret"

    def cancelled_delete_password(service: str, account: str) -> None:
        raise PasswordDeleteError("Cancelled by user")

    monkeypatch.setattr(
        "hirundo._credentials.keyring.delete_password", cancelled_delete_password
    )

    with pytest.raises(KeyringDeleteError):
        delete_api_key_from_keyring("https://api.hirundo.io")
