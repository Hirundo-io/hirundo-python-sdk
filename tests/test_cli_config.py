import os
import stat
import sys
from pathlib import Path
from unittest.mock import Mock

import pytest
import typer
from dotenv import dotenv_values
from hirundo._credentials import KeyringUnavailableError
from hirundo._env import EnvLocation
from hirundo.cli import (
    API_HOST,
    KeyStorage,
    _rewrite_env,
    _save_api_key,
    _upsert_env,
    app,
    setup,
)
from keyring.errors import KeyringLocked
from typer.testing import CliRunner

TrustedBackend = type("Keyring", (), {"priority": 5})
TrustedBackend.__module__ = "keyring.backends.macOS"


def _assert_owner_only(path: Path) -> None:
    # Windows has no POSIX permission bits: os.chmod only toggles read-only.
    if sys.platform == "win32":
        return
    assert stat.S_IMODE(path.stat().st_mode) == 0o600


def test_upsert_env_creates_private_file_and_quotes_value(tmp_path: Path) -> None:
    dotenv_path = tmp_path / ".hirundo.conf"

    _upsert_env(dotenv_path, "HIRUNDO_API_KEY", "secret with 'quotes'")

    _assert_owner_only(dotenv_path)
    assert dotenv_values(dotenv_path)["HIRUNDO_API_KEY"] == "secret with 'quotes'"


def test_upsert_env_tightens_existing_file_permissions(tmp_path: Path) -> None:
    dotenv_path = tmp_path / ".env"
    dotenv_path.write_text("OTHER_SETTING='preserved'\n")
    dotenv_path.chmod(0o644)

    _upsert_env(dotenv_path, "HIRUNDO_API_KEY", "secret")

    _assert_owner_only(dotenv_path)
    assert dotenv_values(dotenv_path) == {
        "OTHER_SETTING": "preserved",
        "HIRUNDO_API_KEY": "secret",
    }


def test_upsert_env_skips_mode_change_on_windows(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    dotenv_path = tmp_path / ".env"
    dotenv_path.write_text("OTHER_SETTING='preserved'\n")
    # On Windows, Python 3.13+ provides os.fchmod, but it fails on a read-only handle.
    fchmod = Mock(side_effect=PermissionError(13, "Access is denied"))
    monkeypatch.setattr(os, "fchmod", fchmod, raising=False)
    monkeypatch.setattr(sys, "platform", "win32")

    _upsert_env(dotenv_path, "HIRUNDO_API_KEY", "secret")

    fchmod.assert_not_called()
    assert dotenv_values(dotenv_path) == {
        "OTHER_SETTING": "preserved",
        "HIRUNDO_API_KEY": "secret",
    }


def test_upsert_env_updates_symbolic_link_target_securely(tmp_path: Path) -> None:
    target_path = tmp_path / "target"
    target_path.write_text("OTHER_SETTING='preserved'\n")
    dotenv_path = tmp_path / ".env"
    dotenv_path.symlink_to(target_path)

    _upsert_env(dotenv_path, "HIRUNDO_API_KEY", "secret")

    assert dotenv_path.is_symlink()
    assert dotenv_values(target_path) == {
        "OTHER_SETTING": "preserved",
        "HIRUNDO_API_KEY": "secret",
    }
    _assert_owner_only(target_path)


def test_rewrite_env_rejects_destination_changed_during_update(
    tmp_path: Path,
) -> None:
    dotenv_path = tmp_path / ".env"
    dotenv_path.write_text("ORIGINAL='value'\n")

    def replace_destination(_: Path) -> None:
        dotenv_path.unlink()
        dotenv_path.write_text("ATTACKER='value'\n")

    with pytest.raises(RuntimeError, match="changed while updating"):
        _rewrite_env(dotenv_path, replace_destination)

    assert dotenv_values(dotenv_path) == {"ATTACKER": "value"}


def test_rewrite_env_rejects_in_place_change_during_update(tmp_path: Path) -> None:
    dotenv_path = tmp_path / ".env"
    dotenv_path.write_text("ORIGINAL='value'\n")

    def modify_destination(_: Path) -> None:
        dotenv_path.write_text("CONCURRENT='value'\n")

    with pytest.raises(RuntimeError, match="changed while updating"):
        _rewrite_env(dotenv_path, modify_destination)

    assert dotenv_values(dotenv_path) == {"CONCURRENT": "value"}


def test_rewrite_env_rejects_concurrent_sdk_update(tmp_path: Path) -> None:
    dotenv_path = tmp_path / ".env"
    dotenv_path.write_text("ORIGINAL='value'\n")
    lock_path = tmp_path / "..env.hirundo.lock"
    lock_path.write_text("")

    with pytest.raises(RuntimeError, match="already being updated"):
        _upsert_env(dotenv_path, "NEW", "value")


@pytest.mark.parametrize("invalid_character", ["\r", "\n", "\0"])
def test_upsert_env_rejects_unsafe_api_key_characters(
    tmp_path: Path, invalid_character: str
) -> None:
    dotenv_path = tmp_path / ".hirundo.conf"

    with pytest.raises(ValueError, match="must not contain"):
        _upsert_env(
            dotenv_path,
            "HIRUNDO_API_KEY",
            f"secret{invalid_character}injected=value",
        )

    assert not dotenv_path.exists()


def test_set_api_key_masks_interactive_input(monkeypatch: pytest.MonkeyPatch) -> None:
    save_api_key_mock = Mock()
    monkeypatch.setattr("hirundo.cli._save_api_key", save_api_key_mock)

    result = CliRunner().invoke(app, ["set-api-key"], input="secret-value\n")

    assert result.exit_code == 0
    assert "secret-value" not in result.output
    save_api_key_mock.assert_called_once_with("secret-value", API_HOST, KeyStorage.AUTO)


def test_setup_validates_api_key_before_writing_host(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    save_api_host_mock = Mock()
    save_api_key_mock = Mock()
    monkeypatch.setattr("hirundo.cli.upsert_env", save_api_host_mock)
    monkeypatch.setattr("hirundo.cli._save_api_key", save_api_key_mock)

    with pytest.raises(ValueError, match="must not contain"):
        setup("bad\nkey", "https://api.hirundo.io")

    save_api_host_mock.assert_not_called()
    save_api_key_mock.assert_not_called()


def test_save_api_key_prefers_keyring_and_removes_plaintext_key(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    dotenv_path = tmp_path / ".env"
    dotenv_path.write_text("HIRUNDO_API_KEY='old-secret'\nOTHER_SETTING='preserved'\n")
    location = EnvLocation.DOTENV
    save_to_keyring_mock = Mock(return_value="TestKeyring")
    monkeypatch.setattr(location, "_value_", str(dotenv_path))
    monkeypatch.setattr("hirundo.cli.save_api_key_to_keyring", save_to_keyring_mock)

    _save_api_key(
        "new-secret",
        "https://api.hirundo.io",
        KeyStorage.AUTO,
        location,
    )

    save_to_keyring_mock.assert_called_once_with("https://api.hirundo.io", "new-secret")
    assert dotenv_values(dotenv_path) == {"OTHER_SETTING": "preserved"}
    _assert_owner_only(dotenv_path)


def _keyring_unavailable(api_host: str, api_key: str) -> str:
    raise KeyringUnavailableError


def test_save_api_key_auto_falls_back_to_private_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    dotenv_path = tmp_path / ".hirundo.conf"
    location = EnvLocation.HOME
    monkeypatch.setattr(location, "_value_", dotenv_path)
    monkeypatch.setattr("hirundo.cli.load_api_key_from_keyring", lambda api_host: None)
    monkeypatch.setattr(
        "hirundo.cli.delete_api_key_from_keyring", lambda api_host: False
    )
    monkeypatch.setattr("hirundo.cli.save_api_key_to_keyring", _keyring_unavailable)

    _save_api_key(
        "secret",
        "https://api.hirundo.io",
        KeyStorage.AUTO,
        location,
    )

    assert dotenv_values(dotenv_path)["HIRUNDO_API_KEY"] == "secret"
    _assert_owner_only(dotenv_path)


def _capture_warnings(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    warnings: list[str] = []
    monkeypatch.setattr("hirundo.cli.warn", warnings.append)
    return warnings


def test_save_api_key_auto_falls_back_when_keyring_discovery_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    dotenv_path = tmp_path / ".hirundo.conf"
    location = EnvLocation.HOME
    warnings = _capture_warnings(monkeypatch)

    def fail_discovery() -> None:
        raise RuntimeError("discovery failed")

    monkeypatch.setattr(location, "_value_", dotenv_path)
    monkeypatch.setattr("hirundo._credentials.keyring.get_keyring", fail_discovery)

    _save_api_key("secret", "https://api.hirundo.io", KeyStorage.AUTO, location)

    assert dotenv_values(dotenv_path)["HIRUNDO_API_KEY"] == "secret"
    assert any("older API key" in message for message in warnings)


def test_save_api_key_to_file_does_not_warn_when_keyring_has_no_old_key(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    dotenv_path = tmp_path / ".hirundo.conf"
    location = EnvLocation.HOME
    warnings = _capture_warnings(monkeypatch)
    monkeypatch.setattr(location, "_value_", dotenv_path)
    monkeypatch.setattr("hirundo.cli.load_api_key_from_keyring", lambda api_host: None)
    monkeypatch.setattr(
        "hirundo.cli.delete_api_key_from_keyring", lambda api_host: False
    )

    _save_api_key("secret", "https://api.hirundo.io", KeyStorage.FILE, location)

    assert dotenv_values(dotenv_path)["HIRUNDO_API_KEY"] == "secret"
    assert not any("older API key" in message for message in warnings)


def test_save_api_key_explicit_file_removes_stale_keyring_value(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    dotenv_path = tmp_path / ".hirundo.conf"
    location = EnvLocation.HOME
    save_to_keyring_mock = Mock()
    delete_keyring_mock = Mock()
    monkeypatch.setattr(location, "_value_", dotenv_path)
    monkeypatch.setattr(
        "hirundo.cli.load_api_key_from_keyring", lambda api_host: "old-secret"
    )
    monkeypatch.setattr("hirundo.cli.save_api_key_to_keyring", save_to_keyring_mock)
    monkeypatch.setattr("hirundo.cli.delete_api_key_from_keyring", delete_keyring_mock)

    _save_api_key(
        "secret",
        "https://api.hirundo.io",
        KeyStorage.FILE,
        location,
    )

    save_to_keyring_mock.assert_not_called()
    delete_keyring_mock.assert_called_once_with("https://api.hirundo.io")
    assert dotenv_values(dotenv_path)["HIRUNDO_API_KEY"] == "secret"


def test_save_api_key_explicit_keyring_fails_closed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr("hirundo.cli.save_api_key_to_keyring", _keyring_unavailable)

    with pytest.raises(
        typer.BadParameter,
        match="No usable operating-system keyring is available",
    ):
        _save_api_key(
            "secret",
            "https://api.hirundo.io",
            KeyStorage.KEYRING,
        )


def _use_home_config(monkeypatch: pytest.MonkeyPatch, dotenv_path: Path) -> None:
    monkeypatch.setattr(EnvLocation.HOME, "_value_", dotenv_path)
    monkeypatch.setattr("hirundo.cli._preferred_env_location", lambda: EnvLocation.HOME)


def test_explicit_file_storage_writes_file_when_keyring_is_locked(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    dotenv_path = tmp_path / ".hirundo.conf"
    _use_home_config(monkeypatch, dotenv_path)
    warnings = _capture_warnings(monkeypatch)

    def locked_get_password(service: str, account: str) -> str | None:
        raise KeyringLocked("Failed to unlock the keyring!")

    monkeypatch.setattr(
        "hirundo._credentials.keyring.get_keyring", lambda: TrustedBackend()
    )
    monkeypatch.setattr(
        "hirundo._credentials.keyring.get_password", locked_get_password
    )

    result = CliRunner().invoke(
        app, ["set-api-key", "--api-key", "dummy", "--key-storage", "file"]
    )

    assert result.exit_code == 0, result.output
    assert dotenv_values(dotenv_path)["HIRUNDO_API_KEY"] == "dummy"
    assert any("older API key" in message for message in warnings)


def test_setup_keeps_previous_host_when_api_key_cannot_be_saved(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    dotenv_path = tmp_path / ".hirundo.conf"
    previous_config = (
        "HIRUNDO_API_HOST='https://old.example.com'\nHIRUNDO_API_KEY='old-secret'\n"
    )
    dotenv_path.write_text(previous_config)
    _use_home_config(monkeypatch, dotenv_path)
    monkeypatch.setattr("hirundo.cli.save_api_key_to_keyring", _keyring_unavailable)

    result = CliRunner().invoke(
        app,
        [
            "setup",
            "--api-key",
            "new-secret",
            "--api-host",
            "https://new.example.com",
            "--key-storage",
            "keyring",
        ],
    )

    assert result.exit_code == 2
    assert "No usable operating-system keyring" in " ".join(result.output.split())
    assert dotenv_path.read_text() == previous_config


def test_setup_removes_new_host_when_api_key_cannot_be_saved(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    dotenv_path = tmp_path / ".hirundo.conf"
    dotenv_path.write_text("HIRUNDO_API_KEY='old-secret'\n")
    _use_home_config(monkeypatch, dotenv_path)
    monkeypatch.setattr("hirundo.cli.save_api_key_to_keyring", _keyring_unavailable)

    result = CliRunner().invoke(
        app,
        [
            "setup",
            "--api-key",
            "new-secret",
            "--api-host",
            "https://new.example.com",
            "--key-storage",
            "keyring",
        ],
    )

    assert result.exit_code == 2
    assert dotenv_values(dotenv_path) == {"HIRUNDO_API_KEY": "old-secret"}


def test_setup_restores_previous_host_when_interrupted_while_saving_api_key(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    dotenv_path = tmp_path / ".hirundo.conf"
    previous_config = (
        "HIRUNDO_API_HOST='https://old.example.com'\nHIRUNDO_API_KEY='old-secret'\n"
    )
    dotenv_path.write_text(previous_config)
    _use_home_config(monkeypatch, dotenv_path)

    def interrupt(api_host: str, api_key: str) -> str:
        raise KeyboardInterrupt

    monkeypatch.setattr("hirundo.cli.save_api_key_to_keyring", interrupt)

    with pytest.raises(KeyboardInterrupt):
        setup("new-secret", "https://new.example.com", KeyStorage.KEYRING)

    assert dotenv_path.read_text() == previous_config


def test_setup_keeps_variable_reference_in_previous_host_when_key_save_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    dotenv_path = tmp_path / ".hirundo.conf"
    dotenv_path.write_text("HIRUNDO_API_HOST=https://${DEPLOY_HOST}\n")
    monkeypatch.setenv("DEPLOY_HOST", "deploy.example.com")
    _use_home_config(monkeypatch, dotenv_path)
    monkeypatch.setattr("hirundo.cli.save_api_key_to_keyring", _keyring_unavailable)

    with pytest.raises(typer.BadParameter, match="No usable operating-system keyring"):
        setup("new-secret", "https://new.example.com", KeyStorage.KEYRING)

    assert dotenv_values(dotenv_path, interpolate=False) == {
        "HIRUNDO_API_HOST": "https://${DEPLOY_HOST}"
    }
    assert dotenv_values(dotenv_path) == {
        "HIRUNDO_API_HOST": "https://deploy.example.com"
    }


def test_setup_keeps_host_saved_by_another_setup_when_api_key_cannot_be_saved(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    dotenv_path = tmp_path / ".hirundo.conf"
    dotenv_path.write_text("HIRUNDO_API_HOST='https://old.example.com'\n")
    _use_home_config(monkeypatch, dotenv_path)
    other_setup = {
        "HIRUNDO_API_HOST": "https://other.example.com",
        "HIRUNDO_API_KEY": "other-secret",
    }

    def finish_other_setup_and_fail(api_host: str, api_key: str) -> str:
        for var_name, var_value in other_setup.items():
            _upsert_env(dotenv_path, var_name, var_value)
        raise KeyringUnavailableError

    monkeypatch.setattr(
        "hirundo.cli.save_api_key_to_keyring", finish_other_setup_and_fail
    )

    with pytest.raises(typer.BadParameter, match="No usable operating-system keyring"):
        setup("new-secret", "https://new.example.com", KeyStorage.KEYRING)

    assert dotenv_values(dotenv_path) == other_setup


def test_setup_reports_failed_host_restore_and_keeps_api_key_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    dotenv_path = tmp_path / ".hirundo.conf"
    dotenv_path.write_text(
        "HIRUNDO_API_HOST='https://old.example.com'\nHIRUNDO_API_KEY='old-secret'\n"
    )
    _use_home_config(monkeypatch, dotenv_path)
    errors: list[str] = []
    monkeypatch.setattr("hirundo.cli.error", errors.append)

    def lock_config_and_fail(api_host: str, api_key: str) -> str:
        (tmp_path / "..hirundo.conf.hirundo.lock").touch()
        raise KeyringUnavailableError

    monkeypatch.setattr("hirundo.cli.save_api_key_to_keyring", lock_config_and_fail)

    with pytest.raises(typer.BadParameter, match="No usable operating-system keyring"):
        setup("new-secret", "https://new.example.com", KeyStorage.KEYRING)

    assert len(errors) == 1
    assert "hirundo setup" in errors[0]
    assert dotenv_values(dotenv_path) == {
        "HIRUNDO_API_HOST": "https://new.example.com",
        "HIRUNDO_API_KEY": "old-secret",
    }


def test_setup_keeps_previous_key_when_api_host_cannot_be_saved(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    dotenv_path = tmp_path / ".hirundo.conf"
    previous_config = (
        "HIRUNDO_API_HOST='https://old.example.com'\nHIRUNDO_API_KEY='old-secret'\n"
    )
    dotenv_path.write_text(previous_config)
    (tmp_path / "..hirundo.conf.hirundo.lock").touch()
    _use_home_config(monkeypatch, dotenv_path)
    saved_keys: list[str] = []

    def save_api_key_to_keyring(api_host: str, api_key: str) -> str:
        saved_keys.append(api_key)
        return "TestKeyring"

    monkeypatch.setattr("hirundo.cli.save_api_key_to_keyring", save_api_key_to_keyring)

    result = CliRunner().invoke(
        app,
        [
            "setup",
            "--api-key",
            "new-secret",
            "--api-host",
            "https://new.example.com",
            "--key-storage",
            "keyring",
        ],
    )

    assert isinstance(result.exception, RuntimeError)
    assert "already being updated" in str(result.exception)
    assert saved_keys == []
    assert dotenv_path.read_text() == previous_config


@pytest.mark.parametrize(
    ("api_host", "expected_message"),
    [
        ("https://user:secret@example.com", "must not contain user credentials"),
        ("https://example.com:not-a-port", "invalid port"),
    ],
)
def test_change_remote_rejects_invalid_host_without_traceback(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    api_host: str,
    expected_message: str,
) -> None:
    dotenv_path = tmp_path / ".hirundo.conf"
    _use_home_config(monkeypatch, dotenv_path)

    result = CliRunner().invoke(app, ["change-remote", "--api-host", api_host])

    assert result.exit_code == 2
    assert result.exception is None or isinstance(result.exception, SystemExit)
    assert expected_message in " ".join(result.output.split())
    assert not dotenv_path.exists()


def test_save_api_key_auto_fallback_removes_stale_keyring_value(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    dotenv_path = tmp_path / ".hirundo.conf"
    location = EnvLocation.HOME
    keyring_entries = {"https://api.hirundo.io": "old-secret"}

    def delete_from_keyring(api_host: str) -> bool:
        return keyring_entries.pop(api_host, None) is not None

    monkeypatch.setattr(location, "_value_", dotenv_path)
    monkeypatch.setattr("hirundo.cli.load_api_key_from_keyring", keyring_entries.get)
    monkeypatch.setattr("hirundo.cli.save_api_key_to_keyring", _keyring_unavailable)
    monkeypatch.setattr("hirundo.cli.delete_api_key_from_keyring", delete_from_keyring)

    _save_api_key("new-secret", "https://api.hirundo.io", KeyStorage.AUTO, location)

    assert keyring_entries == {}
    assert dotenv_values(dotenv_path)["HIRUNDO_API_KEY"] == "new-secret"


@pytest.mark.parametrize("key_storage", [KeyStorage.AUTO, KeyStorage.FILE])
def test_save_api_key_restores_keyring_value_when_file_write_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, key_storage: KeyStorage
) -> None:
    dotenv_path = tmp_path / ".hirundo.conf"
    (tmp_path / "..hirundo.conf.hirundo.lock").touch()
    location = EnvLocation.HOME
    keyring_entries = {"https://api.hirundo.io": "old-secret"}

    def save_to_keyring(api_host: str, api_key: str) -> str:
        if key_storage is KeyStorage.AUTO and api_key == "new-secret":
            raise KeyringUnavailableError
        keyring_entries[api_host] = api_key
        return "TestKeyring"

    def delete_from_keyring(api_host: str) -> bool:
        return keyring_entries.pop(api_host, None) is not None

    monkeypatch.setattr(location, "_value_", dotenv_path)
    monkeypatch.setattr("hirundo.cli.load_api_key_from_keyring", keyring_entries.get)
    monkeypatch.setattr("hirundo.cli.save_api_key_to_keyring", save_to_keyring)
    monkeypatch.setattr("hirundo.cli.delete_api_key_from_keyring", delete_from_keyring)

    with pytest.raises(RuntimeError, match="already being updated"):
        _save_api_key("new-secret", "https://api.hirundo.io", key_storage, location)

    assert keyring_entries == {"https://api.hirundo.io": "old-secret"}
    assert not dotenv_path.exists()


def test_save_api_key_keeps_keyring_value_saved_by_another_run_on_file_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    dotenv_path = tmp_path / ".hirundo.conf"
    (tmp_path / "..hirundo.conf.hirundo.lock").touch()
    location = EnvLocation.HOME
    api_host = "https://api.hirundo.io"
    keyring_entries = {api_host: "old-secret"}

    def save_to_keyring(api_host: str, api_key: str) -> str:
        keyring_entries[api_host] = api_key
        return "TestKeyring"

    def delete_then_other_run_saves(api_host: str) -> bool:
        deleted = keyring_entries.pop(api_host, None) is not None
        save_to_keyring(api_host, "other-secret")
        return deleted

    monkeypatch.setattr(location, "_value_", dotenv_path)
    monkeypatch.setattr("hirundo.cli.load_api_key_from_keyring", keyring_entries.get)
    monkeypatch.setattr("hirundo.cli.save_api_key_to_keyring", save_to_keyring)
    monkeypatch.setattr(
        "hirundo.cli.delete_api_key_from_keyring", delete_then_other_run_saves
    )

    with pytest.raises(RuntimeError, match="already being updated"):
        _save_api_key("new-secret", api_host, KeyStorage.FILE, location)

    assert keyring_entries == {api_host: "other-secret"}


@pytest.mark.parametrize("key_storage", [KeyStorage.AUTO, KeyStorage.FILE])
def test_save_api_key_reports_lost_keyring_value_and_keeps_file_write_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, key_storage: KeyStorage
) -> None:
    dotenv_path = tmp_path / ".hirundo.conf"
    (tmp_path / "..hirundo.conf.hirundo.lock").touch()
    location = EnvLocation.HOME
    errors: list[str] = []
    keyring_entries = {"https://api.hirundo.io": "old-secret"}

    def delete_from_keyring(api_host: str) -> bool:
        return keyring_entries.pop(api_host, None) is not None

    monkeypatch.setattr(location, "_value_", dotenv_path)
    monkeypatch.setattr("hirundo.cli.error", errors.append)
    monkeypatch.setattr("hirundo.cli.load_api_key_from_keyring", keyring_entries.get)
    monkeypatch.setattr("hirundo.cli.delete_api_key_from_keyring", delete_from_keyring)
    monkeypatch.setattr("hirundo.cli.save_api_key_to_keyring", _keyring_unavailable)

    with pytest.raises(RuntimeError, match="already being updated"):
        _save_api_key("new-secret", "https://api.hirundo.io", key_storage, location)

    assert len(errors) == 1
    assert "could not be restored" in errors[0]
    assert "hirundo set-api-key" in errors[0]
    assert not dotenv_path.exists()
