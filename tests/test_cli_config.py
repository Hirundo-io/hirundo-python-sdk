import json
import os
import re
import stat
import sys
from pathlib import Path
from typing import TYPE_CHECKING
from unittest.mock import Mock

import pytest
import typer
from dotenv import dotenv_values
from hirundo._credentials import KEYRING_SERVICE, KeyringUnavailableError
from hirundo._env import EnvLocation
from hirundo._hirundo_error import HirundoError
from hirundo.cli import (
    API_HOST,
    KeyStorage,
    _rewrite_env,
    _save_api_key,
    _upsert_env,
    app,
    setup,
)
from hirundo.cli._file_permissions import current_user_sid
from keyring.errors import KeyringLocked, PasswordDeleteError
from typer.testing import CliRunner

if TYPE_CHECKING:
    from ctypes import c_void_p

TrustedBackend = type("Keyring", (), {"priority": 5})
TrustedBackend.__module__ = "keyring.backends.macOS"


class _WindowsAccessControl:
    """Read Windows access-control lists as canonical SDDL text."""

    _SE_FILE_OBJECT = 1
    _DACL_SECURITY_INFORMATION = 0x00000004
    _SDDL_REVISION_1 = 1

    def __init__(self) -> None:
        if sys.platform != "win32":
            raise OSError("Access-control lists are only read on Windows.")

        import ctypes
        from ctypes import wintypes

        self._ctypes = ctypes
        self._wintypes = wintypes
        self._advapi32 = ctypes.WinDLL("advapi32", use_last_error=True)
        self._kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        self._kernel32.LocalFree.restype = wintypes.HLOCAL
        self._kernel32.LocalFree.argtypes = [wintypes.HLOCAL]
        self._advapi32.GetNamedSecurityInfoW.restype = wintypes.DWORD
        self._advapi32.GetNamedSecurityInfoW.argtypes = [
            wintypes.LPCWSTR,
            ctypes.c_int,
            wintypes.DWORD,
            ctypes.POINTER(wintypes.LPVOID),
            ctypes.POINTER(wintypes.LPVOID),
            ctypes.POINTER(wintypes.LPVOID),
            ctypes.POINTER(wintypes.LPVOID),
            ctypes.POINTER(wintypes.LPVOID),
        ]
        self._from_text = (
            self._advapi32.ConvertStringSecurityDescriptorToSecurityDescriptorW
        )
        self._from_text.restype = wintypes.BOOL
        self._from_text.argtypes = [
            wintypes.LPCWSTR,
            wintypes.DWORD,
            ctypes.POINTER(wintypes.LPVOID),
            ctypes.POINTER(wintypes.ULONG),
        ]
        self._to_text = (
            self._advapi32.ConvertSecurityDescriptorToStringSecurityDescriptorW
        )
        self._to_text.restype = wintypes.BOOL
        self._to_text.argtypes = [
            wintypes.LPVOID,
            wintypes.DWORD,
            wintypes.DWORD,
            ctypes.POINTER(wintypes.LPWSTR),
            ctypes.POINTER(wintypes.ULONG),
        ]

    def of_file(self, path: Path) -> str:
        """Return a file's access-control list."""
        security_descriptor = self._wintypes.LPVOID()
        status = self._advapi32.GetNamedSecurityInfoW(
            str(path),
            self._SE_FILE_OBJECT,
            self._DACL_SECURITY_INFORMATION,
            None,
            None,
            None,
            None,
            self._ctypes.byref(security_descriptor),
        )
        if status != 0:
            raise self._ctypes.WinError(status)
        return self._describe_and_free(security_descriptor)

    def canonicalize(self, descriptor_text: str) -> str:
        """Return SDDL text as Windows writes it, e.g. with well-known SID aliases."""
        security_descriptor = self._wintypes.LPVOID()
        if not self._from_text(
            descriptor_text,
            self._SDDL_REVISION_1,
            self._ctypes.byref(security_descriptor),
            None,
        ):
            raise self._ctypes.WinError(self._ctypes.get_last_error())
        return self._describe_and_free(security_descriptor)

    def _describe_and_free(self, security_descriptor: "c_void_p") -> str:
        try:
            descriptor_text = self._wintypes.LPWSTR()
            if not self._to_text(
                security_descriptor,
                self._SDDL_REVISION_1,
                self._DACL_SECURITY_INFORMATION,
                self._ctypes.byref(descriptor_text),
                None,
            ):
                raise self._ctypes.WinError(self._ctypes.get_last_error())
            try:
                return str(descriptor_text.value)
            finally:
                self._kernel32.LocalFree(
                    self._ctypes.cast(descriptor_text, self._wintypes.HLOCAL)
                )
        finally:
            self._kernel32.LocalFree(security_descriptor)


def _access_control_entries(descriptor_text: str) -> tuple[str, str]:
    """Split SDDL access-control-list text into its flags and its entries."""
    parsed_text = re.fullmatch(r"D:(?P<flags>[A-Z]*)(?P<entries>.*)", descriptor_text)
    assert parsed_text is not None, descriptor_text
    return parsed_text["flags"], parsed_text["entries"]


def _assert_owner_only(path: Path) -> None:
    if sys.platform != "win32":
        assert stat.S_IMODE(path.stat().st_mode) == 0o600
        return
    # Windows ignores POSIX permission bits, so check the access-control list:
    # protected from inheritance ("P"), with one entry giving the user full access.
    access_control = _WindowsAccessControl()
    flags, entries = _access_control_entries(access_control.of_file(path))
    _, expected_entries = _access_control_entries(
        access_control.canonicalize(f"D:P(A;;FA;;;{current_user_sid()})")
    )
    assert "P" in flags
    assert entries == expected_entries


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


def test_upsert_env_uses_access_control_list_instead_of_mode_on_windows(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    dotenv_path = tmp_path / ".env"
    dotenv_path.write_text("OTHER_SETTING='preserved'\n")
    # On Windows, Python 3.13+ provides os.fchmod, but it fails on a read-only handle.
    fchmod = Mock(side_effect=PermissionError(13, "Access is denied"))
    restrict_on_windows = Mock()
    monkeypatch.setattr(os, "fchmod", fchmod, raising=False)
    monkeypatch.setattr(
        "hirundo.cli._file_permissions._restrict_to_current_user_on_windows",
        restrict_on_windows,
    )
    monkeypatch.setattr(sys, "platform", "win32")

    _upsert_env(dotenv_path, "HIRUNDO_API_KEY", "secret")

    fchmod.assert_not_called()
    # Once on the empty copy before writing, and once after python-dotenv
    # replaced the copy.
    assert restrict_on_windows.call_count == 2
    first_path, second_path = (
        call.args[0] for call in restrict_on_windows.call_args_list
    )
    assert first_path == second_path
    assert first_path.parent == tmp_path
    assert dotenv_values(dotenv_path) == {
        "OTHER_SETTING": "preserved",
        "HIRUNDO_API_KEY": "secret",
    }


def test_rewrite_env_restricts_copy_before_writing_to_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    dotenv_path = tmp_path / ".env"
    dotenv_path.write_text("HIRUNDO_API_KEY='old-secret'\n")
    copy_contents_when_restricted: list[str] = []

    def record_restrict(path: Path) -> None:
        copy_contents_when_restricted.append(path.read_text())

    monkeypatch.setattr("hirundo.cli.restrict_to_owner", record_restrict)

    _upsert_env(dotenv_path, "HIRUNDO_API_KEY", "new-secret")

    assert copy_contents_when_restricted[0] == ""
    assert "new-secret" in copy_contents_when_restricted[-1]


@pytest.mark.skipif(
    sys.platform == "win32",
    reason="Windows cannot delete the copy while it is open, so it cannot be swapped.",
)
def test_rewrite_env_writes_copy_through_open_file_not_its_path(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    dotenv_path = tmp_path / ".env"
    dotenv_path.write_text("HIRUNDO_API_KEY='secret'\n")
    other_file = tmp_path / "other-file"
    other_file.write_text("unrelated\n")
    swapped_paths: list[Path] = []

    def swap_copy_for_symbolic_link(path: Path) -> None:
        if not swapped_paths:
            path.unlink()
            path.symlink_to(other_file)
            swapped_paths.append(path)

    monkeypatch.setattr("hirundo.cli.restrict_to_owner", swap_copy_for_symbolic_link)

    _upsert_env(dotenv_path, "OTHER_SETTING", "value")

    assert swapped_paths
    assert other_file.read_text() == "unrelated\n"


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


def _fail_to_restrict(path: Path) -> None:
    raise OSError(50, "The request is not supported")


def _files_in(folder: Path) -> list[str]:
    return sorted(path.name for path in folder.iterdir())


@pytest.mark.parametrize("var_name", ["HIRUNDO_API_KEY", "API_KEY"])
def test_rewrite_env_does_not_write_api_key_when_permissions_cannot_be_set(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, var_name: str
) -> None:
    dotenv_path = tmp_path / ".env"
    dotenv_path.write_text("OTHER_SETTING='preserved'\n")
    write_key = Mock()
    monkeypatch.setattr("hirundo.cli.restrict_to_owner", _fail_to_restrict)
    monkeypatch.setattr("hirundo.cli.set_key", write_key)

    with pytest.raises(HirundoError, match="was not changed.*not supported"):
        _upsert_env(dotenv_path, var_name, "secret")

    write_key.assert_not_called()
    assert dotenv_path.read_text() == "OTHER_SETTING='preserved'\n"
    assert _files_in(tmp_path) == [".env"]


def test_set_api_key_reports_json_error_when_permissions_cannot_be_set(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    dotenv_path = tmp_path / ".hirundo.conf"
    _use_home_config(monkeypatch, dotenv_path)
    monkeypatch.setattr("hirundo.cli.load_api_key_from_keyring", lambda api_host: None)
    monkeypatch.setattr(
        "hirundo.cli.delete_api_key_from_keyring", lambda api_host: False
    )
    monkeypatch.setattr("hirundo.cli.restrict_to_owner", _fail_to_restrict)

    result = CliRunner().invoke(
        app,
        ["set-api-key", "--api-key", "secret", "--key-storage", "file", "-o", "json"],
    )

    assert result.exit_code == 1, result.output
    assert "Traceback" not in result.output
    assert "was not changed" in json.loads(result.stdout)["error"]
    assert not dotenv_path.exists()


def test_change_remote_updates_file_without_api_key_when_permissions_cannot_be_set(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    dotenv_path = tmp_path / ".hirundo.conf"
    dotenv_path.write_text("HIRUNDO_API_HOST='https://old.example.com'\n")
    _use_home_config(monkeypatch, dotenv_path)
    monkeypatch.setattr("hirundo.cli.restrict_to_owner", _fail_to_restrict)

    result = CliRunner().invoke(
        app, ["change-remote", "--api-host", "https://new.example.com"]
    )

    assert result.exit_code == 0, result.output
    assert "contains no API key" in " ".join(result.output.split())
    assert dotenv_values(dotenv_path) == {"HIRUNDO_API_HOST": "https://new.example.com"}
    assert _files_in(tmp_path) == [".hirundo.conf"]


def test_change_remote_keeps_file_with_api_key_when_permissions_cannot_be_set(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    dotenv_path = tmp_path / ".hirundo.conf"
    previous_config = (
        "HIRUNDO_API_HOST='https://old.example.com'\nHIRUNDO_API_KEY='secret'\n"
    )
    dotenv_path.write_text(previous_config)
    _use_home_config(monkeypatch, dotenv_path)
    edit_copy = Mock()
    monkeypatch.setattr("hirundo.cli.restrict_to_owner", _fail_to_restrict)
    monkeypatch.setattr("hirundo.cli.set_key", edit_copy)

    result = CliRunner().invoke(
        app, ["change-remote", "--api-host", "https://new.example.com"]
    )

    assert result.exit_code == 1, result.output
    assert "Traceback" not in result.output
    assert "would contain your API key" in " ".join(result.output.split())
    # The existing key is never copied into a file others may read.
    edit_copy.assert_not_called()
    assert dotenv_path.read_text() == previous_config
    assert _files_in(tmp_path) == [".hirundo.conf"]


def test_keyring_save_warns_when_older_file_key_cannot_be_removed_privately(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    dotenv_path = tmp_path / ".hirundo.conf"
    previous_config = "HIRUNDO_API_KEY='old-secret'\nOTHER_SETTING='kept'\n"
    dotenv_path.write_text(previous_config)
    location = EnvLocation.HOME
    warnings = _capture_warnings(monkeypatch)
    monkeypatch.setattr(location, "_value_", dotenv_path)
    monkeypatch.setattr(
        "hirundo.cli.save_api_key_to_keyring", Mock(return_value="TestKeyring")
    )
    monkeypatch.setattr("hirundo.cli.restrict_to_owner", _fail_to_restrict)

    assert (
        _save_api_key("new-secret", "https://api.hirundo.io", KeyStorage.AUTO, location)
        == "keyring"
    )

    # Removing the key means first copying it into a file others may read.
    assert dotenv_path.read_text() == previous_config
    assert _files_in(tmp_path) == [".hirundo.conf"]
    assert any("remove the HIRUNDO_API_KEY line" in message for message in warnings)


def test_rewrite_env_rejects_api_key_when_edited_copy_cannot_be_restricted(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    dotenv_path = tmp_path / ".env"
    dotenv_path.write_text("OTHER_SETTING='preserved'\n")
    restrict_calls: list[Path] = []

    def fail_after_edit(path: Path) -> None:
        restrict_calls.append(path)
        if len(restrict_calls) > 1:
            _fail_to_restrict(path)

    monkeypatch.setattr("hirundo.cli.restrict_to_owner", fail_after_edit)

    with pytest.raises(HirundoError, match="was not changed"):
        _upsert_env(dotenv_path, "HIRUNDO_API_KEY", "secret")

    assert len(restrict_calls) == 2
    assert dotenv_path.read_text() == "OTHER_SETTING='preserved'\n"
    assert _files_in(tmp_path) == [".env"]


def test_explicit_file_storage_fails_when_keyring_is_locked(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    dotenv_path = tmp_path / ".hirundo.conf"
    _use_home_config(monkeypatch, dotenv_path)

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

    # A locked keyring may hold an older key that would win over the file.
    assert result.exit_code == 1, result.output
    assert "Traceback" not in result.output
    assert "Unlock the keyring" in " ".join(result.output.split())
    assert not dotenv_path.exists()


@pytest.mark.parametrize("key_storage", [KeyStorage.AUTO, KeyStorage.FILE])
def test_save_api_key_to_file_fails_when_trusted_keyring_cannot_delete_old_key(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, key_storage: KeyStorage
) -> None:
    dotenv_path = tmp_path / ".hirundo.conf"
    location = EnvLocation.HOME
    account = "https://api.hirundo.io"
    passwords = {(KEYRING_SERVICE, account): "old-secret"}

    def refuse_new_password(service: str, account: str, password: str) -> None:
        raise KeyringLocked("Failed to unlock the keyring!")

    def cancel_delete(service: str, account: str) -> None:
        raise PasswordDeleteError("Cancelled by user")

    monkeypatch.setattr(location, "_value_", dotenv_path)
    monkeypatch.setattr(
        "hirundo._credentials.keyring.get_keyring", lambda: TrustedBackend()
    )
    monkeypatch.setattr(
        "hirundo._credentials.keyring.get_password",
        lambda service, account: passwords.get((service, account)),
    )
    monkeypatch.setattr(
        "hirundo._credentials.keyring.set_password", refuse_new_password
    )
    monkeypatch.setattr("hirundo._credentials.keyring.delete_password", cancel_delete)
    warnings = _capture_warnings(monkeypatch)

    with pytest.raises(HirundoError, match="API key was not saved"):
        _save_api_key("new-secret", account, key_storage, location)

    assert passwords == {(KEYRING_SERVICE, account): "old-secret"}
    assert not dotenv_path.exists()
    # The keyring works but is locked, so saying none is usable would contradict
    # the error, which asks to unlock it.
    assert not any("No usable" in message for message in warnings)


def test_save_api_key_auto_reports_file_fallback_after_trusted_keyring_refuses(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    dotenv_path = tmp_path / ".hirundo.conf"
    location = EnvLocation.HOME

    def refuse_new_password(service: str, account: str, password: str) -> None:
        raise KeyringLocked("Failed to unlock the keyring!")

    monkeypatch.setattr(location, "_value_", dotenv_path)
    monkeypatch.setattr(
        "hirundo._credentials.keyring.get_keyring", lambda: TrustedBackend()
    )
    monkeypatch.setattr(
        "hirundo._credentials.keyring.get_password", lambda service, account: None
    )
    monkeypatch.setattr(
        "hirundo._credentials.keyring.set_password", refuse_new_password
    )
    warnings = _capture_warnings(monkeypatch)

    _save_api_key("secret", "https://api.hirundo.io", KeyStorage.AUTO, location)

    assert dotenv_values(dotenv_path)["HIRUNDO_API_KEY"] == "secret"
    assert not any("No usable" in message for message in warnings)
    assert any("keyring did not save the API key" in message for message in warnings)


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
