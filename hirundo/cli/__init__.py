import os
import re
import stat
import sys
import tempfile
from collections.abc import Callable
from enum import StrEnum
from io import StringIO
from pathlib import Path
from typing import Annotated, TypeAlias, cast
from urllib.parse import urlparse

import httpx
import requests
import typer
from dotenv import dotenv_values, set_key, unset_key
from rich.markup import escape

from hirundo._credentials import (
    KeyringDeleteError,
    KeyringUnavailableError,
    delete_api_key_from_keyring,
    load_api_key_from_keyring,
    normalize_api_host,
    save_api_key_to_keyring,
    with_default_scheme,
)
from hirundo._env import API_HOST, EnvLocation, check_api_host
from hirundo._hirundo_error import HirundoError
from hirundo.cli._common import (
    docs,
    error,
    hirundo_epilog,
    make_app,
    print_runs_table,
    success,
    validate_run_id,
    warn,
)
from hirundo.cli._file_permissions import restrict_to_owner
from hirundo.cli.dataset_qa import dataset_qa_app
from hirundo.cli.eval import eval_app
from hirundo.cli.llm import llm_app
from hirundo.cli.unlearning import unlearning_app

_CONFIG_PANEL = "Configuration"
_RUNS_PANEL = "Runs"
_PIPELINES_PANEL = "Pipelines"
_MODELS_PANEL = "Models"

app = make_app(
    "hirundo",
    "Launch and monitor Hirundo data-quality, unlearning, and evaluation runs. "
    "Run `hirundo setup` once to store your API key, then use the eval, "
    "dataset-qa, unlearning, and llm command groups.",
)

app.add_typer(eval_app, name="eval", rich_help_panel=_PIPELINES_PANEL)
app.add_typer(dataset_qa_app, name="dataset-qa", rich_help_panel=_PIPELINES_PANEL)
app.add_typer(unlearning_app, name="unlearning", rich_help_panel=_PIPELINES_PANEL)
app.add_typer(llm_app, name="llm", rich_help_panel=_MODELS_PANEL)


class RunType(StrEnum):
    LLM_UNLEARNING = "llm-unlearning"
    LLM_EVALUATION = "llm-evaluation"
    DATASET_QA = "dataset-qa"
    EXTERNAL_EVALUATION = "external-evaluation"


class KeyStorage(StrEnum):
    """Where to save the API key: keyring with file fallback, keyring, or file."""

    AUTO = "auto"
    KEYRING = "keyring"
    FILE = "file"


def _location_label(saved_to: str) -> str:
    """Return the display name for an environment-file location."""
    return "~/.hirundo.conf" if saved_to == EnvLocation.HOME.name else ".env"


def _validate_env_value(var_name: str, var_value: str) -> None:
    if re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", var_name) is None:
        raise ValueError(f"Invalid environment variable name: {var_name!r}")
    if any(character in var_value for character in ("\r", "\n", "\0")):
        raise ValueError(f"{var_name} must not contain line breaks or null bytes")


def _read_secure_config(
    dotenv_filepath: str | Path,
) -> tuple[Path, os.stat_result | None, str]:
    dotenv_path = Path(dotenv_filepath).resolve(strict=False)
    open_flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0)
    try:
        file_descriptor = os.open(dotenv_path, open_flags)
    except FileNotFoundError:
        return dotenv_path, None, ""

    try:
        file_status = os.fstat(file_descriptor)
        if not stat.S_ISREG(file_status.st_mode):
            raise ValueError(
                f"Configuration path must be a regular file: {dotenv_path}"
            )
        # Windows has no POSIX permission bits, and its os.fchmod (Python 3.13+)
        # fails on this read-only handle, so only POSIX systems tighten the mode
        # here. On Windows, each rewrite replaces the file with an owner-only copy.
        if sys.platform != "win32":
            os.fchmod(file_descriptor, 0o600)
        with os.fdopen(file_descriptor, encoding="utf-8") as config_file:
            file_descriptor = -1
            contents = config_file.read()
    finally:
        if file_descriptor >= 0:
            os.close(file_descriptor)
    return dotenv_path, file_status, contents


def _rewrite_env(
    dotenv_filepath: str | Path,
    mutation: Callable[[Path], None],
) -> None:
    unresolved_path = Path(dotenv_filepath)
    dotenv_path = unresolved_path.resolve(strict=False)
    lock_path = dotenv_path.with_name(f".{dotenv_path.name}.hirundo.lock")
    try:
        lock_descriptor = os.open(
            lock_path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600
        )
    except FileExistsError:
        raise RuntimeError(
            f"Configuration file is already being updated: {dotenv_path}"
        ) from None
    temporary_path: Path | None = None
    try:
        os.close(lock_descriptor)
        dotenv_path, original_status, contents = _read_secure_config(dotenv_path)
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            delete=False,
            prefix=".hirundo-",
            dir=dotenv_path.parent,
        ) as temporary_file:
            temporary_file.write(contents)
            temporary_path = Path(temporary_file.name)
        mutation(temporary_path)
        # The mutation may replace the file, so restrict the version that is kept.
        restrict_to_owner(temporary_path)
        _, current_status, current_contents = _read_secure_config(dotenv_path)
        if (
            (original_status is None) != (current_status is None)
            or (original_status is not None and current_status is not None)
            and (
                current_status.st_dev != original_status.st_dev
                or current_status.st_ino != original_status.st_ino
            )
            or current_contents != contents
        ):
            raise RuntimeError(
                f"Configuration file changed while updating it: {dotenv_path}"
            )

        os.replace(temporary_path, dotenv_path)
        temporary_path = None
    finally:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)
        lock_path.unlink(missing_ok=True)


def _upsert_env(dotenv_filepath: str | Path, var_name: str, var_value: str) -> None:
    """Add or replace an environment variable in a private dotenv file."""
    _validate_env_value(var_name, var_value)

    def set_value(temporary_path: Path) -> None:
        set_key(temporary_path, var_name, var_value, quote_mode="always")

    _rewrite_env(dotenv_filepath, set_value)


def _preferred_env_location() -> EnvLocation:
    # Re-use a local `.env` if present, otherwise fall back to `~/.hirundo.conf`.
    return (
        EnvLocation.DOTENV
        if os.path.exists(EnvLocation.DOTENV.value)
        else EnvLocation.HOME
    )


def upsert_env(
    var_name: str, var_value: str, location: EnvLocation | None = None
) -> str:
    """Add or replace a variable in the SDK's private configuration file.

    Args:
        var_name: Name of the environment variable to set.
        var_value: Value to store.
        location: File to update. Defaults to `.env` when it exists, otherwise
            `~/.hirundo.conf`.

    Returns:
        The name of the `EnvLocation` that was updated.
    """
    location = location or _preferred_env_location()
    _upsert_env(location.value, var_name, var_value)
    return location.name


def _remove_env_key(dotenv_filepath: str | Path, var_name: str) -> None:
    dotenv_path, _, contents = _read_secure_config(dotenv_filepath)
    if var_name not in dotenv_values(stream=StringIO(contents)):
        return

    def remove_value(temporary_path: Path) -> None:
        unset_key(temporary_path, var_name)

    _rewrite_env(dotenv_path, remove_value)


# Shared option definitions reused across set-api-key, change-remote, and setup.
_API_KEY_OPTION: TypeAlias = Annotated[
    str,
    typer.Option(
        prompt="Please enter the API key value",
        hide_input=True,
        help=""
        if docs
        else (
            f"Visit '{API_HOST}/api-key' to generate your API key."
            if API_HOST
            else "Generate your API key in the Hirundo web interface."
        ),
    ),
]

_KEY_STORAGE_OPTION: TypeAlias = Annotated[
    KeyStorage,
    typer.Option(
        "--key-storage",
        help=(
            "Where to persist the API key. 'auto' prefers the operating-system "
            "keyring and falls back to a private configuration file."
        ),
    ),
]

# TODO: Change to HttpUrl when https://github.com/tiangolo/typer/pull/723 is merged
_API_HOST_OPTION: TypeAlias = Annotated[
    str,
    typer.Option(
        prompt="Please enter the API server address",
        help=""
        if docs
        else (
            f"Current API server address: '{API_HOST}'. "
            if API_HOST
            else "The current API server address is invalid. "
        )
        + "This is the same address where you access the Hirundo web interface.",
    ),
]


def fix_api_host(api_host: str) -> str:
    """Normalize an API server address, warning about the parts that were changed.

    Args:
        api_host: API server address entered by the user.

    Returns:
        The canonical HTTP or HTTPS origin of the API server.

    Raises:
        typer.BadParameter: The address is not a valid HTTP or HTTPS origin.
    """
    api_url = with_default_scheme(api_host)
    try:
        normalized_api_host = normalize_api_host(api_url)
    except ValueError as validation_error:
        raise typer.BadParameter(
            str(validation_error), param_hint="'--api-host'"
        ) from None
    if api_url != api_host.strip():
        warn("API host must start with 'http://' or 'https://'. Added 'https://'.")
    if urlparse(api_url).path not in {"", "/"}:
        warn("API host should not contain a path. Removing it.")
    return normalized_api_host


def _save_api_key_to_file(
    api_key: str, api_host: str, env_location: EnvLocation | None = None
) -> None:
    # A keyring key takes precedence over the file, so it must be removed before
    # the file key is reported as active, and restored if the file write fails,
    # unless another run saved a keyring key meanwhile.
    previous_api_key = load_api_key_from_keyring(api_host)
    try:
        delete_api_key_from_keyring(api_host)
        keyring_checked = True
    except KeyringUnavailableError:
        keyring_checked = False
    except KeyringDeleteError as delete_error:
        raise HirundoError(
            "The API key was not saved: the operating-system keyring may hold an "
            "older API key that would be used instead, and it could not be "
            "removed. Unlock the keyring and try again, or set HIRUNDO_API_KEY "
            "in the environment."
        ) from delete_error
    try:
        saved_to = upsert_env("HIRUNDO_API_KEY", api_key, env_location)
    except Exception:
        if previous_api_key is not None and load_api_key_from_keyring(api_host) is None:
            try:
                save_api_key_to_keyring(api_host, previous_api_key)
            except KeyringUnavailableError:
                error(
                    "The previous API key was removed from the operating-system "
                    "keyring and could not be restored. Run `hirundo set-api-key` "
                    "again to save your API key."
                )
        raise
    location = _location_label(saved_to)
    success(f"API key saved to [bold]{location}[/bold].")
    warn(f"Keep [bold]{location}[/bold] private; it contains your secret API key.")
    if not keyring_checked:
        warn(
            "Could not check the operating-system keyring for an older API key. "
            f"If one is stored there, it is used instead of [bold]{location}[/bold] "
            "whenever the keyring is available. To remove it, run `hirundo "
            "set-api-key --key-storage file` where the keyring works."
        )


def _save_api_key(
    api_key: str,
    api_host: str,
    key_storage: KeyStorage,
    env_location: EnvLocation | None = None,
) -> None:
    if key_storage is not KeyStorage.FILE:
        try:
            backend_name = save_api_key_to_keyring(api_host, api_key)
        except KeyringUnavailableError:
            if key_storage is KeyStorage.KEYRING:
                raise typer.BadParameter(
                    "No usable operating-system keyring is available. Use "
                    "HIRUNDO_API_KEY for non-interactive environments or select "
                    "--key-storage file."
                ) from None
            warn(
                "No usable operating-system keyring is available; falling back "
                "to a private configuration file. For CI, containers, SSH "
                "sessions, and headless servers, prefer HIRUNDO_API_KEY."
            )
        else:
            location = env_location or _preferred_env_location()
            _remove_env_key(location.value, "HIRUNDO_API_KEY")
            success(
                "API key saved to the operating-system keyring "
                f"([bold]{backend_name}[/bold])."
            )
            return

    _save_api_key_to_file(api_key, api_host, env_location)


def _report_api_host_saved(saved_to: str) -> None:
    success(f"API host saved to [bold]{_location_label(saved_to)}[/bold].")


def _save_api_host(api_host: str, env_location: EnvLocation | None = None) -> None:
    _report_api_host_saved(upsert_env("HIRUNDO_API_HOST", api_host, env_location))


def _read_env_value(env_location: EnvLocation, var_name: str) -> str | None:
    _, _, contents = _read_secure_config(env_location.value)
    return dotenv_values(stream=StringIO(contents), interpolate=False).get(var_name)


def _restore_env_value(
    env_location: EnvLocation, var_name: str, previous_value: str | None
) -> None:
    if previous_value is None:
        _remove_env_key(env_location.value, var_name)
    else:
        _upsert_env(env_location.value, var_name, previous_value)


@app.command("set-api-key", epilog=hirundo_epilog, rich_help_panel=_CONFIG_PANEL)
def setup_api_key(
    api_key: _API_KEY_OPTION,
    key_storage: _KEY_STORAGE_OPTION = KeyStorage.AUTO,
):
    """
    Save the API key for the Hirundo SDK.

    The key is stored in the operating-system keyring when one is available.
    Headless environments fall back to a private configuration file.
    """
    check_api_host()
    _save_api_key(api_key, API_HOST, key_storage)


@app.command("change-remote", epilog=hirundo_epilog, rich_help_panel=_CONFIG_PANEL)
def change_api_remote(api_host: _API_HOST_OPTION):
    """
    Change the API server address (same URL as the Hirundo web interface).
    """
    _save_api_host(fix_api_host(api_host))


@app.command("setup", epilog=hirundo_epilog, rich_help_panel=_CONFIG_PANEL)
def setup(
    api_key: _API_KEY_OPTION,
    api_host: _API_HOST_OPTION,
    key_storage: _KEY_STORAGE_OPTION = KeyStorage.AUTO,
):
    """
    Setup the Hirundo Python SDK.
    """
    _validate_env_value("HIRUNDO_API_HOST", api_host)
    _validate_env_value("HIRUNDO_API_KEY", api_key)
    normalized_api_host = fix_api_host(api_host)
    env_location = _preferred_env_location()
    # Save the host first, so a failed host write leaves the old setup untouched,
    # and put the old host back if the key then cannot be saved for any reason,
    # including Ctrl+C, so the new host is not left paired with the old key.
    # The old host is only put back while the file still holds this run's host,
    # so a setup that finished meanwhile keeps its host next to its key.
    previous_api_host = _read_env_value(env_location, "HIRUNDO_API_HOST")
    saved_to = upsert_env("HIRUNDO_API_HOST", normalized_api_host, env_location)
    try:
        _save_api_key(api_key, normalized_api_host, key_storage, env_location)
    except BaseException:
        try:
            if _read_env_value(env_location, "HIRUNDO_API_HOST") == normalized_api_host:
                _restore_env_value(env_location, "HIRUNDO_API_HOST", previous_api_host)
        except Exception:
            error(
                "The API key could not be saved, and the previous API host could "
                f"not be restored. The API host is now {normalized_api_host}, but "
                "the old API key may still be saved. Run `hirundo setup` again."
            )
        raise
    _report_api_host_saved(saved_to)


@app.command("check-run", epilog=hirundo_epilog, rich_help_panel=_RUNS_PANEL)
def check_run(
    run_id: str,
    run_type: Annotated[
        RunType,
        typer.Option("--run-type", "-t", help="Type of run to check."),
    ] = RunType.LLM_UNLEARNING,
):
    """
    Check the status of a run.
    """
    validated_run_id = (
        run_id if run_type is RunType.EXTERNAL_EVALUATION else validate_run_id(run_id)
    )
    if run_type is RunType.LLM_UNLEARNING:
        from hirundo.unlearning_llm import LlmUnlearningRun

        print(LlmUnlearningRun.check_run_by_id(validated_run_id))
    elif run_type is RunType.LLM_EVALUATION:
        from hirundo.llm_behavior_eval import LlmBehaviorEval

        results = LlmBehaviorEval.check_run_by_id(validated_run_id)
        if results is not None:
            print(f"Run results saved to {results.cached_zip_path}")
    elif run_type is RunType.EXTERNAL_EVALUATION:
        from hirundo.external_eval import ExternalEval

        results = ExternalEval.check_run_by_id(validated_run_id)
        if results is not None:
            print(f"Run results saved to {results.cached_zip_path}")
    else:
        from hirundo.dataset_qa import QADataset

        results = QADataset.check_run_by_id(validated_run_id)
        if results is not None:
            print(f"Run results saved to {results.cached_zip_path}")


@app.command("list-runs", epilog=hirundo_epilog, rich_help_panel=_RUNS_PANEL)
def list_runs(
    run_type: Annotated[
        RunType,
        typer.Option("--run-type", "-t", help="Type of runs to list."),
    ] = RunType.LLM_UNLEARNING,
):
    """
    List all runs available.
    """
    if run_type is RunType.LLM_UNLEARNING:
        from hirundo.unlearning_llm import LlmUnlearningRun

        runs = LlmUnlearningRun.list()
    elif run_type is RunType.LLM_EVALUATION:
        from hirundo.llm_behavior_eval import LlmBehaviorEval

        runs = LlmBehaviorEval.list_runs()
    elif run_type is RunType.DATASET_QA:
        from hirundo.dataset_qa import QADataset

        runs = QADataset.list_runs()
    else:
        from hirundo.llm_behavior_eval import EvalFramework, LlmBehaviorEval

        runs = [
            run
            for run in LlmBehaviorEval.list_runs()
            if run.framework is EvalFramework.INSPECT_EVALS
        ]

    columns = ("Name", "Run ID", "Status", "Created At")
    rows = []
    for run_record in runs:
        row = (
            str(run_record.name),
            str(run_record.run_id),
            str(run_record.status),
            run_record.created_at.isoformat(),
        )
        if run_type is RunType.DATASET_QA:
            from hirundo.dataset_qa import DataQARunOut

            dataset_qa_run = cast("DataQARunOut", run_record)
            if hasattr(dataset_qa_run, "run_args") and dataset_qa_run.run_args:
                row += (dataset_qa_run.run_args.model_dump_json(),)
            else:
                row += ("",)
        rows.append(row)

    if run_type is RunType.DATASET_QA:
        columns += ("Run Args",)
    print_runs_table("Runs:", columns, rows)


_HTTP_ERROR_HINTS = {
    401: "Check your API key: run `hirundo setup` or set HIRUNDO_API_KEY.",
    403: "Your API key does not have access to this resource.",
    404: "Check the run ID, and that this API host offers this feature "
    "(`hirundo change-remote` switches hosts).",
}


def _describe_http_error(http_error: requests.HTTPError) -> str:
    response = http_error.response
    hint = _HTTP_ERROR_HINTS.get(response.status_code) if response is not None else None
    return f"{http_error}. {hint}" if hint else str(http_error)


def main() -> None:
    """Run the CLI, showing setup, API, and run errors as one line, not a traceback."""
    try:
        app()
    except HirundoError as sdk_error:
        message = str(sdk_error)
    except requests.HTTPError as http_error:
        message = _describe_http_error(http_error)
    except (requests.ConnectionError, httpx.TransportError):
        message = (
            f"Could not reach the Hirundo API host {API_HOST}. Check your network "
            "connection, or switch hosts with `hirundo change-remote`."
        )
    else:
        return
    error(escape(message))
    raise SystemExit(1) from None


typer_click_object = typer.main.get_command(app)
