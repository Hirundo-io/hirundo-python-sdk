import json
import re
import sys
from collections.abc import Callable, Sequence
from contextlib import redirect_stdout
from datetime import datetime
from enum import Enum, StrEnum
from io import StringIO
from typing import Annotated, Any, NoReturn, Protocol, Self, TypeAlias, TypeVar

import httpx
import requests
import typer
from pydantic import BaseModel, JsonValue
from rich import box
from rich.console import Console
from rich.markup import escape
from rich.table import Table
from typer import _click as click
from typer.core import TyperGroup

from hirundo._env import API_HOST
from hirundo._hirundo_error import HirundoError

_RUN_ID_RE = re.compile(r"^[a-zA-Z0-9_-]+$")
_RunResult = TypeVar("_RunResult")

docs = "sphinx" in sys.modules
hirundo_epilog = (
    None
    if docs
    else "Made with ❤️ by Hirundo. Visit https://www.hirundo.io for more information."
)

# Results go to stdout in text mode; in JSON mode stdout is reserved for the
# machine-readable document, so results move to stderr too.
console = Console()
# Warnings and errors go to stderr, so redirected output holds only results.
error_console = Console(stderr=True)


class OutputFormat(StrEnum):
    text = "text"
    json = "json"


_output_format = OutputFormat.text


def set_output_format(output_format: OutputFormat) -> None:
    global _output_format
    _output_format = output_format


def is_json() -> bool:
    return _output_format is OutputFormat.json


OutputOption: TypeAlias = Annotated[
    OutputFormat,
    typer.Option(
        "--output",
        "-o",
        help="Output format. Use 'json' for machine-readable output.",
    ),
]


def _human_console() -> Console:
    """Where human-facing results go: stderr in JSON mode, else stdout."""
    return error_console if is_json() else console


def emit_json(data: Any) -> None:
    """Write a single machine-readable JSON document to stdout."""
    json.dump(data, sys.stdout, default=str, indent=2)
    sys.stdout.write("\n")


def emit_if_json(data: Any) -> None:
    """Emit ``data`` as JSON only in JSON mode (no-op in text mode)."""
    if is_json():
        emit_json(data)


def success(message: str) -> None:
    """Print a success message in green."""
    _human_console().print(f"[green]{message}[/green]")


def info(message: str) -> None:
    """Print a plain informational message."""
    _human_console().print(message)


def warn(message: str) -> None:
    """Print a warning message in yellow to stderr."""
    error_console.print(f"[yellow]{message}[/yellow]")


def error(message: str) -> None:
    """Print an error message in red to stderr."""
    error_console.print(f"[red]{message}[/red]")


class CliInputError(ValueError):
    """A problem with the user's input or configuration, shown without a traceback."""


class ErrorPayload(BaseModel):
    """The JSON document a failed command writes to stdout."""

    error: str
    run_id: str | None = None


_launched_run_id: str | None = None


def _set_launched_run_id(run_id: str | None) -> None:
    """Remember the run this command launched, so a later error can name it."""
    global _launched_run_id
    _launched_run_id = run_id


def _emit_error(message: str) -> None:
    """Report an error as JSON on stdout (JSON mode) or red on stderr (text).

    In JSON mode the document also holds the ID of the run this command
    launched, if any, so a script can check that run instead of launching
    another one.
    """
    if is_json():
        error_payload = ErrorPayload(error=message, run_id=_launched_run_id)
        emit_json(error_payload.model_dump(exclude_none=True))
    else:
        error(escape(message))


def fail(message: str) -> NoReturn:
    """Report an error and exit with code 1."""
    _emit_error(message)
    raise typer.Exit(code=1)


ArchivedOption: TypeAlias = Annotated[
    bool,
    typer.Option(
        "--archived/--no-archived", help="Show archived runs instead of active ones."
    ),
]

WaitOption: TypeAlias = Annotated[
    bool,
    typer.Option(
        "--wait/--no-wait", help="Wait for the run to complete and stream progress."
    ),
]


_HTTP_ERROR_HINTS = {
    401: "Check your API key: run `hirundo setup` or set HIRUNDO_API_KEY.",
    403: "Your API key does not have access to this resource.",
    404: "Check the run ID, and that this API host offers this feature "
    "(`hirundo change-remote` switches hosts).",
}


def _describe_http_error(http_error: requests.HTTPError) -> str:
    """Describe an HTTP error from the API, with a hint for common statuses.

    JSON output names only the status: the API's reason and the request URL
    can hold input values, and scripts often log the document.

    Args:
        http_error: Error raised for an unsuccessful API response.

    Returns:
        A one-line message for the user.
    """
    response = http_error.response
    status_code = None if response is None else response.status_code
    if not is_json():
        summary = str(http_error)
    elif status_code is None:
        summary = "HTTP request failed"
    else:
        summary = f"HTTP request failed with status {status_code}"
    hint = None if status_code is None else _HTTP_ERROR_HINTS.get(status_code)
    return f"{summary}. {hint}" if hint else f"{summary}."


def _missing_json_prompt_value(arguments: Sequence[str]) -> str | None:
    """Return an error when JSON mode would otherwise start an interactive prompt.

    Args:
        arguments: Command-line arguments being prepared for Click validation.

    Returns:
        An error message when a prompted value is missing, otherwise ``None``.
    """
    prompted_options = {
        "set-api-key": {"--api-key"},
        "change-remote": {"--api-host"},
        "setup": {"--api-key", "--api-host"},
    }
    if not arguments or arguments[0] not in prompted_options:
        return None
    provided: set[str] = set()
    argument_index = 1
    while argument_index < len(arguments):
        argument = arguments[argument_index]
        option_name, separator, option_value = argument.partition("=")
        if option_name in prompted_options[arguments[0]]:
            if separator and option_value:
                provided.add(option_name)
            elif (
                not separator
                and argument_index + 1 < len(arguments)
                and not arguments[argument_index + 1].startswith("-")
            ):
                provided.add(option_name)
                argument_index += 1
        elif argument in {"--output", "-o", "--key-storage"}:
            argument_index += 1
        argument_index += 1
    if not prompted_options[arguments[0]].issubset(provided):
        return f"Missing required value for {arguments[0]} in JSON mode."
    return None


class HirundoCliGroup(TyperGroup):
    """Typer group that turns SDK errors into clean CLI output + exit code 1."""

    def main(
        self,
        args: Sequence[str] | None = None,
        prog_name: str | None = None,
        complete_var: str | None = None,
        standalone_mode: bool = True,
        windows_expand_args: bool = True,
        **extra: Any,
    ) -> Any:
        """Run the CLI with JSON-aware handling for parsing failures.

        Args:
            args: Command-line arguments, or ``sys.argv[1:]`` when omitted.
            prog_name: Program name shown in usage and error messages.
            complete_var: Environment variable used for shell completion.
            standalone_mode: Whether exits should raise ``SystemExit``.
            windows_expand_args: Whether to expand glob and user-path arguments on
                Windows.
            **extra: Additional context settings forwarded to Typer.

        Returns:
            The command callback result, or an exit code when JSON-mode execution
            fails with ``standalone_mode=False``.
        """
        arguments = list(sys.argv[1:] if args is None else args)
        output_format = self._detect_output_format(arguments)
        set_output_format(output_format)
        _set_launched_run_id(None)
        if output_format is not OutputFormat.json:
            return super().main(
                args=args,
                prog_name=prog_name,
                complete_var=complete_var,
                standalone_mode=standalone_mode,
                windows_expand_args=windows_expand_args,
                **extra,
            )

        try:
            if self._handle_json_preflight(
                arguments,
                args,
                prog_name,
                complete_var,
                windows_expand_args,
                extra,
            ):
                return None

            result = super().main(
                args=args,
                prog_name=prog_name,
                complete_var=complete_var,
                standalone_mode=False,
                windows_expand_args=windows_expand_args,
                **extra,
            )
            if isinstance(result, int) and result != 0:
                if standalone_mode:
                    raise SystemExit(result)
                return result
            return result
        except click.ClickException as error_value:
            _emit_error(error_value.format_message())
            if standalone_mode:
                raise SystemExit(error_value.exit_code) from error_value
            return error_value.exit_code
        except click.exceptions.Exit as exit_value:
            if standalone_mode:
                raise SystemExit(exit_value.exit_code) from exit_value
            return exit_value.exit_code

    def _handle_json_preflight(
        self,
        arguments: Sequence[str],
        args: Sequence[str] | None,
        prog_name: str | None,
        complete_var: str | None,
        windows_expand_args: bool,
        extra: dict[str, Any],
    ) -> bool:
        """Handle JSON-mode cases that must finish before Click parses arguments.

        Help is written as a ``{"help": ...}`` document, and a command that would
        prompt for a missing value fails instead of waiting for input.

        Args:
            arguments: Command-line arguments given to this group.
            args: Arguments to forward to Click, as given to ``main``.
            prog_name: Program name shown in usage and error messages.
            complete_var: Environment variable used for shell completion.
            windows_expand_args: Whether to expand glob and user-path arguments on
                Windows.
            extra: Additional context settings forwarded to Typer.

        Returns:
            ``True`` when help was already written and the command must stop,
            ``False`` when the command should run.

        Raises:
            click.exceptions.UsageError: A value the command would prompt for
                is missing.
        """
        if any(argument in {"--help", "-h"} for argument in arguments):
            help_buffer = StringIO()
            try:
                with redirect_stdout(help_buffer):
                    super().main(
                        args=args,
                        prog_name=prog_name,
                        complete_var=complete_var,
                        standalone_mode=False,
                        windows_expand_args=windows_expand_args,
                        **extra,
                    )
            except click.exceptions.Exit as exit_value:
                if exit_value.exit_code != 0:
                    raise
            emit_json({"help": help_buffer.getvalue()})
            return True
        prompted_error = _missing_json_prompt_value(arguments)
        if prompted_error is None:
            return False
        raise click.exceptions.UsageError(prompted_error)

    def invoke(self, ctx: click.Context) -> Any:
        try:
            return super().invoke(ctx)
        except requests.HTTPError as error_value:
            _emit_error(_describe_http_error(error_value))
            raise typer.Exit(code=1) from error_value
        except (
            requests.ConnectionError,
            requests.Timeout,
            httpx.TransportError,
        ) as error_value:
            _emit_error(
                f"Could not reach the Hirundo API host {API_HOST}. Check your "
                "network connection, or switch hosts with `hirundo change-remote`."
            )
            raise typer.Exit(code=1) from error_value
        except requests.JSONDecodeError as error_value:
            _emit_error(
                f"The Hirundo API host {API_HOST} returned a response that is not "
                "valid JSON."
            )
            raise typer.Exit(code=1) from error_value
        except (HirundoError, CliInputError) as error_value:
            _emit_error(str(error_value))
            raise typer.Exit(code=1) from error_value
        except click.ClickException as error_value:
            if not is_json():
                raise
            _emit_error(error_value.format_message())
            raise click.exceptions.Exit(error_value.exit_code) from error_value

    def _detect_output_format(self, arguments: Sequence[str]) -> OutputFormat:
        """Detect JSON mode before Click validates subcommand arguments.

        Args:
            arguments: Command-line arguments given to this group.

        Returns:
            JSON when the leaf command was given ``--output json``, else text.
        """
        is_nested_group = bool(arguments) and isinstance(
            self.commands.get(arguments[0]), TyperGroup
        )
        leaf_arguments = arguments[2 if is_nested_group else 1 :]
        for argument_index, argument in enumerate(leaf_arguments):
            if argument in {"--output=json", "-ojson"}:
                return OutputFormat.json
            if argument in {"--output", "-o"} and argument_index + 1 < len(
                leaf_arguments
            ):
                if leaf_arguments[argument_index + 1] == OutputFormat.json.value:
                    return OutputFormat.json
        return OutputFormat.text


def make_app(name: str, help_text: str) -> typer.Typer:
    """Create a Typer app with the shared Hirundo CLI settings.

    Local variables are never shown in tracebacks, since they can hold API keys.

    Args:
        name: Command name of the app.
        help_text: Help text shown for the app.

    Returns:
        The configured Typer app.
    """
    return typer.Typer(
        name=name,
        cls=HirundoCliGroup,
        no_args_is_help=True,
        rich_markup_mode="rich",
        epilog=hirundo_epilog,
        help=help_text,
        pretty_exceptions_show_locals=False,
    )


def validate_run_id(run_id: str) -> str:
    if not _RUN_ID_RE.fullmatch(run_id):
        fail(
            f"Invalid run ID '{run_id}'. Run IDs may only contain "
            "alphanumeric characters, hyphens, and underscores."
        )
    return run_id


def enum_values(enum_cls: type[Enum]) -> str:
    """Return an enum's values as a comma-separated list for messages."""
    return ", ".join(member.value for member in enum_cls)


def enum_or_raw_value(value: Enum | str | None) -> str | None:
    """Return an enum member's value, or a raw server value this SDK does not know."""
    return value.value if isinstance(value, Enum) else value


def validate_enum(value: str, enum_cls: type[Enum], label: str) -> Any:
    """Return the enum member for a case-insensitive value, or exit with an error."""
    try:
        return enum_cls(value.upper())
    except ValueError:
        fail(f"Invalid {label} '{value}'. Valid options: {enum_values(enum_cls)}.")


def require_exactly_one(*options: tuple[str, Any]) -> None:
    """Exit with an error unless exactly one of the named options is set."""
    provided = [name for name, value in options if value is not None]
    if len(provided) != 1:
        names = " or ".join(option_name for option_name, _option_value in options)
        fail(f"Exactly one of {names} must be provided.")


class RunPayload(BaseModel):
    """The JSON document describing a launched or checked run."""

    run_id: str
    cached_zip_path: str | None = None
    result: JsonValue = None


class RunRecord(Protocol):
    """The fields every run listing shares across SDK run models."""

    @property
    def name(self) -> str: ...

    @property
    def run_id(self) -> str: ...

    @property
    def status(self) -> Enum | str | None: ...

    @property
    def created_at(self) -> datetime: ...


class RunSummary(BaseModel):
    """One row of a run listing."""

    name: str
    run_id: str
    status: str | None
    created_at: str

    @classmethod
    def from_run_record(cls, run_record: RunRecord) -> Self:
        """Summarize an SDK run model for list output.

        Args:
            run_record: Run returned by an SDK ``list`` call.

        Returns:
            The run's name, ID, status and creation time.
        """
        return cls(
            name=str(run_record.name),
            run_id=str(run_record.run_id),
            status=enum_or_raw_value(run_record.status),
            created_at=run_record.created_at.isoformat(),
        )


RUN_COLUMNS = [
    ("Name", "name"),
    ("Run ID", "run_id"),
    ("Status", "status"),
    ("Created At", "created_at"),
]
"""Table columns for the fields every ``RunSummary`` holds."""


def report_run_started(label: str, run_id: str) -> None:
    """Announce a freshly launched run in a consistent style."""
    success(f"{label} run started — Run ID: [bold]{run_id}[/bold]")


def _cached_zip_path(results: Any) -> str | None:
    path = getattr(results, "cached_zip_path", None)
    return str(path) if path is not None else None


def _json_result(results: Any) -> JsonValue:
    """Return results the API sent as plain JSON, such as unlearning results.

    Results saved to a ZIP file are reached through ``cached_zip_path`` instead.
    """
    return results if isinstance(results, dict | list | str) else None


def run_payload(run_id: str, results: Any = None) -> RunPayload:
    """Describe a run and, once it has finished, its results.

    Args:
        run_id: Identifier of the run.
        results: What the SDK returned for the run, or ``None`` while it is
            still running.

    Returns:
        The run's JSON document.
    """
    return RunPayload(
        run_id=run_id,
        cached_zip_path=_cached_zip_path(results),
        result=_json_result(results),
    )


def _emit_run_if_json(run_id: str, results: Any) -> None:
    emit_if_json(run_payload(run_id, results).model_dump(mode="json"))


def _report_results(results: _RunResult) -> _RunResult:
    cached_zip_path = _cached_zip_path(results)
    if cached_zip_path is not None:
        # Plain print: Rich wraps long paths when output is piped to a script.
        print(
            f"Run results saved to {cached_zip_path}",
            file=sys.stderr if is_json() else sys.stdout,
        )
    return results


def wait_or_notify(
    run_id: str,
    check_fn: Callable[[str], _RunResult],
    cmd_name: str,
    wait: bool,
) -> _RunResult | None:
    """Wait for a run and report its results, or explain how to check it later."""
    if not wait:
        info(
            f"Use [bold]hirundo {cmd_name} check[/bold] [italic]<run_id>[/italic] "
            "to monitor progress."
        )
        return None
    return _report_results(check_fn(run_id))


def wait_and_emit_run(
    run_id: str,
    check_function: Callable[[str], _RunResult],
    command_name: str,
    wait: bool,
) -> _RunResult | None:
    """Wait for a launched run when requested, then emit its JSON payload.

    Args:
        run_id: Identifier returned by the launch operation.
        check_function: SDK function that waits for and returns the run result.
        command_name: CLI command group shown in the text-mode progress hint.
        wait: Whether to wait for completion before returning.

    Returns:
        The SDK result when waiting, otherwise ``None``.
    """
    _set_launched_run_id(run_id)
    results = wait_or_notify(run_id, check_function, command_name, wait)
    _emit_run_if_json(run_id, results)
    return results


def check_run_and_print(
    run_id: str,
    check_fn: Callable[[str], _RunResult],
    *,
    validate: bool = True,
) -> _RunResult:
    checked_run_id = validate_run_id(run_id) if validate else run_id
    return _report_results(check_fn(checked_run_id))


def check_and_emit_run(
    run_id: str,
    check_function: Callable[[str], _RunResult],
    *,
    validate: bool = True,
) -> _RunResult:
    """Check a run and emit the shared JSON payload when requested.

    Args:
        run_id: Run identifier supplied by the user.
        check_function: SDK function that checks and returns the run result.
        validate: Whether to apply the shared run-ID validator before checking.

    Returns:
        The result returned by ``check_function``.
    """
    results = check_run_and_print(run_id, check_function, validate=validate)
    _emit_run_if_json(run_id, results)
    return results


def _cell(value: Any) -> str | None:
    """Render a value for a table cell (objects become compact JSON)."""
    if value is None:
        return None
    text = value if isinstance(value, str) else json.dumps(value, separators=(",", ":"))
    return escape(text)


def emit_rows(
    title: str, columns: list[tuple[str, str]], items: Sequence[BaseModel]
) -> None:
    """List output: a JSON array in JSON mode, else a Rich table.

    Args:
        title: Table title in text mode.
        columns: Each table header and the item field it renders.
        items: One model per row.
    """
    rows = [row_item.model_dump(mode="json") for row_item in items]
    if is_json():
        emit_json(rows)
        return

    table = Table(
        title=title,
        box=box.SIMPLE,
        show_lines=False,
        show_edge=True,
        header_style="bold",
    )
    for column_header, _column_key in columns:
        table.add_column(column_header, overflow="fold")
    for row in rows:
        table.add_row(
            *(_cell(row[column_key]) for _column_header, column_key in columns)
        )
    console.print(table)
