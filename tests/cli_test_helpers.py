import datetime

import pytest
from rich.console import Console

CREATED_AT = datetime.datetime(2026, 1, 2, 3, 4, 5, tzinfo=datetime.timezone.utc)


def use_wide_console(monkeypatch: pytest.MonkeyPatch) -> None:
    """Print CLI tables and errors wide enough that assertions see whole lines."""
    monkeypatch.setattr("hirundo.cli._common.console", Console(width=200))
    monkeypatch.setattr(
        "hirundo.cli._common.error_console", Console(width=200, stderr=True)
    )
