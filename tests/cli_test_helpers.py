import datetime

import pytest
from rich.console import Console

CREATED_AT = datetime.datetime(2026, 1, 2, 3, 4, 5, tzinfo=datetime.timezone.utc)


def use_wide_console(monkeypatch: pytest.MonkeyPatch) -> None:
    """Print CLI tables wide enough that test assertions see whole cells."""
    monkeypatch.setattr("hirundo.cli._common.console", Console(width=200))
