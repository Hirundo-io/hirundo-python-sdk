import typing
from pathlib import Path

from pydantic import BaseModel

T = typing.TypeVar("T")


class LlmBehaviorEvalResults(BaseModel, typing.Generic[T]):
    """Downloaded Inspect archive with its brief summary."""

    model_config = {"arbitrary_types_allowed": True}

    cached_zip_path: Path
    """Original ZIP containing the native Inspect logs and summary."""

    summary_brief: T
    """Inspect-brief DataFrame, or None without pandas or polars."""


class ExternalEvalResults(LlmBehaviorEvalResults[T]):
    """Inspect results for a server catalogue task."""
