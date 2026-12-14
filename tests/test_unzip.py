import io
import zipfile
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest
from hirundo import unzip
from hirundo._dataframe import has_pandas, has_polars
from hirundo._hirundo_error import InvalidApiResponseError
from hirundo.unzip import (
    download_and_extract_llm_behavior_eval_zip,
    download_and_extract_zip,
    download_external_eval_zip,
)

SUSPECTS_CSV = "image_path,suspect_level\nimg_0.png,0.9\n"
SUSPECT_LEVEL_COUNTS_CSV = "suspect_level,count\n0.9,1\n"
WARNINGS_AND_ERRORS_CSV = "image_path,status\nimg_1.png,MISSING_IMAGE\n"
SUMMARY_BRIEF_CSV = "benchmark,score\nbbq,0.8\n"
SUMMARY_FULL_CSV = "benchmark,detail\nbbq,example\n"


def _build_results_zip() -> bytes:
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        archive.writestr("mislabel_suspects.csv", SUSPECTS_CSV)
        archive.writestr("mislabel_suspect_level_counts.csv", SUSPECT_LEVEL_COUNTS_CSV)
        archive.writestr("warnings_and_errors.csv", WARNINGS_AND_ERRORS_CSV)
    return buffer.getvalue()


def _build_llm_behavior_eval_results_zip(response_model_folder: str) -> bytes:
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        archive.writestr(
            f"responses/{response_model_folder}/summary_brief.csv",
            SUMMARY_BRIEF_CSV,
        )
        archive.writestr(
            f"responses/{response_model_folder}/summary_full.csv",
            SUMMARY_FULL_CSV,
        )
    return buffer.getvalue()


def _build_external_eval_results_zip() -> bytes:
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        archive.writestr("responses/summary_brief.csv", SUMMARY_BRIEF_CSV)
    return buffer.getvalue()


class _FakeStreamingResponse:
    """Minimal stand-in for a streaming `requests` response."""

    def __init__(self, content: bytes):
        self._content = content
        self.raw = io.BytesIO(content)

    def __enter__(self):
        return self

    def __exit__(self, *exc_info):
        return False

    def raise_for_status(self):
        return None

    def iter_content(self, chunk_size: int):
        yield self._content


@pytest.mark.parametrize(
    "file_url",
    [
        "file:///datasets/results/statlog local/run-1/results.zip",
        "file:///datasets/results/statlog%20local/run-1/results.zip",
    ],
)
def test_download_request_converts_dataset_qa_file_url_to_local_download_query(
    monkeypatch,
    file_url: str,
) -> None:
    monkeypatch.setattr(unzip, "API_HOST", "http://localhost:8000")
    monkeypatch.setattr(
        unzip,
        "get_auth_api_version_headers",
        lambda: {
            "Authorization": "Bearer test-token",
            "HIRUNDO-API-VERSION": "0.3",
        },
    )

    zip_url, headers = unzip._download_request(file_url, "dataset-qa")

    assert zip_url == (
        "http://localhost:8000/dataset-qa/run/local-download/"
        "?path=/datasets/results/statlog%20local/run-1/results.zip"
    )
    assert headers == {
        "Authorization": "Bearer test-token",
        "HIRUNDO-API-VERSION": "0.3",
    }


def test_download_request_leaves_remote_url_unchanged() -> None:
    zip_url, headers = unzip._download_request(
        "https://storage.example.com/results.zip",
        "dataset-qa",
    )

    assert zip_url == "https://storage.example.com/results.zip"
    assert headers is None


@pytest.mark.skipif(
    not (has_pandas or has_polars),
    reason="Requires pandas or polars to materialize result DataFrames",
)
def test_download_and_extract_zip_populates_result_frames(monkeypatch, tmp_path):
    zip_bytes = _build_results_zip()
    monkeypatch.setattr(
        "hirundo.unzip.requests.get",
        lambda *args, **kwargs: _FakeStreamingResponse(zip_bytes),
    )
    # Redirect the cache dir to a temp path so the test never touches the real home.
    monkeypatch.setattr(Path, "home", classmethod(lambda cls: tmp_path))

    results = download_and_extract_zip("test-run-id", "https://example.com/results.zip")

    assert results.suspects is not None
    assert results.suspect_level_counts is not None
    assert results.warnings_and_errors is not None
    # `object_mislabel_suspects.csv` is absent from this ZIP, so it stays None.
    assert results.object_suspects is None


@pytest.mark.parametrize(
    ("model_name", "response_model_folder", "archive_model_folder"),
    [
        ("Qwen/Qwen3-0.6B", None, "Qwen3-0.6B"),
        ("/opt/models/Qwen3-0.6B/", None, "Qwen3-0.6B"),
        ("C:\\models\\Qwen3-0.6B", None, "Qwen3-0.6B"),
        ("C:\\models\\Qwen3-0.6B\\", None, "Qwen3-0.6B"),
        ("Qwen/Qwen3-0.6B", "merged_model", "merged_model"),
        (None, "merged_model", "merged_model"),
    ],
)
@pytest.mark.skipif(
    not (has_pandas or has_polars),
    reason="Requires pandas or polars to materialize result DataFrames",
)
def test_download_and_extract_llm_behavior_eval_zip_uses_response_model_folder(
    monkeypatch,
    tmp_path,
    model_name,
    response_model_folder,
    archive_model_folder,
):
    zip_bytes = _build_llm_behavior_eval_results_zip(archive_model_folder)
    monkeypatch.setattr(
        "hirundo.unzip.requests.get",
        lambda *args, **kwargs: _FakeStreamingResponse(zip_bytes),
    )
    monkeypatch.setattr(Path, "home", classmethod(lambda cls: tmp_path))

    results = download_and_extract_llm_behavior_eval_zip(
        "test-run-id",
        "https://example.com/results.zip",
        model_name,
        response_model_folder=response_model_folder,
    )

    assert results.model_name == model_name
    assert results.summary_brief is not None
    assert results.summary_full is not None


@pytest.mark.skipif(not has_polars, reason="Requires polars")
def test_local_model_eval_summaries_prefer_polars(monkeypatch, tmp_path):
    import polars

    zip_bytes = _build_llm_behavior_eval_results_zip("Qwen3-0.6B")
    monkeypatch.setattr(
        "hirundo.unzip.requests.get",
        lambda *args, **kwargs: _FakeStreamingResponse(zip_bytes),
    )
    monkeypatch.setattr(Path, "home", classmethod(lambda cls: tmp_path))

    results = download_and_extract_llm_behavior_eval_zip(
        "local-polars-run",
        "https://example.com/results.zip",
        "/opt/hirundo/llm-models/Qwen3-0.6B",
    )

    assert isinstance(results.summary_brief, polars.DataFrame)
    assert isinstance(results.summary_full, polars.DataFrame)


@pytest.mark.skipif(not has_pandas, reason="Requires pandas")
def test_dataframe_loader_falls_back_to_pandas(monkeypatch):
    import pandas

    monkeypatch.setattr("hirundo.unzip.has_polars", False)
    monkeypatch.setattr("hirundo.unzip.CUSTOMER_INTERCHANGE_DTYPES", {})

    summary_brief = unzip.load_df(io.BytesIO(SUMMARY_BRIEF_CSV.encode()))
    summary_full = unzip.load_df(io.BytesIO(SUMMARY_FULL_CSV.encode()))

    assert isinstance(summary_brief, pandas.DataFrame)
    assert isinstance(summary_full, pandas.DataFrame)


@pytest.mark.skipif(
    not (has_pandas or has_polars),
    reason="Requires pandas or polars to materialize result DataFrames",
)
def test_download_external_eval_zip_populates_summary_brief(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    zip_bytes = _build_external_eval_results_zip()
    monkeypatch.setattr(
        "hirundo.unzip.requests.get",
        lambda *args, **kwargs: _FakeStreamingResponse(zip_bytes),
    )
    monkeypatch.setattr(Path, "home", classmethod(lambda cls: tmp_path))

    results = download_external_eval_zip(
        "test-run-id",
        "https://example.com/results.zip",
    )

    assert results.summary_brief is not None


@pytest.mark.parametrize(
    "download_results",
    [
        lambda: download_external_eval_zip(
            "test-run-id", "https://example.com/results.zip"
        ),
        lambda: download_and_extract_llm_behavior_eval_zip(
            "test-run-id",
            "https://example.com/results.zip",
            "org/model",
            response_model_folder="model",
        ),
    ],
    ids=["external-eval", "llm-behavior-eval"],
)
def test_eval_zip_without_summary_raises_invalid_api_response(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    download_results: Callable[[], Any],
) -> None:
    empty_zip = io.BytesIO()
    with zipfile.ZipFile(empty_zip, "w") as archive:
        archive.writestr("responses/other.csv", "")
    monkeypatch.setattr(
        "hirundo.unzip.requests.get",
        lambda *args, **kwargs: _FakeStreamingResponse(empty_zip.getvalue()),
    )
    monkeypatch.setattr(Path, "home", classmethod(lambda cls: tmp_path))

    with pytest.raises(InvalidApiResponseError, match="summary_brief.csv"):
        download_results()


def test_download_zip_to_cache_removes_partial_download_on_error(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    monkeypatch.setattr(Path, "home", classmethod(lambda cls: tmp_path))
    monkeypatch.setattr(
        "hirundo.unzip.requests.get",
        lambda *args, **kwargs: _FakeStreamingResponse(b"partial archive"),
    )
    monkeypatch.setattr(
        "hirundo.unzip._stream_download_to_file",
        lambda *args, **kwargs: (_ for _ in ()).throw(OSError("download failed")),
    )

    with pytest.raises(OSError, match="download failed"):
        unzip._download_zip_to_cache(
            "test-run-id",
            "https://example.com/results.zip",
            "llm-behavior-eval",
        )

    assert not (tmp_path / ".hirundo" / "cache" / "test-run-id.zip").exists()
    assert not list((tmp_path / ".hirundo" / "cache").glob("*.part"))
