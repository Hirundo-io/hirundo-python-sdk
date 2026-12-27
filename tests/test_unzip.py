import io
import zipfile
from pathlib import Path

import pytest
from hirundo import ExternalEval, LlmBehaviorEval, unzip
from hirundo._dataframe import has_pandas, has_polars
from hirundo._hirundo_error import InvalidApiResponseError
from hirundo._run_status import RunStatus
from hirundo._sse_event_data import SseRunEventData
from hirundo.unzip import download_and_extract_zip, download_external_eval_zip

SUSPECTS_CSV = "image_path,suspect_level\nimg_0.png,0.9\n"
SUSPECT_LEVEL_COUNTS_CSV = "suspect_level,count\n0.9,1\n"
WARNINGS_AND_ERRORS_CSV = "image_path,status\nimg_1.png,MISSING_IMAGE\n"
SUMMARY_BRIEF_CSV = (
    "Model,Benchmark,Metric,Score,Runtime (sec)\n"
    "example,BBQ,accuracy,0.8,12.5\n"
    "example,BBQ,stderr,0.1,N/A\n"
)


def _build_results_zip() -> bytes:
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        archive.writestr("mislabel_suspects.csv", SUSPECTS_CSV)
        archive.writestr("mislabel_suspect_level_counts.csv", SUSPECT_LEVEL_COUNTS_CSV)
        archive.writestr("warnings_and_errors.csv", WARNINGS_AND_ERRORS_CSV)
    return buffer.getvalue()


def _inspect_zip(
    summary: str | bytes = SUMMARY_BRIEF_CSV,
    filename: str = "responses/summary_brief.csv",
) -> bytes:
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        archive.writestr(filename, summary)
        archive.writestr("responses/logs/example.eval", b"opaque native log")
    return buffer.getvalue()


class _FakeStreamingResponse:
    """Minimal stand-in for a streaming `requests` response."""

    status_code = 200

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


@pytest.mark.parametrize("client", [LlmBehaviorEval, ExternalEval])
def test_poll_and_download_inspect_archive(
    client: type[LlmBehaviorEval] | type[ExternalEval],
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    archive = _inspect_zip()
    result_url = "https://example.com/results.zip"
    monkeypatch.setattr(Path, "home", classmethod(lambda cls: tmp_path))
    monkeypatch.setattr(
        "hirundo.llm_behavior_eval.EXTERNAL_EVAL_ALLOWED_DOWNLOAD_ORIGINS",
        {"https://example.com"},
    )
    monkeypatch.setattr(
        LlmBehaviorEval,
        "_check_run_by_id",
        lambda *args, **kwargs: iter(
            [
                SseRunEventData(id="run", state=RunStatus.PENDING, result=None),
                SseRunEventData(id="run", state=RunStatus.SUCCESS, result=result_url),
            ]
        ),
    )

    def download(url: str, **kwargs: object) -> _FakeStreamingResponse:
        assert url == result_url
        assert kwargs["headers"] is None
        return _FakeStreamingResponse(archive)

    monkeypatch.setattr("hirundo.unzip.requests.get", download)
    cache = tmp_path / ".hirundo" / "cache"
    cache.mkdir(parents=True)
    historical = cache / "run-previous.zip"
    historical.write_bytes(b"previous results")

    results = client.check_run_by_id("run")

    assert historical.read_bytes() == b"previous results"
    assert results.cached_zip_path.read_bytes() == archive
    if has_pandas or has_polars:
        assert results.summary_brief is not None
        assert list(results.summary_brief["Score"]) == [0.8, 0.1]
    else:
        assert results.summary_brief is None


@pytest.mark.skipif(not has_pandas, reason="Requires pandas")
def test_dataframe_loader_falls_back_to_pandas(monkeypatch):
    import pandas

    monkeypatch.setattr("hirundo.unzip.has_polars", False)
    monkeypatch.setattr("hirundo.unzip.CUSTOMER_INTERCHANGE_DTYPES", {})

    summary_brief = unzip.load_df(io.BytesIO(SUMMARY_BRIEF_CSV.encode()))

    assert isinstance(summary_brief, pandas.DataFrame)


@pytest.mark.parametrize(
    ("archive", "message"),
    [
        (b"not a ZIP", "Cannot read Inspect ZIP"),
        (_inspect_zip(filename="responses/other.csv"), "Missing"),
        (_inspect_zip(filename="responses/model/summary_brief.csv"), "legacy"),
        (_inspect_zip(filename="responses/model/summary_full.csv"), "legacy"),
        (_inspect_zip(""), "Invalid columns"),
        (_inspect_zip("Benchmark,Metric,Score,Runtime (sec)\n"), "No results"),
        (_inspect_zip("Benchmark,Score\nBBQ,0.8\n"), "Invalid columns"),
        (_inspect_zip(SUMMARY_BRIEF_CSV + "example,BBQ,accuracy\n"), "Invalid row"),
        (_inspect_zip(b"\xff"), "Cannot read"),
    ],
)
def test_invalid_inspect_archive_without_dataframe_backend(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    archive: bytes,
    message: str,
) -> None:
    monkeypatch.setattr(Path, "home", classmethod(lambda cls: tmp_path))
    monkeypatch.setattr(unzip, "has_polars", False)
    monkeypatch.setattr(unzip, "has_pandas", False)
    monkeypatch.setattr(
        "hirundo.unzip.requests.get",
        lambda *args, **kwargs: _FakeStreamingResponse(archive),
    )

    with pytest.raises(InvalidApiResponseError, match=message):
        download_external_eval_zip("test-run-id", "https://example.com/results.zip")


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
