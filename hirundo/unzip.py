import typing
import zipfile
from collections import Counter
from collections.abc import Mapping
from hashlib import sha256
from pathlib import Path
from shutil import copyfileobj
from tempfile import NamedTemporaryFile
from typing import IO, cast
from urllib.parse import quote, unquote

from pydantic_core import Url

from hirundo._dataframe import (
    float32,
    has_pandas,
    has_polars,
    int32,
    pd,
    pl,
    string,
)
from hirundo._env import API_HOST
from hirundo._headers import get_auth_api_version_headers
from hirundo._http import raise_for_status_with_reason, requests
from hirundo._timeouts import DOWNLOAD_READ_TIMEOUT
from hirundo.dataset_qa_results import (
    DataFrameType,
    DatasetQAResults,
)
from hirundo.llm_behavior_eval_results import (
    ExternalEvalResults,
    LlmBehaviorEvalResults,
)
from hirundo.logger import get_logger

ZIP_FILE_CHUNK_SIZE = 50 * 1024 * 1024  # 50 MB

Dtype = type[int32] | type[float32] | type[string]


CUSTOMER_INTERCHANGE_DTYPES: Mapping[str, Dtype] = {
    "image_path": string,
    "label_path": string,
    "segments_mask_path": string,
    "segment_id": int32,
    "label": string,
    "bbox_id": string,
    "xmin": float32,
    "ymin": float32,
    "xmax": float32,
    "ymax": float32,
    "suspect_level": float32,  # If exists, must be one of the values in the enum below
    "suggested_label": string,
    "suggested_label_conf": float32,
    "status": string,
    # ⬆️ If exists, must be one of the following:
    # NO_LABELS/MISSING_IMAGE/INVALID_IMAGE/INVALID_BBOX/INVALID_BBOX_SIZE/INVALID_SEG/INVALID_SEG_SIZE
}

logger = get_logger(__name__)


def _download_request(
    zip_url: str, route_prefix: str
) -> tuple[str, dict[str, str] | None]:
    if Url(zip_url).scheme != "file":
        return zip_url, None

    local_path = unquote(zip_url.removeprefix("file://"))
    local_download_url = (
        f"{API_HOST}/{route_prefix}/run/local-download/?path={quote(local_path)}"
    )
    return local_download_url, get_auth_api_version_headers()


def _clean_df_index(df: "pd.DataFrame") -> "pd.DataFrame":
    """
    Clean the index of a DataFrame in case it has unnamed columns.

    Args:
        df (DataFrame): DataFrame to clean

    Returns:
        Cleaned Pandas DataFrame
    """
    index_cols = sorted(
        [col for col in df.columns if col.startswith("Unnamed")], reverse=True
    )
    if len(index_cols) > 0:
        df.set_index(index_cols.pop(), inplace=True)
        df.rename_axis(index=None, columns=None, inplace=True)
        if len(index_cols) > 0:
            df.drop(columns=index_cols, inplace=True)

    return df


def load_df(
    file: "str | IO[bytes]",
) -> "DataFrameType":
    """
    Load a DataFrame from a CSV file.

    Args:
        file_name: The name of the CSV file to load.
        dtypes: The data types of the columns in the DataFrame.

    Returns:
        The loaded DataFrame or `None` if neither Polars nor Pandas is available.
    """
    if has_polars:
        return pl.read_csv(file, schema_overrides=CUSTOMER_INTERCHANGE_DTYPES)
    elif has_pandas:
        if typing.TYPE_CHECKING:
            from pandas._typing import DtypeArg

        dtype = cast("DtypeArg", CUSTOMER_INTERCHANGE_DTYPES)
        #  ⬆️ Casting since CUSTOMER_INTERCHANGE_DTYPES is a Mapping[str, Dtype] in this case
        df = pd.read_csv(file, dtype=dtype)
        return cast("DataFrameType", _clean_df_index(df))
        #  ⬆️ Casting since the return type is pd.DataFrame, but this is what DataFrameType is in this case
    else:
        return None


def get_mislabel_suspect_filename(filenames: list[str]):
    mislabel_suspect_filename = "mislabel_suspects.csv"
    if mislabel_suspect_filename not in filenames:
        mislabel_suspect_filename = "image_mislabel_suspects.csv"
    if mislabel_suspect_filename not in filenames:
        mislabel_suspect_filename = "suspects.csv"
    if mislabel_suspect_filename not in filenames:
        raise ValueError(
            "None of mislabel_suspects.csv, image_mislabel_suspects.csv or suspects.csv were found in the zip file"
        )
    return mislabel_suspect_filename


def load_from_zip(zip_path: Path, file_name: str) -> "DataFrameType":
    """
    Load a given file from a given zip file.

    Args:
        zip_path: The path to the zip file.
        file_name: The name of the file to load.

    Returns:
        The loaded DataFrame or `None` if neither Polars nor Pandas is available.
    """
    with zipfile.ZipFile(zip_path, "r") as z:
        try:
            with z.open(file_name) as file:
                return load_df(file)
        except Exception as e:
            logger.error("Failed to load %s from zip file", file_name, exc_info=e)
    return None


def _stream_download_to_file(response, zip_file_path: Path) -> None:
    response.raw.decode_content = True
    with open(zip_file_path, "wb") as output_file:
        copyfileobj(response.raw, output_file, length=ZIP_FILE_CHUNK_SIZE)


def _download_zip_to_cache(
    run_id: str, zip_url: str, route_prefix: str, cache_key: str | None = None
) -> Path:
    cache_dir = Path.home() / ".hirundo" / "cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    filename = f"{run_id}-{cache_key}.zip" if cache_key else f"{run_id}.zip"
    zip_file_path = cache_dir / filename

    with NamedTemporaryFile(
        dir=cache_dir,
        prefix=f".{run_id}.",
        suffix=".part",
        delete=False,
    ) as temporary_file:
        temporary_file_path = Path(temporary_file.name)

    try:
        zip_url, headers = _download_request(zip_url, route_prefix)
        with requests.get(
            zip_url,
            headers=headers,
            timeout=DOWNLOAD_READ_TIMEOUT,
            stream=True,
        ) as response:
            raise_for_status_with_reason(response)
            _stream_download_to_file(response, temporary_file_path)
        temporary_file_path.replace(zip_file_path)
        if cache_key:
            for stale_zip_path in cache_dir.glob(f"{run_id}-*.zip"):
                if stale_zip_path != zip_file_path:
                    stale_zip_path.unlink(missing_ok=True)
    except Exception:
        temporary_file_path.unlink(missing_ok=True)
        raise

    return zip_file_path


def download_and_extract_zip(
    run_id: str, zip_url: str
) -> DatasetQAResults[DataFrameType]:
    """
    Download and extract the zip file from the given URL.

    Note: It will only extract the `mislabel_suspects.csv` (vision - classification)
    or `image_mislabel_suspects.csv` & `object_mislabel_suspects.csv` (vision - OD)
    or `suspects.csv` (STT),
    plus `mislabel_suspect_level_counts.csv` and `warnings_and_errors.csv`
    files from the zip file.

    Args:
        run_id: The ID of the dataset QA run.
        zip_url: The URL of the zip file to download.

    Returns:
        The dataset QA results object.
    """
    zip_file_path = _download_zip_to_cache(run_id, zip_url, "dataset-qa")
    logger.info(
        "Successfully downloaded the result zip file for run ID %s to %s",
        run_id,
        zip_file_path,
    )

    filenames = []
    try:
        with zipfile.ZipFile(zip_file_path, "r") as zip_file:
            filenames = zip_file.namelist()
    except Exception as exc:
        logger.error("Failed to get filenames from ZIP", exc_info=exc)

    def _load_optional(filename: str) -> DataFrameType:
        # Only attempt to load files that are present, to avoid noisy error
        # logs for legitimately-absent optional files (e.g. object suspects).
        return load_from_zip(zip_file_path, filename) if filename in filenames else None

    try:
        mislabel_suspect_filename = get_mislabel_suspect_filename(filenames)
        suspects_df = load_from_zip(zip_file_path, mislabel_suspect_filename)
    except ValueError as exc:
        logger.error("Failed to find mislabel suspects file", exc_info=exc)
        suspects_df = None

    return DatasetQAResults[DataFrameType](
        cached_zip_path=zip_file_path,
        suspects=suspects_df,
        object_suspects=_load_optional("object_mislabel_suspects.csv"),
        suspect_level_counts=_load_optional("mislabel_suspect_level_counts.csv"),
        warnings_and_errors=load_from_zip(zip_file_path, "warnings_and_errors.csv"),
    )


def download_and_extract_llm_behavior_eval_zip(
    run_id: str,
    zip_url: str,
    model_name: str | None = None,
    response_model_folder: str | None = None,
) -> LlmBehaviorEvalResults[DataFrameType]:
    """
    Download and extract the LLM behavior evaluation results zip file.

    Args:
        run_id: The ID of the LLM behavior eval run.
        zip_url: The URL of the zip file to download.
        model_name (optional): The full model name, whose last component is a fallback folder name.
        response_model_folder (optional): The preferred fallback folder name.

    Returns:
        The LLM behavior eval results object.
    """
    zip_file_path = _download_zip_to_cache(
        run_id,
        zip_url,
        "llm-behavior-eval",
        cache_key=sha256(zip_url.encode()).hexdigest()[:16],
    )
    logger.info(
        "Successfully downloaded the LLM behavior eval result zip file for run ID %s to %s",
        run_id,
        zip_file_path,
    )

    with zipfile.ZipFile(zip_file_path, "r") as zip_file:
        member_counts = Counter(zip_file.namelist())

    response_folders: set[str] = set()
    for filename in member_counts:
        parts = filename.split("/", maxsplit=3)
        if (
            len(parts) == 3
            and parts[0] == "responses"
            and parts[1]
            and parts[2] == "summary_brief.csv"
        ):
            response_folders.add(parts[1])

    if len(response_folders) > 1:
        raise ValueError(
            f"Multiple response directories contain summary_brief.csv in LLM "
            f"behavior eval zip for run {run_id}: {sorted(response_folders)}"
        )

    model_folder = next(iter(response_folders), response_model_folder)
    if model_folder is None and model_name:
        normalized_model_name = model_name.rstrip("/\\").replace("\\", "/")
        model_folder = normalized_model_name.rsplit("/", maxsplit=1)[-1] or None
    if not model_folder:
        raise ValueError(
            f"No response directory contains summary_brief.csv in LLM behavior "
            f"eval zip for run {run_id}"
        )

    summary_brief_name = f"responses/{model_folder}/summary_brief.csv"
    summary_full_name = f"responses/{model_folder}/summary_full.csv"
    for required_name in (summary_brief_name, summary_full_name):
        count = member_counts[required_name]
        if count == 0:
            raise ValueError(
                f"Missing {required_name} in LLM behavior eval zip for run {run_id}"
            )
        if count > 1:
            raise ValueError(
                f"Duplicate {required_name} in LLM behavior eval zip for run {run_id}"
            )

    return LlmBehaviorEvalResults[DataFrameType](
        cached_zip_path=zip_file_path,
        model_name=model_name,
        summary_brief=load_from_zip(zip_file_path, summary_brief_name),
        summary_full=load_from_zip(zip_file_path, summary_full_name),
    )


def download_external_eval_zip(
    run_id: str,
    zip_url: str,
) -> ExternalEvalResults[DataFrameType]:
    """Download an Inspect result archive and load its summary metrics."""
    zip_file_path = _download_zip_to_cache(
        run_id,
        zip_url,
        "llm-behavior-eval",
        cache_key=sha256(zip_url.encode()).hexdigest()[:16],
    )
    logger.info(
        "Successfully downloaded the external evaluation result zip for run ID %s to %s",
        run_id,
        zip_file_path,
    )
    summary_brief_name = "responses/summary_brief.csv"
    with zipfile.ZipFile(zip_file_path, "r") as zip_file:
        if summary_brief_name not in zip_file.namelist():
            raise ValueError(
                f"Missing {summary_brief_name} in external evaluation zip for run {run_id}"
            )

    return ExternalEvalResults[DataFrameType](
        cached_zip_path=zip_file_path,
        summary_brief=load_from_zip(zip_file_path, summary_brief_name),
    )
