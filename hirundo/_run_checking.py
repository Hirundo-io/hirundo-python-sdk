import json
import logging
from collections.abc import AsyncGenerator, Generator

import httpx
from tqdm import tqdm

from hirundo._iter_sse_retrying import aiter_sse_retrying, iter_sse_retrying
from hirundo._run_status import RunStatus
from hirundo._sse_event_data import SseRunEventData
from hirundo._timeouts import SSE_TIMEOUT
from hirundo.logger import get_logger

_logger = get_logger(__name__)

DEFAULT_MAX_RETRIES = 200


STATUS_TO_PROGRESS_MAP = {
    RunStatus.STARTED.value: 0.0,
    RunStatus.PENDING.value: 0.0,
    RunStatus.SUCCESS.value: 100.0,
    RunStatus.FAILURE.value: 100.0,
    RunStatus.AWAITING_MANUAL_APPROVAL.value: 100.0,
    RunStatus.RETRY.value: 0.0,
    RunStatus.REVOKED.value: 100.0,
    RunStatus.REJECTED.value: 0.0,
}


class EmptyStreamTracker:
    """Track consecutive event streams that close without yielding an event."""

    _limit = 3

    def __init__(
        self, run_id: str, *, error_cls: type[Exception], log: logging.Logger
    ) -> None:
        self._error_cls = error_cls
        self._log = log
        self._message = (
            f"The server closed the event stream for run {run_id} "
            "without sending a status"
        )
        self._consecutive_empty = 0

    def record_event(self) -> None:
        self._consecutive_empty = 0

    def record_empty_close(self) -> None:
        self._consecutive_empty += 1
        if self._consecutive_empty >= self._limit:
            raise self._error_cls(
                f"{self._message} on {self._consecutive_empty} consecutive connections."
            )

    def warn_before_reconnect(self, *, reconnecting: bool) -> None:
        if reconnecting and self._consecutive_empty:
            self._log.warning(
                "%s. Reconnecting after empty stream %d of %d.",
                self._message,
                self._consecutive_empty,
                self._limit,
            )


def build_status_text_map(
    run_label: str, *, started_detail: str | None = None
) -> dict[str, str]:
    """
    Build a status->text mapping for a given run label.

    Args:
        run_label: Human-readable label used in status text.
        started_detail: Optional override for the STARTED status text.

    Returns:
        Mapping of run state values to user-facing status text.
    """
    started_text = started_detail or f"{run_label} run in progress"
    return {
        RunStatus.STARTED.value: started_text,
        RunStatus.PENDING.value: f"{run_label} run queued and not yet started",
        RunStatus.SUCCESS.value: f"{run_label} run completed successfully",
        RunStatus.FAILURE.value: f"{run_label} run failed",
        RunStatus.AWAITING_MANUAL_APPROVAL.value: "Awaiting manual approval",
        RunStatus.RETRY.value: f"{run_label} run failed. Retrying",
        RunStatus.REVOKED.value: f"{run_label} run was cancelled",
        RunStatus.REJECTED.value: f"{run_label} run was rejected",
    }


def get_state(
    payload: dict | SseRunEventData, status_keys: tuple[str, ...]
) -> str | None:
    """
    Return the first non-null state value from a payload using a list of keys.

    Args:
        payload: Run payload containing state/status information.
        status_keys: Ordered keys to search for state values.

    Returns:
        The first non-null state value, or None if none are present.
    """
    for key in status_keys:
        value = (
            payload.get(key)
            if isinstance(payload, dict)
            else getattr(payload, key, None)
        )
        if value is not None:
            return value
    return None


def _extract_event_data(event: dict, error_cls: type[Exception]) -> dict:
    if "data" in event:
        return event["data"]
    if "detail" in event:
        raise error_cls(event["detail"])
    if "reason" in event:
        raise error_cls(event["reason"])
    raise error_cls("Unknown error")


def _should_retry_after_stream(
    last_event: dict | None,
    status_keys: tuple[str, ...],
    pending_state_value: str,
) -> bool:
    if not last_event:
        return True
    data = last_event.get("data")
    if data is None:
        return False
    last_state = get_state(data, status_keys)
    return last_state == pending_state_value


def iter_run_events(
    url: str,
    *,
    run_id: str,
    headers: dict[str, str] | None = None,
    retry: int = 0,
    max_retries: int = DEFAULT_MAX_RETRIES,
    pending_state_value: str = RunStatus.PENDING.value,
    status_keys: tuple[str, ...] = ("state",),
    error_cls: type[Exception] = RuntimeError,
    log=_logger,
) -> Generator[dict, None, None]:
    """
    Stream run events from an SSE endpoint with retries.

    Args:
        url: SSE endpoint URL.
        run_id: Run ID included in empty-stream warnings and errors.
        headers: Optional HTTP headers.
        retry: Internal retry counter (do not set manually).
        max_retries: Maximum reconnections after a stream closes without a
            terminal state. SSE connection failures use the shared connection
            retry policy separately. Consecutive empty streams have a lower limit.
        pending_state_value: State value that triggers a re-check loop.
        status_keys: Payload keys to search for the run state.
        error_cls: Exception type to raise on errors.
        log: Logger instance for debug output.

    Yields:
        Event payloads decoded from the SSE data field.
    """
    empty_streams = EmptyStreamTracker(run_id, error_cls=error_cls, log=log)
    while True:
        if retry > max_retries:
            raise error_cls("Max retries reached")
        last_event = None
        with httpx.Client(timeout=SSE_TIMEOUT) as client:
            for sse in iter_sse_retrying(
                client,
                "GET",
                url,
                headers=headers,
                on_empty_close=empty_streams.record_empty_close,
            ):
                empty_streams.record_event()
                if sse.event == "ping":
                    continue
                log.debug(
                    "[SYNC] received event: %s with data: %s and ID: %s and retry: %s",
                    sse.event,
                    sse.data,
                    sse.id,
                    sse.retry,
                )
                last_event = json.loads(sse.data)
                if not last_event:
                    continue
                data = _extract_event_data(last_event, error_cls)
                yield data
        if _should_retry_after_stream(last_event, status_keys, pending_state_value):
            empty_streams.warn_before_reconnect(reconnecting=retry < max_retries)
            retry += 1
            continue
        return


async def aiter_run_events(
    url: str,
    *,
    run_id: str,
    headers: dict[str, str] | None = None,
    retry: int = 0,
    max_retries: int = DEFAULT_MAX_RETRIES,
    pending_state_value: str = RunStatus.PENDING.value,
    status_keys: tuple[str, ...] = ("state",),
    error_cls: type[Exception] = RuntimeError,
    log=_logger,
) -> AsyncGenerator[dict, None]:
    """
    Async stream run events from an SSE endpoint with retries.

    Args:
        url: SSE endpoint URL.
        run_id: Run ID included in empty-stream warnings and errors.
        headers: Optional HTTP headers.
        retry: Internal retry counter (do not set manually).
        max_retries: Maximum reconnections after a stream closes without a
            terminal state. SSE connection failures use the shared connection
            retry policy separately. Consecutive empty streams have a lower limit.
        pending_state_value: State value that triggers a re-check loop.
        status_keys: Payload keys to search for the run state.
        error_cls: Exception type to raise on errors.
        log: Logger instance for debug output.

    Yields:
        Event payloads decoded from the SSE data field.
    """
    empty_streams = EmptyStreamTracker(run_id, error_cls=error_cls, log=log)
    while True:
        if retry > max_retries:
            raise error_cls("Max retries reached")
        last_event = None
        async with httpx.AsyncClient(timeout=SSE_TIMEOUT) as client:
            async_iterator = await aiter_sse_retrying(
                client,
                "GET",
                url,
                headers=headers or {},
                on_empty_close=empty_streams.record_empty_close,
            )
            async for sse in async_iterator:
                empty_streams.record_event()
                if sse.event == "ping":
                    continue
                log.debug(
                    "[ASYNC] Received event: %s with data: %s and ID: %s and retry: %s",
                    sse.event,
                    sse.data,
                    sse.id,
                    sse.retry,
                )
                last_event = json.loads(sse.data)
                data = _extract_event_data(last_event, error_cls)
                yield data
        if _should_retry_after_stream(last_event, status_keys, pending_state_value):
            empty_streams.warn_before_reconnect(reconnecting=retry < max_retries)
            retry += 1
            continue
        return


def update_progress_from_result(
    iteration: dict | SseRunEventData,
    progress: tqdm,
    *,
    uploading_text: str,
    log=_logger,
) -> bool:
    """
    Update a tqdm progress bar based on a serialized progress result string.

    Args:
        iteration: Payload containing a nested result string.
        progress: tqdm instance to update.
        uploading_text: Description to show when progress reaches 100%.
        log: Logger instance for debug output.

    Returns:
        True if a progress update occurred, False otherwise.
    """
    result_outer = (
        iteration.get("result") if isinstance(iteration, dict) else iteration.result
    )
    result_inner = (
        result_outer.get("result") if isinstance(result_outer, dict) else result_outer
    )

    if isinstance(result_inner, str):
        result_info = result_inner.split(":")
        if len(result_info) > 1:
            stage = result_info[0]
            current_progress_percentage = float(
                result_info[1].removeprefix(" ").removesuffix("% done")
            )
        elif len(result_info) == 1:
            stage = result_info[0]
            current_progress_percentage = progress.n
        else:
            stage = "Unknown progress state"
            current_progress_percentage = progress.n
        desc = uploading_text if current_progress_percentage == 100.0 else stage
        progress.set_description(desc)
        progress.n = current_progress_percentage
        log.debug("Setting progress to %s", progress.n)
        progress.refresh()
        return True
    if result_inner is not None:
        log.debug("Skipping non-string progress result payload: %s", result_inner)
    return False


def handle_run_failure(
    iteration: dict | SseRunEventData, *, error_cls: type[Exception], run_label: str
) -> None:
    """
    Raise a run-specific failure exception based on the iteration payload.

    Args:
        iteration: Payload containing error details.
        error_cls: Exception type to raise.
        run_label: Human-readable label for the run type.
    """
    if (
        result := iteration.get("result")
        if isinstance(iteration, dict)
        else iteration.result
    ):
        raise error_cls(f"{run_label} run failed with error: {result}")
    raise error_cls(f"{run_label} run failed with an unknown error")
