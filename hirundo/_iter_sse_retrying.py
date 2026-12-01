import asyncio
import time
import uuid
from collections.abc import AsyncGenerator, Callable, Generator

import httpx
from httpx_sse import ServerSentEvent, SSEError, aconnect_sse, connect_sse
from stamina import retry_context
from urllib3.exceptions import ReadTimeoutError

from hirundo._http import requests
from hirundo._timeouts import READ_TIMEOUT
from hirundo.logger import get_logger

logger = get_logger(__name__)

MAX_RETRIES = 50
RETRYABLE_SSE_EXCEPTIONS = (
    httpx.ConnectTimeout,
    httpx.ReadError,
    httpx.RemoteProtocolError,
    ReadTimeoutError,
)


# Credit: https://github.com/florimondmanca/httpx-sse/blob/master/README.md#handling-reconnections
def iter_sse_retrying(
    client: httpx.Client,
    method: str,
    url: str,
    headers: dict[str, str] | None = None,
    *,
    on_empty_close: Callable[[], None] | None = None,
) -> Generator[ServerSentEvent, None, None]:
    """Yield events with transport retries and report a clean, empty SSE response."""
    if headers is None:
        headers = {}
    last_event_id = ""
    reconnection_delay = 0.0

    # `stamina` will apply jitter and exponential backoff on top of
    # the `retry` reconnection delay sent by the server.
    # httpx.ConnectTimeout and httpx.ReadError are thrown when a connection
    # cannot be established or another network error occurs.
    #   Some network errors may be temporary, hence the retries.
    # httpx.RemoteProtocolError is thrown when the server closes the connection.
    #  This may happen when the server is overloaded and closes the connection or
    #  when Kubernetes restarts / replaces a pod.
    #  Likewise, this will likely be temporary, hence the retries.
    def _iter_sse() -> Generator[ServerSentEvent, None, None]:
        nonlocal last_event_id, reconnection_delay

        for attempt in retry_context(
            on=RETRYABLE_SSE_EXCEPTIONS,
            attempts=MAX_RETRIES,
        ):
            with attempt:
                time.sleep(reconnection_delay)

                connect_headers = {
                    **headers,
                    "Accept": "text/event-stream",
                    "X-Accel-Buffering": "no",
                }

                if last_event_id:
                    connect_headers["Last-Event-ID"] = last_event_id

                yielded_event = False
                with connect_sse(
                    client, method, url, headers=connect_headers
                ) as event_source:
                    try:
                        for sse in event_source.iter_sse():
                            yielded_event = True
                            last_event_id = sse.id

                            if sse.retry is not None:
                                reconnection_delay = sse.retry / 1000

                            yield sse
                    except SSEError:
                        logger.error("SSE error occurred. Trying regular request")
                        response = requests.get(
                            url,
                            headers=connect_headers,
                            timeout=READ_TIMEOUT,
                        )
                        yielded_event = True
                        yield ServerSentEvent(
                            event="",
                            data=response.text,
                            id=uuid.uuid4().hex,
                            retry=None,
                        )

                if not yielded_event and on_empty_close is not None:
                    on_empty_close()

    return _iter_sse()


async def aiter_sse_retrying(
    client: httpx.AsyncClient,
    method: str,
    url: str,
    headers: dict[str, str],
    *,
    on_empty_close: Callable[[], None] | None = None,
) -> AsyncGenerator[ServerSentEvent, None]:
    """Yield events with transport retries and report a clean, empty SSE response."""
    last_event_id = ""
    reconnection_delay = 0.0

    # `stamina` will apply jitter and exponential backoff on top of
    # the `retry` reconnection delay sent by the server.
    # httpx.ConnectTimeout and httpx.ReadError are thrown when a connection
    # cannot be established or another network error occurs.
    #   Some network errors may be temporary, hence the retries.
    # httpx.RemoteProtocolError is thrown when the server closes the connection.
    #  This may happen when the server is overloaded and closes the connection or
    #  when Kubernetes restarts / replaces a pod.
    #  Likewise, this will likely be temporary, hence the retries.
    async def _iter_sse() -> AsyncGenerator[ServerSentEvent, None]:
        nonlocal last_event_id, reconnection_delay

        async for attempt in retry_context(
            on=RETRYABLE_SSE_EXCEPTIONS,
            attempts=MAX_RETRIES,
        ):
            with attempt:
                await asyncio.sleep(reconnection_delay)

                connect_headers = {**headers, "Accept": "text/event-stream"}

                if last_event_id:
                    connect_headers["Last-Event-ID"] = last_event_id

                yielded_event = False
                async with aconnect_sse(
                    client, method, url, headers=connect_headers
                ) as event_source:
                    try:
                        async for sse in event_source.aiter_sse():
                            yielded_event = True
                            last_event_id = sse.id

                            if sse.retry is not None:
                                reconnection_delay = sse.retry / 1000

                            yield sse
                    except SSEError:
                        logger.error("SSE error occurred. Trying regular request")
                        response = await client.get(url, headers=connect_headers)
                        yielded_event = True
                        yield ServerSentEvent(
                            event="",
                            data=response.text,
                            id=uuid.uuid4().hex,
                            retry=None,
                        )

                if not yielded_event and on_empty_close is not None:
                    on_empty_close()

    return _iter_sse()
