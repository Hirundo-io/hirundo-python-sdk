import json
import logging
from collections import deque
from collections.abc import AsyncIterator, Iterator
from functools import partial

import hirundo._env as sdk_env
import hirundo._headers as sdk_headers
import hirundo.dataset_qa as dataset_qa
import hirundo.llm_behavior_eval as behavior_eval
import hirundo.unlearning_llm as unlearning
import httpx
import pytest
import stamina
from hirundo import (
    ExternalEval,
    HirundoError,
    HirundoExternalEvalError,
    HirundoLlmBehaviorEvalError,
    LlmBehaviorEval,
    LlmUnlearningRun,
    QADataset,
    RunStatus,
)

RUN_ID = "test-run-id"
PING = "event: ping\ndata: {}\n\n"
TERMINAL_EVENT = (
    "data: "
    + json.dumps(
        {
            "data": {
                "id": RUN_ID,
                "state": RunStatus.AWAITING_MANUAL_APPROVAL.value,
                "result": None,
            }
        }
    )
    + "\n\n"
)


class InterruptedStream(httpx.SyncByteStream, httpx.AsyncByteStream):
    def __init__(self, body: str = "") -> None:
        self._body = body

    def __iter__(self) -> Iterator[bytes]:
        if self._body:
            yield self._body.encode()
        raise httpx.ReadError("connection interrupted")

    async def __aiter__(self) -> AsyncIterator[bytes]:
        if self._body:
            yield self._body.encode()
        raise httpx.ReadError("connection interrupted")


@pytest.fixture
def stream_bodies(monkeypatch: pytest.MonkeyPatch) -> deque[str | InterruptedStream]:
    bodies: deque[str | InterruptedStream] = deque()
    sdk_host = "https://api.hirundo.test"
    for sdk_module in (dataset_qa, behavior_eval, unlearning):
        monkeypatch.setattr(sdk_module, "API_HOST", sdk_host)
    monkeypatch.setattr(sdk_env, "API_KEY", "test-api-key")
    monkeypatch.setattr(sdk_headers, "API_KEY", "test-api-key")
    monkeypatch.setattr(behavior_eval, "RECONNECT_DELAY_SECONDS", 0)

    def respond(request: httpx.Request) -> httpx.Response:
        assert request.url.host == "api.hirundo.test"
        assert request.url.path.endswith(f"/run/{RUN_ID}")
        assert request.headers["Accept"] == "text/event-stream"
        body = bodies.popleft()
        headers = {"Content-Type": "text/event-stream"}
        if isinstance(body, InterruptedStream):
            return httpx.Response(200, headers=headers, stream=body)
        return httpx.Response(200, headers=headers, text=body)

    transport = httpx.MockTransport(respond)
    monkeypatch.setattr(httpx, "Client", partial(httpx.Client, transport=transport))
    monkeypatch.setattr(
        httpx, "AsyncClient", partial(httpx.AsyncClient, transport=transport)
    )
    return bodies


@pytest.mark.asyncio
@pytest.mark.parametrize("asynchronous", [False, True], ids=["sync", "async"])
@pytest.mark.parametrize(
    ("run_client", "error_cls"),
    [
        (QADataset, HirundoError),
        (LlmUnlearningRun, HirundoError),
        (LlmBehaviorEval, HirundoLlmBehaviorEvalError),
        (ExternalEval, HirundoExternalEvalError),
    ],
)
@pytest.mark.parametrize(
    ("streams", "warning_counts"),
    [
        pytest.param(("", "", ""), [1, 2], id="three-empty-streams"),
        pytest.param(
            ("", "", PING, PING, PING, "", "", TERMINAL_EVENT),
            [1, 2, 1, 2],
            id="ping-reconnects-and-resets-empty-count",
        ),
        pytest.param(
            ("", "", InterruptedStream(PING), "", "", ""),
            [1, 2, 1, 2],
            id="interrupted-ping-resets-count-before-clean-empty-responses",
        ),
        pytest.param(
            ("", InterruptedStream(), "", ""),
            [1, 2],
            id="read-error-without-events-does-not-count-as-an-empty-close",
        ),
        pytest.param((TERMINAL_EVENT,), [], id="terminal-status"),
    ],
)
async def test_check_run_stream_reconnects(
    run_client: type[QADataset | LlmUnlearningRun | LlmBehaviorEval | ExternalEval],
    error_cls: type[HirundoError],
    asynchronous: bool,
    streams: tuple[str | InterruptedStream, ...],
    warning_counts: list[int],
    stream_bodies: deque[str | InterruptedStream],
    caplog: pytest.LogCaptureFixture,
) -> None:
    async def check_run() -> None:
        if asynchronous:
            states = [
                event["state"] if isinstance(event, dict) else event.state
                async for event in run_client.acheck_run_by_id(RUN_ID)
            ]
            assert states == [RunStatus.AWAITING_MANUAL_APPROVAL]
        else:
            assert (
                run_client.check_run_by_id(RUN_ID, stop_on_manual_approval=True) is None
            )

    stream_bodies.extend(streams)
    with stamina.set_testing(True, attempts=2):
        if streams[-1] == TERMINAL_EVENT:
            await check_run()
        else:
            with pytest.raises(
                error_cls,
                match=rf"run {RUN_ID} without sending a status on 3 consecutive connections",
            ):
                await check_run()

    assert not stream_bodies
    warnings = [
        record.getMessage()
        for record in caplog.records
        if record.levelno == logging.WARNING
        and record.getMessage().startswith("The server closed the event stream")
    ]
    assert warnings == [
        f"The server closed the event stream for run {RUN_ID} without sending a "
        f"status. Reconnecting after empty stream {count} of 3."
        for count in warning_counts
    ]
