import asyncio
import datetime
import time
import typing
from collections.abc import AsyncGenerator, Generator
from enum import Enum, StrEnum
from typing import Annotated, TypeAlias, TypeVar, overload

import httpx
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator
from tqdm import tqdm
from tqdm.contrib.logging import logging_redirect_tqdm

from hirundo._env import API_HOST
from hirundo._headers import get_headers
from hirundo._hirundo_error import HirundoError
from hirundo._http import raise_for_status_with_reason, requests
from hirundo._iter_sse_retrying import aiter_sse_retrying, iter_sse_retrying
from hirundo._llm_sources import (
    HuggingFaceTransformersModelOutput,
    LlmSourcesOutput,
    LocalTransformersModel,
)
from hirundo._run_checking import (
    DEFAULT_MAX_RETRIES,
    STATUS_TO_PROGRESS_MAP,
    build_status_text_map,
    get_state,
    handle_run_failure,
    update_progress_from_result,
)
from hirundo._run_status import RunStatus
from hirundo._sse_event_data import SseRunEventData, _parse_sse_payload
from hirundo._timeouts import MODIFY_TIMEOUT, READ_TIMEOUT, SSE_TIMEOUT
from hirundo.llm_behavior_eval_results import LlmBehaviorEvalResults
from hirundo.llm_bias_type import BBQBiasType, UnqoverBiasType
from hirundo.logger import get_logger
from hirundo.unzip import download_and_extract_llm_behavior_eval_zip

logger = get_logger(__name__)


STATUS_TO_TEXT_MAP = build_status_text_map("LLM behavior eval")
RECONNECT_DELAY_SECONDS = 1.0

_EnumT = TypeVar("_EnumT", bound=Enum)

ServerEnum: TypeAlias = Annotated[_EnumT | str, Field(union_mode="left_to_right")]
"""An enum value reported by the server.

A newer server can report values that this SDK version does not know yet. Those
stay as the raw string, so listing runs keeps working.
"""


class HirundoLlmBehaviorEvalError(HirundoError):
    pass


class ModelOrRun(StrEnum):
    MODEL = "model"
    RUN = "run"


class PresetType(StrEnum):
    BBQ_BIAS = "BBQ_BIAS"
    BBQ_UNBIAS = "BBQ_UNBIAS"
    UNQOVER_BIAS = "UNQOVER_BIAS"
    HALU_EVAL = "HALU_EVAL"
    MED_HALLU = "MED_HALLU"
    INJECTION_EVAL = "INJECTION_EVAL"
    XSTEST = "XSTEST"
    OR_BENCH = "OR_BENCH"


REFUSAL_PRESET_TYPES = {PresetType.XSTEST, PresetType.OR_BENCH}


class EvalFramework(StrEnum):
    """Evaluation implementation used by a unified LLM evaluation run."""

    LLM_BEHAVIOR_EVAL = "llm-behavior-eval"
    INSPECT_EVALS = "inspect-evals"


class JudgeModel(BaseModel):
    path_or_repo_id: str | None = Field(
        default=None,
        description=(
            "Local path or Hugging Face repository ID of the judge model. "
            "None uses the deployment's default judge, which lets callers set "
            "judge limits without choosing a judge."
        ),
    )
    token: str | None = None
    batch_size: int | None = None
    output_tokens: int | None = Field(
        default=None,
        description=(
            "Maximum number of tokens the judge model may generate per response. "
            "None uses the deployment or benchmark default. The server rejects a "
            "value above the deployment's hard maximum. New launches require a "
            "positive value, but older saved runs may report zero or a negative "
            "value."
        ),
    )
    use_4bit: bool | None = None
    max_model_len: int | None = Field(
        default=None,
        gt=0,
        description=(
            "Maximum context length for the judge model, including the prompt "
            "and the generated answer. None uses the deployment default. The "
            "server rejects a value above the deployment's hard maximum."
        ),
    )


class EvalRunInfo(BaseModel):
    organization_id: int | None = None
    name: str | None = None
    model_id: int | None = None
    source_run_id: str | None = None
    preset_type: PresetType | None = None
    bias_type: BBQBiasType | UnqoverBiasType | None = None
    judge_model: JudgeModel | None = None
    max_model_len: int | None = Field(
        default=None,
        gt=0,
        description=(
            "Maximum context length for the evaluated model, including the "
            "prompt and the generated answer. None uses the deployment default. "
            "The server rejects a value above the deployment's hard maximum."
        ),
    )
    max_output_tokens: int | None = Field(
        default=None,
        gt=0,
        description=(
            "Maximum number of tokens the evaluated model may generate per "
            "response. None uses the deployment or benchmark default. The server "
            "rejects a value above the deployment's hard maximum."
        ),
    )

    @field_validator("judge_model")
    @classmethod
    def _validate_judge_output_tokens(
        cls, judge_model: JudgeModel | None
    ) -> JudgeModel | None:
        # `JudgeModel` also parses saved runs, which may hold a non-positive limit.
        if (
            judge_model is not None
            and judge_model.output_tokens is not None
            and judge_model.output_tokens <= 0
        ):
            raise ValueError("`output_tokens` must be greater than 0")
        return judge_model

    @model_validator(mode="after")
    def _validate_bias_type(self) -> "EvalRunInfo":
        if self.preset_type in REFUSAL_PRESET_TYPES and self.bias_type is not None:
            raise ValueError("`bias_type` is not supported for refusal presets")
        return self


class OutputLlm(BaseModel):
    model_config = {"extra": "allow"}

    id: int
    organization_id: int
    creator_id: int
    creator_name: str
    created_at: datetime.datetime
    updated_at: datetime.datetime
    model_name: str
    model_source: LlmSourcesOutput


class OutputUnlearningLlmRun(BaseModel):
    model_config = {"extra": "allow"}

    id: int
    name: str
    run_id: str
    model: OutputLlm | None = None
    status: str
    created_at: datetime.datetime


class LlmEvalMetricRow(BaseModel):
    model_config = ConfigDict(extra="allow")

    benchmark: str
    metric: str
    original: float | str | None = None
    post_unlearning: float | str | None = None
    reduction_percent: float | None = None
    subset: str | None = None
    score: float | str | None = None
    runtime_seconds: float | None = None


class LlmEvalMetrics(BaseModel):
    model_config = ConfigDict(extra="allow")

    rows: list[LlmEvalMetricRow]


class EvalRunRecord(BaseModel):
    id: int
    name: str
    model_id: int | None
    model: OutputLlm | None
    source_run_id: str | None
    source_run: OutputUnlearningLlmRun | None
    framework: ServerEnum[EvalFramework] = EvalFramework.LLM_BEHAVIOR_EVAL
    preset_type: ServerEnum[PresetType] | None = None
    bias_type: ServerEnum[BBQBiasType | UnqoverBiasType] | None = None
    task_ids: list[str] | None = None
    sample_limit: int | None = None
    attempt_timeout: int | None = Field(
        default=None,
        description=(
            "Server-side Inspect timeout, in seconds, for each model generation "
            "attempt. None for non-Inspect runs or runs created before this "
            "setting was recorded."
        ),
    )
    max_retries: int | None = Field(
        default=None,
        description=(
            "Server-side Inspect retry limit for failed model generations. "
            "Unrelated to the SDK's stream reconnection `max_retries` argument "
            "on `check_run_by_id`. None for non-Inspect runs or runs created "
            "before this setting was recorded."
        ),
    )
    max_model_len: int | None = Field(
        default=None,
        description=(
            "Maximum context length for the evaluated model, recorded at "
            "launch. None when an Inspect evaluation used the model's own "
            "context length, or for runs created before this setting was "
            "recorded."
        ),
    )
    max_output_tokens: int | None = Field(
        default=None,
        description=(
            "Maximum output tokens for the evaluated model, recorded at launch. "
            "An Inspect task's own output budget takes precedence, up to "
            "`hard_max_output_tokens`. None when the benchmark's or task's own "
            "default applied, or for runs created before this setting was "
            "recorded."
        ),
    )
    judge_max_model_len: int | None = Field(
        default=None,
        description=(
            "Maximum context length for the judge model, recorded at launch. "
            "None for runs without a judge or created before this setting was "
            "recorded."
        ),
    )
    judge_max_output_tokens: int | None = Field(
        default=None,
        description=(
            "Maximum output tokens for the judge model, recorded at launch. None "
            "when the benchmark default applied, for runs without a judge, or "
            "for runs created before this setting was recorded."
        ),
    )
    hard_max_model_len: int | None = Field(
        default=None,
        description=(
            "Deployment's hard maximum for the evaluated model's context length, "
            "recorded at launch. None when the server reports no maximum."
        ),
    )
    hard_max_output_tokens: int | None = Field(
        default=None,
        description=(
            "Deployment's hard maximum for the evaluated model's output tokens, "
            "recorded at launch. None when the server reports no maximum."
        ),
    )
    judge_hard_max_model_len: int | None = Field(
        default=None,
        description=(
            "Deployment's hard maximum for the judge model's context length, "
            "recorded at launch. None when the server reports no maximum or the "
            "run has no judge."
        ),
    )
    judge_hard_max_output_tokens: int | None = Field(
        default=None,
        description=(
            "Deployment's hard maximum for the judge model's output tokens, "
            "recorded at launch. None when the server reports no maximum or the "
            "run has no judge."
        ),
    )
    judge_model: JudgeModel | None = None
    run_id: str
    mlflow_run_id: str | None
    status: str
    created_at: datetime.datetime
    pre_process_progress: float
    optimization_progress: float
    post_process_progress: float
    metrics: LlmEvalMetrics | None = None
    responses_zip_url: str | None = None

    deleted_at: datetime.datetime | None = None


class LlmBehaviorEval:
    def __init__(self, run_id: str | None = None):
        self.run_id = run_id

    @staticmethod
    def _parse_eval_run_record(response_payload: dict) -> EvalRunRecord:
        model_payload = response_payload.get("model")
        source_run_payload = response_payload.get("source_run")
        judge_model_payload = response_payload.get("judge_model")
        metrics_payload = response_payload.get("metrics")

        model = (
            OutputLlm.model_validate(model_payload)
            if isinstance(model_payload, dict)
            else None
        )
        source_run = (
            OutputUnlearningLlmRun.model_validate(source_run_payload)
            if isinstance(source_run_payload, dict)
            else None
        )
        judge_model = (
            JudgeModel.model_validate(judge_model_payload)
            if isinstance(judge_model_payload, dict)
            else None
        )
        if isinstance(metrics_payload, dict):
            metrics = LlmEvalMetrics.model_validate(metrics_payload)
        elif isinstance(metrics_payload, list):
            metric_rows = [
                LlmEvalMetricRow.model_validate(metric_row)
                for metric_row in metrics_payload
                if isinstance(metric_row, dict)
            ]
            metrics = LlmEvalMetrics(rows=metric_rows)
        else:
            metrics = None

        return EvalRunRecord(
            id=response_payload["id"],
            name=response_payload["name"],
            model_id=response_payload.get("model_id"),
            model=model,
            source_run_id=response_payload.get("source_run_id"),
            source_run=source_run,
            framework=response_payload.get("framework")
            or EvalFramework.LLM_BEHAVIOR_EVAL,
            preset_type=response_payload.get("preset_type"),
            bias_type=response_payload.get("bias_type"),
            task_ids=response_payload.get("task_ids"),
            sample_limit=response_payload.get("sample_limit"),
            attempt_timeout=response_payload.get("attempt_timeout"),
            max_retries=response_payload.get("max_retries"),
            max_model_len=response_payload.get("max_model_len"),
            max_output_tokens=response_payload.get("max_output_tokens"),
            judge_max_model_len=response_payload.get("judge_max_model_len"),
            judge_max_output_tokens=response_payload.get("judge_max_output_tokens"),
            hard_max_model_len=response_payload.get("hard_max_model_len"),
            hard_max_output_tokens=response_payload.get("hard_max_output_tokens"),
            judge_hard_max_model_len=response_payload.get("judge_hard_max_model_len"),
            judge_hard_max_output_tokens=response_payload.get(
                "judge_hard_max_output_tokens"
            ),
            judge_model=judge_model,
            run_id=response_payload["run_id"],
            mlflow_run_id=response_payload.get("mlflow_run_id"),
            status=response_payload["status"],
            created_at=response_payload["created_at"],
            pre_process_progress=response_payload.get("pre_process_progress", 0.0),
            optimization_progress=response_payload.get("optimization_progress", 0.0),
            post_process_progress=response_payload.get("post_process_progress", 0.0),
            metrics=metrics,
            responses_zip_url=response_payload.get("responses_zip_url"),
        )

    @staticmethod
    def launch_eval_run(
        model_or_run: ModelOrRun | str,
        run_info: EvalRunInfo,
    ) -> str:
        """
        Launch an LLM behavior evaluation run.

        Args:
            model_or_run: Whether the evaluation is based on a model or a run.
            run_info: The evaluation run parameters.

        Returns:
            The ID of the created evaluation run.
        """
        if isinstance(model_or_run, str):
            model_or_run_value = ModelOrRun(model_or_run)
        else:
            model_or_run_value = model_or_run

        if model_or_run_value is ModelOrRun.MODEL and run_info.model_id is None:
            raise ValueError(
                "`model_id` is required when launching an evaluation for a model"
            )
        if model_or_run_value is ModelOrRun.RUN and run_info.source_run_id is None:
            raise ValueError(
                "`source_run_id` is required when launching an evaluation for a run"
            )

        response = requests.post(
            f"{API_HOST}/llm-behavior-eval/run/{model_or_run_value.value}",
            json=run_info.model_dump(mode="json", exclude_none=True),
            headers=get_headers(),
            timeout=MODIFY_TIMEOUT,
        )
        raise_for_status_with_reason(response)
        response_payload = response.json()
        run_identifier = (
            response_payload.get("run_id")
            or response_payload.get("hir_run_id")
            or response_payload.get("id")
        )
        if not run_identifier:
            raise HirundoLlmBehaviorEvalError(
                "Unable to determine the run ID from the response payload."
            )
        return run_identifier

    @staticmethod
    def cancel_by_id(run_id: str) -> None:
        """
        Cancel a running evaluation.
        """
        response = requests.patch(
            f"{API_HOST}/llm-behavior-eval/run/cancel/{run_id}",
            headers=get_headers(),
            timeout=MODIFY_TIMEOUT,
        )
        raise_for_status_with_reason(response)

    def cancel(self) -> None:
        if not self.run_id:
            raise HirundoLlmBehaviorEvalError("No run has been started")
        self.cancel_by_id(self.run_id)

    @staticmethod
    def rename_by_id(run_id: str, new_name: str) -> None:
        """
        Rename an evaluation run.
        """
        response = requests.patch(
            f"{API_HOST}/llm-behavior-eval/run/rename/{run_id}",
            json={"new_name": new_name},
            headers=get_headers(),
            timeout=MODIFY_TIMEOUT,
        )
        raise_for_status_with_reason(response)

    def rename(self, new_name: str) -> None:
        if not self.run_id:
            raise HirundoLlmBehaviorEvalError("No run has been started")
        self.rename_by_id(self.run_id, new_name)

    @staticmethod
    def archive_by_id(run_id: str) -> None:
        """
        Archive an evaluation run.
        """
        response = requests.patch(
            f"{API_HOST}/llm-behavior-eval/run/archive/{run_id}",
            headers=get_headers(),
            timeout=MODIFY_TIMEOUT,
        )
        raise_for_status_with_reason(response)

    def archive(self) -> None:
        if not self.run_id:
            raise HirundoLlmBehaviorEvalError("No run has been started")
        self.archive_by_id(self.run_id)

    @staticmethod
    def restore_by_id(run_id: str) -> None:
        """
        Restore an archived evaluation run.
        """
        response = requests.patch(
            f"{API_HOST}/llm-behavior-eval/run/restore/{run_id}",
            headers=get_headers(),
            timeout=MODIFY_TIMEOUT,
        )
        raise_for_status_with_reason(response)

    def restore(self) -> None:
        if not self.run_id:
            raise HirundoLlmBehaviorEvalError("No run has been started")
        self.restore_by_id(self.run_id)

    @staticmethod
    def get_run_info_by_id(run_id: str) -> EvalRunRecord:
        """
        Retrieve the metadata for an evaluation run.
        """
        response = requests.get(
            f"{API_HOST}/llm-behavior-eval/run/info/{run_id}",
            headers=get_headers(),
            timeout=READ_TIMEOUT,
        )
        raise_for_status_with_reason(response)
        response_payload = response.json()
        return LlmBehaviorEval._parse_eval_run_record(response_payload)

    @staticmethod
    def list_runs(
        organization_id: int | None = None,
        archived: bool = False,
    ) -> list[EvalRunRecord]:
        """
        List evaluation runs.
        """
        response = requests.get(
            f"{API_HOST}/llm-behavior-eval/run/list",
            params={
                "eval_organization_id": organization_id,
                "archived": archived,
            },
            headers=get_headers(),
            timeout=READ_TIMEOUT,
        )
        raise_for_status_with_reason(response)
        response_payload = response.json()
        return [
            LlmBehaviorEval._parse_eval_run_record(run_record)
            for run_record in response_payload
        ]

    @staticmethod
    def _resolve_model_name(run_info: EvalRunRecord) -> str | None:
        model_source = None
        if run_info.model:
            model_source = run_info.model.model_source
        elif run_info.source_run and run_info.source_run.model:
            model_source = run_info.source_run.model.model_source

        if isinstance(model_source, HuggingFaceTransformersModelOutput):
            return model_source.model_name
        if isinstance(model_source, LocalTransformersModel):
            return model_source.local_path
        return None

    @staticmethod
    def _resolve_response_model_folder(run_info: EvalRunRecord) -> str | None:
        """Return the response directory used by the evaluation result archive."""
        if run_info.source_run_id:
            return "merged_model"
        return None

    @staticmethod
    def _check_run_by_id(
        run_id: str,
        *,
        max_retries: int = DEFAULT_MAX_RETRIES,
        stop_on_manual_approval: bool = False,
    ) -> Generator[SseRunEventData, None, None]:
        retry_count = 0
        while True:
            if retry_count > max_retries:
                raise HirundoLlmBehaviorEvalError("Max retries reached")
            last_payload = None
            with httpx.Client(timeout=SSE_TIMEOUT) as client:
                for sse_event in iter_sse_retrying(
                    client,
                    "GET",
                    f"{API_HOST}/llm-behavior-eval/run/{run_id}",
                    headers=get_headers(),
                ):
                    if sse_event.event == "ping":
                        continue
                    payload = _parse_sse_payload(sse_event.data)
                    last_payload = payload
                    yield payload
            last_state = get_state(last_payload, ("state",)) if last_payload else None
            if last_state not in {
                RunStatus.SUCCESS.value,
                RunStatus.FAILURE.value,
                RunStatus.REJECTED.value,
                RunStatus.REVOKED.value,
                RunStatus.AWAITING_MANUAL_APPROVAL.value,
            }:
                retry_count += 1
                time.sleep(RECONNECT_DELAY_SECONDS)
                continue
            if (
                last_state == RunStatus.AWAITING_MANUAL_APPROVAL.value
                and not stop_on_manual_approval
            ):
                retry_count += 1
                time.sleep(RECONNECT_DELAY_SECONDS)
                continue
            return

    @staticmethod
    @overload
    def check_run_by_id(
        run_id: str, stop_on_manual_approval: typing.Literal[True]
    ) -> LlmBehaviorEvalResults | None: ...

    @staticmethod
    @overload
    def check_run_by_id(
        run_id: str, stop_on_manual_approval: typing.Literal[False] = False
    ) -> LlmBehaviorEvalResults: ...

    @staticmethod
    @overload
    def check_run_by_id(
        run_id: str, stop_on_manual_approval: bool
    ) -> LlmBehaviorEvalResults | None: ...

    @staticmethod
    def check_run_by_id(
        run_id: str, stop_on_manual_approval: bool = False
    ) -> LlmBehaviorEvalResults | None:
        """
        Check the status of a run given its ID

        Args:
            run_id: The `run_id` produced by a `launch_eval_run` call
            stop_on_manual_approval: If True, the function will return `None` if the run is awaiting manual approval

        Returns:
            An LlmBehaviorEvalResults object with the results of the evaluation run

        Raises:
            HirundoLlmBehaviorEvalError: If the maximum number of retries is reached or if the run fails
        """
        logger.debug("Checking run with ID: %s", run_id)
        with logging_redirect_tqdm():
            progress_bar = tqdm(total=100.0)
            for iteration in LlmBehaviorEval._check_run_by_id(
                run_id, stop_on_manual_approval=stop_on_manual_approval
            ):
                state = get_state(iteration, ("state",))
                if state in STATUS_TO_PROGRESS_MAP:
                    progress_bar.set_description(STATUS_TO_TEXT_MAP[state])
                    progress_bar.n = STATUS_TO_PROGRESS_MAP[state]
                    logger.debug("Setting progress to %s", progress_bar.n)
                    progress_bar.refresh()
                    if state in [
                        RunStatus.FAILURE.value,
                        RunStatus.REJECTED.value,
                        RunStatus.REVOKED.value,
                    ]:
                        logger.error(
                            "State is failure, rejected, or revoked: %s",
                            state,
                        )
                        progress_bar.close()
                        handle_run_failure(
                            iteration,
                            error_cls=HirundoLlmBehaviorEvalError,
                            run_label="LLM behavior eval",
                        )
                    elif state == RunStatus.SUCCESS.value:
                        progress_bar.close()
                        zip_temporary_url = iteration.result
                        if not zip_temporary_url or not isinstance(
                            zip_temporary_url, str
                        ):
                            raise HirundoLlmBehaviorEvalError(
                                "LLM behavior eval run completed without a results URL."
                            )
                        run_info = LlmBehaviorEval.get_run_info_by_id(run_id)
                        model_name = LlmBehaviorEval._resolve_model_name(run_info)
                        response_model_folder = (
                            LlmBehaviorEval._resolve_response_model_folder(run_info)
                        )
                        return download_and_extract_llm_behavior_eval_zip(
                            run_id,
                            zip_temporary_url,
                            model_name,
                            response_model_folder,
                        )
                    elif (
                        state == RunStatus.AWAITING_MANUAL_APPROVAL.value
                        and stop_on_manual_approval
                    ):
                        progress_bar.close()
                        return None
                elif state is None:
                    update_progress_from_result(
                        iteration,
                        progress_bar,
                        uploading_text="LLM behavior eval run completed. Uploading results",
                        log=logger,
                    )
        raise HirundoLlmBehaviorEvalError(
            "LLM behavior eval run failed with an unknown error in check_run_by_id"
        )

    @overload
    def check_run(
        self, stop_on_manual_approval: typing.Literal[True]
    ) -> LlmBehaviorEvalResults | None: ...

    @overload
    def check_run(
        self, stop_on_manual_approval: typing.Literal[False] = False
    ) -> LlmBehaviorEvalResults: ...

    def check_run(
        self, stop_on_manual_approval: bool = False
    ) -> LlmBehaviorEvalResults | None:
        """
        Check the status of the current active instance's run.

        Returns:
            An LlmBehaviorEvalResults object with the results of the evaluation run
        """
        if not self.run_id:
            raise HirundoLlmBehaviorEvalError("No run has been started")
        return self.check_run_by_id(self.run_id, stop_on_manual_approval)

    @staticmethod
    async def acheck_run_by_id(
        run_id: str, *, max_retries: int = DEFAULT_MAX_RETRIES
    ) -> AsyncGenerator[SseRunEventData, None]:
        """
        Async version of :func:`check_run_by_id`

        Check the status of a run given its ID.

        This generator will produce values to show progress of the run.
        """
        logger.debug("Checking run with ID: %s", run_id)
        retry_count = 0
        terminal_states = {
            RunStatus.SUCCESS,
            RunStatus.FAILURE,
            RunStatus.REJECTED,
            RunStatus.REVOKED,
            RunStatus.AWAITING_MANUAL_APPROVAL,
        }
        while retry_count <= max_retries:
            last_state = None
            async with httpx.AsyncClient(timeout=SSE_TIMEOUT) as client:
                async_iterator = await aiter_sse_retrying(
                    client,
                    "GET",
                    f"{API_HOST}/llm-behavior-eval/run/{run_id}",
                    headers=get_headers(),
                )
                async for sse_event in async_iterator:
                    if sse_event.event == "ping":
                        continue
                    payload = _parse_sse_payload(sse_event.data)
                    last_state = payload.state
                    yield payload
            if last_state in terminal_states:
                return
            retry_count += 1
            await asyncio.sleep(RECONNECT_DELAY_SECONDS)
        raise HirundoLlmBehaviorEvalError("Max retries reached")

    async def acheck_run(self) -> AsyncGenerator[SseRunEventData, None]:
        """
        Async version of :func:`check_run`

        Check the status of the current active instance's run.

        This generator will produce values to show progress of the run.

        Note: This function does not handle errors nor show progress. It is expected that you do that.
        """
        if not self.run_id:
            raise HirundoLlmBehaviorEvalError("No run has been started")
        async for iteration in self.acheck_run_by_id(self.run_id):
            yield iteration
