from typing import Annotated, Self

import typer

from hirundo.cli._common import (
    ArchivedOption,
    OutputFormat,
    OutputOption,
    RunSummary,
    WaitOption,
    check_and_emit_run,
    emit_rows,
    enum_or_raw_value,
    enum_values,
    fail,
    hirundo_epilog,
    make_app,
    report_run_started,
    require_exactly_one,
    set_output_format,
    validate_enum,
    validate_run_id,
    wait_and_emit_run,
)
from hirundo.llm_behavior_eval import EvalRunRecord, PresetType
from hirundo.llm_bias_type import BBQBiasType, UnqoverBiasType


class EvalRunSummary(RunSummary):
    """One row of an evaluation run listing, with its framework and preset."""

    framework: str | None
    preset: str | None

    @classmethod
    def from_eval_run(cls, run_record: EvalRunRecord) -> Self:
        """Summarize an evaluation run for list output.

        Args:
            run_record: Run returned by ``LlmBehaviorEval.list_runs``.

        Returns:
            The run's name, ID, status, framework, preset and creation time.
        """
        return cls(
            **RunSummary.from_run_record(run_record).model_dump(),
            framework=enum_or_raw_value(run_record.framework),
            preset=enum_or_raw_value(run_record.preset_type),
        )


eval_app = make_app("eval", "Launch and monitor LLM behavior evaluation runs.")

_BIAS_TYPES_BY_PRESET: dict[PresetType, type[BBQBiasType | UnqoverBiasType]] = {
    PresetType.BBQ_BIAS: BBQBiasType,
    PresetType.BBQ_UNBIAS: BBQBiasType,
    PresetType.UNQOVER_BIAS: UnqoverBiasType,
}
_BIAS_TYPE_HELP = "Bias type to evaluate (default: ALL). " + "; ".join(
    f"{preset.value}: {enum_values(bias_type_enum)}"
    for preset, bias_type_enum in _BIAS_TYPES_BY_PRESET.items()
)


@eval_app.command("run", epilog=hirundo_epilog)
def eval_run(
    preset: Annotated[
        str,
        typer.Option(
            "--preset",
            help=f"Evaluation preset. One of: {enum_values(PresetType)}",
        ),
    ],
    model_id: Annotated[
        int | None,
        typer.Option("--model-id", help="ID of the LLM model to evaluate."),
    ] = None,
    source_run_id: Annotated[
        str | None,
        typer.Option("--source-run-id", help="ID of the unlearning run to evaluate."),
    ] = None,
    bias_type: Annotated[
        str | None,
        typer.Option("--bias-type", help=_BIAS_TYPE_HELP),
    ] = None,
    name: Annotated[
        str | None,
        typer.Option("--name", help="Optional name for this evaluation run."),
    ] = None,
    wait: WaitOption = True,
    output: OutputOption = OutputFormat.text,
):
    """
    Launch a supported behavior preset on the server's Inspect worker.

    Either --model-id or --source-run-id must be provided.
    """
    set_output_format(output)
    from hirundo.llm_behavior_eval import EvalRunInfo, LlmBehaviorEval, ModelOrRun

    require_exactly_one(("--model-id", model_id), ("--source-run-id", source_run_id))

    if source_run_id is not None:
        source_run_id = validate_run_id(source_run_id)

    preset_type = validate_enum(preset, PresetType, "preset")
    bias_type_enum = _BIAS_TYPES_BY_PRESET.get(preset_type)
    validated_bias_type = None
    if bias_type_enum is None:
        if bias_type is not None:
            supported_presets = ", ".join(
                supported_preset.value for supported_preset in _BIAS_TYPES_BY_PRESET
            )
            fail(f"--bias-type is only supported for presets: {supported_presets}.")
    elif bias_type is None:
        # The evaluation worker requires a bias type for these presets.
        validated_bias_type = bias_type_enum.ALL
    else:
        validated_bias_type = validate_enum(bias_type, bias_type_enum, "bias type")
    model_or_run = ModelOrRun.MODEL if model_id is not None else ModelOrRun.RUN
    run_info = EvalRunInfo(
        model_id=model_id,
        source_run_id=source_run_id,
        preset_type=preset_type,
        bias_type=validated_bias_type,
        name=name,
    )

    run_id = LlmBehaviorEval.launch_eval_run(model_or_run, run_info)
    report_run_started("Eval", run_id)

    wait_and_emit_run(run_id, LlmBehaviorEval.check_run_by_id, "eval", wait)


@eval_app.command("list", epilog=hirundo_epilog)
def eval_list(
    archived: ArchivedOption = False,
    output: OutputOption = OutputFormat.text,
):
    """
    List LLM behavior evaluation runs.
    """
    set_output_format(output)
    from hirundo.llm_behavior_eval import LlmBehaviorEval

    run_records = LlmBehaviorEval.list_runs(archived=archived)
    emit_rows(
        "Eval Runs:",
        [
            ("Run ID", "run_id"),
            ("Name", "name"),
            ("Status", "status"),
            ("Framework", "framework"),
            ("Preset", "preset"),
            ("Created At", "created_at"),
        ],
        [EvalRunSummary.from_eval_run(run_record) for run_record in run_records],
    )


@eval_app.command("check", epilog=hirundo_epilog)
def eval_check(
    run_id: Annotated[str, typer.Argument(help="The run ID to check.")],
    output: OutputOption = OutputFormat.text,
):
    """
    Check the status of an LLM evaluation run and stream progress.
    """
    set_output_format(output)
    from hirundo.external_eval import ExternalEval
    from hirundo.llm_behavior_eval import EvalFramework, LlmBehaviorEval

    validated_run_id = validate_run_id(run_id)
    run_info = LlmBehaviorEval.get_run_info_by_id(validated_run_id)
    if not isinstance(run_info.framework, EvalFramework):
        fail(f"Unsupported evaluation framework: {run_info.framework}")
    if run_info.result_format == "legacy":
        fail("Unsupported legacy evaluation archive. Open the original ZIP directly.")
    if run_info.result_format not in (None, "inspect"):
        fail(f"Unsupported evaluation result format: {run_info.result_format}")
    check_fn = (
        ExternalEval.check_run_by_id
        if run_info.framework is EvalFramework.INSPECT_EVALS
        else LlmBehaviorEval.check_run_by_id
    )
    check_and_emit_run(validated_run_id, check_fn, validate=False)
