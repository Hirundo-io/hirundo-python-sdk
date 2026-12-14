from typing import Annotated

import typer

from hirundo.cli._common import (
    ArchivedOption,
    WaitOption,
    enum_or_raw_value,
    enum_values,
    error,
    hirundo_epilog,
    make_app,
    print_runs_table,
    report_results,
    report_run_started,
    require_exactly_one,
    validate_enum,
    validate_run_id,
    wait_or_notify,
)
from hirundo.llm_behavior_eval import PresetType
from hirundo.llm_bias_type import BBQBiasType, UnqoverBiasType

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
):
    """
    Launch an LLM behavior evaluation run.

    Either --model-id or --source-run-id must be provided.
    """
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
            error(f"--bias-type is only supported for presets: {supported_presets}.")
            raise typer.Exit(code=1)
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

    wait_or_notify(run_id, LlmBehaviorEval.check_run_by_id, "eval", wait)


@eval_app.command("list", epilog=hirundo_epilog)
def eval_list(archived: ArchivedOption = False):
    """
    List LLM behavior evaluation runs.
    """
    from hirundo.llm_behavior_eval import LlmBehaviorEval

    runs = LlmBehaviorEval.list_runs(archived=archived)
    print_runs_table(
        "Eval Runs:",
        ("Run ID", "Name", "Status", "Framework", "Preset", "Created At"),
        [
            (
                str(run.run_id),
                str(run.name),
                str(run.status),
                enum_or_raw_value(run.framework),
                enum_or_raw_value(run.preset_type),
                run.created_at.isoformat(),
            )
            for run in runs
        ],
    )


@eval_app.command("check", epilog=hirundo_epilog)
def eval_check(
    run_id: Annotated[str, typer.Argument(help="The run ID to check.")],
):
    """
    Check the status of an LLM evaluation run and stream progress.
    """
    from hirundo.external_eval import ExternalEval
    from hirundo.llm_behavior_eval import EvalFramework, LlmBehaviorEval

    validated_run_id = validate_run_id(run_id)
    run_info = LlmBehaviorEval.get_run_info_by_id(validated_run_id)
    check_fn = (
        ExternalEval.check_run_by_id
        if run_info.framework is EvalFramework.INSPECT_EVALS
        else LlmBehaviorEval.check_run_by_id
    )
    report_results(check_fn(validated_run_id))
