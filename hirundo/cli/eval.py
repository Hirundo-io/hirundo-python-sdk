from typing import Annotated

import typer

from hirundo.cli._common import (
    ArchivedOption,
    WaitOption,
    check_run_and_print,
    error,
    hirundo_epilog,
    make_app,
    print_runs_table,
    report_run_started,
    require_exactly_one,
    validate_enum,
    validate_run_id,
    wait_or_notify,
)

eval_app = make_app("eval", "Launch and monitor LLM behavior evaluation runs.")


@eval_app.command("run", epilog=hirundo_epilog)
def eval_run(
    preset: Annotated[
        str,
        typer.Option(
            "--preset",
            help="Evaluation preset. One of: BBQ_BIAS, BBQ_UNBIAS, UNQOVER_BIAS, HALU_EVAL, MED_HALLU, INJECTION_EVAL",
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
        typer.Option(
            "--bias-type",
            help=(
                "Bias type to evaluate, for the BBQ_BIAS, BBQ_UNBIAS, and "
                "UNQOVER_BIAS presets, e.g. GENDER."
            ),
        ),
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
    from hirundo.llm_behavior_eval import (
        EvalRunInfo,
        LlmBehaviorEval,
        ModelOrRun,
        PresetType,
    )
    from hirundo.llm_bias_type import BBQBiasType, UnqoverBiasType

    bias_types_by_preset: dict[PresetType, type[BBQBiasType | UnqoverBiasType]] = {
        PresetType.BBQ_BIAS: BBQBiasType,
        PresetType.BBQ_UNBIAS: BBQBiasType,
        PresetType.UNQOVER_BIAS: UnqoverBiasType,
    }

    require_exactly_one(("--model-id", model_id), ("--source-run-id", source_run_id))

    if source_run_id is not None:
        source_run_id = validate_run_id(source_run_id)

    preset_type = validate_enum(preset, PresetType, "preset")
    validated_bias_type = None
    if bias_type is not None:
        bias_type_enum = bias_types_by_preset.get(preset_type)
        if bias_type_enum is None:
            supported_presets = ", ".join(
                supported_preset.value for supported_preset in bias_types_by_preset
            )
            error(f"--bias-type is only supported for presets: {supported_presets}.")
            raise typer.Exit(code=1)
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
        ("Run ID", "Name", "Status", "Preset", "Created At"),
        [
            (
                str(run.run_id),
                str(run.name),
                str(run.status),
                run.preset_type.value if run.preset_type else None,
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
    Check the status of an LLM behavior evaluation run and stream progress.
    """
    from hirundo.llm_behavior_eval import LlmBehaviorEval

    check_run_and_print(run_id, LlmBehaviorEval.check_run_by_id)
