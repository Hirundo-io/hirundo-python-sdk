from typing import Annotated

import typer
from pydantic import BaseModel

from hirundo._llm_sources import HuggingFaceTransformersModelOutput, LlmSourcesOutput
from hirundo.cli._common import (
    OutputFormat,
    OutputOption,
    emit_rows,
    hirundo_epilog,
    make_app,
    set_output_format,
)

llm_app = make_app("llm", "List the LLMs available for unlearning and evaluation.")


def _source_label(model_source: LlmSourcesOutput) -> str:
    if isinstance(model_source, HuggingFaceTransformersModelOutput):
        return model_source.model_name
    return model_source.local_path


class LlmSummary(BaseModel):
    """One row of the LLM listing."""

    id: int
    name: str
    source_type: str
    source: str
    created_at: str


@llm_app.command("list", epilog=hirundo_epilog)
def llm_list(
    organization_id: Annotated[
        int | None,
        typer.Option(
            "--organization-id",
            help="Only list LLMs that belong to this organization.",
        ),
    ] = None,
    output: OutputOption = OutputFormat.text,
):
    """
    List LLMs registered in Hirundo.

    Use the ID column as --model-id for eval runs or as the model ID argument
    for unlearning runs.
    """
    set_output_format(output)
    from hirundo.unlearning_llm import LlmModel

    llm_models = LlmModel.list(organization_id=organization_id)
    items = [
        LlmSummary(
            id=llm_model.id,
            name=llm_model.model_name,
            source_type=llm_model.model_source.type.value,
            source=_source_label(llm_model.model_source),
            created_at=llm_model.created_at.isoformat(),
        )
        for llm_model in llm_models
    ]
    emit_rows(
        "LLMs:",
        [
            ("ID", "id"),
            ("Name", "name"),
            ("Source Type", "source_type"),
            ("Source", "source"),
            ("Created At", "created_at"),
        ],
        items,
    )
