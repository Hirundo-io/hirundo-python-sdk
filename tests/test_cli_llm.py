import json
from unittest.mock import Mock

import pytest
from hirundo._llm_sources import (
    HuggingFaceTransformersModelOutput,
    LocalTransformersModel,
)
from hirundo.cli import app
from hirundo.unlearning_llm import LlmModel, LlmModelOut
from tests.cli_test_helpers import CREATED_AT, use_wide_console
from typer.testing import CliRunner


def _llm_model(
    model_id: int,
    model_name: str,
    model_source: HuggingFaceTransformersModelOutput | LocalTransformersModel,
) -> LlmModelOut:
    return LlmModelOut(
        id=model_id,
        organization_id=7,
        creator_id=3,
        creator_name="Test User",
        created_at=CREATED_AT,
        updated_at=CREATED_AT,
        model_name=model_name,
        model_source=model_source,
    )


def test_llm_list_prints_each_model(monkeypatch: pytest.MonkeyPatch) -> None:
    llm_models = [
        _llm_model(
            11,
            "hub-llm",
            HuggingFaceTransformersModelOutput(model_name="org/hub-model"),
        ),
        _llm_model(12, "disk-llm", LocalTransformersModel(local_path="/models/x")),
    ]

    list_mock = Mock(return_value=llm_models)
    monkeypatch.setattr(LlmModel, "list", list_mock)
    use_wide_console(monkeypatch)

    result = CliRunner().invoke(app, ["llm", "list"])

    assert result.exit_code == 0, result.output
    list_mock.assert_called_once_with(organization_id=None)
    for expected_text in (
        "11",
        "hub-llm",
        "huggingface_transformers",
        "org/hub-model",
        "12",
        "disk-llm",
        "local_transformers",
        "/models/x",
        CREATED_AT.isoformat(),
    ):
        assert expected_text in result.output


def test_llm_list_filters_by_organization(monkeypatch: pytest.MonkeyPatch) -> None:
    list_mock = Mock(return_value=[])
    monkeypatch.setattr(LlmModel, "list", list_mock)

    result = CliRunner().invoke(app, ["llm", "list", "--organization-id", "7"])

    assert result.exit_code == 0, result.output
    list_mock.assert_called_once_with(organization_id=7)


def test_llm_list_emits_json_array(monkeypatch: pytest.MonkeyPatch) -> None:
    llm_model = _llm_model(
        11, "hub-llm", HuggingFaceTransformersModelOutput(model_name="org/hub-model")
    )
    monkeypatch.setattr(LlmModel, "list", Mock(return_value=[llm_model]))

    result = CliRunner().invoke(app, ["llm", "list", "-o", "json"])

    assert result.exit_code == 0, result.output
    assert json.loads(result.stdout) == [
        {
            "id": 11,
            "name": "hub-llm",
            "source_type": "huggingface_transformers",
            "source": "org/hub-model",
            "created_at": CREATED_AT.isoformat(),
        }
    ]
