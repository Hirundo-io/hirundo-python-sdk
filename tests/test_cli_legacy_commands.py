from unittest.mock import Mock

import pytest
import typer
from hirundo._env import EnvLocation
from hirundo.cli import KeyStorage, RunType, check_run, setup
from hirundo.cli.unlearning import unlearning_run
from hirundo.external_eval import ExternalEval
from hirundo.unlearning_llm import LlmUnlearningCapabilities, LlmUnlearningRun


def test_setup_uses_one_environment_location_for_both_values(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    save_api_host_mock = Mock(return_value="https://app.hirundo.io")
    save_api_key_mock = Mock()
    monkeypatch.setattr("hirundo.cli._preferred_env_location", lambda: EnvLocation.HOME)
    monkeypatch.setattr("hirundo.cli._save_api_host", save_api_host_mock)
    monkeypatch.setattr("hirundo.cli._save_api_key", save_api_key_mock)

    setup("secret-key", "https://app.hirundo.io")

    save_api_host_mock.assert_called_once_with(
        "https://app.hirundo.io", EnvLocation.HOME
    )
    save_api_key_mock.assert_called_once_with(
        "secret-key",
        "https://app.hirundo.io",
        KeyStorage.AUTO,
        EnvLocation.HOME,
    )


def test_legacy_check_allows_dotted_external_run_id(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    check_run_by_id_mock = Mock(return_value=None)
    monkeypatch.setattr(ExternalEval, "check_run_by_id", check_run_by_id_mock)

    check_run("inspect.run-1", RunType.EXTERNAL_EVALUATION)

    check_run_by_id_mock.assert_called_once_with("inspect.run-1")


def _mock_unlearning_run(
    monkeypatch: pytest.MonkeyPatch, refusal_unlearning_enabled: bool
) -> Mock:
    launch_mock = Mock(return_value="behavior-run")
    monkeypatch.setattr(
        LlmUnlearningRun,
        "get_capabilities",
        lambda: LlmUnlearningCapabilities(
            refusal_unlearning_enabled=refusal_unlearning_enabled
        ),
    )
    monkeypatch.setattr(LlmUnlearningRun, "launch", launch_mock)
    return launch_mock


@pytest.mark.parametrize(
    ("security", "refusal", "expected_type"),
    [(True, False, "SECURITY"), (False, True, "REFUSAL")],
)
def test_unlearning_run_supports_flag_behaviors(
    monkeypatch: pytest.MonkeyPatch, security: bool, refusal: bool, expected_type: str
) -> None:
    launch_mock = _mock_unlearning_run(monkeypatch, refusal_unlearning_enabled=True)

    unlearning_run(42, security=security, refusal=refusal, wait=False)

    run_info = launch_mock.call_args.args[1]
    assert run_info.target_behaviors[0].type == expected_type


def test_unlearning_run_rejects_refusal_when_capability_is_disabled(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    launch_mock = _mock_unlearning_run(monkeypatch, refusal_unlearning_enabled=False)

    with pytest.raises(typer.BadParameter, match="not enabled"):
        unlearning_run(42, refusal=True, wait=False)

    launch_mock.assert_not_called()
