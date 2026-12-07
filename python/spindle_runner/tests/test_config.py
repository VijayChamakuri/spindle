import pytest

from spindle_runner.config import RunnerConfig, load_config


def test_default_is_fake() -> None:
    assert load_config({}) == RunnerConfig(providers="fake")


def test_explicit_fake() -> None:
    assert load_config({"SPINDLE_PROVIDERS": "fake"}).providers == "fake"


def test_blank_value_falls_back_to_default() -> None:
    assert load_config({"SPINDLE_PROVIDERS": "  "}).providers == "fake"


def test_unknown_provider_names_the_variable() -> None:
    with pytest.raises(ValueError) as excinfo:
        load_config({"SPINDLE_PROVIDERS": "openai"})
    message = str(excinfo.value)
    assert "SPINDLE_PROVIDERS" in message
    assert "fake" in message
