from __future__ import annotations

import pytest

from spindle_runner.engine import GreedyEngine, PromptTooLongError
from spindle_runner.model import load_model

PROMPT = [5, 17, 300, 42]


@pytest.fixture
def engine(tiny_checkpoint) -> GreedyEngine:
    return GreedyEngine(load_model(tiny_checkpoint(seed=1)), eos_token_ids=frozenset())


def test_cap_gives_length(engine: GreedyEngine) -> None:
    result = engine.generate_greedy(PROMPT, 9)
    assert len(result.token_ids) == 9
    assert result.finish_reason == "length"


def test_eos_gives_stop_and_includes_eos(engine: GreedyEngine) -> None:
    free_run = engine.generate_greedy(PROMPT, 10).token_ids
    eos = free_run[3]
    first = free_run.index(eos)
    engine.eos_token_ids = frozenset({eos})
    result = engine.generate_greedy(PROMPT, 10)
    assert result.finish_reason == "stop"
    assert result.token_ids == free_run[: first + 1]


def test_should_stop_callback(engine: GreedyEngine) -> None:
    result = engine.generate_greedy(PROMPT, 10, should_stop=lambda ids: len(ids) == 2)
    assert len(result.token_ids) == 2
    assert result.finish_reason == "stop"


def test_zero_tokens_and_bad_inputs(engine: GreedyEngine) -> None:
    assert engine.generate_greedy(PROMPT, 0).token_ids == []
    with pytest.raises(ValueError):
        engine.generate_greedy([], 3)
    with pytest.raises(ValueError):
        engine.generate_greedy(PROMPT, -1)
    with pytest.raises(PromptTooLongError):
        engine.generate_greedy(PROMPT, engine.max_context)


def test_deterministic(engine: GreedyEngine) -> None:
    assert engine.generate_greedy(PROMPT, 12) == engine.generate_greedy(PROMPT, 12)
