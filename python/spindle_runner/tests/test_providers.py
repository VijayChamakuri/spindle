import pytest

import spindle_runner
from spindle_runner.providers import FakeModelProvider, GenerationResult, ModelProvider
from spindle_runner.tokenizer import FakeTokenizer


def test_version_is_set() -> None:
    assert spindle_runner.__version__ == "0.0.0"


def test_fake_satisfies_protocol() -> None:
    provider: ModelProvider = FakeModelProvider()
    assert provider.generate_greedy([1], 1) == GenerationResult([2], "length")


def test_next_token_is_last_plus_one() -> None:
    assert FakeModelProvider().generate_greedy([10, 20, 30], 4).token_ids == [31, 32, 33, 34]


def test_wraps_modulo_256() -> None:
    assert FakeModelProvider().generate_greedy([254], 4).token_ids == [255, 0, 1, 2]


def test_empty_prompt_starts_at_zero() -> None:
    assert FakeModelProvider().generate_greedy([], 3).token_ids == [0, 1, 2]


@pytest.mark.parametrize("n", [0, 1, 7, 300])
def test_exact_output_length(n: int) -> None:
    result = FakeModelProvider().generate_greedy([5], n)
    assert len(result.token_ids) == n
    assert result.finish_reason == "length"


def test_eos_stops_and_is_included() -> None:
    result = FakeModelProvider(eos_token_ids=frozenset({8})).generate_greedy([5], 10)
    assert result == GenerationResult([6, 7, 8], "stop")


def test_should_stop_callback() -> None:
    result = FakeModelProvider().generate_greedy([5], 10, should_stop=lambda ids: 7 in ids)
    assert result == GenerationResult([6, 7], "stop")


def test_deterministic_across_calls_and_instances() -> None:
    prompt = [3, 1, 4, 1, 5]
    first = FakeModelProvider().generate_greedy(prompt, 50)
    assert FakeModelProvider().generate_greedy(prompt, 50) == first


def test_prompt_is_not_mutated() -> None:
    prompt = [1, 2, 3]
    FakeModelProvider().generate_greedy(prompt, 5)
    assert prompt == [1, 2, 3]


def test_negative_max_new_tokens_rejected() -> None:
    with pytest.raises(ValueError, match="max_new_tokens"):
        FakeModelProvider().generate_greedy([1], -1)


def test_fake_tokenizer_round_trip() -> None:
    tok = FakeTokenizer()
    ids = tok.encode_chat(
        [{"role": "system", "content": "be brief"}, {"role": "user", "content": "héllo"}]
    )
    assert tok.decode(ids) == "<system>be brief\n<user>héllo\n<assistant>"
    assert all(0 <= i < 256 for i in ids)
