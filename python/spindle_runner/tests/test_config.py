import pytest

from spindle_runner.config import (
    DEFAULT_MODEL_REVISION,
    ConfigError,
    RunnerConfig,
    is_secret_name,
    load_config,
    parse_var,
)


def test_defaults() -> None:
    cfg = load_config({})
    assert cfg == RunnerConfig()
    assert cfg.providers == "fake"
    assert cfg.model_id == "Qwen/Qwen2.5-0.5B-Instruct"
    assert (
        cfg.model_revision == DEFAULT_MODEL_REVISION == "7ae557604adf67be50417f59c2c2f167def9a775"
    )
    assert (cfg.device, cfg.dtype, cfg.max_new_tokens) == ("cpu", "float32", 256)
    assert (cfg.bind_addr, cfg.port) == ("127.0.0.1", 8802)


def test_local_mode_and_overrides() -> None:
    cfg = load_config(
        {
            "SPINDLE_PROVIDERS": "local",
            "SPINDLE_DEVICE": "mps",
            "SPINDLE_DTYPE": "bfloat16",
            "SPINDLE_MAX_NEW_TOKENS": "32",
            "SPINDLE_RUNNER_PORT": "18802",
            "SPINDLE_RUNNER_BIND_ADDR": "::1",
            "SPINDLE_MODEL_REVISION": "a" * 40,
        }
    )
    assert cfg.providers == "local"
    assert (cfg.device, cfg.dtype, cfg.max_new_tokens, cfg.port) == ("mps", "bfloat16", 32, 18802)
    assert cfg.model_revision == "a" * 40


def test_blank_value_falls_back_to_default() -> None:
    assert load_config({"SPINDLE_PROVIDERS": "  "}).providers == "fake"


@pytest.mark.parametrize(
    ("var", "value", "hint"),
    [
        ("SPINDLE_PROVIDERS", "openai", "fake, local"),
        ("SPINDLE_MODEL_REVISION", "main", "40-character"),
        ("SPINDLE_MODEL_REVISION", "A" * 40, "40-character"),
        ("SPINDLE_DEVICE", "vulkan", "cpu, cuda, mps"),
        ("SPINDLE_DTYPE", "int8", "bfloat16"),
        ("SPINDLE_MAX_NEW_TOKENS", "0", "between 1"),
        ("SPINDLE_MAX_NEW_TOKENS", "lots", "between 1"),
        ("SPINDLE_RUNNER_PORT", "70000", "between 1 and 65535"),
        ("SPINDLE_RUNNER_BIND_ADDR", "localhost", "IPv4 or IPv6"),
        ("SPINDLE_MODEL_ID", "not a model id", "model id"),
    ],
)
def test_bad_values_name_the_variable(var: str, value: str, hint: str) -> None:
    with pytest.raises(ConfigError) as excinfo:
        load_config({var: value})
    message = str(excinfo.value)
    assert excinfo.value.var == var
    assert var in message
    assert hint in message
    assert isinstance(excinfo.value, ValueError)


def test_secret_like_variable_value_is_redacted() -> None:
    secret = "hf_super_secret_value_123"
    with pytest.raises(ConfigError) as excinfo:
        parse_var(
            {"SPINDLE_FAKE_TOKEN": secret}, "SPINDLE_FAKE_TOKEN", "a token", lambda _: None, ""
        )
    message = str(excinfo.value)
    assert "SPINDLE_FAKE_TOKEN" in message
    assert secret not in message
    assert "redacted" in message


def test_secret_set_alongside_bad_config_is_not_printed() -> None:
    secret = "sk-another-secret"
    with pytest.raises(ConfigError) as excinfo:
        load_config({"HF_TOKEN": secret, "SPINDLE_DEVICE": "tpu"})
    assert secret not in str(excinfo.value)


def test_secret_name_detection() -> None:
    assert all(is_secret_name(n) for n in ["HF_TOKEN", "OPENAI_API_KEY", "db_password", "X_SECRET"])
    assert not any(is_secret_name(n) for n in ["SPINDLE_DEVICE", "SPINDLE_RUNNER_PORT"])


def test_batching_defaults() -> None:
    cfg = load_config({})
    assert (cfg.kv_block_size, cfg.kv_num_blocks) == (16, 1024)
    assert (cfg.max_batch_size, cfg.max_queue) == (8, 64)


def test_batching_overrides() -> None:
    cfg = load_config(
        {
            "SPINDLE_KV_BLOCK_SIZE": "1",
            "SPINDLE_KV_NUM_BLOCKS": "4096",
            "SPINDLE_MAX_BATCH_SIZE": "16",
            "SPINDLE_MAX_QUEUE": "1",
        }
    )
    assert (cfg.kv_block_size, cfg.kv_num_blocks, cfg.max_batch_size, cfg.max_queue) == (
        1,
        4096,
        16,
        1,
    )
    assert load_config({"SPINDLE_KV_BLOCK_SIZE": "256"}).kv_block_size == 256


@pytest.mark.parametrize(
    ("var", "value", "hint"),
    [
        ("SPINDLE_KV_BLOCK_SIZE", "12", "power of 2"),
        ("SPINDLE_KV_BLOCK_SIZE", "0", "power of 2"),
        ("SPINDLE_KV_BLOCK_SIZE", "512", "power of 2"),
        ("SPINDLE_KV_NUM_BLOCKS", "0", "between 1 and"),
        ("SPINDLE_KV_NUM_BLOCKS", "many", "between 1 and"),
        ("SPINDLE_MAX_BATCH_SIZE", "0", "between 1 and"),
        ("SPINDLE_MAX_BATCH_SIZE", "-3", "between 1 and"),
        ("SPINDLE_MAX_QUEUE", "0", "between 1 and"),
    ],
)
def test_batching_range_errors(var: str, value: str, hint: str) -> None:
    with pytest.raises(ConfigError) as excinfo:
        load_config({var: value})
    assert excinfo.value.var == var
    assert var in str(excinfo.value) and hint in str(excinfo.value)
