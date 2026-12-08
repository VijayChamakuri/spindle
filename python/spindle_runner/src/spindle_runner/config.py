"""Runner configuration, parsed once at startup and failing fast on invalid values.

Every reader takes an injectable mapping (defaulting to ``os.environ``), so tests never
touch the real process environment. Errors name the variable and the accepted format; the
rejected value is echoed only when the variable name does not look secret.
"""

from __future__ import annotations

import ipaddress
import os
import re
from collections.abc import Callable, Mapping
from dataclasses import dataclass

PROVIDERS_VAR = "SPINDLE_PROVIDERS"
MODEL_ID_VAR = "SPINDLE_MODEL_ID"
MODEL_REVISION_VAR = "SPINDLE_MODEL_REVISION"
DEVICE_VAR = "SPINDLE_DEVICE"
DTYPE_VAR = "SPINDLE_DTYPE"
MAX_NEW_TOKENS_VAR = "SPINDLE_MAX_NEW_TOKENS"
RUNNER_BIND_ADDR_VAR = "SPINDLE_RUNNER_BIND_ADDR"
RUNNER_PORT_VAR = "SPINDLE_RUNNER_PORT"
RUNNER_MODE_VAR = "SPINDLE_RUNNER_MODE"
KV_BLOCK_SIZE_VAR = "SPINDLE_KV_BLOCK_SIZE"
KV_NUM_BLOCKS_VAR = "SPINDLE_KV_NUM_BLOCKS"
MAX_BATCH_SIZE_VAR = "SPINDLE_MAX_BATCH_SIZE"
MAX_QUEUE_VAR = "SPINDLE_MAX_QUEUE"
WEIGHTS_VAR = "SPINDLE_WEIGHTS"
SPECULATIVE_VAR = "SPINDLE_SPECULATIVE"
DRAFT_MODEL_ID_VAR = "SPINDLE_DRAFT_MODEL_ID"
DRAFT_MODEL_REVISION_VAR = "SPINDLE_DRAFT_MODEL_REVISION"
LORA_DIR_VAR = "SPINDLE_LORA_DIR"

SUPPORTED_PROVIDERS = frozenset({"fake", "local"})
SUPPORTED_DEVICES = frozenset({"cpu", "mps", "cuda"})
SUPPORTED_DTYPES = frozenset({"float32", "bfloat16", "float16"})
SUPPORTED_WEIGHTS = frozenset({"fp32", "int8", "int4"})
SUPPORTED_SPECULATIVE = frozenset({"off", "ngram", "draft"})
SPECULATIVE_K = 4

DEFAULT_PROVIDERS = "fake"
DEFAULT_WEIGHTS = "fp32"
DEFAULT_SPECULATIVE = "off"
DEFAULT_MODEL_ID = "Qwen/Qwen2.5-0.5B-Instruct"
# Pinned commit of Qwen/Qwen2.5-0.5B-Instruct, verified ungated and apache-2.0 at M1.
DEFAULT_MODEL_REVISION = "7ae557604adf67be50417f59c2c2f167def9a775"
DEFAULT_DEVICE = "cpu"
DEFAULT_DTYPE = "float32"
DEFAULT_MAX_NEW_TOKENS = 256
DEFAULT_RUNNER_BIND_ADDR = "127.0.0.1"
DEFAULT_RUNNER_PORT = 8802
DEFAULT_RUNNER_MODE = "standalone"
DEFAULT_KV_BLOCK_SIZE = 16
DEFAULT_KV_NUM_BLOCKS = 1024
DEFAULT_MAX_BATCH_SIZE = 8
DEFAULT_MAX_QUEUE = 64

KV_BLOCK_SIZE_LIMIT = 256
KV_NUM_BLOCKS_LIMIT = 1_000_000
MAX_BATCH_SIZE_LIMIT = 1024
MAX_QUEUE_LIMIT = 100_000

MAX_NEW_TOKENS_LIMIT = 32768

_SECRET_MARKERS = ("KEY", "TOKEN", "SECRET", "PASSWORD")
_REVISION_RE = re.compile(r"^[0-9a-f]{40}$")
_MODEL_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*/[A-Za-z0-9][A-Za-z0-9._-]*$")


def is_secret_name(name: str) -> bool:
    """True when a variable name suggests it holds a credential."""
    upper = name.upper()
    return any(marker in upper for marker in _SECRET_MARKERS)


class ConfigError(ValueError):
    """A configuration variable held a value that could not be parsed."""

    def __init__(self, var: str, expected: str, raw: str) -> None:
        self.var = var
        self.expected = expected
        shown = "(value redacted)" if is_secret_name(var) else f"got {raw!r}"
        super().__init__(f"invalid {var}: expected {expected}, {shown}")


def parse_var[T](
    env: Mapping[str, str],
    var: str,
    expected: str,
    parse: Callable[[str], T | None],
    default: T,
) -> T:
    """Read ``var`` from ``env`` and parse it; unset or blank gives ``default``.

    ``parse`` returns ``None`` (or raises ``ValueError``) for an invalid value, which
    becomes a :class:`ConfigError` naming ``var``.
    """
    raw = env.get(var)
    if raw is None or not raw.strip():
        return default
    try:
        value = parse(raw.strip())
    except ValueError:
        value = None
    if value is None:
        raise ConfigError(var, expected, raw)
    return value


def _one_of(choices: frozenset[str]) -> Callable[[str], str | None]:
    return lambda s: s if s in choices else None


def _int_in(lo: int, hi: int) -> Callable[[str], int | None]:
    def parse(s: str) -> int | None:
        n = int(s)
        return n if lo <= n <= hi else None

    return parse


def _power_of_two(lo: int, hi: int) -> Callable[[str], int | None]:
    def parse(s: str) -> int | None:
        n = int(s)
        return n if lo <= n <= hi and n & (n - 1) == 0 else None

    return parse


def _ip(s: str) -> str | None:
    return s if ipaddress.ip_address(s).is_loopback else None


@dataclass(frozen=True)
class RunnerConfig:
    """Parsed runner configuration."""

    providers: str = DEFAULT_PROVIDERS
    model_id: str = DEFAULT_MODEL_ID
    model_revision: str = DEFAULT_MODEL_REVISION
    device: str = DEFAULT_DEVICE
    attention: str | None = None
    cuda_graphs: bool = True
    dtype: str = DEFAULT_DTYPE
    max_new_tokens: int = DEFAULT_MAX_NEW_TOKENS
    bind_addr: str = DEFAULT_RUNNER_BIND_ADDR
    port: int = DEFAULT_RUNNER_PORT
    mode: str = DEFAULT_RUNNER_MODE
    kv_block_size: int = DEFAULT_KV_BLOCK_SIZE
    kv_num_blocks: int = DEFAULT_KV_NUM_BLOCKS
    max_batch_size: int = DEFAULT_MAX_BATCH_SIZE
    max_queue: int = DEFAULT_MAX_QUEUE
    weights: str = DEFAULT_WEIGHTS
    speculative: str = DEFAULT_SPECULATIVE
    draft_model_id: str | None = None
    draft_model_revision: str | None = None
    lora_dir: str | None = None


def _choices(values: frozenset[str]) -> str:
    return "one of [" + ", ".join(sorted(values)) + "]"


def load_config(env: Mapping[str, str] | None = None) -> RunnerConfig:
    """Parse configuration from ``env`` (defaults to ``os.environ``).

    Raises:
        ConfigError: (a ``ValueError``) naming the first invalid variable.
    """
    source: Mapping[str, str] = os.environ if env is None else env
    cfg = RunnerConfig(
        providers=parse_var(
            source,
            PROVIDERS_VAR,
            _choices(SUPPORTED_PROVIDERS),
            _one_of(SUPPORTED_PROVIDERS),
            DEFAULT_PROVIDERS,
        ),
        model_id=parse_var(
            source,
            MODEL_ID_VAR,
            "a Hugging Face model id such as Qwen/Qwen2.5-0.5B-Instruct",
            lambda s: s if _MODEL_ID_RE.match(s) else None,
            DEFAULT_MODEL_ID,
        ),
        model_revision=parse_var(
            source,
            MODEL_REVISION_VAR,
            "a full 40-character lowercase hex commit sha",
            lambda s: s if _REVISION_RE.match(s) else None,
            DEFAULT_MODEL_REVISION,
        ),
        device=parse_var(
            source,
            DEVICE_VAR,
            _choices(SUPPORTED_DEVICES),
            _one_of(SUPPORTED_DEVICES),
            DEFAULT_DEVICE,
        ),
        attention=parse_var(
            source,
            "SPINDLE_ATTENTION",
            "one of [torch, triton]",
            _one_of(frozenset({"torch", "triton"})),
            None,
        ),
        cuda_graphs=parse_var(
            source,
            "SPINDLE_CUDA_GRAPHS",
            "0 or 1",
            {"0": False, "1": True}.get,
            True,
        ),
        dtype=parse_var(
            source,
            DTYPE_VAR,
            _choices(SUPPORTED_DTYPES),
            _one_of(SUPPORTED_DTYPES),
            DEFAULT_DTYPE,
        ),
        max_new_tokens=parse_var(
            source,
            MAX_NEW_TOKENS_VAR,
            f"an integer between 1 and {MAX_NEW_TOKENS_LIMIT}",
            _int_in(1, MAX_NEW_TOKENS_LIMIT),
            DEFAULT_MAX_NEW_TOKENS,
        ),
        bind_addr=parse_var(
            source,
            RUNNER_BIND_ADDR_VAR,
            "a loopback IPv4 or IPv6 address such as 127.0.0.1",
            _ip,
            DEFAULT_RUNNER_BIND_ADDR,
        ),
        port=parse_var(
            source,
            RUNNER_PORT_VAR,
            "an integer port between 1 and 65535",
            _int_in(1, 65535),
            DEFAULT_RUNNER_PORT,
        ),
        mode=parse_var(
            source,
            RUNNER_MODE_VAR,
            "one of [standalone, worker]",
            _one_of(frozenset({"standalone", "worker"})),
            DEFAULT_RUNNER_MODE,
        ),
        kv_block_size=parse_var(
            source,
            KV_BLOCK_SIZE_VAR,
            f"a power of 2 between 1 and {KV_BLOCK_SIZE_LIMIT} (tokens per KV block)",
            _power_of_two(1, KV_BLOCK_SIZE_LIMIT),
            DEFAULT_KV_BLOCK_SIZE,
        ),
        kv_num_blocks=parse_var(
            source,
            KV_NUM_BLOCKS_VAR,
            f"an integer between 1 and {KV_NUM_BLOCKS_LIMIT} (KV blocks in the pool)",
            _int_in(1, KV_NUM_BLOCKS_LIMIT),
            DEFAULT_KV_NUM_BLOCKS,
        ),
        max_batch_size=parse_var(
            source,
            MAX_BATCH_SIZE_VAR,
            f"an integer between 1 and {MAX_BATCH_SIZE_LIMIT} (running requests per step)",
            _int_in(1, MAX_BATCH_SIZE_LIMIT),
            DEFAULT_MAX_BATCH_SIZE,
        ),
        max_queue=parse_var(
            source,
            MAX_QUEUE_VAR,
            f"an integer between 1 and {MAX_QUEUE_LIMIT} (waiting requests)",
            _int_in(1, MAX_QUEUE_LIMIT),
            DEFAULT_MAX_QUEUE,
        ),
        weights=parse_var(
            source,
            WEIGHTS_VAR,
            _choices(SUPPORTED_WEIGHTS),
            _one_of(SUPPORTED_WEIGHTS),
            DEFAULT_WEIGHTS,
        ),
        speculative=parse_var(
            source,
            SPECULATIVE_VAR,
            _choices(SUPPORTED_SPECULATIVE),
            _one_of(SUPPORTED_SPECULATIVE),
            DEFAULT_SPECULATIVE,
        ),
        draft_model_id=parse_var(
            source,
            DRAFT_MODEL_ID_VAR,
            "a Hugging Face model id such as Qwen/Qwen2.5-0.5B-Instruct",
            lambda s: s if _MODEL_ID_RE.match(s) else None,
            None,
        ),
        draft_model_revision=parse_var(
            source,
            DRAFT_MODEL_REVISION_VAR,
            "a full 40-character lowercase hex commit sha",
            lambda s: s if _REVISION_RE.match(s) else None,
            None,
        ),
        lora_dir=parse_var(source, LORA_DIR_VAR, "a directory path", lambda s: s, None),
    )
    if cfg.lora_dir is not None and (cfg.speculative != "off" or cfg.weights != "fp32"):
        raise ConfigError(
            LORA_DIR_VAR,
            "SPINDLE_SPECULATIVE=off and SPINDLE_WEIGHTS=fp32 when LoRA is enabled",
            f"speculative={cfg.speculative}, weights={cfg.weights}",
        )
    return cfg
