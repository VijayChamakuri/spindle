"""Runner configuration, parsed once and failing fast on invalid values."""

from __future__ import annotations

import os
from collections.abc import Mapping
from dataclasses import dataclass

PROVIDERS_VAR = "SPINDLE_PROVIDERS"
SUPPORTED_PROVIDERS = frozenset({"fake"})
DEFAULT_PROVIDERS = "fake"


@dataclass(frozen=True)
class RunnerConfig:
    """Parsed runner configuration."""

    providers: str = DEFAULT_PROVIDERS


def load_config(env: Mapping[str, str] | None = None) -> RunnerConfig:
    """Parse configuration from ``env`` (defaults to ``os.environ``).

    Tests pass a plain dict so the real process environment is never touched.

    Raises:
        ValueError: if a variable holds an unsupported value; the message names
            the variable and the accepted values.
    """
    source = os.environ if env is None else env
    raw = source.get(PROVIDERS_VAR, "").strip()
    providers = raw or DEFAULT_PROVIDERS
    if providers not in SUPPORTED_PROVIDERS:
        accepted = ", ".join(sorted(SUPPORTED_PROVIDERS))
        raise ValueError(
            f"invalid {PROVIDERS_VAR}: expected one of [{accepted}], got {providers!r}"
        )
    return RunnerConfig(providers=providers)
