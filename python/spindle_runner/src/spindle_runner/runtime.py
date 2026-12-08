"""Builds the served model (tokenizer + provider) from :class:`RunnerConfig`.

``fake`` needs nothing downloaded. ``local`` fetches the pinned checkpoint revision into
the Hugging Face cache (outside the repo) without any token, then loads it with
Spindle's own loader.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

from spindle_runner.batched_engine import BatchedEngine, build_fake_engine, build_paged_engine
from spindle_runner.config import RunnerConfig
from spindle_runner.providers import FakeModelProvider, ModelProvider
from spindle_runner.tokenizer import FakeTokenizer, Tokenizer

if TYPE_CHECKING:
    from spindle_runner.model.qwen2 import Qwen2Model

log = logging.getLogger(__name__)

FAKE_MODEL_NAME = "spindle-fake"
FAKE_CONTEXT = 4096

# Files needed for config, weights, generation settings and the tokenizer.
CHECKPOINT_PATTERNS = [
    "config.json",
    "generation_config.json",
    "*.safetensors",
    "model.safetensors.index.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "vocab.json",
    "merges.txt",
    "special_tokens_map.json",
]


@dataclass
class ServedModel:
    name: str
    revision: str | None
    tokenizer: Tokenizer
    provider: ModelProvider
    engine: BatchedEngine
    max_new_tokens: int
    max_context: int


def download_checkpoint(model_id: str, revision: str) -> Path:
    """Fetch (or reuse from cache) the checkpoint at ``revision``; never sends a token."""
    from huggingface_hub import snapshot_download

    path = snapshot_download(
        repo_id=model_id,
        revision=revision,
        allow_patterns=CHECKPOINT_PATTERNS,
        token=False,
    )
    return Path(path)


def load_local_model(cfg: RunnerConfig) -> tuple[Qwen2Model, frozenset[int], Tokenizer]:
    import torch

    from spindle_runner.model import load_eos_token_ids, load_model
    from spindle_runner.tokenizer import HFTokenizer

    dtype = {"float32": torch.float32, "bfloat16": torch.bfloat16, "float16": torch.float16}[
        cfg.dtype
    ]
    if cfg.device == "mps" and not torch.backends.mps.is_available():
        raise RuntimeError("SPINDLE_DEVICE=mps but the MPS backend is not available")

    if cfg.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("SPINDLE_DEVICE=cuda but CUDA is unavailable")
    if cfg.attention == "triton" and cfg.device != "cuda":
        raise ValueError("SPINDLE_ATTENTION=triton requires SPINDLE_DEVICE=cuda")

    log.info("loading checkpoint model=%s revision=%s", cfg.model_id, cfg.model_revision)
    path = download_checkpoint(cfg.model_id, cfg.model_revision)
    model = load_model(path, dtype=dtype, device=cfg.device, weights=cfg.weights)
    eos = load_eos_token_ids(path)
    return model, eos, HFTokenizer(path)


def build_served_model(cfg: RunnerConfig) -> ServedModel:
    if cfg.providers == "fake":
        return ServedModel(
            name=FAKE_MODEL_NAME,
            revision=None,
            tokenizer=FakeTokenizer(),
            provider=FakeModelProvider(),
            engine=build_fake_engine(
                cfg.max_batch_size,
                cfg.max_queue,
                cfg.kv_block_size,
                cfg.kv_num_blocks,
                FAKE_CONTEXT,
            ),
            max_new_tokens=cfg.max_new_tokens,
            max_context=FAKE_CONTEXT,
        )

    from spindle_runner.engine import GreedyEngine

    model, eos, tokenizer = load_local_model(cfg)
    engine = GreedyEngine(model, eos)
    batched = build_paged_engine(
        model,
        eos,
        cfg.max_batch_size,
        cfg.max_queue,
        cfg.kv_block_size,
        cfg.kv_num_blocks,
        attention=cfg.attention,
        cuda_graphs=cfg.cuda_graphs,
    )
    log.info(
        "model ready device=%s dtype=%s layers=%d kv_blocks=%d block_size=%d max_batch=%d",
        cfg.device,
        cfg.dtype,
        model.cfg.num_hidden_layers,
        cfg.kv_num_blocks,
        cfg.kv_block_size,
        cfg.max_batch_size,
    )
    return ServedModel(
        name=cfg.model_id,
        revision=cfg.model_revision,
        tokenizer=tokenizer,
        provider=engine,
        engine=batched,
        max_new_tokens=cfg.max_new_tokens,
        max_context=engine.max_context,
    )
