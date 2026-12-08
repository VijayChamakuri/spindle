from __future__ import annotations

import json
from pathlib import Path

import jsonschema
import pytest
import torch
from fastapi.testclient import TestClient

from spindle_runner.batched_engine import PagedModelRunner
from spindle_runner.config import DEFAULT_MODEL_ID, DEFAULT_MODEL_REVISION, RunnerConfig
from spindle_runner.kv_blocks import BlockAllocator, PagedKVPool
from spindle_runner.model import load_eos_token_ids, load_model
from spindle_runner.runtime import download_checkpoint
from spindle_runner.tokenizer import FakeTokenizer, HFTokenizer
from spindle_runner.worker import Decode, Extend, ModelWorker, Step, create_worker_app, sample

REPO = Path(__file__).resolve().parents[3]
SCHEMAS = json.loads((REPO / "bench/prompts/schemas_v1.json").read_text("utf-8"))
PROMPTS = [
    json.loads(line)
    for line in (REPO / "bench/prompts/golden_v1.jsonl").read_text("utf-8").splitlines()
    if line
]


def _generate(worker: ModelWorker, body: dict) -> str:
    prepared = worker.prepare(body)
    prompt = prepared["prompt"]
    max_new = prepared["max_new_tokens"]
    bs = worker.cfg.kv_block_size
    alloc = BlockAllocator(worker.cfg.kv_num_blocks, bs)
    alloc.allocate(1, len(prompt))
    out = worker.step(
        Step(
            session="c",
            extend=[
                Extend(
                    id=1,
                    tokens=prompt,
                    position=0,
                    sample=True,
                    blocks=alloc.block_table(1),
                    max_new_tokens=max_new,
                    stop=prepared["stop"],
                    json_schema=prepared["json_schema"],
                    sampling=prepared["sampling"],
                )
            ],
        )
    )
    tok = out["tokens"][0]
    pieces = [tok["delta"]]
    generated = 1
    pos = len(prompt)
    while not (tok["eos"] or tok["stop"] or generated == max_new):
        alloc.append_tokens(1, 1)
        out = worker.step(
            Step(
                session="c",
                decode=[
                    Decode(
                        id=1,
                        token=tok["token"],
                        position=pos,
                        blocks=alloc.block_table(1),
                    )
                ],
            )
        )
        tok = out["tokens"][0]
        pieces.append(tok["delta"])
        generated += 1
        pos += 1
    worker.step(Step(session="c", drop=[1]))
    return "".join(pieces)


def test_committed_schema_set_has_at_least_20() -> None:
    assert len(SCHEMAS) >= 20


@pytest.mark.parametrize(
    ("bad_format", "expected_name"),
    [
        ({"type": "json_object"}, "json_object"),
        (
            {
                "type": "json_schema",
                "json_schema": {"name": "r", "schema": {"$ref": "#/$defs/a"}},
            },
            "$ref",
        ),
        (
            {
                "type": "json_schema",
                "json_schema": {
                    "name": "a",
                    "schema": {"anyOf": [{"type": "string"}, {"type": "integer"}]},
                },
            },
            "anyOf",
        ),
        (
            {
                "type": "json_schema",
                "json_schema": {
                    "name": "o",
                    "schema": {"oneOf": [{"type": "string"}]},
                },
            },
            "oneOf",
        ),
        (
            {
                "type": "json_schema",
                "json_schema": {"name": "p", "schema": {"type": "string", "pattern": "^a+$"}},
            },
            "pattern",
        ),
        (
            {
                "type": "json_schema",
                "json_schema": {"name": "m", "schema": {"type": "integer", "minimum": 0}},
            },
            "minimum",
        ),
        (
            {
                "type": "json_schema",
                "json_schema": {
                    "name": "ap",
                    "schema": {
                        "type": "object",
                        "properties": {"a": {"type": "string"}},
                        "required": ["a"],
                        "additionalProperties": True,
                    },
                },
            },
            "additionalProperties",
        ),
        (
            {
                "type": "json_schema",
                "json_schema": {
                    "name": "opt",
                    "schema": {
                        "type": "object",
                        "properties": {"a": {"type": "string"}, "b": {"type": "integer"}},
                        "required": ["a"],
                    },
                },
            },
            "optional properties",
        ),
        (
            {
                "type": "json_schema",
                "json_schema": {
                    "name": "tup",
                    "schema": {"type": "array", "items": [{"type": "string"}, {"type": "integer"}]},
                },
            },
            "items",
        ),
        (
            {
                "type": "json_schema",
                "json_schema": {"name": "nul", "schema": {"type": "null"}},
            },
            "null",
        ),
    ],
)
def test_unsupported_schema_features_return_400(bad_format: dict, expected_name: str) -> None:
    worker = ModelWorker(RunnerConfig(providers="fake"))
    client = TestClient(create_worker_app(worker))
    resp = client.post(
        "/prepare",
        json={
            "model": "spindle-fake",
            "messages": [{"role": "user", "content": "hi"}],
            "response_format": bad_format,
        },
    )
    assert resp.status_code == 400
    msg = resp.json()["error"]["message"]
    assert expected_name in msg, msg


def test_all_schemas_all_golden_prompts_fake_worker() -> None:
    worker = ModelWorker(RunnerConfig(providers="fake", max_new_tokens=64))
    for entry in SCHEMAS:
        schema = entry["schema"]
        for item in PROMPTS:
            text = _generate(
                worker,
                {
                    "model": "spindle-fake",
                    "messages": item["messages"],
                    "max_tokens": 64,
                    "response_format": {
                        "type": "json_schema",
                        "json_schema": {"name": entry["id"], "schema": schema, "strict": True},
                    },
                },
            )
            parsed = json.loads(text)
            jsonschema.validate(parsed, schema)


@pytest.fixture
def tiny_worker(tiny_checkpoint) -> ModelWorker:
    model = load_model(tiny_checkpoint(tied=True, seed=5), dtype=torch.float32, device="cpu")
    cfg = RunnerConfig(providers="fake", max_new_tokens=64, kv_block_size=16, kv_num_blocks=64)
    worker = ModelWorker(cfg)
    worker.tokenizer = FakeTokenizer()
    worker.max_context = model.cfg.max_position_embeddings
    pool = PagedKVPool(
        None,
        model.cfg.num_hidden_layers,
        model.cfg.num_key_value_heads,
        model.cfg.head_dim,
        torch.float32,
        "cpu",
        dimensions=(64, 16),
    )
    worker.model_runner = PagedModelRunner(model, pool, attention="torch", cuda_graphs=False)
    return worker


@pytest.mark.parametrize("sampling", [{}, {"temperature": 1, "top_p": 0.9, "seed": 3}])
def test_all_schemas_tiny_model(tiny_worker: ModelWorker, sampling: dict) -> None:
    worker = tiny_worker
    for entry in SCHEMAS:
        schema = entry["schema"]
        text = _generate(
            worker,
            {
                "model": "spindle-fake",
                "messages": PROMPTS[0]["messages"],
                "max_tokens": 64,
                "response_format": {
                    "type": "json_schema",
                    "json_schema": {"name": entry["id"], "schema": schema, "strict": True},
                },
                **sampling,
            },
        )
        jsonschema.validate(json.loads(text), schema)


def test_sampling_tiny_model(tiny_worker: ModelWorker) -> None:
    def run(**params) -> str:
        body = {"model": "spindle-fake", "messages": PROMPTS[0]["messages"], "max_tokens": 32}
        return _generate(tiny_worker, {**body, **params})

    greedy = run()
    assert run(temperature=0) == greedy
    assert run(temperature=0, top_p=0.5) == greedy
    assert run(temperature=1, top_p=1e-9) == greedy
    assert run(temperature=1, seed=7) == run(temperature=1, seed=7)
    assert run(temperature=2, seed=1) != run(temperature=2, seed=2)


def test_sample_matches_softmax() -> None:
    logits = torch.tensor([2.0, 1.0, 0.5, 0.0, -1.0])
    generator = torch.Generator().manual_seed(0)
    draws = [sample(logits, 1.0, 1.0, generator) for _ in range(10_000)]
    freq = torch.bincount(torch.tensor(draws), minlength=5) / 10_000
    assert (freq - torch.softmax(logits, -1)).abs().max() < 0.015


@pytest.mark.real_model
def test_all_schemas_all_golden_prompts_real_model() -> None:
    path = download_checkpoint(DEFAULT_MODEL_ID, DEFAULT_MODEL_REVISION)
    model = load_model(path, dtype=torch.float32, device="cpu")
    eos = load_eos_token_ids(path)
    tok = HFTokenizer(path)
    cfg = RunnerConfig(providers="fake", max_new_tokens=64, kv_block_size=16, kv_num_blocks=256)
    worker = ModelWorker(cfg)
    worker.name = DEFAULT_MODEL_ID
    worker.tokenizer = tok
    worker.eos = eos
    worker.max_context = model.cfg.max_position_embeddings
    pool = PagedKVPool(
        None,
        model.cfg.num_hidden_layers,
        model.cfg.num_key_value_heads,
        model.cfg.head_dim,
        torch.float32,
        "cpu",
        dimensions=(256, 16),
    )
    worker.model_runner = PagedModelRunner(model, pool, attention="torch", cuda_graphs=False)

    # Batch 16 pairs at a time to cover all 24 x 20 = 480 schema-prompt pairs quickly.
    pairs = [(entry, item) for entry in SCHEMAS for item in PROMPTS]
    alloc = BlockAllocator(256, 16)
    for batch_start in range(0, len(pairs), 16):
        chunk = pairs[batch_start : batch_start + 16]
        active: dict[int, dict] = {}
        extends: list[Extend] = []
        for idx, (entry, item) in enumerate(chunk):
            rid = batch_start + idx
            prepared = worker.prepare(
                {
                    "model": DEFAULT_MODEL_ID,
                    "messages": item["messages"],
                    "max_tokens": 64,
                    "response_format": {
                        "type": "json_schema",
                        "json_schema": {
                            "name": entry["id"],
                            "schema": entry["schema"],
                            "strict": True,
                        },
                    },
                }
            )
            prompt = prepared["prompt"]
            alloc.allocate(rid, len(prompt))
            active[rid] = {
                "schema": entry["schema"],
                "pos": len(prompt),
                "generated": 0,
                "max_new": prepared["max_new_tokens"],
                "pieces": [],
                "last": -1,
            }
            extends.append(
                Extend(
                    id=rid,
                    tokens=prompt,
                    position=0,
                    sample=True,
                    blocks=alloc.block_table(rid),
                    max_new_tokens=prepared["max_new_tokens"],
                    stop=[],
                    json_schema=prepared["json_schema"],
                )
            )
        drops: list[int] = []
        out = worker.step(Step(session=f"b{batch_start}", extend=extends))
        for tok_out in out["tokens"]:
            rid = tok_out["id"]
            st = active[rid]
            st["pieces"].append(tok_out["delta"])
            st["generated"] += 1
            st["last"] = tok_out["token"]
            if tok_out["eos"] or tok_out["stop"] or st["generated"] == st["max_new"]:
                jsonschema.validate(json.loads("".join(st["pieces"])), st["schema"])
                alloc.free(rid)
                del active[rid]
                drops.append(rid)
        while active:
            decodes = []
            for rid, st in active.items():
                alloc.append_tokens(rid, 1)
                decodes.append(
                    Decode(
                        id=rid,
                        token=st["last"],
                        position=st["pos"],
                        blocks=alloc.block_table(rid),
                    )
                )
                st["pos"] += 1
            out = worker.step(Step(session=f"b{batch_start}", decode=decodes, drop=drops))
            drops = []
            for tok_out in out["tokens"]:
                rid = tok_out["id"]
                st = active[rid]
                st["pieces"].append(tok_out["delta"])
                st["generated"] += 1
                st["last"] = tok_out["token"]
                if tok_out["eos"] or tok_out["stop"] or st["generated"] == st["max_new"]:
                    jsonschema.validate(json.loads("".join(st["pieces"])), st["schema"])
                    alloc.free(rid)
                    del active[rid]
                    drops.append(rid)
        worker.step(Step(session=f"b{batch_start}", drop=drops))
