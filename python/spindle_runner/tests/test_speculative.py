from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch

from spindle_runner.batched_engine import PagedModelRunner
from spindle_runner.config import (
    DEFAULT_MODEL_ID,
    DEFAULT_MODEL_REVISION,
    SPECULATIVE_K,
    RunnerConfig,
)
from spindle_runner.kv_blocks import BlockAllocator, PagedKVPool, Segment
from spindle_runner.model import Qwen2Model, load_eos_token_ids, load_model
from spindle_runner.runtime import download_checkpoint
from spindle_runner.speculative import DraftModelDrafter, NgramDrafter
from spindle_runner.tokenizer import FakeTokenizer, HFTokenizer
from spindle_runner.worker import Decode, Extend, ModelWorker, Step

REPO = Path(__file__).resolve().parents[3]


def _make_worker(
    model: Qwen2Model,
    tokenizer,
    eos: frozenset[int],
    speculative: str,
    *,
    block_size: int = 16,
    num_blocks: int = 256,
    draft_model: Qwen2Model | None = None,
) -> ModelWorker:
    cfg = RunnerConfig(
        providers="fake",
        kv_block_size=block_size,
        kv_num_blocks=num_blocks,
        speculative=speculative,
    )
    worker = ModelWorker(cfg, draft_model=draft_model)
    worker.name = "test"
    worker.tokenizer = tokenizer
    worker.eos = eos
    worker.max_context = model.cfg.max_position_embeddings
    weight = model.embed.weight
    pool = PagedKVPool(
        None,
        model.cfg.num_hidden_layers,
        model.cfg.num_key_value_heads,
        model.cfg.head_dim,
        weight.dtype,
        weight.device,
        dimensions=(num_blocks, block_size),
    )
    worker.model_runner = PagedModelRunner(model, pool, attention="torch", cuda_graphs=False)
    if speculative == "ngram":
        worker.drafter = NgramDrafter()
    elif speculative == "draft":
        assert draft_model is not None
        worker.drafter = DraftModelDrafter(draft_model, block_size, num_blocks)
    else:
        worker.drafter = None
    return worker


def _run_sequences(
    worker: ModelWorker,
    prompts: list[list[int]],
    max_new: int,
    *,
    speculative_k: int,
    block_size: int,
    num_blocks: int,
) -> tuple[list[list[int]], int, int, int]:
    alloc = BlockAllocator(num_blocks, block_size)
    all_reqs = [
        {"id": i, "tokens": list(p), "prompt_len": len(p), "pos": 0} for i, p in enumerate(prompts)
    ]
    waiting = list(all_reqs)
    running: list[dict] = []
    preemptions = 0
    total_drafted = 0
    total_accepted = 0
    drops: list[int] = []

    while waiting or running:
        decodes: list[Decode] = []
        extends: list[Extend] = []
        planned: dict[int, int] = {}
        preempted = False
        idx = 0
        while idx < len(running):
            req = running[idx]
            if len(req["tokens"]) <= req["prompt_len"] or req["pos"] != len(req["tokens"]) - 1:
                idx += 1
                continue
            rem = max_new - (len(req["tokens"]) - req["prompt_len"])
            max_draft = min(speculative_k, rem - 1)
            try:
                alloc.append_tokens(req["id"], 1 + max_draft)
            except Exception:
                if max_draft > 0:
                    try:
                        alloc.append_tokens(req["id"], 1)
                        max_draft = 0
                    except Exception:
                        victim = running.pop()
                        alloc.free(victim["id"])
                        victim["pos"] = 0
                        waiting.insert(0, victim)
                        preemptions += 1
                        preempted = True
                        continue
                else:
                    victim = running.pop()
                    alloc.free(victim["id"])
                    victim["pos"] = 0
                    waiting.insert(0, victim)
                    preemptions += 1
                    preempted = True
                    continue
            decodes.append(
                Decode(
                    id=req["id"],
                    token=req["tokens"][-1],
                    position=req["pos"],
                    blocks=alloc.block_table(req["id"]),
                    max_draft=max_draft,
                )
            )
            req["pos"] += 1 + max_draft
            planned[req["id"]] = 1 + max_draft
            idx += 1

        if not preempted:
            for req in running:
                end = len(req["tokens"]) - (1 if len(req["tokens"]) > req["prompt_len"] else 0)
                chunk = end - req["pos"]
                if chunk <= 0:
                    continue
                try:
                    alloc.append_tokens(req["id"], chunk)
                except Exception:
                    break
                start = req["pos"]
                req["pos"] += chunk
                sample = req["pos"] == req["prompt_len"] and len(req["tokens"]) == req["prompt_len"]
                extends.append(
                    Extend(
                        id=req["id"],
                        tokens=req["tokens"][start : req["pos"]],
                        position=start,
                        sample=sample,
                        blocks=alloc.block_table(req["id"]),
                        max_new_tokens=max_new,
                        stop=[],
                        prompt=req["tokens"][: req["prompt_len"]]
                        if sample and speculative_k
                        else [],
                    )
                )
            while waiting and len(running) < 8:
                req = waiting[0]
                end = len(req["tokens"]) - (1 if len(req["tokens"]) > req["prompt_len"] else 0)
                try:
                    alloc.allocate(req["id"], end)
                except Exception:
                    break
                waiting.pop(0)
                req["pos"] = end
                sample = end == req["prompt_len"] and len(req["tokens"]) == req["prompt_len"]
                extends.append(
                    Extend(
                        id=req["id"],
                        tokens=req["tokens"][:end],
                        position=0,
                        sample=sample,
                        blocks=alloc.block_table(req["id"]),
                        max_new_tokens=max_new,
                        stop=[],
                        prompt=req["tokens"][: req["prompt_len"]]
                        if sample and speculative_k
                        else [],
                    )
                )
                running.append(req)

        out = worker.step(Step(session="s", extend=extends, decode=decodes, drop=drops))
        drops = []
        total_drafted += out["spec_drafted"]
        total_accepted += out["spec_accepted"]
        by_id: dict[int, list[dict]] = {}
        for tok in out["tokens"]:
            by_id.setdefault(tok["id"], []).append(tok)
        for req in list(running):
            rid = req["id"]
            if rid not in by_id:
                continue
            group = by_id[rid]
            if rid in planned:
                rollback = planned[rid] - len(group)
                if rollback > 0:
                    req["pos"] -= rollback
                    alloc.truncate(rid, req["pos"])
            req["tokens"].extend(t["token"] for t in group)
            if (
                group[-1]["eos"]
                or group[-1]["stop"]
                or len(req["tokens"]) - req["prompt_len"] == max_new
            ):
                alloc.free(rid)
                running.remove(req)
                drops.append(rid)

    alloc.check_invariants()
    assert alloc.stats().blocks_in_use == 0
    return (
        [r["tokens"][r["prompt_len"] :] for r in all_reqs],
        preemptions,
        total_drafted,
        total_accepted,
    )


@torch.inference_mode()
@pytest.mark.parametrize("match_prefix", [0, 1, 2])
def test_kv_rollback_logits_match_clean_run(tiny_checkpoint, match_prefix: int) -> None:
    model = load_model(tiny_checkpoint(tied=True, seed=3), dtype=torch.float32, device="cpu")
    prompt = [10, 20, 30, 40, 50, 60, 70]
    bs = 4
    blocks = 32

    def make_runner() -> PagedModelRunner:
        pool = PagedKVPool(
            None,
            model.cfg.num_hidden_layers,
            model.cfg.num_key_value_heads,
            model.cfg.head_dim,
            torch.float32,
            "cpu",
            dimensions=(blocks, bs),
        )
        return PagedModelRunner(model, pool, attention="torch", cuda_graphs=False)

    table = list(range(10))
    ref = make_runner()
    t0 = ref.prefill_tokens(prompt, Segment(0, 0, len(prompt), table[:2]))
    clean_tokens = [t0]
    pos = len(prompt)
    for _ in range(match_prefix + 1):
        need = (pos + 1 + bs - 1) // bs
        nxt = ref.decode_tokens([clean_tokens[-1]], [Segment(0, pos, 1, table[:need])])[0]
        clean_tokens.append(nxt)
        pos += 1
    need = (pos + 1 + bs - 1) // bs
    expected_logits = ref.extend_logits(
        [clean_tokens[-1]], Segment(0, pos, 1, table[:need]), last_only=True
    )[-1]

    spec = make_runner()
    s0 = spec.prefill_tokens(prompt, Segment(0, 0, len(prompt), table[:2]))
    assert s0 == t0
    draft = [
        clean_tokens[1 + i]
        if i < match_prefix
        else (clean_tokens[1 + match_prefix] + 17 + i) % model.cfg.vocab_size
        for i in range(SPECULATIVE_K)
    ]
    seq = [s0, *draft]
    verify_pos = len(prompt)
    verify_need = (verify_pos + len(seq) + bs - 1) // bs
    v_logits = spec.extend_logits(
        seq, Segment(0, verify_pos, len(seq), table[:verify_need]), last_only=False
    )
    accepted = []
    for j in range(len(seq)):
        tok = int(v_logits[j].argmax().item())
        accepted.append(tok)
        if j >= len(draft) or tok != draft[j]:
            break
    assert accepted == clean_tokens[1 : 1 + match_prefix + 1]
    new_pos = verify_pos + len(accepted)
    spec.pool.rollback(table[:verify_need], new_pos, len(seq) - len(accepted))

    next_need = (new_pos + 1 + bs - 1) // bs
    actual_logits = spec.extend_logits(
        [accepted[-1]], Segment(0, new_pos, 1, table[:next_need]), last_only=True
    )[-1]
    err = float((actual_logits - expected_logits).abs().max().item())
    assert err <= 1e-4


@pytest.mark.parametrize("mode", ["ngram", "draft"])
@pytest.mark.parametrize("num_blocks", [64, 8])
def test_speculative_equivalence_tiny_and_preemption(
    tiny_checkpoint, mode: str, num_blocks: int
) -> None:
    target = load_model(tiny_checkpoint(tied=True, seed=11), dtype=torch.float32, device="cpu")
    draft = load_model(
        tiny_checkpoint(
            tied=True, seed=12, num_hidden_layers=1, hidden_size=32, intermediate_size=64
        ),
        dtype=torch.float32,
        device="cpu",
    )
    prompts = [
        [5, 6, 7, 8, 5, 6, 7, 8, 5, 6],
        [10, 11, 12, 13, 10, 11, 12],
        [20, 21, 22, 23, 24, 25],
        [30, 31, 32, 33, 30, 31, 32, 33],
    ]
    tok = FakeTokenizer()
    base_worker = _make_worker(target, tok, frozenset(), "off", block_size=4, num_blocks=64)
    expected, _, _, _ = _run_sequences(
        base_worker, prompts, max_new=16, speculative_k=0, block_size=4, num_blocks=64
    )

    spec_worker = _make_worker(
        target,
        tok,
        frozenset(),
        mode,
        block_size=4,
        num_blocks=num_blocks,
        draft_model=draft if mode == "draft" else None,
    )
    actual, preemptions, drafted, _ = _run_sequences(
        spec_worker,
        prompts,
        max_new=16,
        speculative_k=SPECULATIVE_K,
        block_size=4,
        num_blocks=num_blocks,
    )
    assert actual == expected
    if num_blocks == 8:
        assert preemptions > 0
    if mode == "draft":
        assert drafted > 0


@pytest.mark.real_model
@pytest.mark.parametrize("mode", ["ngram", "draft"])
def test_speculative_equivalence_golden_prompts_real_model(tiny_checkpoint, mode: str) -> None:
    path = download_checkpoint(DEFAULT_MODEL_ID, DEFAULT_MODEL_REVISION)
    model = load_model(path, dtype=torch.float32, device="cpu")
    eos = load_eos_token_ids(path)
    tok = HFTokenizer(path)
    items = [
        json.loads(line)
        for line in (REPO / "bench/prompts/golden_v1.jsonl").read_text("utf-8").splitlines()
        if line
    ]
    ref_samples = json.loads(
        (REPO / "results/m2/golden-batched-mac-cpu-samples.json").read_text("utf-8")
    )
    prompts = [tok.encode_chat(item["messages"]) for item in items]
    expected = [row["hf_generate_ids"] for row in ref_samples]

    draft_model = None
    if mode == "draft":
        draft_ckpt = tiny_checkpoint(
            tied=True,
            seed=21,
            vocab_size=model.cfg.vocab_size,
            num_hidden_layers=1,
            hidden_size=32,
            intermediate_size=64,
            num_attention_heads=2,
            num_key_value_heads=2,
        )
        draft_model = load_model(draft_ckpt, dtype=torch.float32, device="cpu")

    for num_blocks in (256, 12):
        worker = _make_worker(
            model, tok, eos, mode, block_size=16, num_blocks=num_blocks, draft_model=draft_model
        )
        actual, preemptions, drafted, _ = _run_sequences(
            worker,
            prompts,
            max_new=64,
            speculative_k=SPECULATIVE_K,
            block_size=16,
            num_blocks=num_blocks,
        )
        assert actual == expected
        assert drafted > 0
        if num_blocks == 12:
            assert preemptions > 0
