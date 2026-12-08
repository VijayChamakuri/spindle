"""Golden correctness check: Spindle's greedy decode vs Hugging Face generate.

Run from the repository root on a Mac:

    uv run --project python/spindle_runner python bench/golden.py            # M1: one at a time
    uv run --project python/spindle_runner python bench/golden.py --batched  # M2: batched

For every prompt in bench/prompts/golden_v1.jsonl, Hugging Face ``generate`` and Spindle
decode up to 64 new tokens greedily in float32 on CPU from the same prompt token ids
(Spindle's tokenizer adapter applies the checkpoint's chat template). Token ids are
compared exactly.

- Default mode runs Spindle's single-request ``GreedyEngine`` with M1's contiguous KV
  cache and writes results/m1/golden-mac-cpu.json plus a samples file.
- ``--batched`` submits all 20 prompts at once to the continuous-batching engine (block KV
  pool, max batch 8) and writes results/m2/golden-batched-mac-cpu.json plus a samples file.
- ``--gateway`` submits the frozen prompts to the running CPU gateway and compares the
  returned token ids against the committed Hugging Face reference from M2.

On a mismatch the samples file records the first differing index and, at that position,
the top-2 logit gap of both models on the shared prefix. Exits 1 if any prompt mismatches.

The Hugging Face reference is pure greedy: the model's generation config is *replaced* by
one with do_sample=False and only the checkpoint's eos/pad ids, because the checkpoint's
own generation_config.json sets repetition_penalty=1.1, which transformers would
otherwise apply even with do_sample=False.
"""

from __future__ import annotations

import argparse
import asyncio
import gc
import json
import os
import statistics
from pathlib import Path

import _common
import httpx
import torch
from spindle_runner.batched_engine import build_paged_engine
from spindle_runner.config import load_config
from spindle_runner.engine import GreedyEngine
from spindle_runner.model import load_eos_token_ids, load_model
from spindle_runner.providers import GenerationResult
from spindle_runner.runtime import download_checkpoint
from spindle_runner.tokenizer import HFTokenizer
from transformers import AutoModelForCausalLM, GenerationConfig

PROMPTS = Path("bench/prompts/golden_v1.jsonl")
MAX_NEW_TOKENS = 64
BATCHED_MAX_BATCH = 8
REFERENCE_NOTE = (
    "Reference: Hugging Face generate with a replaced generation config (do_sample=False, "
    "no repetition penalty, eos ids from the checkpoint), float32, CPU. "
    f"max_new_tokens={MAX_NEW_TOKENS}. tokens_compared counts, per prompt, the longer of "
    "the two outputs."
)


def first_mismatch(a: list[int], b: list[int]) -> int | None:
    for i, (x, y) in enumerate(zip(a, b, strict=False)):
        if x != y:
            return i
    return None if len(a) == len(b) else min(len(a), len(b))


def load_prompts() -> list[dict]:
    text = (_common.REPO / PROMPTS).read_text("utf-8")
    return [json.loads(line) for line in text.splitlines() if line]


def hf_reference(
    path: Path, eos: list[int], dtype: torch.dtype = torch.float32, device: str = "cpu"
):
    reference = (
        AutoModelForCausalLM.from_pretrained(path, dtype=dtype).to(device).eval()
    )
    reference.generation_config = GenerationConfig(
        do_sample=False,
        max_new_tokens=MAX_NEW_TOKENS,
        eos_token_id=eos,
        pad_token_id=eos[0],
    )
    return reference


@torch.inference_mode()
def hf_generate(reference, ids: list[int]) -> list[int]:
    t = torch.tensor([ids], device=reference.device)
    return reference.generate(t, attention_mask=torch.ones_like(t))[
        0, len(ids) :
    ].tolist()


@torch.inference_mode()
def top2_gap(logits: torch.Tensor) -> dict:
    top = torch.topk(logits, 2)
    return {
        "top1_id": int(top.indices[0]),
        "top2_id": int(top.indices[1]),
        "gap": float(top.values[0] - top.values[1]),
    }


@torch.inference_mode()
def diagnose(path: Path, ids: list[int], prefix: list[int], ours_model) -> dict:
    """Top-2 logit gap of both models at the first differing position."""
    seq = torch.tensor(ids + prefix)
    ours = ours_model(seq, torch.arange(len(seq)))[-1]
    ref_model = AutoModelForCausalLM.from_pretrained(path, dtype=torch.float32).eval()
    ref = ref_model(seq[None]).logits[0, -1]
    del ref_model
    gc.collect()
    return {"spindle": top2_gap(ours), "hf_generate": top2_gap(ref)}


def sample_row(item: dict, prompt_len: int, hf_ids: list[int], result) -> dict:
    mismatch = first_mismatch(hf_ids, result.token_ids)
    return {
        "id": item["id"],
        "prompt_tokens": prompt_len,
        "hf_generate_ids": hf_ids,
        "spindle_ids": result.token_ids,
        "spindle_finish_reason": result.finish_reason,
        "match": mismatch is None,
        "first_mismatch_index": mismatch,
    }


async def gateway_outputs(
    client: httpx.AsyncClient, items: list[dict], model: str
) -> list:
    async def completion(item):
        response = await client.post(
            "/v1/chat/completions",
            headers={"x-spindle-token-ids": "1"},
            json={
                "model": model,
                "messages": item["messages"],
                "max_tokens": MAX_NEW_TOKENS,
                "temperature": 0,
            },
        )
        payload = response.raise_for_status().json()
        return GenerationResult(
            payload["spindle_token_ids"], payload["choices"][0]["finish_reason"]
        )

    return await asyncio.gather(*(completion(item) for item in items))


async def run_gateway(allow_dirty: bool) -> int:
    from hf_server import cached_checkpoint
    from latency_m3 import write_json

    git_sha, git_dirty = _common.git_state()
    _common.require_clean(git_dirty, allow_dirty)
    started_at = _common.now_utc()
    cfg = load_config({})
    model = _common.model_stamp(cfg.model_id, cfg.model_revision, cfg.dtype)
    reference_path = Path("results/m2/golden-batched-mac-cpu.json")
    reference = json.loads((_common.REPO / reference_path).read_text("utf-8"))
    if (
        reference["model"] != model
        or reference["settings"]["max_new_tokens"] != MAX_NEW_TOKENS
    ):
        raise SystemExit("the frozen Hugging Face reference uses different settings")
    expected = json.loads(
        (_common.REPO / reference["raw_samples_path"]).read_text("utf-8")
    )
    items = load_prompts()
    assert [row["id"] for row in expected] == [item["id"] for item in items]
    port = int(os.environ.get("SPINDLE_GATEWAY_PORT", "8801"))
    async with httpx.AsyncClient(
        base_url=f"http://127.0.0.1:{port}", timeout=300, trust_env=False
    ) as client:
        health = (await client.get("/healthz")).raise_for_status().json()
        required = (cfg.model_id, cfg.model_revision, "float32", "cpu")
        if (
            tuple(health.get(k) for k in ("model", "model_revision", "dtype", "device"))
            != required
        ):
            raise SystemExit(
                "gateway must serve the pinned Qwen model on CPU in float32"
            )
        results = await gateway_outputs(client, items, cfg.model_id)

    samples = []
    for item, frozen, result in zip(items, expected, results, strict=True):
        ids = frozen["hf_generate_ids"]
        row = sample_row(item, frozen["prompt_tokens"], ids, result)
        samples.append(row)
        if row["match"]:
            print(f"gateway {item['id']:<24} {len(result.token_ids):>3} tokens  match")
            continue
        path = cached_checkpoint()
        prompt = HFTokenizer(path).encode_chat(item["messages"])
        ours = load_model(path, dtype=torch.float32, device="cpu")
        gap = diagnose(path, prompt, ids[: row["first_mismatch_index"]], ours)
        row["logit_gap_at_mismatch"] = gap
        row["near_tie"] = min(result["gap"] for result in gap.values()) < 1e-4
        print(json.dumps(row))
        break

    matches = sum(row["match"] for row in samples)
    tokens = sum(max(len(s["hf_generate_ids"]), len(s["spindle_ids"])) for s in samples)
    out = Path("results/m4/golden-gateway-mac-cpu.json")
    raw = out.with_name(out.stem + "-samples.json")
    if _common.git_state() != (git_sha, git_dirty):
        raise SystemExit("git tree changed during golden comparison")
    write_json(raw, samples)
    write_json(
        out,
        {
            "schema_version": 1,
            "benchmark": "golden_greedy_gateway",
            "engine": "spindle-rust",
            "git_sha": git_sha,
            "git_dirty": git_dirty,
            "command": _common.command_line(),
            "started_at": started_at,
            "hardware": _common.mac_hardware(),
            "software": _common.software(),
            "model": model,
            "trace": PROMPTS.as_posix(),
            "concurrency": len(items),
            "warmup_requests": 0,
            "runs": 1,
            "settings": {
                "max_new_tokens": MAX_NEW_TOKENS,
                "max_batch_size": health["max_batch_size"],
                "kv_block_size": health["kv_block_size"],
                "kv_num_blocks": health["kv_num_blocks"],
            },
            "notes": REFERENCE_NOTE
            + " Gateway token ids compared to the frozen Hugging Face output.",
            "reference_path": reference_path.as_posix(),
            "raw_samples_path": raw.as_posix(),
            "metrics": {
                "prompts_total": _common.single_value(len(items), "prompts"),
                "prompts_matched": _common.single_value(matches, "prompts"),
                "match_rate": _common.single_value(matches / len(items), "ratio"),
                "tokens_compared": _common.single_value(tokens, "tokens"),
            },
        },
    )
    print(f"matched {matches}/{len(items)} prompts, {tokens} tokens compared")
    print(f"wrote {out} and {raw}")
    return 0 if matches == len(items) == 20 and tokens == 861 else 1


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--batched", action="store_true", help="use the batched engine (M2)"
    )
    mode.add_argument(
        "--gateway", action="store_true", help="use the running Rust gateway (M4)"
    )
    parser.add_argument(
        "--allow-dirty", action="store_true", help="development runs only"
    )
    args = parser.parse_args()
    if args.gateway:
        return asyncio.run(run_gateway(args.allow_dirty))

    out_dir = Path("results/m2" if args.batched else "results/m1")
    stem = "golden-batched-mac-cpu" if args.batched else "golden-mac-cpu"
    out, samples_path = out_dir / f"{stem}.json", out_dir / f"{stem}-samples.json"

    started_at = _common.now_utc()
    command = _common.command_line()
    git_sha, git_dirty = _common.git_state()
    _common.require_clean(git_dirty, args.allow_dirty)
    hardware = _common.mac_hardware()

    cfg = load_config({})  # defaults: pinned model id and revision, float32, cpu
    path = download_checkpoint(cfg.model_id, cfg.model_revision)
    tokenizer = HFTokenizer(path)
    eos = sorted(load_eos_token_ids(path))
    items = load_prompts()
    prompt_ids = [tokenizer.encode_chat(item["messages"]) for item in items]

    # Reference first, then free it, so only one float32 model is resident at a time.
    torch.manual_seed(0)
    reference = hf_reference(path, eos)
    hf_out = []
    for item, ids in zip(items, prompt_ids, strict=True):
        hf_out.append(hf_generate(reference, ids))
        print(f"hf_generate {item['id']:<24} {len(hf_out[-1]):>3} tokens", flush=True)
    del reference
    gc.collect()

    model = load_model(path, dtype=torch.float32, device="cpu")
    if args.batched:
        engine = build_paged_engine(
            model,
            frozenset(eos),
            max_batch_size=BATCHED_MAX_BATCH,
            max_queue=len(items),
            kv_block_size=cfg.kv_block_size,
            kv_num_blocks=cfg.kv_num_blocks,
        )
        futures = [engine.submit(ids, MAX_NEW_TOKENS) for ids in prompt_ids]
        results = [f.result() for f in futures]
        engine.stop()
    else:
        single = GreedyEngine(model, frozenset(eos))
        results = [single.generate_greedy(ids, MAX_NEW_TOKENS) for ids in prompt_ids]

    samples = []
    for item, ids, hf_ids, result in zip(
        items, prompt_ids, hf_out, results, strict=True
    ):
        row = sample_row(item, len(ids), hf_ids, result)
        if not row["match"]:
            k = row["first_mismatch_index"]
            row["logit_gap_at_mismatch"] = diagnose(path, ids, hf_ids[:k], model)
        samples.append(row)
        status = (
            "match" if row["match"] else f"MISMATCH at {row['first_mismatch_index']}"
        )
        print(
            f"spindle     {item['id']:<24} {len(result.token_ids):>3} tokens  {status}"
        )

    matched = sum(s["match"] for s in samples)
    tokens_compared = sum(
        max(len(s["hf_generate_ids"]), len(s["spindle_ids"])) for s in samples
    )
    mode_note = (
        f"Batched mode: all {len(items)} prompts submitted at once to the continuous-batching "
        f"engine (block KV pool: block size {cfg.kv_block_size}, {cfg.kv_num_blocks} blocks; "
        f"max batch {BATCHED_MAX_BATCH}). "
        if args.batched
        else ""
    )
    result_json = {
        "schema_version": 1,
        "benchmark": "golden_greedy_batched" if args.batched else "golden_greedy",
        "engine": "spindle",
        "git_sha": git_sha,
        "git_dirty": git_dirty,
        "command": command,
        "started_at": started_at,
        "hardware": hardware,
        "software": _common.software(),
        "model": _common.model_stamp(cfg.model_id, cfg.model_revision, "float32"),
        "trace": PROMPTS.as_posix(),
        "concurrency": len(items) if args.batched else 1,
        "warmup_requests": 0,
        "runs": 1,
        "settings": {
            "max_new_tokens": MAX_NEW_TOKENS,
            "max_batch_size": BATCHED_MAX_BATCH if args.batched else 1,
            "kv_block_size": cfg.kv_block_size if args.batched else None,
            "kv_num_blocks": cfg.kv_num_blocks if args.batched else None,
        },
        "notes": mode_note
        + "Greedy decoding is deterministic, so one run is reported. "
        + REFERENCE_NOTE,
        "metrics": {
            "prompts_total": _common.single_value(len(samples), "prompts"),
            "prompts_matched": _common.single_value(matched, "prompts"),
            "match_rate": _common.single_value(matched / len(samples), "ratio"),
            "tokens_compared": _common.single_value(tokens_compared, "tokens"),
        },
        "raw_samples_path": samples_path.as_posix(),
    }

    (_common.REPO / out_dir).mkdir(parents=True, exist_ok=True)
    (_common.REPO / samples_path).write_text(
        json.dumps(samples, indent=2) + "\n", "utf-8"
    )
    (_common.REPO / out).write_text(json.dumps(result_json, indent=2) + "\n", "utf-8")
    median_len = statistics.median(len(s["spindle_ids"]) for s in samples)
    print(
        f"matched {matched}/{len(samples)} prompts, {tokens_compared} tokens compared "
        f"(median output {median_len} tokens)"
    )
    print(f"wrote {out} and {samples_path}")
    return 0 if matched == len(samples) else 1


if __name__ == "__main__":
    raise SystemExit(main())
