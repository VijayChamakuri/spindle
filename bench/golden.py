"""Golden correctness check: Spindle's greedy decode vs Hugging Face generate.

Run from the repository root on a Mac:

    uv run --project python/spindle_runner python bench/golden.py

For every prompt in bench/prompts/golden_v1.jsonl, both engines decode up to 64 new
tokens greedily in float32 on CPU from the same prompt token ids (Spindle's tokenizer
adapter applies the checkpoint's chat template). Token ids are compared exactly.

Writes results/m1/golden-mac-cpu.json (schema in results/README.md) and
results/m1/golden-mac-cpu-samples.json (per-prompt token ids for both engines and the
index of the first mismatch). Exits 1 if any prompt mismatches.

The Hugging Face reference is pure greedy: the model's generation config is *replaced* by
one with do_sample=False and only the checkpoint's eos/pad ids, because the checkpoint's
own generation_config.json sets repetition_penalty=1.1, which transformers would
otherwise apply even with do_sample=False.
"""

from __future__ import annotations

import json
import platform
import shlex
import statistics
import subprocess
import sys
from datetime import UTC, datetime
from importlib.metadata import version
from pathlib import Path

import spindle_runner
import torch
from spindle_runner.config import load_config
from spindle_runner.engine import GreedyEngine
from spindle_runner.model import load_eos_token_ids, load_model
from spindle_runner.runtime import download_checkpoint
from spindle_runner.tokenizer import HFTokenizer
from transformers import AutoModelForCausalLM, GenerationConfig

REPO = Path(__file__).resolve().parent.parent
PROMPTS = Path("bench/prompts/golden_v1.jsonl")
OUT_DIR = Path("results/m1")
OUT = OUT_DIR / "golden-mac-cpu.json"
SAMPLES = OUT_DIR / "golden-mac-cpu-samples.json"
MAX_NEW_TOKENS = 64
# Verified through the Hugging Face API (cardData.license) at M1 for the pinned revision.
MODEL_LICENSE = "apache-2.0"


def _run(*cmd: str) -> str:
    return subprocess.run(cmd, check=True, capture_output=True, text=True, cwd=REPO).stdout.strip()


def _try(*cmd: str) -> str | None:
    try:
        return _run(*cmd)
    except (OSError, subprocess.CalledProcessError):
        return None


def _hardware() -> dict:
    if sys.platform != "darwin":
        raise SystemExit("bench/golden.py records Mac CPU results; run it on macOS")
    return {
        "kind": "mac",
        "cpu": _try("sysctl", "-n", "machdep.cpu.brand_string") or platform.processor(),
        "gpu": None,
        "memory_gb": round(int(_run("sysctl", "-n", "hw.memsize")) / 2**30, 1),
        "driver": None,
        "os": f"macOS {platform.mac_ver()[0]} ({platform.machine()})",
    }


def _metric(value: float, unit: str) -> dict:
    # One deterministic run: min, median and max are the same value.
    return {"value": value, "unit": unit, "spread": {"min": value, "median": value, "max": value}}


def _first_mismatch(a: list[int], b: list[int]) -> int | None:
    for i, (x, y) in enumerate(zip(a, b, strict=False)):
        if x != y:
            return i
    return None if len(a) == len(b) else min(len(a), len(b))


def main() -> int:
    started_at = datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")
    command = "uv run --project python/spindle_runner python " + shlex.join(sys.argv)
    git_sha = _run("git", "rev-parse", "HEAD")
    git_dirty = bool(_run("git", "status", "--porcelain"))
    hardware = _hardware()

    cfg = load_config({})  # defaults: pinned model id and revision, float32, cpu
    path = download_checkpoint(cfg.model_id, cfg.model_revision)
    tokenizer = HFTokenizer(path)
    eos = sorted(load_eos_token_ids(path))

    torch.manual_seed(0)
    engine = GreedyEngine(load_model(path, dtype=torch.float32, device="cpu"), frozenset(eos))
    reference = AutoModelForCausalLM.from_pretrained(path, dtype=torch.float32).eval()
    reference.generation_config = GenerationConfig(
        do_sample=False, max_new_tokens=MAX_NEW_TOKENS, eos_token_id=eos, pad_token_id=eos[0]
    )

    prompts = [
        json.loads(line) for line in (REPO / PROMPTS).read_text("utf-8").splitlines() if line
    ]
    samples = []
    for item in prompts:
        ids = tokenizer.encode_chat(item["messages"])
        t = torch.tensor([ids])
        with torch.inference_mode():
            hf_ids = reference.generate(t, attention_mask=torch.ones_like(t))[0, len(ids) :]
        hf_ids = hf_ids.tolist()
        ours = engine.generate_greedy(ids, MAX_NEW_TOKENS)
        mismatch = _first_mismatch(hf_ids, ours.token_ids)
        samples.append(
            {
                "id": item["id"],
                "prompt_tokens": len(ids),
                "hf_generate_ids": hf_ids,
                "spindle_ids": ours.token_ids,
                "spindle_finish_reason": ours.finish_reason,
                "match": mismatch is None,
                "first_mismatch_index": mismatch,
            }
        )
        status = "match" if mismatch is None else f"MISMATCH at {mismatch}"
        print(f"{item['id']:<24} {len(ours.token_ids):>3} tokens  {status}", flush=True)

    matched = sum(s["match"] for s in samples)
    tokens_compared = sum(max(len(s["hf_generate_ids"]), len(s["spindle_ids"])) for s in samples)
    rust = _try("rustc", "--version")
    result = {
        "schema_version": 1,
        "benchmark": "golden_greedy",
        "engine": "spindle",
        "git_sha": git_sha,
        "git_dirty": git_dirty,
        "command": command,
        "started_at": started_at,
        "hardware": hardware,
        "software": {
            "python": platform.python_version(),
            "torch": torch.__version__,
            "rust": rust.split()[1] if rust else None,
            "engines": {
                "spindle_runner": spindle_runner.__version__,
                "transformers": version("transformers"),
                "safetensors": version("safetensors"),
                "huggingface_hub": version("huggingface-hub"),
            },
        },
        "model": {
            "name": cfg.model_id,
            "revision": cfg.model_revision,
            "dtype": "float32",
            "license": MODEL_LICENSE,
        },
        "trace": PROMPTS.as_posix(),
        "concurrency": 1,
        "warmup_requests": 0,
        "runs": 1,
        "notes": (
            "Greedy decoding is deterministic, so one run is reported. Reference: Hugging "
            "Face generate with a replaced generation config (do_sample=False, no "
            "repetition penalty, eos ids from the checkpoint), float32, CPU. "
            f"max_new_tokens={MAX_NEW_TOKENS}. tokens_compared counts, per prompt, the "
            "longer of the two outputs."
        ),
        "metrics": {
            "prompts_total": _metric(len(samples), "prompts"),
            "prompts_matched": _metric(matched, "prompts"),
            "match_rate": _metric(matched / len(samples), "ratio"),
            "tokens_compared": _metric(tokens_compared, "tokens"),
        },
        "raw_samples_path": SAMPLES.as_posix(),
    }

    (REPO / OUT_DIR).mkdir(parents=True, exist_ok=True)
    (REPO / SAMPLES).write_text(json.dumps(samples, indent=2) + "\n", "utf-8")
    (REPO / OUT).write_text(json.dumps(result, indent=2) + "\n", "utf-8")
    print(
        f"matched {matched}/{len(samples)} prompts, {tokens_compared} tokens compared "
        f"(median output {statistics.median(len(s['spindle_ids']) for s in samples)} tokens)"
    )
    print(f"wrote {OUT} and {SAMPLES}")
    return 0 if matched == len(samples) else 1


if __name__ == "__main__":
    raise SystemExit(main())
