import argparse
import gc
import json
import math
import os
from pathlib import Path
from xml.etree import ElementTree

import torch
from golden import MAX_NEW_TOKENS, hf_generate, hf_reference, load_prompts, sample_row
from hf_server import cached_checkpoint
from huggingface_hub import HfApi
from m5_latency import run_latency
from m5_run import MODEL_7, write
from spindle_runner.batched_engine import build_fake_engine, build_paged_engine
from spindle_runner.config import DEFAULT_MODEL_ID, DEFAULT_MODEL_REVISION
from spindle_runner.model import load_eos_token_ids, load_model
from spindle_runner.providers import FakeModelProvider
from spindle_runner.runtime import download_checkpoint
from spindle_runner.tokenizer import FakeTokenizer, HFTokenizer

FROZEN = Path("results/m2/golden-batched-mac-cpu-samples.json")
TESTS = "python/spindle_runner/tests/test_paged_attention.py"


def download(name, output):
    model_id = DEFAULT_MODEL_ID if name == "0.5b" else MODEL_7["name"]
    revision = (
        DEFAULT_MODEL_REVISION
        if name == "0.5b"
        else HfApi(token=False).model_info(model_id, token=False).sha
    )
    model = {
        "name": model_id,
        "revision": revision,
        "dtype": "float32" if name == "0.5b" else "bfloat16",
    }
    write(output, {"model": model})
    path = download_checkpoint(model_id, revision)
    write(output, {"model": model, "checkpoint": str(path)})


def golden(model, dry, frozen):
    prompts = load_prompts()
    if dry:
        tokenizer = FakeTokenizer()
        reference = FakeModelProvider()
        ids = [tokenizer.encode_chat(item["messages"]) for item in prompts]
        expected = [
            reference.generate_greedy(tokens, MAX_NEW_TOKENS).token_ids
            for tokens in ids
        ]
        engine = build_fake_engine(32, 64, 16, 1024, 4096)
    else:
        if not model["revision"]:
            raise ValueError("No resolved model revision.")
        checkpoint = cached_checkpoint(model["name"], model["revision"])
        dtype = getattr(torch, model["dtype"])
        eos = load_eos_token_ids(checkpoint)
        tokenizer = HFTokenizer(checkpoint)
        ids = [tokenizer.encode_chat(item["messages"]) for item in prompts]
        if frozen:
            rows = json.loads(FROZEN.read_text(encoding="utf-8"))
            assert [row["id"] for row in rows] == [prompt["id"] for prompt in prompts]
            expected = [row["hf_generate_ids"] for row in rows]
        else:
            reference = hf_reference(checkpoint, sorted(eos), dtype, "cuda")
            expected = [hf_generate(reference, tokens) for tokens in ids]
            del reference
            gc.collect()
            torch.cuda.empty_cache()
        engine = build_paged_engine(
            load_model(checkpoint, dtype, "cuda"), eos, 32, 64, 16, 1024
        )
    try:
        futures = [engine.submit(tokens, MAX_NEW_TOKENS) for tokens in ids]
        rows = [
            sample_row(prompt, len(tokens), reference_ids, future.result())
            for prompt, tokens, reference_ids, future in zip(
                prompts, ids, expected, futures, strict=True
            )
        ]
        captured = sorted(getattr(engine.scheduler.runner, "graphs", {}))
    finally:
        engine.stop()
    matched = sum(row["match"] for row in rows)
    pairs = [(row["hf_generate_ids"], row["spindle_ids"]) for row in rows]
    count = sum(max(len(a), len(b)) for a, b in pairs)
    matching = sum(x == y for a, b in pairs for x, y in zip(a, b, strict=False))
    return {
        "prompts": len(rows),
        "matched_prompts": matched,
        "tokens_compared": count,
        "matching_tokens": matching,
        "token_match_rate": matching / count,
        "graph_buckets": captured,
        "criterion": "not evaluated"
        if dry or not frozen
        else "pass"
        if matched == len(rows) == 20 and count == 861 and captured
        else "miss",
        "samples": rows,
    }


def kernel_correctness(output, checkpoint, dry):
    if dry:
        return {"status": "not run", "cases": [], "logprob_max_abs": {}}
    import pytest

    junit = output.with_suffix(".xml")
    os.environ.pop("TRITON_INTERPRET", None)
    if checkpoint:
        os.environ["SPINDLE_M5_QWEN_CHECKPOINT"] = checkpoint
    code = pytest.main(
        [
            "-q",
            "-o",
            "junit_family=xunit1",
            "--junitxml",
            str(junit),
            "-c",
            "python/spindle_runner/pyproject.toml",
            TESTS,
        ]
    )
    cases, logprobs = [], {}
    tests = ElementTree.parse(junit)
    junit.unlink()
    for test in tests.iter("testcase"):
        status = "ok"
        for problem in ("failure", "error", "skipped"):
            if test.find(problem) is not None:
                status = problem
                break
        row = {"case": test.attrib["name"], "status": status}
        for property_ in test.findall("properties/property"):
            value = float(property_.attrib["value"])
            error = value if math.isfinite(value) else None
            if property_.attrib["name"] == "max_abs_error":
                row["max_abs_error"] = error
            if property_.attrib["name"] == "max_abs_logprob":
                logprobs[row["case"].split("[")[-1].rstrip("]")] = error
        if status in ("failure", "error"):
            row["error"] = test.find(status).attrib.get("message", "")
        cases.append(row)
    grid = [case for case in cases if case["case"].startswith("test_decode_matches")]
    return {
        "status": "ok"
        if code == 0 and cases and all(c["status"] == "ok" for c in cases)
        else "failed",
        "grid_within_tolerance": len(grid) == 108
        and all(c["status"] == "ok" for c in grid),
        "cases": cases,
        "logprob_max_abs": logprobs,
    }


def main():
    args = argparse.ArgumentParser()
    args.add_argument("stage")
    args.add_argument("output", type=Path)
    args.add_argument("--model")
    args.add_argument("--revision")
    args.add_argument("--dtype")
    args.add_argument("--dry-run", action="store_true")
    args.add_argument("--flashinfer-result", type=Path)
    args.add_argument("--checkpoint")
    cfg = args.parse_args()
    stage, output, dry = cfg.stage, cfg.output, cfg.dry_run
    model = {"name": cfg.model, "revision": cfg.revision, "dtype": cfg.dtype}
    if stage == "versions":
        from importlib.metadata import version

        write(
            output,
            {
                "torch": torch.__version__,
                "triton": version("triton") if not dry else None,
                "cuda": torch.version.cuda,
                "gpu": torch.cuda.get_device_name(0)
                if torch.cuda.is_available()
                else None,
            },
        )
    elif stage.startswith("download-"):
        download(stage.removeprefix("download-"), output)
    elif stage == "kernel-correctness":
        write(output, kernel_correctness(output, cfg.checkpoint, dry))
    elif stage == "kernel-bench":
        if dry:
            write(output, {"status": "not run", "cases": []})
        else:
            from m5_kernels import kernel_bench

            setup = json.loads(cfg.flashinfer_result.read_text(encoding="utf-8"))
            error = None if setup["status"] == "ok" else setup["error"]
            for rows in kernel_bench(error):
                write(output, {"cases": rows})
    elif stage.startswith("golden-"):
        write(output, golden(model, dry, stage == "golden-0.5b"))
    else:
        raw = output.with_name(output.stem + "-samples.json")
        report = run_latency(
            stage.removeprefix("latency-"),
            model,
            dry,
            lambda levels: write(raw, {"levels": levels}),
        )
        write(output, report | {"raw_samples_path": f"results/m5/{raw.name}"})


if __name__ == "__main__":
    main()
