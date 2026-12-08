from __future__ import annotations

import asyncio
import json
import os
import socket
import subprocess
import sys
import threading
import time
from pathlib import Path

import pytest
import uvicorn
from fastapi import FastAPI, Request
from fastapi.responses import StreamingResponse

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "bench"))
sys.path.insert(0, str(ROOT / "scripts"))
import gen_benchmarks  # noqa: E402
import m9  # noqa: E402
import m9_run  # noqa: E402


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _stub_server(style: str, prompt_offset: int = 0) -> tuple[str, list[dict], callable]:
    seen: list[dict] = []
    app = FastAPI()

    @app.post("/v1/chat/completions")
    async def chat(req: Request) -> StreamingResponse:
        body = await req.json()
        seen.append(body)
        ptok = len(body["messages"][-1]["content"]) + prompt_offset

        def ev(obj: dict) -> str:
            return f"data: {json.dumps(obj)}\n\n"

        async def stream():
            usage = {"prompt_tokens": ptok, "completion_tokens": 4, "total_tokens": ptok + 4}
            if style == "vllm":
                yield ev(
                    {
                        "choices": [
                            {
                                "index": 0,
                                "delta": {"role": "assistant", "content": ""},
                                "finish_reason": None,
                            }
                        ]
                    }
                )
                for tok in ("one", " two", " three", " four"):
                    yield ev(
                        {
                            "choices": [
                                {"index": 0, "delta": {"content": tok}, "finish_reason": None}
                            ]
                        }
                    )
                yield ev({"choices": [{"index": 0, "delta": {}, "finish_reason": "length"}]})
                yield ev({"choices": [], "usage": usage})
            else:
                for tok in ("a", " b", " c", " d"):
                    yield ev(
                        {
                            "choices": [
                                {"index": 0, "delta": {"content": tok}, "finish_reason": None}
                            ]
                        }
                    )
                yield ev(
                    {
                        "choices": [
                            {"index": 0, "delta": {"content": ""}, "finish_reason": "length"}
                        ],
                        "usage": usage,
                    }
                )
            yield "data: [DONE]\n\n"

        return StreamingResponse(stream(), media_type="text/event-stream")

    port = _free_port()
    server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=port, log_level="error"))
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    while not server.started:
        time.sleep(0.01)

    def stop() -> None:
        server.should_exit = True
        thread.join(timeout=5)

    return f"http://127.0.0.1:{port}/v1/chat/completions", seen, stop


def test_dry_run_prints_ordered_stages_and_deadline() -> None:
    proc = subprocess.run(
        ["bash", "scripts/gpu_m9.sh", "--dry-run"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=True,
    )
    out = proc.stdout
    assert "global deadline 180 min" in out
    assert "[20m] compare-hf-generate" in out
    assert "-DCMAKE_CUDA_ARCHITECTURES=" in out
    assert "checkpoint-7b:" in out
    assert m9_run.MODEL_7["revision"] in out
    order = [
        "system-disk-check",
        "install-vllm-venv",
        "build-llamacpp",
        "checkpoint-7b",
        "golden-gpu-0.5b-fp32",
        "compare-spindle-rust",
        "compare-vllm",
        "compare-llamacpp",
        "compare-hf-generate",
        "archive-checkpoint",
        "extras-kv-prefix-chunk",
        "extras-speculative",
        "kernel-bench-gpu",
        "profile-spindle",
    ]
    positions = [out.index(stage) for stage in order]
    assert positions == sorted(positions)


def test_checkpoint_step_reads_written_file_and_fails_if_missing(tmp_path: Path) -> None:
    run = m9_run.M9Run(dry=True)
    run.dry = False
    run.out = tmp_path
    run.scratch = tmp_path / "scratch"
    run.scratch.mkdir()
    script = tmp_path / "fake_dl.py"
    script.write_text(
        "import json, sys\nfrom pathlib import Path\n"
        "Path(sys.argv[1]).write_text(json.dumps({'checkpoint': '/cache/qwen7b'}))\n",
        encoding="utf-8",
    )
    out = run.step(
        "checkpoint-7b",
        [sys.executable, str(script), str(tmp_path / "checkpoint-7b.json")],
        seconds=10,
        output=True,
    )
    assert m9_run.resolve_checkpoint(out, dry=False) == "/cache/qwen7b"
    with pytest.raises(SystemExit):
        m9_run.resolve_checkpoint({}, dry=False)


def test_cuda_arch_conversion() -> None:
    assert m9_run.cuda_arch("8.6") == "86"
    assert m9_run.cuda_arch("8.0\n8.0\n") == "80"
    assert m9_run.cuda_arch(" 9.0 ") == "90"
    with pytest.raises(ValueError):
        m9_run.cuda_arch("unknown")


def test_hourly_usd_required_for_real_run_only() -> None:
    assert m9_run.parse_hourly_usd({}, dry=True) is None
    assert m9_run.parse_hourly_usd({"SPINDLE_GPU_HOURLY_USD": "0.75"}, dry=False) == 0.75
    with pytest.raises(SystemExit):
        m9_run.parse_hourly_usd({}, dry=False)
    with pytest.raises(SystemExit):
        m9_run.parse_hourly_usd({"SPINDLE_GPU_HOURLY_USD": "-1"}, dry=False)
    env = {k: v for k, v in os.environ.items() if k != "SPINDLE_GPU_HOURLY_USD"}
    proc = subprocess.run(
        ["bash", "scripts/gpu_m9.sh"],
        cwd=ROOT,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode != 0
    assert "SPINDLE_GPU_HOURLY_USD" in proc.stderr


def test_profile_spindle_nonzero_exit_marks_failed(tmp_path: Path) -> None:
    async def run() -> dict:
        fake_fail = await asyncio.create_subprocess_exec(
            "bash",
            "-c",
            "echo 'Permission denied: ptrace' >&2; exit 2",
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        ok_svg = tmp_path / "gateway-flamegraph.svg"
        fake_ok = await asyncio.create_subprocess_exec(
            "bash",
            "-c",
            f"echo '<svg/>' > {ok_svg}",
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        worker = await m9.collect_profiler("py-spy", fake_fail, tmp_path / "worker-pyspy.svg")
        gateway = await m9.collect_profiler("flamegraph", fake_ok, ok_svg)
        return m9.profile_payload(worker, gateway, [])

    payload = asyncio.run(run())
    assert payload["status"] == "failed"
    assert payload["worker_svg"] is None
    assert payload["gateway_svg"] == "results/m9/profile/gateway-flamegraph.svg"
    assert payload["profilers"]["py_spy"]["exit_code"] == 2
    assert "Permission denied: ptrace" in payload["profilers"]["py_spy"]["stderr"]
    assert "py-spy: exit=2" in payload["error"]


def test_stop_process_group_kills_sigterm_trapping_group() -> None:
    async def run() -> int:
        proc = await asyncio.create_subprocess_exec(
            "bash",
            "-c",
            "trap '' TERM; sleep 60 & wait",
            start_new_session=True,
        )
        await asyncio.sleep(0.1)
        elapsed = await m9.stop_process_group(proc, timeout=0.3)
        assert proc.returncode is not None
        assert elapsed >= 0.25
        return proc.pid

    pid = asyncio.run(run())
    with pytest.raises(ProcessLookupError):
        os.killpg(pid, 0)


def test_compare_client_against_vllm_and_llamacpp_stubs(tmp_path: Path) -> None:
    vllm_url, vllm_seen, stop_vllm = _stub_server("vllm", prompt_offset=0)
    llama_url, llama_seen, stop_llama = _stub_server("llamacpp", prompt_offset=2)
    items = [
        {"id": "p1", "messages": [{"role": "user", "content": "hello"}]},
        {"id": "p2", "messages": [{"role": "user", "content": "world!"}]},
    ]
    try:
        vllm_rep, _ = asyncio.run(
            m9.compare_client(
                "vllm", vllm_url, "test-model", items, levels=(1, 2), warmups=1, runs=2
            )
        )
        llama_rep, _ = asyncio.run(
            m9.compare_client(
                "llamacpp", llama_url, "test-model", items, levels=(1, 2), warmups=1, runs=2
            )
        )
    finally:
        stop_vllm()
        stop_llama()

    assert all(req.get("ignore_eos") is True for req in vllm_seen + llama_seen)
    for rep in (vllm_rep, llama_rep):
        for lvl in ("1", "2"):
            assert rep["metrics"][f"throughput_c{lvl}"]["value"] > 0
            assert rep["metrics"][f"ttft_p50_c{lvl}"]["value"] >= 0
            assert rep["metrics"][f"inter_token_latency_p99_c{lvl}"]["value"] >= 0
            assert rep["metrics"][f"output_tokens_c{lvl}"]["value"] == 8

    summary = m9.summarize_comparisons({"vllm": vllm_rep, "llamacpp": llama_rep})
    out_file = tmp_path / "comparison.json"
    out_file.write_text(json.dumps(summary), encoding="utf-8")
    loaded = json.loads(out_file.read_text(encoding="utf-8"))
    assert loaded["prompt_length_mismatch"] is True
    assert len(loaded["prompt_mismatches"]) == 2
    assert "1" in loaded["ratios"]["llamacpp"]["vs_vllm"]


def test_gen_benchmarks_m9_fixture(tmp_path: Path) -> None:
    m9dir = tmp_path / "results/m9"
    (m9dir / "profile").mkdir(parents=True)

    def sp(val: float, unit: str) -> dict:
        return {"value": val, "unit": unit, "spread": {"min": val, "median": val, "max": val}}

    def write(name: str, data: dict) -> None:
        (m9dir / name).write_text(json.dumps(data), encoding="utf-8")

    write(
        "summary.json",
        {
            "gpu": "NVIDIA A10",
            "gpu_memory": "23028 MiB",
            "driver": "580.105.08",
            "cuda": "13.2",
            "torch": "2.15.0+cu132",
            "triton": "3.9.0",
            "vllm_version": "0.34.0",
            "llamacpp_version": "b13065",
            "flashinfer_version": "0.7.6.post1",
            "git_sha": "1234567890abcdef1234567890abcdef12345678",
            "git_dirty": False,
            "elapsed_minutes": 44.7,
            "estimated_cost_usd": 0.81,
            "command": "bash scripts/gpu_m9.sh",
        },
    )
    write(
        "manual-rerun.json",
        {
            "git_sha": "1234567890abcdef1234567890abcdef12345678",
            "gpu": "NVIDIA A10",
            "gpu_memory": "23028 MiB",
            "hourly_usd": None,
            "rental_minutes": None,
        },
    )
    write(
        "golden-gpu-0.5b-fp32.json",
        {
            "prompts": 20,
            "matched_prompts": 20,
            "tokens_compared": 861,
            "matching_tokens": 861,
            "token_match_rate": 1.0,
        },
    )
    write(
        "golden-gpu-7b-bf16.json",
        {
            "prompts": 20,
            "matched_prompts": 14,
            "tokens_compared": 862,
            "matching_tokens": 608,
            "token_match_rate": 608 / 862,
        },
    )
    for eng, tp in (
        ("hf-generate", 35.0),
        ("spindle-rust", 420.0),
        ("vllm", 600.0),
        ("llamacpp", 510.0),
    ):
        write(
            f"compare-{eng}.json",
            {
                "engine": eng,
                "command": "bash scripts/gpu_m9.sh",
                "raw_samples_path": f"results/m9/compare-{eng}-samples.json",
                "metrics": {
                    "throughput_c16": sp(tp, "tokens/s"),
                    "ttft_p50_c16": sp(40.0, "ms"),
                    "ttft_p99_c16": sp(90.0, "ms"),
                    "inter_token_latency_p50_c16": sp(20.0, "ms"),
                    "inter_token_latency_p99_c16": sp(45.0, "ms"),
                    "output_tokens_c16": sp(2048, "tokens"),
                },
            },
        )
    write(
        "comparison.json",
        {
            "concurrency": [16],
            "command": "bash scripts/gpu_m9.sh",
            "prompt_length_mismatch": False,
            "prompt_mismatches": [],
            "ratios": {
                "hf-generate": {"vs_hf": {"16": 1.0}, "vs_vllm": {"16": 35.0 / 600.0}},
                "spindle-rust": {"vs_hf": {"16": 12.0}, "vs_vllm": {"16": 0.7}},
                "vllm": {"vs_hf": {"16": 600.0 / 35.0}, "vs_vllm": {"16": 1.0}},
                "llamacpp": {"vs_hf": {"16": 510.0 / 35.0}, "vs_vllm": {"16": 0.85}},
            },
        },
    )
    write(
        "extras-kv-prefix-chunk.json",
        {
            "command": "bash scripts/gpu_m9.sh",
            "kv_waste": {
                "paged_mean_waste": sp(0.08, "ratio"),
                "contiguous_mean_waste": sp(0.28, "ratio"),
            },
            "prefix_cache": {
                "cache-on_c16": {
                    "request_hit_rate": sp(1.0, "ratio"),
                    "token_hit_rate": sp(0.98, "ratio"),
                    "ttft_p50": sp(30.0, "ms"),
                    "ttft_p99": sp(50.0, "ms"),
                }
            },
            "chunked_prefill": {
                "chunk-on": {
                    "throughput_c16": sp(420.0, "tokens/s"),
                    "inter_token_latency_p99_c16": sp(40.0, "ms"),
                }
            },
        },
    )
    write(
        "extras-speculative.json",
        {
            "command": "bash scripts/gpu_m9.sh",
            "metrics": {
                "off_throughput_c1": sp(35.0, "tokens/s"),
                "ngram_throughput_c1": sp(42.0, "tokens/s"),
                "ngram_speedup_c1": sp(1.2, "ratio"),
                "ngram_acceptance_c1": sp(0.3, "ratio"),
            },
        },
    )
    write(
        "kernel-bench-gpu.json",
        {
            "command": "bash scripts/gpu_m9.sh",
            "cases": [
                {
                    "batch": 16,
                    "context": 2048,
                    "spindle": {"status": "ok", "median_ms": 0.25},
                    "sdpa_flash": {"status": "ok", "median_ms": 0.12},
                    "flashinfer": {"status": "ok", "median_ms": 0.09},
                }
            ],
        },
    )
    write(
        "profile-spindle.json",
        {
            "command": "bash scripts/gpu_m9.sh",
            "worker_svg": None,
            "gateway_svg": None,
            "cuda_kernels_json": "results/m9/profile/cuda-kernels-top20.json",
        },
    )

    md = gen_benchmarks.gpu_m9(tmp_path)
    assert "## M9 GPU (NVIDIA A10 24 GB)" in md
    assert "Rental cost not recorded (not yet invoiced)." in md
    assert "initial harness pass 44.7 min" in md
    assert "$0.81" not in md
    assert "0.700x **Loss**" in md
    assert "Spindle Rust" in md and "vLLM" in md and "llama.cpp" in md
    assert "Failed to write worker py-spy SVG and gateway Rust flamegraph SVG" in md
    assert "cuda-kernels-top20.json" in md
    assert "FlashInfer (ms)" in md
    assert "HF generate was measured at c1 and c8 only" in md
    assert "prefix cache (Spindle, vLLM, llama.cpp)" in md
    assert "not directly comparable with M2 to M8 tables" in md
    assert "SPINDLE_ATTENTION=triton" in md
    assert "results/baseline/m8" in md
    assert "results/baseline/m9" in md
    assert "not comparable to the M5 NVIDIA RTX A6000 section" in md
    assert "manual-rerun.json" in md
    assert "shared CPU with GGUF conversion" in md
