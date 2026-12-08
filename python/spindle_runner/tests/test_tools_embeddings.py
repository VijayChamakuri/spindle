from __future__ import annotations

import json
import math
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import httpx
import jsonschema
import pytest
import torch

from spindle_runner.config import RunnerConfig
from spindle_runner.worker import ModelWorker

ROOT = Path(__file__).resolve().parents[3]
TOOL_CASES = json.loads((ROOT / "bench/prompts/tool_cases_v1.json").read_text("utf-8"))


def _sse_frames(text: str) -> list[str]:
    frames = []
    cur: list[str] = []
    for line in text.splitlines():
        if not line:
            if cur:
                frames.append("\n".join(cur))
                cur.clear()
        elif line.startswith("data:"):
            cur.append(line[5:].removeprefix(" "))
    return frames


def _start_stack(worker_port: int, gateway_port: int):
    binary = ROOT / "target/debug/spindle-server"
    if not binary.exists():
        binary = ROOT / "target/release/spindle-server"
    if not binary.exists():
        pytest.skip("spindle-server binary not built")
    base_env = {
        "PATH": "/usr/bin:/bin:/usr/sbin:/sbin",
        "SPINDLE_PROVIDERS": "fake",
        "SPINDLE_RUNNER_MODE": "worker",
        "SPINDLE_RUNNER_PORT": str(worker_port),
        "SPINDLE_GATEWAY_PORT": str(gateway_port),
        "SPINDLE_WORKER_URL": f"http://127.0.0.1:{worker_port}",
        "SPINDLE_MAX_BATCH_SIZE": "8",
    }
    wlog = tempfile.TemporaryFile()
    glog = tempfile.TemporaryFile()
    w = subprocess.Popen(
        [sys.executable, "-m", "spindle_runner.server"],
        cwd=ROOT,
        env=base_env,
        stdout=wlog,
        stderr=subprocess.STDOUT,
    )
    g = None
    try:
        with httpx.Client(trust_env=False, timeout=2) as c:
            for _ in range(100):
                try:
                    if c.get(f"http://127.0.0.1:{worker_port}/healthz").is_success:
                        break
                except httpx.HTTPError:
                    pass
                time.sleep(0.05)
            g = subprocess.Popen(
                [str(binary)],
                cwd=ROOT,
                env=base_env,
                stdout=glog,
                stderr=subprocess.STDOUT,
            )
            for _ in range(100):
                try:
                    if c.get(f"http://127.0.0.1:{gateway_port}/healthz").is_success:
                        break
                except httpx.HTTPError:
                    pass
                time.sleep(0.05)
        yield f"http://127.0.0.1:{gateway_port}"
    finally:
        for p in (g, w):
            if p is not None and p.poll() is None:
                p.terminate()
                try:
                    p.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    p.kill()
                    p.wait()
        wlog.close()
        glog.close()


@pytest.fixture(scope="module")
def fake_gateway():
    yield from _start_stack(18812, 18811)


@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("case", TOOL_CASES, ids=[c["id"] for c in TOOL_CASES])
def test_tool_choice_modes_gateway(fake_gateway: str, case: dict, stream: bool) -> None:
    payload = {
        "model": "spindle-fake",
        "messages": case["messages"],
        "tools": case["tools"],
        "tool_choice": case["tool_choice"],
        "max_tokens": 64,
        "stream": stream,
    }
    schemas = {t["function"]["name"]: t["function"]["parameters"] for t in case["tools"]}
    with httpx.Client(trust_env=False, timeout=15) as client:
        resp = client.post(f"{fake_gateway}/v1/chat/completions", json=payload)
    assert resp.status_code == 200, resp.text
    if not stream:
        data = resp.json()
        choice = data["choices"][0]
        if case["mode"] in ("required", "named"):
            assert choice["finish_reason"] == "tool_calls"
            tc = choice["message"]["tool_calls"][0]
            name = tc["function"]["name"]
            if case["mode"] == "named":
                assert name == case["tool_choice"]["function"]["name"]
            else:
                assert name in schemas
            args = json.loads(tc["function"]["arguments"])
            jsonschema.validate(args, schemas[name])
        elif case["mode"] == "none":
            assert "tool_calls" not in choice["message"]
            assert choice["finish_reason"] in ("stop", "length")
        else:
            assert choice["finish_reason"] in ("stop", "length", "tool_calls")
    else:
        frames = _sse_frames(resp.text)
        assert frames[-1] == "[DONE]"
        chunks = [json.loads(f) for f in frames[:-1]]
        reasons = [
            c["choices"][0]["finish_reason"] for c in chunks if c["choices"][0]["finish_reason"]
        ]
        assert len(reasons) == 1
        if case["mode"] in ("required", "named"):
            assert reasons[0] == "tool_calls"
            name = None
            arg_parts: list[str] = []
            for c in chunks:
                tcs = c["choices"][0]["delta"].get("tool_calls") or []
                for tc in tcs:
                    fn = tc.get("function") or {}
                    if fn.get("name"):
                        name = fn["name"]
                    if "arguments" in fn:
                        arg_parts.append(fn["arguments"])
            assert name in schemas
            if case["mode"] == "named":
                assert name == case["tool_choice"]["function"]["name"]
            jsonschema.validate(json.loads("".join(arg_parts)), schemas[name])
        elif case["mode"] == "none":
            assert reasons[0] in ("stop", "length")
            assert not any("tool_calls" in c["choices"][0]["delta"] for c in chunks)


def test_embeddings_fake_and_validation(fake_gateway: str) -> None:
    worker = ModelWorker(RunnerConfig(providers="fake", mode="worker"))
    out = worker.embed({"model": "spindle-fake", "input": ["hello", "world"]})
    assert out["object"] == "list"
    assert len(out["data"]) == 2
    for row in out["data"]:
        norm = math.sqrt(sum(v * v for v in row["embedding"]))
        assert abs(norm - 1.0) < 1e-5

    with httpx.Client(trust_env=False, timeout=10) as client:
        r = client.post(
            f"{fake_gateway}/v1/embeddings",
            json={"model": "spindle-fake", "input": "hello"},
        )
        assert r.status_code == 200
        body = r.json()
        assert body["object"] == "list" and len(body["data"]) == 1
        assert body["usage"]["prompt_tokens"] == 5
        bad = client.post(
            f"{fake_gateway}/v1/embeddings",
            json={"model": "spindle-fake", "input": []},
        )
        assert bad.status_code == 400
        missing = client.post(
            f"{fake_gateway}/v1/embeddings",
            json={"model": "no-such-model", "input": "hi"},
        )
        assert missing.status_code == 404


@pytest.mark.real_model
def test_embeddings_match_hf_reference() -> None:
    from transformers import AutoModelForCausalLM, AutoTokenizer

    from spindle_runner.config import DEFAULT_MODEL_ID, DEFAULT_MODEL_REVISION
    from spindle_runner.runtime import download_checkpoint

    ckpt = download_checkpoint(DEFAULT_MODEL_ID, DEFAULT_MODEL_REVISION)
    worker = ModelWorker(
        RunnerConfig(
            providers="local",
            mode="worker",
            model_id=DEFAULT_MODEL_ID,
            model_revision=DEFAULT_MODEL_REVISION,
            device="cpu",
            dtype="float32",
        )
    )
    texts = ["Hello world", "Paged KV cache in Rust.", "Qwen2.5 embeddings check."]
    got = worker.embed({"model": DEFAULT_MODEL_ID, "input": texts})
    hf_tok = AutoTokenizer.from_pretrained(str(ckpt))
    hf_model = AutoModelForCausalLM.from_pretrained(str(ckpt), dtype=torch.float32).eval()
    max_diff = 0.0
    with torch.inference_mode():
        for i, text in enumerate(texts):
            ids = hf_tok(text, return_tensors="pt")["input_ids"]
            hidden = hf_model(ids, output_hidden_states=True).hidden_states[-1][0]
            ref = torch.nn.functional.normalize(hidden.mean(dim=0).float(), p=2, dim=-1)
            vec = torch.tensor(got["data"][i]["embedding"], dtype=torch.float32)
            max_diff = max(max_diff, float((vec - ref).abs().max().item()))
    assert max_diff < 1e-4, f"embedding max abs diff {max_diff} >= 1e-4"


def test_gateway_sampling(fake_gateway: str) -> None:
    def ids(**params) -> httpx.Response:
        body = {"model": "spindle-fake", "messages": [{"role": "user", "content": "hi"}]}
        return client.post(
            f"{fake_gateway}/v1/chat/completions",
            headers={"x-spindle-token-ids": "1"},
            json={**body, "max_tokens": 8, **params},
        )

    with httpx.Client(trust_env=False, timeout=10) as client:
        greedy = ids().json()["spindle_token_ids"]
        seeded = ids(temperature=1.5, top_p=0.95, seed=5).json()["spindle_token_ids"]
        assert ids(temperature=0, top_p=0.5).json()["spindle_token_ids"] == greedy
        assert ids(temperature=1.5, top_p=0.95, seed=5).json()["spindle_token_ids"] == seeded
        assert seeded != greedy
        for param, value in (("temperature", 2.5), ("top_p", 0), ("top_p", 1.5), ("seed", 1.5)):
            r = ids(**{param: value})
            assert r.status_code == 400 and r.json()["error"]["param"] == param
