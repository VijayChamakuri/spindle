"""Exercise the real gateway and loopback fake worker through HTTP."""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
import tempfile
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path

import httpx

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "bench"))
from loadgen import sse_data

GATEWAY = "http://127.0.0.1:8801"
WORKER = "http://127.0.0.1:8802"
CHAT = GATEWAY + "/v1/chat/completions"
PROMETHEUS = "http://127.0.0.1:9092"
GRAFANA = "http://127.0.0.1:3400"
MODEL = "spindle-fake"
BODY = {
    "model": MODEL,
    "messages": [{"role": "user", "content": "Count."}],
    "stream": True,
    "stream_options": {"include_usage": True},
}


def worker_process() -> None:
    from time import sleep

    import uvicorn
    from spindle_runner.config import load_config
    from spindle_runner.worker import ModelWorker, Step, create_worker_app

    class SlowFakeWorker(ModelWorker):
        def step(self, batch: Step) -> dict:
            if batch.extend or batch.decode:
                sleep(0.025)
            return super().step(batch)

    cfg = load_config()
    uvicorn.run(
        create_worker_app(SlowFakeWorker(cfg)), host=cfg.bind_addr, port=cfg.port
    )


@asynccontextmanager
async def running(
    client: httpx.AsyncClient, address: str, *args: str, batch_size: str = "1"
) -> AsyncIterator[asyncio.subprocess.Process]:
    env = {
        key: val for key, val in os.environ.items() if not key.startswith("SPINDLE_")
    }
    env.update(
        SPINDLE_MAX_BATCH_SIZE=batch_size,
        SPINDLE_MAX_QUEUE="1",
        SPINDLE_PROVIDERS="fake",
        SPINDLE_RUNNER_MODE="worker",
    )
    with tempfile.TemporaryFile() as log:
        child = await asyncio.create_subprocess_exec(
            *args, cwd=ROOT, env=env, stdout=log, stderr=asyncio.subprocess.STDOUT
        )
        try:
            for _ in range(200):
                if child.returncode is not None:
                    break
                try:
                    if (await client.get(address + "/healthz")).is_success:
                        break
                except httpx.TransportError:
                    pass
                await asyncio.sleep(0.05)
            else:
                raise RuntimeError(f"{address} did not start")
            assert child.returncode is None, f"{address} exited during startup"
            yield child
        except BaseException:
            log.seek(0)
            print(log.read().decode(errors="replace"), file=sys.stderr)
            raise
        finally:
            if child.returncode is None:
                child.terminate()
                try:
                    await asyncio.wait_for(child.wait(), 10)
                except TimeoutError:
                    child.kill()
                    await child.wait()


async def metric(client: httpx.AsyncClient, suffix: str) -> int:
    body = (await client.get(GATEWAY + "/metrics")).raise_for_status().text
    name = f"spindle_gateway_{suffix} "
    return int(
        float(
            next(
                line.removeprefix(name)
                for line in body.splitlines()
                if line.startswith(name)
            )
        )
    )


async def wait_metric(client: httpx.AsyncClient, name: str, expected: int) -> None:
    async with asyncio.timeout(5):
        while await metric(client, name) != expected:
            await asyncio.sleep(0.025)


async def ordinary_requests(client: httpx.AsyncClient) -> None:
    models = (await client.get(GATEWAY + "/v1/models")).raise_for_status().json()
    assert [row["id"] for row in models["data"]] == [MODEL]
    invalid = await client.post(CHAT, json={**BODY, "temperature": 0.8})
    assert (
        invalid.status_code == 400 and invalid.json()["error"]["param"] == "temperature"
    )
    missing = await client.post(CHAT, json={**BODY, "model": "missing"})
    assert (
        missing.status_code == 404
        and missing.json()["error"]["code"] == "model_not_found"
    )
    too_long = await client.post(
        CHAT, json={**BODY, "messages": [{"role": "user", "content": "a" * 4096}]}
    )
    assert (
        too_long.status_code == 400 and too_long.json()["error"]["param"] == "messages"
    )

    async with client.stream("POST", CHAT, json={**BODY, "max_tokens": 5}) as response:
        response.raise_for_status()
        received = [event async for event in sse_data(response)]
    assert received[-1] == "[DONE]"
    role, *tokens, final, usage = map(json.loads, received[:-1])
    assert role["choices"][0]["delta"] == {"role": "assistant"}
    assert len(tokens) == usage["usage"]["completion_tokens"] == 5
    assert final["choices"][0]["finish_reason"] == "length"
    combined = "".join(token["choices"][0]["delta"]["content"] for token in tokens)
    ordinary = await client.post(CHAT, json={**BODY, "stream": False, "max_tokens": 5})
    assert (
        ordinary.raise_for_status().json()["choices"][0]["message"]["content"]
        == combined
    )
    print(
        "Gateway JSON and SSE reach length and [DONE], and validation matches the runner"
    )


async def queue_and_disconnect(client: httpx.AsyncClient) -> None:
    before = await metric(client, "generated_tokens_total")
    async with client.stream(
        "POST", CHAT, json={**BODY, "max_tokens": 256}
    ) as response:
        response.raise_for_status()
        frames = sse_data(response)
        await anext(frames)  # role
        await anext(frames)  # first token, with blocks allocated
        assert await metric(client, "kv_blocks_in_use") > 0
        queued = asyncio.create_task(client.post(CHAT, json={**BODY, "max_tokens": 2}))
        await wait_metric(client, "waiting_requests", 1)
        rejected = await client.post(CHAT, json={**BODY, "max_tokens": 2})
        assert (
            rejected.status_code == 429
            and rejected.json()["error"]["code"] == "queue_full"
        )
    assert "[DONE]" in (await queued).raise_for_status().text
    await wait_metric(client, "kv_blocks_in_use", 0)
    assert await metric(client, "generated_tokens_total") - before < 256
    print("Full queue returns 429 and a live disconnect releases all KV blocks")


async def shared_prefix_disconnect(client: httpx.AsyncClient) -> None:
    bodies = [
        {
            **BODY,
            "messages": [{"role": "user", "content": "Shared prompt " * 5 + suffix}],
            "max_tokens": 200,
        }
        for suffix in ("first", "second")
    ]
    prompts = [
        (await client.post(WORKER + "/prepare", json=body))
        .raise_for_status()
        .json()["prompt"]
        for body in bodies
    ]
    common = next(i for i, (a, b) in enumerate(zip(*prompts)) if a != b)
    async with client.stream("POST", CHAT, json=bodies[0]) as first:
        first_frames = sse_data(first.raise_for_status())
        await anext(first_frames)
        await anext(first_frames)
        async with client.stream("POST", CHAT, json=bodies[1]) as second:
            second_frames = sse_data(second.raise_for_status())
            await anext(second_frames)
            await anext(second_frames)
            shared = await metric(client, "kv_shared_references")
            assert shared == common // 16 > 0, (
                await client.get(GATEWAY + "/metrics")
            ).text
        await wait_metric(client, "kv_shared_references", 0)
        assert await metric(client, "kv_blocks_in_use") > 0
    await wait_metric(client, "running_requests", 0)
    await wait_metric(client, "kv_blocks_in_use", 0)
    assert await metric(client, "kv_shared_references") == 0
    assert await metric(client, "admissions_total") == 2
    assert await metric(client, "prefix_hits_total") == 1
    assert await metric(client, "prompt_tokens_total") == sum(map(len, prompts))
    assert await metric(client, "cached_prompt_tokens_total") == shared * 16
    cached = await metric(client, "kv_blocks_cached")
    free = await metric(client, "kv_blocks_free")
    assert cached >= shared
    assert cached + free == await metric(client, "kv_blocks_total")
    print(
        "Overlapping streams share full blocks and both disconnects return all blocks"
    )


async def observability(client: httpx.AsyncClient) -> None:
    async with asyncio.timeout(50):
        while True:
            active = (
                (await client.get(PROMETHEUS + "/api/v1/targets"))
                .raise_for_status()
                .json()["data"]["activeTargets"]
            )
            if len(active) == 2 and all(target["health"] == "up" for target in active):
                break
            await asyncio.sleep(1)
        dashboard = (
            (await client.get(GRAFANA + "/api/dashboards/uid/spindle"))
            .raise_for_status()
            .json()["dashboard"]
        )
        assert len(dashboard["panels"]) == 8
        page = await client.get(GRAFANA + "/d/spindle/spindle-gateway")
        assert page.raise_for_status().headers["content-type"].startswith("text/html")
        proxy = GRAFANA + "/api/datasources/proxy/uid/spindle-prometheus/api/v1/query"
        while True:
            result = (
                (
                    await client.get(
                        proxy,
                        params={"query": "spindle_gateway_generated_tokens_total"},
                    )
                )
                .raise_for_status()
                .json()["data"]["result"]
            )
            if result and float(result[0]["value"][1]) > 0:
                break
            await asyncio.sleep(1)
    print(
        "Prometheus reports both targets up and Grafana returns the provisioned dashboard and live data"
    )


async def corpus_replay(client: httpx.AsyncClient) -> None:
    files = sorted((ROOT / "fuzz" / "corpus").glob("*.json"))
    assert files, "fuzz/corpus is empty"
    for path in files:
        case = json.loads(path.read_text("utf-8"))
        kwargs: dict[str, object] = {}
        if "body_raw" in case:
            kwargs["content"] = case["body_raw"]
            kwargs["headers"] = {"Content-Type": "application/json"}
        elif "body" in case:
            kwargs["json"] = case["body"]
        resp = await client.request(
            case["method"], GATEWAY + case["path"], timeout=30, **kwargs
        )
        assert resp.status_code < 500, (
            f"{path.name}: HTTP {resp.status_code} {resp.text}"
        )
    print(f"Fuzz corpus replay passed ({len(files)} cases, 0 5xx)")


async def main(binary: str, check_grafana: bool) -> None:
    async with (
        httpx.AsyncClient(timeout=10, trust_env=False) as client,
        running(client, WORKER, sys.executable, __file__, "--worker"),
        running(client, GATEWAY, binary) as gateway,
    ):
        await ordinary_requests(client)
        await queue_and_disconnect(client)
        await corpus_replay(client)
        if check_grafana:
            await observability(client)
        async with client.stream(
            "POST", CHAT, json={**BODY, "max_tokens": 8}
        ) as response:
            response.raise_for_status()
            frames = sse_data(response)
            await anext(frames)
            await anext(frames)
            gateway.terminate()
            async with asyncio.timeout(5):
                while True:
                    probe = await client.post(
                        CHAT, json={**BODY, "stream": False, "max_tokens": 2}
                    )
                    if probe.status_code == 503:
                        break
                    await asyncio.sleep(0.01)
            rest = [frame async for frame in frames]
            assert rest[-1] == "[DONE]", rest
        assert await asyncio.wait_for(gateway.wait(), 10) == 0
        print("SIGTERM stops admission (503), completes in-flight stream, and exits 0")

    async with (
        httpx.AsyncClient(timeout=10, trust_env=False) as client,
        running(client, WORKER, sys.executable, __file__, "--worker"),
        running(client, GATEWAY, binary, batch_size="2"),
    ):
        await shared_prefix_disconnect(client)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--worker", action="store_true")
    parser.add_argument("--grafana", action="store_true")
    parser.add_argument("--binary", default="target/debug/spindle-server")
    args = parser.parse_args()
    if args.worker:
        worker_process()
    else:
        asyncio.run(main(args.binary, args.grafana))
