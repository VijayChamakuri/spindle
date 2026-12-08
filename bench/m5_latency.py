import asyncio
from contextlib import AsyncExitStack
from pathlib import Path

import _common
import httpx
from latency_m3 import Server, serving
from loadgen import MAX_TOKENS, TRACE, closed_loop, measure, read_trace
from spindle_runner.config import DEFAULT_MODEL_ID, DEFAULT_MODEL_REVISION

LEVELS = (1, 4, 8, 16, 32)
RUNS = 5
WARMUPS = 2


async def latency(engine, model, dry, save):
    if not dry and not model["revision"]:
        raise ValueError("No resolved model revision.")
    graphs = "0" if engine.endswith("graphs-off") else "1"
    env = {
        "SPINDLE_PROVIDERS": "fake" if dry else "local",
        "SPINDLE_MODEL_ID": model["name"] if not dry else DEFAULT_MODEL_ID,
        "SPINDLE_MODEL_REVISION": model["revision"] or DEFAULT_MODEL_REVISION,
        "SPINDLE_DEVICE": "cpu" if dry else "cuda",
        "SPINDLE_DTYPE": model["dtype"] if not dry else "float32",
        "SPINDLE_MAX_BATCH_SIZE": "32",
        "SPINDLE_CUDA_GRAPHS": graphs,
    }
    port = 8803 if engine == "hf-generate" else 8802
    if engine == "hf-generate" and not dry:
        args = ("bench/hf_server.py",)
    else:
        args = ("-m", "spindle_runner.server")
        env["SPINDLE_RUNNER_MODE"] = (
            "worker" if engine == "spindle-rust" else "standalone"
        )
        env["SPINDLE_RUNNER_PORT"] = str(port)
        if engine == "hf-generate":
            env["SPINDLE_MAX_BATCH_SIZE"] = "1"
    server = Server(f"m5-{engine}", port, args, env)
    levels = (2,) if dry else (16, 32) if graphs == "0" else LEVELS
    items = read_trace(_common.REPO / TRACE)
    if dry:
        items = items[:4]
    out = {}
    async with AsyncExitStack() as stack:
        await stack.enter_async_context(serving(server, model["name"], 240))
        url = server.base_url
        if engine == "spindle-rust":
            gateway = Server(
                "m5-gateway",
                8801,
                (),
                env,
                str(_common.REPO / "target/release/spindle-server"),
            )
            await stack.enter_async_context(serving(gateway, model["name"]))
            url = gateway.base_url
        client = await stack.enter_async_context(
            httpx.AsyncClient(timeout=600, trust_env=False)
        )
        url += "/v1/chat/completions"
        for level in levels:
            for _ in range(1 if dry else WARMUPS):
                await closed_loop(client, url, model["name"], items[:level], level)
            runs = []
            out[str(level)] = {"runs": runs}
            for index in range(1 if dry else RUNS):
                run = await measure(client, url, model["name"], items, level)
                for row in run["requests"]:
                    if len(row["inter_token_gaps_ms"]) + 1 != row["output_tokens"]:
                        raise RuntimeError(
                            f"{row['id']}: SSE token count differs from usage"
                        )
                runs.append(run)
                save(out)
                print(
                    f"{engine} c{level} run {index + 1}: {run['output_tokens']} tokens",
                    flush=True,
                )
    return {
        "engine": engine,
        "trace": Path(TRACE).as_posix(),
        "concurrency": list(levels),
        "warmup_rounds": 1 if dry else WARMUPS,
        "runs": 1 if dry else RUNS,
        "settings": {
            "max_new_tokens": MAX_TOKENS,
            "cuda_graphs": graphs == "1" and not dry,
        },
        "metrics": {
            f"{name}_c{level}": _common.spread(
                [run["metrics"][name] for run in data["runs"]],
                "tokens/s" if name == "throughput" else "ms",
            )
            for level, data in out.items()
            for name in data["runs"][0]["metrics"]
            if all(run["metrics"][name] is not None for run in data["runs"])
        },
    }


def run_latency(engine, model, dry, save):
    return asyncio.run(latency(engine, model, dry, save))
