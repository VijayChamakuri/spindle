"""Replay a JSONL chat trace against an OpenAI-compatible streaming endpoint."""

from __future__ import annotations

import argparse
import asyncio
import json
import math
import re
import sys
from collections.abc import AsyncIterator
from pathlib import Path
from time import perf_counter

import _common
import httpx

TRACE = Path("bench/prompts/throughput_v1.jsonl")
MAX_TOKENS = 64


def read_trace(path: Path) -> list[dict]:
    items = [
        json.loads(line)
        for line in path.read_text("utf-8").splitlines()
        if line.strip()
    ]
    ids = {item["id"] for item in items}
    if not items or len(ids) != len(items):
        raise ValueError("trace requires at least one request and unique ids")
    return items


def memory_snapshot() -> dict | None:
    if sys.platform != "darwin":
        return None
    vm_stat = _common.run("vm_stat")

    def stat(pattern: str) -> int:
        return int(re.search(pattern, vm_stat, re.MULTILINE)[1])

    return {
        "page_size_bytes": stat(r"page size of (\d+) bytes"),
        "pages_free": stat(r"^Pages free:\s+(\d+)"),
        "pageouts": stat(r"^Pageouts:\s+(\d+)"),
        "swapusage": _common.run("sysctl", "-n", "vm.swapusage"),
    }


async def sse_data(response: httpx.Response) -> AsyncIterator[str]:
    data: list[str] = []
    async for line in response.aiter_lines():
        if not line:
            if data:
                yield "\n".join(data)
                data.clear()
        elif line.startswith("data:"):
            data.append(line[5:].removeprefix(" "))
    if data:
        raise ValueError("response ended mid-event")


async def request_sample(
    client: httpx.AsyncClient,
    url: str,
    model: str,
    item: dict,
    *,
    extra: dict | None = None,
) -> dict:
    payload = {
        "model": item.get("model", model),
        "messages": item["messages"],
        "temperature": 0,
        "max_tokens": MAX_TOKENS,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    if extra:
        payload.update(extra)
    if "response_format" in item:
        payload["response_format"] = item["response_format"]
    sent = perf_counter()
    first_content = last_token = done = None
    gaps = []
    chunks = [] if "response_format" in item else None
    tokens = None
    prompt_tokens = None
    finish_reason = None
    async with client.stream("POST", url, json=payload) as response:
        if response.status_code != 200:
            raise RuntimeError(f"{item['id']}: HTTP {response.status_code}")
        async for raw in sse_data(response):
            now = perf_counter()
            if done is not None:
                raise ValueError(f"{item['id']}: received an event after [DONE]")
            if raw == "[DONE]":
                done = now
                continue
            frame = json.loads(raw)
            if "error" in frame:
                raise RuntimeError(f"{item['id']}: server returned a streaming error")
            if frame.get("usage") is not None:
                tokens = frame["usage"].get("completion_tokens")
                prompt_tokens = frame["usage"].get("prompt_tokens")
            choices = frame.get("choices", [])
            if choices:
                choice = choices[0]
                delta = choice.get("delta") or {}
                content = delta.get("content")
                if isinstance(content, str):
                    is_framing = not content and (
                        "role" in delta or choice.get("finish_reason") is not None
                    )
                    if chunks is not None:
                        chunks.append(content)
                    if content and first_content is None:
                        first_content = now
                    if not is_framing:
                        if last_token is not None:
                            gaps.append((now - last_token) * 1000)
                        last_token = now
                if choice.get("finish_reason") is not None:
                    finish_reason = choice["finish_reason"]
    if done is None or finish_reason is None or type(tokens) is not int or tokens < 0:
        raise ValueError(f"{item['id']}: stream missing finish reason, usage or [DONE]")
    result = {
        "id": item["id"],
        "prompt_tokens": prompt_tokens,
        "output_tokens": tokens,
        "finish_reason": finish_reason,
        "ttft_ms": (first_content - sent) * 1000 if first_content is not None else None,
        "inter_token_gaps_ms": gaps,
        "end_to_end_ms": (done - sent) * 1000,
    }
    if chunks is not None:
        result["content"] = "".join(chunks)
    return result


async def closed_loop(
    client: httpx.AsyncClient,
    url: str,
    model: str,
    items: list[dict],
    concurrency: int,
    *,
    extra: dict | None = None,
) -> tuple[float, list[dict]]:
    pending = iter(enumerate(items))
    results: list[dict] = [{} for _ in items]

    async def worker() -> None:
        for index, item in pending:
            results[index] = await request_sample(client, url, model, item, extra=extra)

    start = perf_counter()
    async with asyncio.TaskGroup() as group:
        for _ in range(min(concurrency, len(items))):
            group.create_task(worker())
    return perf_counter() - start, results


def percentile(ordered: list[float], p: float) -> float:
    i = p * (len(ordered) - 1)
    lo, hi = math.floor(i), math.ceil(i)
    return ordered[lo] + (i - lo) * (ordered[hi] - ordered[lo])


async def measure(
    client: httpx.AsyncClient,
    url: str,
    model: str,
    items: list[dict],
    concurrency: int,
    *,
    extra: dict | None = None,
) -> dict:
    before = memory_snapshot()
    wall, requests = await closed_loop(
        client, url, model, items, concurrency, extra=extra
    )
    after = memory_snapshot()
    output_tokens = sum(row["output_tokens"] for row in requests)
    metrics = {"throughput": output_tokens / wall}
    groups = {
        "ttft": sorted(
            row["ttft_ms"] for row in requests if row["ttft_ms"] is not None
        ),
        "inter_token_latency": sorted(
            gap for row in requests for gap in row["inter_token_gaps_ms"]
        ),
        "end_to_end": sorted(row["end_to_end_ms"] for row in requests),
    }
    for name, values in groups.items():
        for label, p in (("p50", 0.5), ("p99", 0.99)):
            metrics[f"{name}_{label}"] = percentile(values, p) if values else None
    return {
        "wall_s": wall,
        "output_tokens": output_tokens,
        "memory_before": before,
        "memory_after": after,
        "metrics": metrics,
        "requests": requests,
    }


async def run(args: argparse.Namespace) -> None:
    items = read_trace(args.trace)
    limits = httpx.Limits(
        max_connections=args.concurrency, max_keepalive_connections=args.concurrency
    )
    async with httpx.AsyncClient(limits=limits, timeout=300, trust_env=False) as client:
        if args.warmup:
            await closed_loop(
                client, args.url, args.model, items[: args.warmup], args.concurrency
            )
        result = await measure(client, args.url, args.model, items, args.concurrency)
    result.update(
        concurrency=args.concurrency, warmup_requests=min(args.warmup, len(items))
    )
    print(json.dumps(result, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", required=True, help="full chat completions endpoint")
    parser.add_argument("--model", required=True)
    parser.add_argument("--trace", type=Path, default=TRACE)
    parser.add_argument("--concurrency", type=int, default=1)
    parser.add_argument("--warmup", type=int, default=4)
    args = parser.parse_args()
    if args.concurrency < 1 or args.warmup < 0:
        parser.error("concurrency must be positive and warmup must be non-negative")
    asyncio.run(run(args))


if __name__ == "__main__":
    main()
