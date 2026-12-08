from __future__ import annotations

import json

import pytest
from fastapi.testclient import TestClient

from spindle_runner.config import load_config
from spindle_runner.runtime import FAKE_MODEL_NAME, build_served_model
from spindle_runner.server import create_app
from spindle_runner.tokenizer import FakeTokenizer

URL = "/v1/chat/completions"
MESSAGES = [{"role": "user", "content": "hi"}]


def make_client(**env: str) -> TestClient:
    served = build_served_model(load_config(env))
    return TestClient(create_app(served))


@pytest.fixture
def client() -> TestClient:
    return make_client(SPINDLE_MAX_NEW_TOKENS="16")


def body(**extra):
    return {"model": FAKE_MODEL_NAME, "messages": MESSAGES, **extra}


def assert_error(resp, status: int, type_: str, param: str | None) -> dict:
    assert resp.status_code == status, resp.text
    err = resp.json()["error"]
    assert set(err) == {"message", "type", "param", "code"}
    assert err["type"] == type_
    assert err["param"] == param
    return err


def test_happy_path_shape_and_usage(client: TestClient) -> None:
    resp = client.post(URL, json=body(max_tokens=5, temperature=0))
    assert resp.status_code == 200, resp.text
    data = resp.json()
    assert data["id"].startswith("chatcmpl-")
    assert data["object"] == "chat.completion"
    assert isinstance(data["created"], int)
    assert data["model"] == FAKE_MODEL_NAME
    (choice,) = data["choices"]
    assert choice["index"] == 0
    assert choice["message"]["role"] == "assistant"
    assert choice["finish_reason"] == "length"
    prompt_len = len(FakeTokenizer().encode_chat(MESSAGES))
    # Fake model: '<assistant>' ends with '>' (62), so the next bytes are '?', '@', 'A', ...
    assert choice["message"]["content"] == "?@ABC"
    assert data["usage"] == {
        "prompt_tokens": prompt_len,
        "completion_tokens": 5,
        "total_tokens": prompt_len + 5,
    }


def test_max_tokens_is_capped(client: TestClient) -> None:
    data = client.post(URL, json=body(max_tokens=1000)).json()
    assert data["usage"]["completion_tokens"] == 16


def test_default_max_tokens_is_the_cap(client: TestClient) -> None:
    assert client.post(URL, json=body()).json()["usage"]["completion_tokens"] == 16


def test_max_completion_tokens_takes_precedence(client: TestClient) -> None:
    data = client.post(URL, json=body(max_tokens=10, max_completion_tokens=3)).json()
    assert data["usage"]["completion_tokens"] == 3


def test_stop_sequence_ends_generation(client: TestClient) -> None:
    data = client.post(URL, json=body(max_tokens=10, stop=["B"])).json()
    assert data["choices"][0]["message"]["content"] == "?@A"
    assert data["choices"][0]["finish_reason"] == "stop"
    assert data["usage"]["completion_tokens"] == 4


@pytest.mark.parametrize(
    ("extra", "param"),
    [
        ({"temperature": 0.7}, "temperature"),
        ({"temperature": 2.5}, "temperature"),
        ({"top_p": 0}, "top_p"),
        ({"top_p": 1.5}, "top_p"),
        ({"seed": 1.5}, "seed"),
        ({"seed": "1"}, "seed"),
        ({"n": 2}, "n"),
        ({"stream": "true"}, "stream"),
        ({"stream": True, "stream_options": {"include_usage": 1}}, "stream_options.include_usage"),
        ({"tools": "bad"}, "tools"),
        ({"max_tokens": 0}, "max_tokens"),
        ({"max_completion_tokens": "5"}, "max_completion_tokens"),
        ({"stop": 5}, "stop"),
        ({"stop": ["a", "b", "c", "d", "e"]}, "stop"),
    ],
)
def test_rejected_parameters_name_the_parameter(client: TestClient, extra, param) -> None:
    err = assert_error(client.post(URL, json=body(**extra)), 400, "invalid_request_error", param)
    assert param in err["message"]


@pytest.mark.parametrize(
    ("payload", "param"),
    [
        ({"messages": MESSAGES}, "model"),
        ({"model": FAKE_MODEL_NAME}, "messages"),
        (
            {"model": FAKE_MODEL_NAME, "messages": [{"role": "function", "content": "x"}]},
            "messages[0].role",
        ),
        (
            {
                "model": FAKE_MODEL_NAME,
                "messages": [{"role": "user", "content": [{"type": "text"}]}],
            },
            "messages[0].content",
        ),
    ],
)
def test_invalid_body(client: TestClient, payload, param) -> None:
    assert_error(client.post(URL, json=payload), 400, "invalid_request_error", param)


def test_invalid_json(client: TestClient) -> None:
    resp = client.post(URL, content=b"{not json", headers={"content-type": "application/json"})
    assert_error(resp, 400, "invalid_request_error", "body")


def test_unknown_model_is_404(client: TestClient) -> None:
    err = assert_error(
        client.post(URL, json={"model": "gpt-4o", "messages": MESSAGES}),
        404,
        "invalid_request_error",
        "model",
    )
    assert err["code"] == "model_not_found"


def test_models_endpoint(client: TestClient) -> None:
    data = client.get("/v1/models").json()
    assert data["object"] == "list"
    assert [m["id"] for m in data["data"]] == [FAKE_MODEL_NAME]
    assert data["data"][0]["object"] == "model"


def test_healthz(client: TestClient) -> None:
    resp = client.get("/healthz")
    assert resp.status_code == 200
    assert resp.json()["status"] == "ok"


def test_unknown_path_is_openai_shaped_404(client: TestClient) -> None:
    assert_error(client.get("/v1/nope"), 404, "not_found", None)


def test_prompt_text_is_not_logged(client: TestClient, caplog) -> None:
    secret_prompt = "my private prompt text"
    caplog.set_level("DEBUG")
    client.post(URL, json=body(messages=[{"role": "user", "content": secret_prompt}]))
    assert "chat_completion" in caplog.text
    assert secret_prompt not in caplog.text


# -- M2: concurrency through the batched engine -----------------------------------------

import asyncio  # noqa: E402
import threading  # noqa: E402

import httpx  # noqa: E402

from spindle_runner.batched_engine import (  # noqa: E402
    BatchedEngine,
    FakeStepRunner,
    build_paged_engine,
)
from spindle_runner.engine import GreedyEngine  # noqa: E402
from spindle_runner.kv_blocks import BlockAllocator  # noqa: E402
from spindle_runner.providers import FakeModelProvider  # noqa: E402
from spindle_runner.runtime import ServedModel  # noqa: E402
from spindle_runner.scheduler import Scheduler  # noqa: E402


async def _post_all(app, payloads: list[dict]) -> list[httpx.Response]:
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        return await asyncio.gather(*(client.post(URL, json=p) for p in payloads))


def _user(text: str) -> list[dict]:
    return [{"role": "user", "content": text}]


def test_concurrent_requests_fake() -> None:
    served = build_served_model(load_config({"SPINDLE_MAX_BATCH_SIZE": "3"}))
    texts = [f"prompt number {i}" * (i + 1) for i in range(8)]
    payloads = [
        {"model": FAKE_MODEL_NAME, "messages": _user(t), "max_tokens": 3 + i}
        for i, t in enumerate(texts)
    ]
    responses = asyncio.run(_post_all(create_app(served), payloads))
    tok = FakeTokenizer()
    for i, (t, resp) in enumerate(zip(texts, responses, strict=True)):
        assert resp.status_code == 200, resp.text
        expected = FakeModelProvider().generate_greedy(tok.encode_chat(_user(t)), 3 + i)
        assert resp.json()["choices"][0]["message"]["content"] == tok.decode(expected.token_ids)
        assert resp.json()["usage"]["completion_tokens"] == 3 + i
    served.engine.stop()


def test_concurrent_requests_tiny_local(tiny_checkpoint) -> None:
    from spindle_runner.model import load_model

    model = load_model(tiny_checkpoint(seed=31))
    single = GreedyEngine(model, frozenset())
    served = ServedModel(
        name="tiny",
        revision=None,
        tokenizer=FakeTokenizer(),
        provider=single,
        engine=build_paged_engine(model, frozenset(), 4, 16, 4, 256),
        max_new_tokens=20,
        max_context=model.cfg.max_position_embeddings,
    )
    texts = ["a", "hello there", "the quick brown fox", "x" * 30, "zz", "batching!"]
    payloads = [
        {"model": "tiny", "messages": _user(t), "max_tokens": 5 + 2 * i}
        for i, t in enumerate(texts)
    ]
    responses = asyncio.run(_post_all(create_app(served), payloads))
    tok = FakeTokenizer()
    for i, (t, resp) in enumerate(zip(texts, responses, strict=True)):
        assert resp.status_code == 200, resp.text
        expected = single.generate_greedy(tok.encode_chat(_user(t)), 5 + 2 * i)
        data = resp.json()
        assert data["usage"]["completion_tokens"] == len(expected.token_ids)
        assert data["choices"][0]["message"]["content"] == tok.decode(expected.token_ids)
        assert data["choices"][0]["finish_reason"] == expected.finish_reason
    assert served.engine.scheduler.allocator.stats().blocks_in_use == 0
    served.engine.stop()


class _GatedRunner(FakeStepRunner):
    def __init__(self) -> None:
        self.entered = threading.Event()
        self.release = threading.Event()

    def prefill(self, request):
        self.entered.set()
        assert self.release.wait(30), "test never released the runner"
        return super().prefill(request)


@pytest.mark.parametrize("stream", [False, True])
def test_queue_full_returns_429(stream: bool) -> None:
    runner = _GatedRunner()
    scheduler = Scheduler(BlockAllocator(64, 4), runner, frozenset(), 1, 1)
    engine = BatchedEngine(scheduler, max_context=4096)
    served = ServedModel(
        name=FAKE_MODEL_NAME,
        revision=None,
        tokenizer=FakeTokenizer(),
        provider=FakeModelProvider(),
        engine=engine,
        max_new_tokens=4,
        max_context=4096,
    )
    app = create_app(served)

    async def scenario() -> list[httpx.Response]:
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            first = asyncio.create_task(client.post(URL, json=body(stream=stream)))
            await asyncio.to_thread(runner.entered.wait, 30)  # A is running, loop is busy
            rest = [
                asyncio.create_task(client.post(URL, json=body(stream=stream))) for _ in range(2)
            ]
            while engine._inbox.qsize() < 2:  # B and C are submitted, not yet drained
                await asyncio.sleep(0.01)
            runner.release.set()
            return [await first] + [await t for t in rest]

    a, b, c = asyncio.run(scenario())
    assert a.status_code == 200 and b.status_code == 200
    err = assert_error(c, 429, "rate_limit_error", None)
    assert err["code"] == "queue_full"
    assert "queue is full" in err["message"]
    engine.stop()


@pytest.mark.parametrize("stop", [None, ["AB", "ABC"], ["@AB", "BCD"], ["?@"]])
def test_stream_matches_json_and_never_leaks_stop(client: TestClient, stop) -> None:
    payload = body(max_tokens=10, stop=stop)
    expected = client.post(URL, json=payload).json()
    response = client.post(
        URL, json={**payload, "stream": True, "stream_options": {"include_usage": True}}
    )
    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/event-stream")
    *lines, done = [line for line in response.text.splitlines() if line]
    assert done == "data: [DONE]"
    chunks = [json.loads(line.removeprefix("data: ")) for line in lines]
    assert {chunk["object"] for chunk in chunks} == {"chat.completion.chunk"}
    assert len({chunk["id"] for chunk in chunks}) == 1
    assert chunks[0]["choices"][0]["delta"] == {"role": "assistant"}
    text = "".join(chunk["choices"][0]["delta"]["content"] for chunk in chunks[1:-2])
    assert text == expected["choices"][0]["message"]["content"]
    assert chunks[-2]["choices"][0]["finish_reason"] == expected["choices"][0]["finish_reason"]
    assert chunks[-1]["choices"] == []
    assert chunks[-1]["usage"] == expected["usage"]


def test_stream_disconnect_cancels_running_request() -> None:
    class GatedDecode(FakeStepRunner):
        def decode(self, requests):
            entered.set()
            assert release.wait(5)
            return super().decode(requests)

    entered, release = threading.Event(), threading.Event()
    served = build_served_model(load_config({}))
    engine = served.engine
    engine.scheduler.runner = GatedDecode()
    app = create_app(served)

    async def disconnect_after_token():
        incoming = asyncio.Queue()
        await incoming.put({"type": "http.request", "body": json.dumps(body(stream=True)).encode()})
        sent = []

        async def send(message):
            sent.append(message)
            if b'"content"' in message.get("body", b""):
                assert await asyncio.to_thread(entered.wait, 5)
                assert engine.scheduler.allocator.stats().blocks_in_use > 0
                await incoming.put({"type": "http.disconnect"})

        await asyncio.wait_for(
            app(
                {
                    "type": "http",
                    "asgi": {"spec_version": "2.4"},
                    "method": "POST",
                    "path": URL,
                    "headers": [],
                    "query_string": b"",
                },
                incoming.get,
                send,
            ),
            timeout=5,
        )
        assert not any(b"[DONE]" in message.get("body", b"") for message in sent)
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://test"
        ) as client:
            metrics = await client.get("/metrics")
        assert 'requests_total{finish_reason="cancelled",status="499"} 1.0' in metrics.text

    try:
        asyncio.run(disconnect_after_token())
        release.set()
        assert engine.submit([1], 1).result(5).token_ids == [2]
        assert engine.scheduler.allocator.stats().blocks_in_use == 0
    finally:
        release.set()
        engine.stop()


def test_metrics_describe_stream_and_reset_gauges(client: TestClient) -> None:
    from prometheus_client.parser import text_string_to_metric_families

    assert client.post(URL, json=body(max_tokens=3, stream=True)).status_code == 200
    assert client.post(URL, json=body(max_tokens=0)).status_code == 400
    response = client.get("/metrics")
    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/plain")
    samples = {
        (
            sample.name.removeprefix("spindle_runner_"),
            tuple(sorted(sample.labels.items())),
        ): sample.value
        for family in text_string_to_metric_families(response.text)
        for sample in family.samples
    }
    assert samples["queue_time_seconds_count", ()] == 1
    assert samples["batch_size_count", ()] == 2
    assert samples["ttft_seconds_count", ()] == 1
    assert samples["inter_token_latency_seconds_count", ()] == 2
    assert samples["request_latency_seconds_count", ()] == 2
    assert samples["generated_tokens_total", ()] == 3
    assert samples["kv_blocks_total", ()] == 1024
    assert samples["kv_blocks_in_use", ()] == 0
    assert samples["running_requests", ()] == 0
    assert samples["waiting_requests", ()] == 0
    assert samples["requests_total", (("finish_reason", "length"), ("status", "200"))] == 1
    assert samples["requests_total", (("finish_reason", "none"), ("status", "400"))] == 1
