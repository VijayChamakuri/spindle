from __future__ import annotations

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
        ({"temperature": 3}, "temperature"),
        ({"top_p": 0.9}, "top_p"),
        ({"n": 2}, "n"),
        ({"stream": True}, "stream"),
        ({"tools": [{"type": "function", "function": {"name": "f"}}]}, "tools"),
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
            {"model": FAKE_MODEL_NAME, "messages": [{"role": "tool", "content": "x"}]},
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
