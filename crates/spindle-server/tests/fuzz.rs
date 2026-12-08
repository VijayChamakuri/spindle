use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

use axum::extract::Path as AxumPath;
use axum::http::StatusCode;
use axum::routing::{delete, get, post};
use axum::{Json, Router};
use proptest::prelude::*;
use proptest::strategy::ValueTree;
use proptest::test_runner::{Config as PropConfig, RngAlgorithm, TestRng, TestRunner};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use spindle_server::{router, AppState, Config};

#[derive(Debug, Clone, Serialize, Deserialize)]
struct FuzzCase {
    method: String,
    path: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    body: Option<Value>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    body_raw: Option<String>,
}

fn corpus_dir() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../fuzz/corpus")
}

fn send_strategy(adapter_dir: Option<String>) -> BoxedStrategy<FuzzCase> {
    let valid_path = adapter_dir.unwrap_or_else(|| "/nonexistent/adapter".to_owned());
    let model = prop_oneof![
        Just("spindle-fake".to_owned()),
        Just("fuzz_lora".to_owned()),
        Just("missing-model".to_owned()),
        Just(String::new()),
        "[a-zA-Z0-9._/-]{0,24}",
    ];
    let role = prop_oneof![
        Just("system".to_owned()),
        Just("user".to_owned()),
        Just("assistant".to_owned()),
        Just("tool".to_owned()),
        Just("admin".to_owned()),
        Just(String::new()),
    ];
    let content = prop_oneof![
        Just("hi".to_owned()),
        Just(String::new()),
        Just("\u{0000}\u{001f}☃🚀".to_owned()),
        "[a-zA-Z0-9 {}\"':,\\n<>/-]{0,64}",
    ];
    let msg = (role, content, 0u8..4).prop_map(|(r, c, variant)| match variant {
        0 if r == "assistant" => json!({"role": r, "content": Value::Null, "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "f1", "arguments": "{\"x\":1}"}}]}),
        1 if r == "assistant" => json!({"role": r, "content": "", "tool_calls": []}),
        2 if r == "assistant" => json!({"role": r, "content": Value::Null, "tool_calls": [{"function": {"name": "f1", "arguments": 123}}]}),
        _ => json!({"role": r, "content": c}),
    });
    let messages = prop_oneof![
        prop::collection::vec(msg, 1..=4).prop_map(Value::Array),
        Just(json!([])),
        Just(json!("not-array")),
        Just(Value::Null),
    ];
    let temp = prop_oneof![
        Just(Value::Null),
        Just(json!(0)),
        Just(json!(0.0)),
        Just(json!(0.7)),
        Just(json!(2)),
        Just(json!(-1)),
        Just(json!(3.5)),
        Just(json!("hot")),
    ];
    let top_p = prop_oneof![
        Just(Value::Null),
        Just(json!(0.9)),
        Just(json!(1)),
        Just(json!(0)),
        Just(json!(1.5)),
    ];
    let seed = prop_oneof![
        Just(Value::Null),
        Just(json!(1)),
        Just(json!(-7)),
        Just(json!(u64::MAX)),
        Just(json!(1.5)),
        Just(json!("1")),
    ];
    let max_tok = prop_oneof![
        Just(Value::Null),
        (1u64..=6).prop_map(|n| json!(n)),
        Just(json!(0)),
        Just(json!(-5)),
        Just(json!(true)),
        Just(json!(1_000_000_000u64)),
    ];
    let stop = prop_oneof![
        Just(Value::Null),
        Just(json!("")),
        Just(json!("stop")),
        Just(json!(["a", "b"])),
        Just(json!(["a", "b", "c", "d", "e"])),
        Just(json!([123])),
    ];
    let stream = prop_oneof![
        Just(Value::Null),
        Just(json!(false)),
        Just(json!(true)),
        Just(json!("yes"))
    ];

    let chat_case = (
        model.clone(),
        messages,
        temp,
        top_p,
        seed,
        max_tok,
        stop,
        stream,
    )
        .prop_map(|(m, msgs, t, tp, sd, mt, st, s)| FuzzCase {
            method: "POST".into(),
            path: "/v1/chat/completions".into(),
            body: Some(json!({
                "model": m, "messages": msgs, "temperature": t, "top_p": tp, "seed": sd,
                "max_tokens": mt, "stop": st, "stream": s
            })),
            body_raw: None,
        });

    let tool_param_schema = prop_oneof![
        Just(
            json!({"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"], "additionalProperties": false})
        ),
        Just(
            json!({"type": "object", "properties": {"n": {"type": "integer"}, "ok": {"type": "boolean"}}, "required": ["n", "ok"]})
        ),
        Just(json!({"type": "object", "properties": {}, "required": []})),
        Just(json!({"type": "object", "properties": {"opt": {"type": "string"}}})),
        Just(json!({"$ref": "#/defs/bad"})),
        Just(json!("not-schema")),
    ];
    let tool_choice = prop_oneof![
        Just(Value::Null),
        Just(json!("auto")),
        Just(json!("none")),
        Just(json!("required")),
        Just(json!({"type": "function", "function": {"name": "f1"}})),
        Just(json!({"type": "function", "function": {"name": "missing"}})),
        Just(json!("bogus")),
        Just(json!(42)),
    ];
    let tools_case = (
        model.clone(),
        tool_param_schema,
        tool_choice,
        any::<bool>(),
        1u64..=24,
    )
        .prop_map(|(m, p, tc, s, mt)| FuzzCase {
            method: "POST".into(),
            path: "/v1/chat/completions".into(),
            body: Some(json!({
                "model": m,
                "messages": [{"role": "user", "content": "call tool"}],
                "tools": [{"type": "function", "function": {"name": "f1", "parameters": p}}],
                "tool_choice": tc,
                "stream": s,
                "max_tokens": mt
            })),
            body_raw: None,
        });

    let rf_schema = prop_oneof![
        Just(json!({"type": "text"})),
        Just(
            json!({"type": "json_schema", "json_schema": {"name": "s", "schema": {"type": "object", "properties": {"a": {"type": "integer"}}, "required": ["a"], "additionalProperties": false}}})
        ),
        Just(
            json!({"type": "json_schema", "json_schema": {"name": "e", "schema": {"enum": ["yes", "no"]}}})
        ),
        Just(
            json!({"type": "json_schema", "json_schema": {"name": "bad", "schema": {"anyOf": [{"type": "string"}]}}})
        ),
        Just(json!({"type": "json_object"})),
        Just(json!("invalid")),
    ];
    let rf_case =
        (model.clone(), rf_schema, any::<bool>(), 1u64..=16).prop_map(|(m, rf, s, mt)| FuzzCase {
            method: "POST".into(),
            path: "/v1/chat/completions".into(),
            body: Some(json!({
                "model": m,
                "messages": [{"role": "user", "content": "json"}],
                "response_format": rf,
                "stream": s,
                "max_tokens": mt
            })),
            body_raw: None,
        });

    let completions_case =
        (model.clone(), "[a-z ]{0,24}", 0u64..=8).prop_map(|(m, p, mt)| FuzzCase {
            method: "POST".into(),
            path: "/v1/completions".into(),
            body: Some(json!({"model": m, "prompt": p, "max_tokens": mt})),
            body_raw: None,
        });

    let emb_input = prop_oneof![
        Just(json!("hello world")),
        Just(json!("")),
        Just(json!(["a", "b"])),
        Just(json!([])),
        Just(json!([""])),
        Just(json!(123)),
        prop::collection::vec("[a-z]{1,8}", 1..=5).prop_map(|v| json!(v)),
    ];
    let emb_case = (
        model,
        emb_input,
        prop_oneof![
            Just(Value::Null),
            Just(json!("float")),
            Just(json!("base64"))
        ],
    )
        .prop_map(|(m, inp, fmt)| FuzzCase {
            method: "POST".into(),
            path: "/v1/embeddings".into(),
            body: Some(json!({"model": m, "input": inp, "encoding_format": fmt})),
            body_raw: None,
        });

    let adapter_name = prop_oneof![
        Just("fuzz_lora".to_owned()),
        Just("missing".to_owned()),
        Just("../bad".to_owned()),
        Just(String::new()),
        Just("spindle-fake".to_owned()),
    ];
    let adapter_case =
        (0u8..4, adapter_name, Just(valid_path)).prop_map(|(kind, name, vp)| match kind {
            0 => FuzzCase {
                method: "POST".into(),
                path: "/v1/adapters".into(),
                body: Some(json!({"name": name, "path": vp})),
                body_raw: None,
            },
            1 => FuzzCase {
                method: "POST".into(),
                path: "/v1/adapters".into(),
                body: Some(json!({"name": name, "path": "/nonexistent/dir"})),
                body_raw: None,
            },
            2 => FuzzCase {
                method: "DELETE".into(),
                path: format!("/v1/adapters/{}", name.replace('/', "_")),
                body: None,
                body_raw: None,
            },
            _ => FuzzCase {
                method: "GET".into(),
                path: "/v1/adapters".into(),
                body: None,
                body_raw: None,
            },
        });

    let raw_case = (
        prop_oneof![
            Just("/v1/chat/completions"),
            Just("/v1/completions"),
            Just("/v1/embeddings"),
            Just("/v1/adapters"),
            Just("/v1/unknown"),
        ],
        prop_oneof![
            Just("{".to_owned()),
            Just("[]".to_owned()),
            Just("null".to_owned()),
            Just("123".to_owned()),
            Just("{\"model\":\"spindle-fake\"}".to_owned()),
            Just("\"\u{0000}\"".to_owned()),
        ],
    )
        .prop_map(|(path, raw)| FuzzCase {
            method: "POST".into(),
            path: path.into(),
            body: None,
            body_raw: Some(raw),
        });

    prop_oneof![
        3 => chat_case,
        3 => tools_case,
        2 => rf_case,
        1 => completions_case,
        2 => emb_case,
        2 => adapter_case,
        1 => raw_case,
    ]
    .boxed()
}

async fn send_case(client: &reqwest::Client, base: &str, case: &FuzzCase) -> Result<u16, String> {
    let url = format!("{base}{}", case.path);
    let method = reqwest::Method::from_bytes(case.method.as_bytes()).map_err(|e| e.to_string())?;
    let mut req = client.request(method, url).timeout(Duration::from_secs(30));
    if let Some(raw) = &case.body_raw {
        req = req
            .header("content-type", "application/json")
            .body(raw.clone());
    } else if let Some(body) = &case.body {
        req = req.json(body);
    }
    let resp = req
        .send()
        .await
        .map_err(|e| format!("transport/timeout: {e}"))?;
    let status = resp.status().as_u16();
    let _ = resp.bytes().await.map_err(|e| format!("body read: {e}"))?;
    Ok(status)
}

async fn mock_worker() -> String {
    let app = Router::new()
        .route(
            "/healthz",
            get(|| async {
                Json(json!({
                    "status": "ok", "mode": "worker", "model": "spindle-fake",
                    "model_revision": null, "dtype": "float32", "device": "cpu",
                    "block_size": 16, "num_blocks": 1024, "weights": "fp32",
                    "weight_bytes": 0, "speculative": "off", "adapters": []
                }))
            }),
        )
        .route(
            "/prepare",
            post(|Json(body): Json<Value>| async move {
                let model = body["model"].as_str().unwrap_or("");
                if model != "spindle-fake" {
                    return (
                        StatusCode::NOT_FOUND,
                        Json(json!({"error": {"message": "not found", "type": "invalid_request_error", "param": "model", "code": "model_not_found"}})),
                    );
                }
                if body.get("response_format").and_then(|v| v.get("json_schema")).and_then(|v| v.get("schema")).and_then(|v| v.get("$ref")).is_some() {
                    return (
                        StatusCode::BAD_REQUEST,
                        Json(json!({"error": {"message": "unsupported", "type": "invalid_request_error", "param": "response_format", "code": null}})),
                    );
                }
                let tc = body.get("tool_choice");
                if tc.and_then(|v| v.get("function")).and_then(|v| v.get("name")).and_then(Value::as_str) == Some("unknown") {
                    return (
                        StatusCode::BAD_REQUEST,
                        Json(json!({"error": {"message": "unknown tool", "type": "invalid_request_error", "param": "tool_choice", "code": null}})),
                    );
                }
                let tool_mode = match tc.and_then(Value::as_str) {
                    Some("required") => "forced",
                    Some("none") => "none",
                    Some("auto") => "auto",
                    _ if tc.is_some_and(Value::is_object) => "forced",
                    _ => "none",
                };
                if tool_mode == "forced" && body.get("response_format").is_some_and(Value::is_object) {
                    return (
                        StatusCode::BAD_REQUEST,
                        Json(json!({"error": {"message": "conflict", "type": "invalid_request_error", "param": "response_format", "code": null}})),
                    );
                }
                let max_new = body["max_tokens"].as_u64().unwrap_or(4).min(8) as usize;
                (
                    StatusCode::OK,
                    Json(json!({
                        "prompt": [1, 2, 3], "max_new_tokens": max_new, "stop": [],
                        "tool_mode": tool_mode, "tool_names": ["get_weather"]
                    })),
                )
            }),
        )
        .route(
            "/step",
            post(|Json(body): Json<Value>| async move {
                let mut tokens = Vec::new();
                for entry in body["decode"].as_array().into_iter().flatten() {
                    let id = entry["id"].as_u64().unwrap();
                    tokens.push(json!({"id": id, "token": 65, "delta": "a", "stop": false, "eos": false}));
                }
                for entry in body["extend"].as_array().into_iter().flatten() {
                    if entry["sample"].as_bool() == Some(true) {
                        let id = entry["id"].as_u64().unwrap();
                        tokens.push(json!({"id": id, "token": 65, "delta": "{\"name\":\"get_weather\",\"arguments\":{\"city\":\"Paris\"}}", "stop": true, "eos": false}));
                    }
                }
                Json(json!({"tokens": tokens, "compute_ns": 1000}))
            }),
        )
        .route(
            "/embeddings",
            post(|Json(body): Json<Value>| async move {
                match &body["input"] {
                    Value::String(s) if !s.is_empty() => (
                        StatusCode::OK,
                        Json(json!({"object": "list", "data": [{"object": "embedding", "index": 0, "embedding": [1.0, 0.0]}], "model": "spindle-fake", "usage": {"prompt_tokens": 1, "total_tokens": 1}})),
                    ),
                    Value::Array(a) if !a.is_empty() => (
                        StatusCode::OK,
                        Json(json!({"object": "list", "data": [{"object": "embedding", "index": 0, "embedding": [1.0, 0.0]}], "model": "spindle-fake", "usage": {"prompt_tokens": a.len(), "total_tokens": a.len()}})),
                    ),
                    _ => (
                        StatusCode::BAD_REQUEST,
                        Json(json!({"error": {"message": "bad input", "type": "invalid_request_error", "param": "input", "code": null}})),
                    ),
                }
            }),
        )
        .route(
            "/adapters",
            post(|| async {
                (
                    StatusCode::BAD_REQUEST,
                    Json(json!({"error": {"message": "bad adapter", "type": "invalid_request_error", "param": "path", "code": null}})),
                )
            }),
        )
        .route(
            "/adapters/{name}",
            delete(|AxumPath(_): AxumPath<String>| async {
                (
                    StatusCode::NOT_FOUND,
                    Json(json!({"error": {"message": "not found", "type": "invalid_request_error", "param": "name", "code": null}})),
                )
            }),
        );
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    tokio::spawn(async move {
        let _ = axum::serve(listener, app).await;
    });
    format!("http://{addr}")
}

#[tokio::test]
async fn corpus_replay() {
    let worker_url = mock_worker().await;
    let map = std::collections::HashMap::from([("SPINDLE_WORKER_URL".into(), worker_url)]);
    let cfg = Config::from_map(&map).unwrap();
    let (state, engine) = AppState::start(&cfg).await.unwrap();
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let base = format!("http://{}", listener.local_addr().unwrap());
    let app = router(state.clone());
    let (stop_tx, stop_rx) = tokio::sync::oneshot::channel::<()>();
    let server = tokio::spawn(async move {
        let _ = axum::serve(listener, app)
            .with_graceful_shutdown(async move {
                let _ = stop_rx.await;
            })
            .await;
    });

    let client = reqwest::Client::builder().no_proxy().build().unwrap();
    let mut files: Vec<_> = std::fs::read_dir(corpus_dir())
        .unwrap()
        .map(|e| e.unwrap().path())
        .filter(|p| p.extension().is_some_and(|e| e == "json"))
        .collect();
    files.sort();
    assert!(!files.is_empty(), "fuzz/corpus must not be empty");
    for path in files {
        let case: FuzzCase =
            serde_json::from_str(&std::fs::read_to_string(&path).unwrap()).unwrap();
        let status = send_case(&client, &base, &case)
            .await
            .unwrap_or_else(|e| panic!("corpus {:?} crashed: {e}", path.file_name()));
        assert!(
            status < 500,
            "corpus {:?} returned HTTP {status}",
            path.file_name()
        );
    }

    state.shutdown();
    let _ = stop_tx.send(());
    let _ = server.await;
    engine.join().unwrap();
}

#[tokio::test]
#[ignore]
async fn fuzz_live() {
    let base = std::env::var("SPINDLE_FUZZ_URL").unwrap_or_else(|_| "http://127.0.0.1:8801".into());
    let iters: usize = std::env::var("SPINDLE_FUZZ_ITERS")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(20_000);
    let seed_num: u64 = std::env::var("SPINDLE_FUZZ_SEED")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(20261208);
    let adapter_dir = std::env::var("SPINDLE_FUZZ_ADAPTER_DIR").ok();
    let out_path = std::env::var("SPINDLE_FUZZ_OUT").ok();

    let mut seed = [0u8; 32];
    seed[..8].copy_from_slice(&seed_num.to_le_bytes());
    let rng = TestRng::from_seed(RngAlgorithm::ChaCha, &seed);
    let mut runner = TestRunner::new_with_rng(PropConfig::default(), rng);
    let strat = send_strategy(adapter_dir);
    let client = reqwest::Client::builder()
        .no_proxy()
        .pool_max_idle_per_host(8)
        .build()
        .unwrap();

    let started = Instant::now();
    let mut by_route: BTreeMap<String, usize> = BTreeMap::new();
    let mut by_status: BTreeMap<String, usize> = BTreeMap::new();
    let mut crashes: Vec<Value> = Vec::new();

    for i in 0..iters {
        let case = strat.new_tree(&mut runner).unwrap().current();
        let key = format!(
            "{} {}",
            case.method,
            case.path.split('/').take(3).collect::<Vec<_>>().join("/")
        );
        *by_route.entry(key).or_default() += 1;
        match send_case(&client, &base, &case).await {
            Ok(status) => {
                *by_status.entry(status.to_string()).or_default() += 1;
                if status >= 500 {
                    crashes.push(json!({"iteration": i, "status": status, "case": case}));
                }
            }
            Err(err) => {
                *by_status.entry("error".into()).or_default() += 1;
                crashes.push(json!({"iteration": i, "error": err, "case": case}));
                break;
            }
        }
    }
    let elapsed_s = started.elapsed().as_secs_f64();
    let summary = json!({
        "seed": seed_num,
        "iterations": iters,
        "elapsed_s": elapsed_s,
        "crashes": crashes.len(),
        "crash_samples": crashes,
        "by_route": by_route,
        "by_status": by_status,
    });
    if let Some(path) = out_path {
        std::fs::write(&path, serde_json::to_string_pretty(&summary).unwrap()).unwrap();
    }
    assert!(
        summary["crashes"].as_u64() == Some(0),
        "fuzzer found crashes: {}",
        serde_json::to_string_pretty(&summary["crash_samples"]).unwrap()
    );
}
