use std::convert::Infallible;
use std::time::{Instant, SystemTime, UNIX_EPOCH};

use axum::body::Bytes;
use axum::extract::rejection::BytesRejection;
use axum::extract::State;
use axum::http::{header, HeaderMap, StatusCode};
use axum::response::sse::{Event as SseEvent, Sse};
use axum::response::{IntoResponse, Response};
use axum::{Extension, Json};
use serde_json::{json, Value};
use spindle_core::scheduler::SchedulerError;
use uuid::Uuid;

use crate::engine::{Event, SubmitError};
use crate::metrics::Delivery;
use crate::routes::{AppState, InFlightGuard};
use crate::worker::PrepareError;

const TOOL_OPEN: &str = "<tool_call>";
const TOOL_CLOSE: &str = "</tool_call>";

struct ChatOptions {
    stream: bool,
    include_usage: bool,
}

pub(crate) struct ApiError {
    status: StatusCode,
    body: Value,
}

impl ApiError {
    fn new(
        status: StatusCode,
        message: &str,
        kind: &str,
        param: Option<&str>,
        code: Option<&str>,
    ) -> Self {
        Self {
            status,
            body: json!({"error": {"message": message, "type": kind, "param": param, "code": code}}),
        }
    }

    pub(crate) fn raw(status: StatusCode, body: Value) -> Self {
        Self { status, body }
    }

    pub(crate) fn bad(param: &str, message: &str) -> Self {
        Self::new(
            StatusCode::BAD_REQUEST,
            message,
            "invalid_request_error",
            Some(param),
            None,
        )
    }

    pub(crate) fn conflict(message: &str) -> Self {
        Self::new(
            StatusCode::CONFLICT,
            message,
            "invalid_request_error",
            Some("name"),
            None,
        )
    }

    pub(crate) fn draining() -> Self {
        Self::new(
            StatusCode::SERVICE_UNAVAILABLE,
            "server is shutting down",
            "server_error",
            None,
            Some("shutting_down"),
        )
    }

    pub(crate) fn failed() -> Self {
        Self::new(
            StatusCode::INTERNAL_SERVER_ERROR,
            "generation failed",
            "server_error",
            None,
            None,
        )
    }

    fn with_delivery(self, delivery: &mut Delivery) -> Response {
        delivery.finish(self.status.as_u16(), "none");
        self.into_response()
    }
}

impl IntoResponse for ApiError {
    fn into_response(self) -> Response {
        (self.status, Json(self.body)).into_response()
    }
}

fn parse_chat(body: &Value) -> Result<ChatOptions, ApiError> {
    if !body.is_object() {
        return Err(ApiError::bad("body", "request body must be a JSON object"));
    }
    if body["model"].as_str().is_none_or(str::is_empty) {
        return Err(ApiError::bad(
            "model",
            "'model' is required and must be a non-empty string",
        ));
    }
    let Some(messages) = body["messages"].as_array().filter(|v| !v.is_empty()) else {
        return Err(ApiError::bad(
            "messages",
            "'messages' is required and must be a non-empty array",
        ));
    };
    for (i, message) in messages.iter().enumerate() {
        let name = format!("messages[{i}]");
        if !message.is_object() {
            return Err(ApiError::bad(&name, &format!("{name} must be an object")));
        }
        let Some(role) = message["role"].as_str() else {
            let param = format!("{name}.role");
            return Err(ApiError::bad(
                &param,
                &format!("{param} must be one of system, user, assistant, tool"),
            ));
        };
        if !matches!(role, "system" | "user" | "assistant" | "tool") {
            let param = format!("{name}.role");
            return Err(ApiError::bad(
                &param,
                &format!("{param} must be one of system, user, assistant, tool"),
            ));
        }
        let has_tc = role == "assistant" && !message["tool_calls"].is_null();
        if !has_tc && !message["content"].is_string() {
            let param = format!("{name}.content");
            return Err(ApiError::bad(&param, &format!("{param} must be a string")));
        }
        if has_tc && !message["content"].is_null() && !message["content"].is_string() {
            let param = format!("{name}.content");
            return Err(ApiError::bad(
                &param,
                &format!("{param} must be a string or null"),
            ));
        }
    }
    if !body["temperature"].is_null()
        && !body["temperature"]
            .as_f64()
            .is_some_and(|v| (0.0..=2.0).contains(&v))
    {
        return Err(ApiError::bad(
            "temperature",
            "'temperature' must be a number between 0 and 2",
        ));
    }
    if !body["top_p"].is_null() && !body["top_p"].as_f64().is_some_and(|v| v > 0.0 && v <= 1.0) {
        return Err(ApiError::bad(
            "top_p",
            "'top_p' must be a number greater than 0 and at most 1",
        ));
    }
    if !body["seed"].is_null() && !body["seed"].is_i64() && !body["seed"].is_u64() {
        return Err(ApiError::bad("seed", "'seed' must be a 64-bit integer"));
    }
    if !body["n"].is_null() && body["n"].as_u64() != Some(1) {
        return Err(ApiError::bad(
            "n",
            "only one choice is supported: 'n' must be 1 or omitted",
        ));
    }
    let stream = match body["stream"].as_bool() {
        Some(stream) => stream,
        None if body["stream"].is_null() => false,
        None => return Err(ApiError::bad("stream", "'stream' must be a boolean")),
    };
    let mut include_usage = false;
    if stream && !body["stream_options"].is_null() {
        let Some(options) = body["stream_options"].as_object() else {
            return Err(ApiError::bad(
                "stream_options",
                "'stream_options' must be an object",
            ));
        };
        if let Some(usage) = options.get("include_usage") {
            include_usage = usage.as_bool().ok_or_else(|| {
                ApiError::bad(
                    "stream_options.include_usage",
                    "'stream_options.include_usage' must be a boolean",
                )
            })?;
        }
    }
    if !body["tools"].is_null() && !body["tools"].is_array() {
        return Err(ApiError::bad("tools", "'tools' must be an array"));
    }
    for key in ["max_completion_tokens", "max_tokens"] {
        if !body[key].is_null() && !positive_integer(&body[key]) {
            return Err(ApiError::bad(
                key,
                &format!("'{key}' must be a positive integer"),
            ));
        }
    }
    let valid_stop = match &body["stop"] {
        Value::Null => true,
        Value::String(stop) => !stop.is_empty(),
        Value::Array(stops) if stops.iter().all(Value::is_string) => {
            stops.len() <= 4
                && stops
                    .iter()
                    .all(|s| s.as_str().is_some_and(|s| !s.is_empty()))
        }
        _ => {
            return Err(ApiError::bad(
                "stop",
                "'stop' must be a string or an array of strings",
            ))
        }
    };
    if !valid_stop {
        return Err(ApiError::bad(
            "stop",
            "'stop' allows up to 4 non-empty strings",
        ));
    }
    Ok(ChatOptions {
        stream,
        include_usage,
    })
}

fn positive_integer(value: &Value) -> bool {
    value.as_number().is_some_and(|number| {
        let digits = number.as_str();
        !digits.starts_with('0') && digits.bytes().all(|b| b.is_ascii_digit())
    })
}

fn usage(prompt: usize, generated: usize) -> Value {
    json!({"prompt_tokens": prompt, "completion_tokens": generated, "total_tokens": prompt + generated})
}

fn now_epoch() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_secs()
}

fn parse_tool_call_json(raw: &str, allowed: &[String]) -> Option<(String, String)> {
    let val: Value = serde_json::from_str(raw.trim()).ok()?;
    let obj = val.as_object()?;
    let name = obj.get("name")?.as_str()?;
    if name.is_empty() || (!allowed.is_empty() && !allowed.iter().any(|n| n == name)) {
        return None;
    }
    let args = obj.get("arguments")?;
    let args_str = match args {
        Value::String(s) => s.clone(),
        other => other.to_string(),
    };
    Some((name.to_owned(), args_str))
}

fn tool_call_object(name: &str, arguments: &str) -> Value {
    json!({
        "id": format!("call_{}", Uuid::new_v4().simple()),
        "type": "function",
        "function": {"name": name, "arguments": arguments},
    })
}

fn extract_auto_tool_calls(text: &str, allowed: &[String]) -> (Option<String>, Vec<Value>) {
    let mut calls = Vec::new();
    let mut content = String::new();
    let mut rest = text;
    while let Some(open) = rest.find(TOOL_OPEN) {
        content.push_str(&rest[..open]);
        let after_open = &rest[open + TOOL_OPEN.len()..];
        let Some(close) = after_open.find(TOOL_CLOSE) else {
            content.push_str(&rest[open..]);
            rest = "";
            break;
        };
        let inner = &after_open[..close];
        if let Some((name, args)) = parse_tool_call_json(inner, allowed) {
            calls.push(tool_call_object(&name, &args));
        } else {
            content.push_str(&rest[open..open + TOOL_OPEN.len() + close + TOOL_CLOSE.len()]);
        }
        rest = &after_open[close + TOOL_CLOSE.len()..];
    }
    content.push_str(rest);
    let trimmed = content.trim();
    let leading = (!trimmed.is_empty()).then(|| trimmed.to_owned());
    (leading, calls)
}

fn longest_tag_prefix(buf: &str, tag: &str) -> usize {
    let max = buf.len().min(tag.len().saturating_sub(1));
    (1..=max)
        .rev()
        .find(|&n| buf.ends_with(&tag[..n]))
        .unwrap_or(0)
}

fn extract_forced_header(buf: &str) -> Option<(String, usize)> {
    let bytes = buf.as_bytes();
    let name_key = buf.find("\"name\"")?;
    let mut i = name_key + "\"name\"".len();
    while i < bytes.len() && bytes[i] == b' ' {
        i += 1;
    }
    if bytes.get(i) != Some(&b':') {
        return None;
    }
    i += 1;
    while i < bytes.len() && bytes[i] == b' ' {
        i += 1;
    }
    if bytes.get(i) != Some(&b'"') {
        return None;
    }
    let str_start = i;
    i += 1;
    while i < bytes.len() {
        if bytes[i] == b'\\' {
            i += 2;
            continue;
        }
        if bytes[i] == b'"' {
            break;
        }
        i += 1;
    }
    if i >= bytes.len() {
        return None;
    }
    let name: String = serde_json::from_str(&buf[str_start..=i]).ok()?;
    i += 1;
    let rest = &buf[i..];
    let arg_key = rest.find("\"arguments\"")?;
    let mut j = i + arg_key + "\"arguments\"".len();
    while j < bytes.len() && bytes[j] == b' ' {
        j += 1;
    }
    if bytes.get(j) != Some(&b':') {
        return None;
    }
    j += 1;
    if bytes.get(j) == Some(&b' ') {
        j += 1;
    }
    Some((name, j))
}

struct ChatResponse {
    id: String,
    created: u64,
    model: String,
    prompt_len: usize,
}

impl ChatResponse {
    fn new(model: String, prompt_len: usize) -> Self {
        Self {
            id: format!("chatcmpl-{}", Uuid::new_v4().simple()),
            created: now_epoch(),
            model,
            prompt_len,
        }
    }

    fn json(
        &self,
        object: &str,
        choices: Value,
        count: Option<usize>,
        include_usage: bool,
    ) -> Value {
        let mut body = json!({
            "id": self.id, "object": object, "created": self.created, "model": self.model, "choices": choices
        });
        if include_usage {
            body["usage"] = count.map_or(Value::Null, |count| usage(self.prompt_len, count));
        }
        body
    }

    fn chunk(&self, delta: Value, reason: Option<&str>, include_usage: bool) -> SseEvent {
        let choices = json!([{"index": 0, "delta": delta, "finish_reason": reason}]);
        sse(self.json("chat.completion.chunk", choices, None, include_usage))
    }
}

fn sse(data: Value) -> SseEvent {
    SseEvent::default().data(data.to_string())
}

pub(crate) async fn chat(
    State(state): State<AppState>,
    Extension(received): Extension<Instant>,
    headers: HeaderMap,
    body: Result<Bytes, BytesRejection>,
) -> Response {
    let mut delivery = Delivery::new(state.metrics.clone(), received);
    match chat_response(&state, &headers, body, &mut delivery).await {
        Ok(output) => match output {
            ChatOutput::Stream {
                response,
                include_usage,
                tool_mode,
                tool_names,
                ticket,
                guard,
                mut events,
            } => {
                let chunks = async_stream::stream! {
                    let _ticket = ticket;
                    let _guard = guard;
                    yield Ok::<_, Infallible>(response.chunk(json!({"role": "assistant"}), None, include_usage));
                    let mut count = 0usize;
                    let mut buf = String::new();
                    let mut in_args = false;
                    let mut in_call = false;
                    let mut call_index = 0usize;
                    while let Some(event) = events.recv().await {
                        match event {
                            Event::Token(token) => {
                                count += 1;
                                delivery.token(!token.delta.is_empty());
                                if tool_mode == "forced" {
                                    buf.push_str(&token.delta);
                                    if !in_args {
                                        if let Some((name, start)) = extract_forced_header(&buf) {
                                            in_args = true;
                                            let id = format!("call_{}", Uuid::new_v4().simple());
                                            yield Ok(response.chunk(json!({
                                                "tool_calls": [{"index": 0, "id": id, "type": "function", "function": {"name": name, "arguments": ""}}]
                                            }), None, include_usage));
                                            buf = buf[start..].to_owned();
                                        }
                                    }
                                    if in_args {
                                        if let Some((last_idx, _)) = buf.char_indices().next_back() {
                                            if last_idx > 0 {
                                                let emit = buf[..last_idx].to_owned();
                                                buf = buf[last_idx..].to_owned();
                                                yield Ok(response.chunk(json!({
                                                    "tool_calls": [{"index": 0, "function": {"arguments": emit}}]
                                                }), None, include_usage));
                                            }
                                        }
                                    }
                                } else if tool_mode == "auto" {
                                    buf.push_str(&token.delta);
                                    loop {
                                        if !in_call {
                                            if let Some(open) = buf.find(TOOL_OPEN) {
                                                let pre = buf[..open].to_owned();
                                                buf = buf[open + TOOL_OPEN.len()..].to_owned();
                                                in_call = true;
                                                if !pre.is_empty() {
                                                    yield Ok(response.chunk(json!({"content": pre}), None, include_usage));
                                                }
                                            } else {
                                                let keep = longest_tag_prefix(&buf, TOOL_OPEN);
                                                let split = buf.len() - keep;
                                                if split > 0 {
                                                    let emit = buf[..split].to_owned();
                                                    buf = buf[split..].to_owned();
                                                    yield Ok(response.chunk(json!({"content": emit}), None, include_usage));
                                                }
                                                break;
                                            }
                                        } else if let Some(close) = buf.find(TOOL_CLOSE) {
                                            let inner = buf[..close].to_owned();
                                            buf = buf[close + TOOL_CLOSE.len()..].to_owned();
                                            in_call = false;
                                            if let Some((name, args)) = parse_tool_call_json(&inner, &tool_names) {
                                                let id = format!("call_{}", Uuid::new_v4().simple());
                                                yield Ok(response.chunk(json!({
                                                    "tool_calls": [{"index": call_index, "id": id, "type": "function", "function": {"name": name, "arguments": ""}}]
                                                }), None, include_usage));
                                                yield Ok(response.chunk(json!({
                                                    "tool_calls": [{"index": call_index, "function": {"arguments": args}}]
                                                }), None, include_usage));
                                                call_index += 1;
                                            } else {
                                                let raw = format!("{TOOL_OPEN}{inner}{TOOL_CLOSE}");
                                                yield Ok(response.chunk(json!({"content": raw}), None, include_usage));
                                            }
                                        } else {
                                            break;
                                        }
                                    }
                                } else {
                                    yield Ok(response.chunk(json!({"content": token.delta}), None, include_usage));
                                }
                            }
                            Event::Finish(reason) => {
                                let final_reason = if tool_mode == "forced" {
                                    if in_args {
                                        let tail = buf.strip_suffix('}').unwrap_or(&buf);
                                        if !tail.is_empty() {
                                            yield Ok(response.chunk(json!({
                                                "tool_calls": [{"index": 0, "function": {"arguments": tail}}]
                                            }), None, include_usage));
                                        }
                                        "tool_calls"
                                    } else {
                                        if !buf.is_empty() {
                                            yield Ok(response.chunk(json!({"content": buf}), None, include_usage));
                                        }
                                        reason.as_str()
                                    }
                                } else if tool_mode == "auto" {
                                    if !buf.is_empty() {
                                        let rem = if in_call { format!("{TOOL_OPEN}{buf}") } else { buf };
                                        if call_index == 0 || !rem.trim().is_empty() {
                                            yield Ok(response.chunk(json!({"content": rem}), None, include_usage));
                                        }
                                    }
                                    if call_index > 0 { "tool_calls" } else { reason.as_str() }
                                } else {
                                    reason.as_str()
                                };
                                yield Ok(response.chunk(json!({}), Some(final_reason), include_usage));
                                if include_usage {
                                    yield Ok(sse(response.json("chat.completion.chunk", json!([]), Some(count), true)));
                                }
                                delivery.finish(200, final_reason);
                                yield Ok(SseEvent::default().data("[DONE]"));
                                return;
                            }
                            Event::Failed => break,
                        }
                    }
                    delivery.finish(500, "error");
                    yield Ok(sse(json!({"error": {"message": "generation failed", "type": "server_error"}})));
                };
                ([(header::CACHE_CONTROL, "no-cache")], Sse::new(chunks)).into_response()
            }
            ChatOutput::Json(body) => Json(body).into_response(),
        },
        Err(error) => error.with_delivery(&mut delivery),
    }
}

enum ChatOutput {
    Stream {
        response: ChatResponse,
        include_usage: bool,
        tool_mode: String,
        tool_names: Vec<String>,
        ticket: crate::engine::Ticket,
        guard: InFlightGuard,
        events: tokio::sync::mpsc::UnboundedReceiver<Event>,
    },
    Json(Value),
}

async fn chat_response(
    state: &AppState,
    headers: &HeaderMap,
    body: Result<Bytes, BytesRejection>,
    delivery: &mut Delivery,
) -> Result<ChatOutput, ApiError> {
    let bytes = body.map_err(|_| ApiError::bad("body", "request body must be valid JSON"))?;
    let body: Value = serde_json::from_slice(&bytes)
        .map_err(|_| ApiError::bad("body", "request body must be valid JSON"))?;
    let options = parse_chat(&body)?;
    let (worker, engine) = state.backend.as_ref().ok_or_else(ApiError::failed)?;
    let prepared = worker.prepare(&body).await.map_err(|err| match err {
        PrepareError::Rejected(status, body) => ApiError { status, body },
        PrepareError::Unavailable => ApiError::failed(),
    })?;
    let tool_mode = prepared.tool_mode.clone();
    let tool_names = prepared.tool_names.clone();
    let response = ChatResponse::new(
        body["model"].as_str().expect("validated model").to_owned(),
        prepared.prompt.len(),
    );
    let (ticket, accepted, mut events) = engine.submit(prepared);
    accepted
        .await
        .map_err(|_| ApiError::failed())?
        .map_err(|err| match err {
            SubmitError::Scheduler(SchedulerError::QueueFull(_)) => ApiError::new(
                StatusCode::TOO_MANY_REQUESTS,
                &err_queue_msg(),
                "rate_limit_error",
                None,
                Some("queue_full"),
            ),
            SubmitError::Scheduler(SchedulerError::RequestTooLarge { needed, total }) => {
                ApiError::bad(
                    "max_tokens",
                    &format!("request needs up to {needed} KV blocks; the pool has {total}"),
                )
            }
            SubmitError::ModelNotFound(name) => ApiError::new(
                StatusCode::NOT_FOUND,
                &format!("the model '{name}' does not exist"),
                "invalid_request_error",
                Some("model"),
                Some("model_not_found"),
            ),
            SubmitError::Scheduler(_) => ApiError::failed(),
        })?;

    if options.stream {
        return Ok(ChatOutput::Stream {
            response,
            include_usage: options.include_usage,
            tool_mode,
            tool_names,
            ticket,
            guard: state.track_in_flight(),
            events,
        });
    }
    let _ticket = ticket;
    let return_ids = headers
        .get("x-spindle-token-ids")
        .is_some_and(|value| value == "1");
    let mut ids = Vec::new();
    let mut count = 0;
    let mut text = String::new();
    while let Some(event) = events.recv().await {
        match event {
            Event::Token(token) => {
                count += 1;
                text.push_str(&token.delta);
                if return_ids {
                    ids.push(token.token);
                }
            }
            Event::Finish(reason) => {
                delivery.token(!text.is_empty());
                let (message, final_reason) = if tool_mode == "forced" {
                    if let Some((name, args)) = parse_tool_call_json(&text, &tool_names) {
                        (
                            json!({"role": "assistant", "content": null, "tool_calls": [tool_call_object(&name, &args)]}),
                            "tool_calls",
                        )
                    } else {
                        (
                            json!({"role": "assistant", "content": text}),
                            reason.as_str(),
                        )
                    }
                } else if tool_mode == "auto" {
                    let (leading, calls) = extract_auto_tool_calls(&text, &tool_names);
                    if !calls.is_empty() {
                        (
                            json!({"role": "assistant", "content": leading, "tool_calls": calls}),
                            "tool_calls",
                        )
                    } else {
                        (
                            json!({"role": "assistant", "content": text}),
                            reason.as_str(),
                        )
                    }
                } else {
                    (
                        json!({"role": "assistant", "content": text}),
                        reason.as_str(),
                    )
                };
                delivery.finish(200, final_reason);
                let choices = json!([{
                    "index": 0, "message": message, "finish_reason": final_reason
                }]);
                let mut body = response.json("chat.completion", choices, Some(count), true);
                if return_ids {
                    body["spindle_token_ids"] = json!(ids);
                }
                return Ok(ChatOutput::Json(body));
            }
            Event::Failed => return Err(ApiError::failed()),
        }
    }
    Err(ApiError::failed())
}

fn err_queue_msg() -> String {
    "the waiting queue is full".to_owned()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_qwen_tool_call_and_forced_header() {
        let raw = "Sure.\n<tool_call>\n{\"name\": \"get_weather\", \"arguments\": {\"city\": \"Paris\"}}\n</tool_call>";
        let (leading, calls) = extract_auto_tool_calls(raw, &["get_weather".into()]);
        assert_eq!(leading.as_deref(), Some("Sure."));
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0]["function"]["name"], "get_weather");
        assert_eq!(calls[0]["function"]["arguments"], "{\"city\":\"Paris\"}");

        let forced = "{\"name\": \"get_weather\", \"arguments\": {\"city\": \"Paris\"}}";
        let (name, start) = extract_forced_header(forced).unwrap();
        assert_eq!(name, "get_weather");
        assert_eq!(&forced[start..], "{\"city\": \"Paris\"}}");
    }

    #[test]
    fn validates_sampling_params() {
        let base = json!({"model": "m", "messages": [{"role": "user", "content": "hi"}]});
        let with = |key: &str, value: Value| {
            let mut body = base.clone();
            body[key] = value;
            parse_chat(&body)
                .err()
                .map(|e| e.body["error"]["param"].clone())
        };
        assert!(with("temperature", json!(0.7)).is_none());
        assert!(with("top_p", json!(0.5)).is_none());
        assert!(with("seed", json!(-3)).is_none());
        assert_eq!(with("temperature", json!(2.5)), Some(json!("temperature")));
        assert_eq!(with("top_p", json!(0)), Some(json!("top_p")));
        assert_eq!(with("top_p", json!(1.5)), Some(json!("top_p")));
        assert_eq!(with("seed", json!(1.5)), Some(json!("seed")));
    }
}
