//! The M3 chat validation rules and gateway response framing.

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
use spindle_core::scheduler::{FinishReason, SchedulerError};
use uuid::Uuid;

use crate::engine::Event;
use crate::metrics::Delivery;
use crate::routes::AppState;
use crate::worker::PrepareError;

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

    fn bad(param: &str, message: &str) -> Self {
        Self::new(
            StatusCode::BAD_REQUEST,
            message,
            "invalid_request_error",
            Some(param),
            None,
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
        if !matches!(
            message["role"].as_str(),
            Some("system" | "user" | "assistant")
        ) {
            let param = format!("{name}.role");
            return Err(ApiError::bad(
                &param,
                &format!("{param} must be one of system, user, assistant"),
            ));
        }
        if !message["content"].is_string() {
            let param = format!("{name}.content");
            return Err(ApiError::bad(&param, &format!("{param} must be a string")));
        }
    }
    if !body["temperature"].is_null() {
        let Some(temperature) = body["temperature"]
            .as_f64()
            .filter(|v| (0.0..=2.0).contains(v))
        else {
            return Err(ApiError::bad(
                "temperature",
                "'temperature' must be a number between 0 and 2",
            ));
        };
        if temperature > 0.0 {
            return Err(ApiError::bad(
                "temperature",
                "only greedy decoding is supported: 'temperature' must be 0 or omitted",
            ));
        }
    }
    if !body["top_p"].is_null() && body["top_p"].as_f64() != Some(1.0) {
        return Err(ApiError::bad(
            "top_p",
            "only greedy decoding is supported: 'top_p' must be 1 or omitted",
        ));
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
    if truthy(&body["tools"]) {
        return Err(ApiError::bad(
            "tools",
            "tool calling is not supported yet: omit 'tools'",
        ));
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

fn truthy(value: &Value) -> bool {
    match value {
        Value::Null => false,
        Value::Bool(v) => *v,
        Value::Number(v) => v.as_f64() != Some(0.0),
        Value::String(v) => !v.is_empty(),
        Value::Array(v) => !v.is_empty(),
        Value::Object(v) => !v.is_empty(),
    }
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

    fn chunk(&self, delta: Value, reason: Option<FinishReason>, include_usage: bool) -> SseEvent {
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
                ticket,
                mut events,
            } => {
                let chunks = async_stream::stream! {
                    let _ticket = ticket;
                    yield Ok::<_, Infallible>(response.chunk(json!({"role": "assistant"}), None, include_usage));
                    let mut count = 0;
                    while let Some(event) = events.recv().await {
                        match event {
                            Event::Token(token) => {
                                count += 1;
                                delivery.token(!token.delta.is_empty());
                                yield Ok(response.chunk(json!({"content": token.delta}), None, include_usage));
                            }
                            Event::Finish(reason) => {
                                yield Ok(response.chunk(json!({}), Some(reason), include_usage));
                                if include_usage {
                                    yield Ok(sse(response.json("chat.completion.chunk", json!([]), Some(count), true)));
                                }
                                delivery.finish(200, reason.as_str());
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
        ticket: crate::engine::Ticket,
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
    let response = ChatResponse::new(
        body["model"].as_str().expect("validated model").to_owned(),
        prepared.prompt.len(),
    );
    let (ticket, accepted, mut events) = engine.submit(prepared);
    accepted
        .await
        .map_err(|_| ApiError::failed())?
        .map_err(|err| match err {
            SchedulerError::QueueFull(_) => ApiError::new(
                StatusCode::TOO_MANY_REQUESTS,
                &err.to_string(),
                "rate_limit_error",
                None,
                Some("queue_full"),
            ),
            SchedulerError::RequestTooLarge { .. } => ApiError::bad("max_tokens", &err.to_string()),
            _ => ApiError::failed(),
        })?;

    if options.stream {
        return Ok(ChatOutput::Stream {
            response,
            include_usage: options.include_usage,
            ticket,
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
                delivery.finish(200, reason.as_str());
                let choices = json!([{
                    "index": 0, "message": {"role": "assistant", "content": text}, "finish_reason": reason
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
