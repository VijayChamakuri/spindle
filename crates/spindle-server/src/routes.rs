use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::thread::JoinHandle;
use std::time::{Instant, SystemTime, UNIX_EPOCH};

use axum::body::Bytes;
use axum::extract::rejection::BytesRejection;
use axum::extract::{MatchedPath, Path, Request, State};
use axum::http::{header, StatusCode};
use axum::middleware::{self, Next};
use axum::response::{IntoResponse, Response};
use axum::routing::{delete, get, post};
use axum::{Json, Router};
use serde_json::{json, Value};
use tokio::sync::Notify;

use crate::chat::{chat, ApiError};
use crate::config::Config;
use crate::engine::{Engine, Samples};
use crate::metrics::{self, Metrics};
use crate::worker::{PrepareError, Worker, WorkerHealth};

const UNMATCHED_ROUTE: &str = "unmatched";

pub(crate) struct InFlightGuard {
    in_flight: Arc<AtomicUsize>,
    draining: Arc<AtomicBool>,
    notify: Arc<Notify>,
}

impl Drop for InFlightGuard {
    fn drop(&mut self) {
        if self.in_flight.fetch_sub(1, Ordering::AcqRel) == 1
            && self.draining.load(Ordering::Acquire)
        {
            self.notify.notify_waiters();
        }
    }
}

#[derive(Clone, Default)]
pub struct AppState {
    pub metrics: Metrics,
    pub(crate) backend: Option<(Worker, Engine)>,
    health: Option<Arc<WorkerHealth>>,
    max_batch: usize,
    created: u64,
    samples: Option<Samples>,
    draining: Arc<AtomicBool>,
    in_flight: Arc<AtomicUsize>,
    drain_notify: Arc<Notify>,
}

impl AppState {
    pub async fn start(
        config: &Config,
    ) -> Result<(Self, JoinHandle<()>), Box<dyn std::error::Error>> {
        let worker = Worker::new(config.worker_url.clone())?;
        let health = worker
            .health()
            .await
            .map_err(|_| "model worker is unavailable at SPINDLE_WORKER_URL")?;
        if health.status != "ok" || health.mode != "worker" {
            return Err("SPINDLE_WORKER_URL must point to a runner in worker mode".into());
        }
        if health.block_size != config.kv_block_size || health.num_blocks != config.kv_num_blocks {
            return Err(
                "worker and gateway must agree on SPINDLE_KV_BLOCK_SIZE and SPINDLE_KV_NUM_BLOCKS"
                    .into(),
            );
        }
        if let Some(expected) = &config.speculative {
            if !health.speculative.is_empty() && health.speculative != *expected {
                return Err("worker and gateway must agree on SPINDLE_SPECULATIVE".into());
            }
        }
        let speculative_k = if matches!(health.speculative.as_str(), "ngram" | "draft") {
            4
        } else {
            0
        };
        let metrics = Metrics::new();
        let samples = config
            .capture_steps
            .then(|| Arc::new(Mutex::new(Default::default())));
        let (engine, thread) = Engine::start(
            config,
            speculative_k,
            health.adapters.clone(),
            metrics.clone(),
            samples.clone(),
        )?;
        Ok((
            Self {
                metrics,
                backend: Some((worker, engine)),
                health: Some(Arc::new(health)),
                max_batch: config.max_batch,
                created: SystemTime::now()
                    .duration_since(UNIX_EPOCH)
                    .unwrap_or_default()
                    .as_secs(),
                samples,
                draining: Arc::new(AtomicBool::new(false)),
                in_flight: Arc::new(AtomicUsize::new(0)),
                drain_notify: Arc::new(Notify::new()),
            },
            thread,
        ))
    }

    pub fn begin_drain(&self) {
        self.draining.store(true, Ordering::Release);
        if self.in_flight.load(Ordering::Acquire) == 0 {
            self.drain_notify.notify_waiters();
        }
    }

    pub fn is_draining(&self) -> bool {
        self.draining.load(Ordering::Acquire)
    }

    pub(crate) fn track_in_flight(&self) -> InFlightGuard {
        self.in_flight.fetch_add(1, Ordering::AcqRel);
        InFlightGuard {
            in_flight: self.in_flight.clone(),
            draining: self.draining.clone(),
            notify: self.drain_notify.clone(),
        }
    }

    pub async fn wait_drained(&self) {
        loop {
            let notified = self.drain_notify.notified();
            if self.in_flight.load(Ordering::Acquire) == 0 {
                return;
            }
            notified.await;
        }
    }

    pub fn shutdown(&self) {
        if let Some((_, engine)) = &self.backend {
            engine.shutdown();
        }
    }
}

pub fn router(state: AppState) -> Router {
    let mut router = Router::new()
        .route("/v1/chat/completions", post(chat))
        .route("/v1/embeddings", post(embeddings))
        .route("/v1/adapters", get(list_adapters).post(load_adapter))
        .route("/v1/adapters/{name}", delete(unload_adapter))
        .route("/v1/models", get(models));
    if state.samples.is_some() {
        router = router.route("/internal/step-samples", post(take_samples));
    }
    router
        .route("/healthz", get(healthz))
        .route("/metrics", get(metrics_handler))
        .fallback(not_found)
        .layer(middleware::from_fn_with_state(
            state.clone(),
            count_requests,
        ))
        .with_state(state)
}

async fn healthz(State(state): State<AppState>) -> impl IntoResponse {
    let mut body = json!({"status": "ok", "version": env!("CARGO_PKG_VERSION")});
    if let Some(health) = state.health {
        body["model"] = json!(health.model);
        body["model_revision"] = json!(health.model_revision);
        body["dtype"] = json!(health.dtype);
        body["device"] = json!(health.device);
        body["kv_block_size"] = json!(health.block_size);
        body["kv_num_blocks"] = json!(health.num_blocks);
        body["max_batch_size"] = json!(state.max_batch);
        body["weights"] = json!(health.weights);
        body["weight_bytes"] = json!(health.weight_bytes);
        body["speculative"] = json!(health.speculative);
    }
    Json(body)
}

async fn models(State(state): State<AppState>) -> Result<Json<Value>, ApiError> {
    let health = state.health.ok_or_else(ApiError::failed)?;
    let mut data = vec![json!({
        "id": health.model, "object": "model", "created": state.created, "owned_by": "spindle"
    })];
    if let Some((_, engine)) = &state.backend {
        for adapter in engine.list_adapters().await {
            data.push(json!({
                "id": adapter, "object": "model", "created": state.created, "owned_by": "spindle"
            }));
        }
    }
    Ok(Json(json!({"object": "list", "data": data})))
}

async fn list_adapters(State(state): State<AppState>) -> Result<Json<Value>, ApiError> {
    let (_, engine) = state.backend.as_ref().ok_or_else(ApiError::failed)?;
    let data: Vec<_> = engine
        .list_adapters()
        .await
        .into_iter()
        .map(|id| json!({"id": id, "object": "adapter"}))
        .collect();
    Ok(Json(json!({"object": "list", "data": data})))
}

fn map_worker_err(err: PrepareError) -> ApiError {
    match err {
        PrepareError::Rejected(status, body) => ApiError::raw(status, body),
        PrepareError::Unavailable => ApiError::failed(),
    }
}

async fn load_adapter(
    State(state): State<AppState>,
    body: Result<Bytes, BytesRejection>,
) -> Result<Json<Value>, ApiError> {
    let bytes = body.map_err(|_| ApiError::bad("body", "request body must be valid JSON"))?;
    let body: Value = serde_json::from_slice(&bytes)
        .map_err(|_| ApiError::bad("body", "request body must be valid JSON"))?;
    let name = body
        .get("name")
        .and_then(Value::as_str)
        .filter(|s| !s.is_empty())
        .ok_or_else(|| ApiError::bad("name", "'name' is required and must be a non-empty string"))?
        .to_owned();
    let (worker, engine) = state.backend.as_ref().ok_or_else(ApiError::failed)?;
    let resp = worker.load_adapter(&body).await.map_err(map_worker_err)?;
    if !engine
        .register_adapter(name)
        .await
        .map_err(|_| ApiError::failed())?
    {
        return Err(ApiError::conflict("adapter is already loaded"));
    }
    Ok(Json(resp))
}

async fn unload_adapter(
    State(state): State<AppState>,
    Path(name): Path<String>,
) -> Result<Json<Value>, ApiError> {
    let (_, engine) = state.backend.as_ref().ok_or_else(ApiError::failed)?;
    let resp = engine.unload_adapter(name).await.map_err(map_worker_err)?;
    Ok(Json(resp))
}

async fn embeddings(
    State(state): State<AppState>,
    body: Result<Bytes, BytesRejection>,
) -> Result<Json<Value>, ApiError> {
    let bytes = body.map_err(|_| ApiError::bad("body", "request body must be valid JSON"))?;
    let body: Value = serde_json::from_slice(&bytes)
        .map_err(|_| ApiError::bad("body", "request body must be valid JSON"))?;
    if !body.is_object() {
        return Err(ApiError::bad("body", "request body must be a JSON object"));
    }
    let (worker, _) = state.backend.as_ref().ok_or_else(ApiError::failed)?;
    let resp = worker.embeddings(&body).await.map_err(map_worker_err)?;
    Ok(Json(resp))
}

async fn take_samples(State(state): State<AppState>) -> impl IntoResponse {
    let samples = state.samples.expect("sample capture enabled");
    let mut queue = samples.lock().expect("step samples lock");
    Json(std::mem::take(&mut *queue))
}

async fn metrics_handler(State(state): State<AppState>) -> impl IntoResponse {
    (
        [(header::CONTENT_TYPE, metrics::CONTENT_TYPE)],
        state.metrics.render(),
    )
}

async fn not_found(req: Request) -> impl IntoResponse {
    let message = format!("no route for {} {}", req.method(), req.uri().path());
    (
        StatusCode::NOT_FOUND,
        Json(json!({
            "error": {
                "message": message,
                "type": "not_found",
                "code": null,
            }
        })),
    )
}

async fn count_requests(State(state): State<AppState>, mut req: Request, next: Next) -> Response {
    req.extensions_mut().insert(Instant::now());
    let route = req
        .extensions()
        .get::<MatchedPath>()
        .map(|p| p.as_str().to_owned())
        .unwrap_or_else(|| UNMATCHED_ROUTE.to_owned());
    let method = req.method().clone();
    let path = req.uri().path().to_owned();

    let _guard = state.track_in_flight();
    let response = if state.is_draining() {
        ApiError::draining().into_response()
    } else {
        next.run(req).await
    };
    let status = response.status().as_u16();
    state.metrics.record_request(&route, status);
    tracing::debug!(%method, %path, %route, status, "request handled");
    response
}
