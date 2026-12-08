//! The gateway HTTP routes, readiness and instrumentation.

use std::sync::{Arc, Mutex};
use std::thread::JoinHandle;
use std::time::{Instant, SystemTime, UNIX_EPOCH};

use axum::extract::{MatchedPath, Request, State};
use axum::http::{header, StatusCode};
use axum::middleware::{self, Next};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use axum::{Json, Router};
use serde_json::json;

use crate::chat::{chat, ApiError};
use crate::config::Config;
use crate::engine::{Engine, Samples};
use crate::metrics::{self, Metrics};
use crate::worker::{Worker, WorkerHealth};

/// Route label used for requests that matched no route, so unknown paths
/// cannot blow up label cardinality.
const UNMATCHED_ROUTE: &str = "unmatched";

/// Shared state for all handlers.
#[derive(Clone, Default)]
pub struct AppState {
    /// Metric registry and handles.
    pub metrics: Metrics,
    pub(crate) backend: Option<(Worker, Engine)>,
    health: Option<Arc<WorkerHealth>>,
    max_batch: usize,
    created: u64,
    samples: Option<Samples>,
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
        let (engine, thread) =
            Engine::start(config, speculative_k, metrics.clone(), samples.clone())?;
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
            },
            thread,
        ))
    }

    pub fn shutdown(&self) {
        if let Some((_, engine)) = &self.backend {
            engine.shutdown();
        }
    }
}

/// Builds the gateway router.
pub fn router(state: AppState) -> Router {
    let mut router = Router::new()
        .route("/v1/chat/completions", post(chat))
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

async fn models(State(state): State<AppState>) -> Result<Json<serde_json::Value>, ApiError> {
    let health = state.health.ok_or_else(ApiError::failed)?;
    Ok(Json(json!({"object": "list", "data": [
        {"id": health.model, "object": "model", "created": state.created, "owned_by": "spindle"}
    ]})))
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

    let response = next.run(req).await;
    let status = response.status().as_u16();
    state.metrics.record_request(&route, status);
    tracing::debug!(%method, %path, %route, status, "request handled");
    response
}
