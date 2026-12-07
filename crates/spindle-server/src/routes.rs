//! HTTP routes for the M0 gateway stub.

use axum::extract::{MatchedPath, Request, State};
use axum::http::{header, StatusCode};
use axum::middleware::{self, Next};
use axum::response::{IntoResponse, Response};
use axum::routing::get;
use axum::{Json, Router};
use serde_json::json;

use crate::metrics::{self, Metrics};

/// Route label used for requests that matched no route, so unknown paths
/// cannot blow up label cardinality.
const UNMATCHED_ROUTE: &str = "unmatched";

/// Shared state for all handlers.
#[derive(Clone, Default)]
pub struct AppState {
    /// Metric registry and handles.
    pub metrics: Metrics,
}

/// Builds the gateway router.
pub fn router(state: AppState) -> Router {
    Router::new()
        .route("/healthz", get(healthz))
        .route("/metrics", get(metrics_handler))
        .fallback(not_found)
        .layer(middleware::from_fn_with_state(
            state.clone(),
            count_requests,
        ))
        .with_state(state)
}

async fn healthz() -> impl IntoResponse {
    Json(json!({
        "status": "ok",
        "version": env!("CARGO_PKG_VERSION"),
    }))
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

async fn count_requests(State(state): State<AppState>, req: Request, next: Next) -> Response {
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
