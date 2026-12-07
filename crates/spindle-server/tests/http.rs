//! In-process router tests: no sockets, requests go through `oneshot`.

use axum::body::Body;
use axum::http::{header, Request, StatusCode};
use axum::Router;
use http_body_util::BodyExt;
use serde_json::Value;
use spindle_server::{router, AppState};
use tower::ServiceExt;

async fn get(app: &Router, path: &str) -> (StatusCode, Option<String>, String) {
    let response = app
        .clone()
        .oneshot(Request::get(path).body(Body::empty()).unwrap())
        .await
        .unwrap();
    let status = response.status();
    let content_type = response
        .headers()
        .get(header::CONTENT_TYPE)
        .map(|v| v.to_str().unwrap().to_owned());
    let bytes = response.into_body().collect().await.unwrap().to_bytes();
    (
        status,
        content_type,
        String::from_utf8(bytes.to_vec()).unwrap(),
    )
}

/// Reads the value of the counter sample whose label set matches exactly.
fn counter(metrics_text: &str, route: &str, status: &str) -> u64 {
    let wanted = format!("spindle_http_requests_total{{route=\"{route}\",status=\"{status}\"}} ");
    metrics_text
        .lines()
        .find_map(|l| l.strip_prefix(&wanted))
        .map(|v| v.trim().parse().unwrap())
        .unwrap_or(0)
}

#[tokio::test]
async fn healthz_returns_ok_and_version() {
    let app = router(AppState::default());
    let (status, content_type, body) = get(&app, "/healthz").await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(content_type.as_deref(), Some("application/json"));
    let json: Value = serde_json::from_str(&body).unwrap();
    assert_eq!(json["status"], "ok");
    assert_eq!(json["version"], env!("CARGO_PKG_VERSION"));
}

#[tokio::test]
async fn metrics_exposes_build_info_with_prometheus_content_type() {
    let app = router(AppState::default());
    let (status, content_type, body) = get(&app, "/metrics").await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(content_type.as_deref(), Some("text/plain; version=0.0.4"));
    assert!(body.contains("# TYPE spindle_build_info gauge"), "{body}");
    let line = body
        .lines()
        .find(|l| l.starts_with("spindle_build_info{"))
        .expect("build_info sample");
    assert!(line.contains(&format!("version=\"{}\"", env!("CARGO_PKG_VERSION"))));
    assert!(line.contains("git_sha=\""));
    assert!(line.ends_with(" 1"), "{line}");
}

#[tokio::test]
async fn request_counter_increases_after_healthz() {
    let app = router(AppState::default());
    let (_, _, before) = get(&app, "/metrics").await;
    let before = counter(&before, "/healthz", "200");

    get(&app, "/healthz").await;
    get(&app, "/healthz").await;

    let (_, _, after) = get(&app, "/metrics").await;
    assert!(after.contains("# TYPE spindle_http_requests_total counter"));
    assert_eq!(counter(&after, "/healthz", "200"), before + 2, "{after}");
}

#[tokio::test]
async fn unknown_path_returns_openai_style_404() {
    let app = router(AppState::default());
    let (status, content_type, body) = get(&app, "/v1/does-not-exist").await;
    assert_eq!(status, StatusCode::NOT_FOUND);
    assert_eq!(content_type.as_deref(), Some("application/json"));
    let json: Value = serde_json::from_str(&body).unwrap();
    let err = &json["error"];
    assert!(err["message"]
        .as_str()
        .unwrap()
        .contains("/v1/does-not-exist"));
    assert_eq!(err["type"], "not_found");
    assert!(err["code"].is_null());
    assert_eq!(err.as_object().unwrap().len(), 3);

    let (_, _, metrics) = get(&app, "/metrics").await;
    assert_eq!(counter(&metrics, "unmatched", "404"), 1, "{metrics}");
}

#[test]
fn build_git_sha_is_valid() {
    let sha = spindle_server::metrics::GIT_SHA;
    assert!(
        sha == "unknown" || (sha.len() == 40 && sha.bytes().all(|byte| byte.is_ascii_hexdigit()))
    );
}
