//! Prometheus metrics for the gateway.
//!
//! Each [`Metrics`] owns its own registry instead of using a process-global
//! one, so every test gets an isolated set of counters.

use prometheus::{Encoder, IntCounterVec, IntGaugeVec, Opts, Registry, TextEncoder};

/// Git commit baked in at build time through `SPINDLE_GIT_SHA`, if provided.
pub const GIT_SHA: &str = match option_env!("SPINDLE_GIT_SHA") {
    Some(sha) => sha,
    None => "unknown",
};

/// Content type of the Prometheus text exposition format.
pub const CONTENT_TYPE: &str = "text/plain; version=0.0.4";

/// The gateway's metric registry and handles.
#[derive(Clone)]
pub struct Metrics {
    registry: Registry,
    http_requests: IntCounterVec,
}

impl Metrics {
    /// Creates a registry with `spindle_build_info` and
    /// `spindle_http_requests_total` registered.
    pub fn new() -> Self {
        let registry = Registry::new();

        let build_info = IntGaugeVec::new(
            Opts::new(
                "spindle_build_info",
                "Build information; the value is always 1.",
            ),
            &["version", "git_sha"],
        )
        .expect("valid build_info definition");
        build_info
            .with_label_values(&[env!("CARGO_PKG_VERSION"), GIT_SHA])
            .set(1);

        let http_requests = IntCounterVec::new(
            Opts::new(
                "spindle_http_requests_total",
                "HTTP requests handled, by matched route and status code.",
            ),
            &["route", "status"],
        )
        .expect("valid http_requests definition");

        registry
            .register(Box::new(build_info))
            .expect("register build_info");
        registry
            .register(Box::new(http_requests.clone()))
            .expect("register http_requests");

        Self {
            registry,
            http_requests,
        }
    }

    /// Counts one handled request.
    pub fn record_request(&self, route: &str, status: u16) {
        self.http_requests
            .with_label_values(&[route, &status.to_string()])
            .inc();
    }

    /// Renders every registered metric in the text exposition format.
    pub fn render(&self) -> String {
        let mut buf = Vec::new();
        TextEncoder::new()
            .encode(&self.registry.gather(), &mut buf)
            .expect("text encoding cannot fail for valid metrics");
        String::from_utf8(buf).expect("prometheus text output is UTF-8")
    }
}

impl Default for Metrics {
    fn default() -> Self {
        Self::new()
    }
}
