//! Prometheus metrics for the gateway.
//!
//! Each [`Metrics`] owns its own registry instead of using a process-global
//! one, so every test gets an isolated set of counters.

use std::time::Instant;

use prometheus::{
    core::Collector, Encoder, Histogram, HistogramOpts, HistogramVec, IntCounter, IntCounterVec,
    IntGauge, IntGaugeVec, Opts, Registry, TextEncoder,
};

const REQUEST_SECONDS: &[f64] = &[
    0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0, 30.0, 60.0,
];
const TOKEN_SECONDS: &[f64] = &[
    0.001, 0.0025, 0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0,
];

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
    pub(crate) queue: Histogram,
    ttft: Histogram,
    itl: Histogram,
    end_to_end: Histogram,
    requests: IntCounterVec,
    pub(crate) tokens: IntCounter,
    pub(crate) kv_in_use: IntGauge,
    pub(crate) kv_total: IntGauge,
    pub(crate) kv_cached: IntGauge,
    pub(crate) kv_free: IntGauge,
    pub(crate) kv_shared: IntGauge,
    pub(crate) admissions: IntCounter,
    pub(crate) prefix_hits: IntCounter,
    pub(crate) prompt_tokens: IntCounter,
    pub(crate) cached_prompt_tokens: IntCounter,
    pub(crate) preemptions: IntCounter,
    pub(crate) spec_drafted: IntCounter,
    pub(crate) spec_accepted: IntCounter,
    pub(crate) running: IntGauge,
    pub(crate) waiting: IntGauge,
    pub(crate) batch: Histogram,
    pub(crate) worker_step: HistogramVec,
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

        let histogram = |name, help, buckets: &[f64]| {
            register(
                &registry,
                Histogram::with_opts(
                    HistogramOpts::new(format!("spindle_gateway_{name}"), help)
                        .buckets(buckets.to_vec()),
                )
                .expect("valid histogram"),
            )
        };
        let gauge = |name, help| {
            register(
                &registry,
                IntGauge::new(format!("spindle_gateway_{name}"), help).expect("valid gauge"),
            )
        };
        let counter = |name, help| {
            register(
                &registry,
                IntCounter::new(format!("spindle_gateway_{name}_total"), help)
                    .expect("valid counter"),
            )
        };
        Self {
            queue: histogram(
                "queue_time_seconds",
                "Submission to admission",
                REQUEST_SECONDS,
            ),
            ttft: histogram(
                "ttft_seconds",
                "Gateway receipt to first content",
                REQUEST_SECONDS,
            ),
            itl: histogram(
                "inter_token_latency_seconds",
                "Time between token frames",
                TOKEN_SECONDS,
            ),
            end_to_end: histogram(
                "request_latency_seconds",
                "Gateway receipt to end of response",
                REQUEST_SECONDS,
            ),
            requests: register(
                &registry,
                IntCounterVec::new(
                    Opts::new(
                        "spindle_gateway_requests_total",
                        "Chat requests by finish reason and status",
                    ),
                    &["finish_reason", "status"],
                )
                .expect("valid request counter"),
            ),
            tokens: register(
                &registry,
                IntCounter::new(
                    "spindle_gateway_generated_tokens_total",
                    "Generated tokens including EOS and withheld stop tokens",
                )
                .expect("valid token counter"),
            ),
            kv_in_use: gauge("kv_blocks_in_use", "KV blocks with an active owner"),
            kv_cached: gauge("kv_blocks_cached", "Cached KV blocks without active owners"),
            kv_free: gauge("kv_blocks_free", "Unallocated KV blocks"),
            kv_shared: gauge(
                "kv_shared_references",
                "KV references beyond the first owner",
            ),
            admissions: counter("admissions", "First admissions"),
            prefix_hits: counter("prefix_hits", "First admissions reusing a cached prefix"),
            prompt_tokens: counter("prompt_tokens", "Prompt tokens at first admission"),
            cached_prompt_tokens: counter(
                "cached_prompt_tokens",
                "Prompt tokens reused from the prefix cache at first admission",
            ),
            preemptions: counter("preemptions", "Sequences requeued for recompute"),
            spec_drafted: counter("spec_drafted", "Speculative draft tokens proposed"),
            spec_accepted: counter("spec_accepted", "Speculative draft tokens accepted"),
            kv_total: gauge("kv_blocks_total", "KV pool capacity in blocks"),
            running: gauge("running_requests", "Admitted requests"),
            waiting: gauge("waiting_requests", "Requests waiting for admission"),
            batch: histogram(
                "batch_size",
                "Requests processed per scheduler step",
                &[
                    1.0, 2.0, 4.0, 8.0, 16.0, 32.0, 64.0, 128.0, 256.0, 512.0, 1024.0,
                ],
            ),
            worker_step: register(
                &registry,
                HistogramVec::new(
                    HistogramOpts::new(
                        "spindle_gateway_worker_step_seconds",
                        "Worker call round trip and worker-reported compute",
                    )
                    .buckets(TOKEN_SECONDS.to_vec()),
                    &["phase"],
                )
                .expect("valid worker histogram"),
            ),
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

fn register<T: Collector + Clone + 'static>(registry: &Registry, collector: T) -> T {
    registry
        .register(Box::new(collector.clone()))
        .expect("unique metric");
    collector
}

pub(crate) struct Delivery {
    metrics: Metrics,
    received: Instant,
    first_content: bool,
    last_token: Option<Instant>,
    finished: bool,
}

impl Delivery {
    pub fn new(metrics: Metrics, received: Instant) -> Self {
        Self {
            metrics,
            received,
            first_content: false,
            last_token: None,
            finished: false,
        }
    }

    pub fn token(&mut self, has_content: bool) {
        let now = Instant::now();
        if has_content && !self.first_content {
            self.metrics
                .ttft
                .observe(now.duration_since(self.received).as_secs_f64());
            self.first_content = true;
        }
        if let Some(last) = self.last_token.replace(now) {
            self.metrics
                .itl
                .observe(now.duration_since(last).as_secs_f64());
        }
    }

    pub fn finish(&mut self, status: u16, reason: &str) {
        if !self.finished {
            self.metrics
                .requests
                .with_label_values(&[reason, &status.to_string()])
                .inc();
            self.metrics
                .end_to_end
                .observe(self.received.elapsed().as_secs_f64());
            self.finished = true;
        }
    }
}

impl Drop for Delivery {
    fn drop(&mut self) {
        self.finish(499, "cancelled");
    }
}
