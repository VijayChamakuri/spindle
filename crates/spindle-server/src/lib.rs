//! Spindle HTTP gateway.
//!
//! In M0 the gateway is a stub: it parses configuration, serves `/healthz`
//! and `/metrics`, and answers every other path with an OpenAI-shaped 404.
//! OpenAI-compatible endpoints, SSE streaming and the scheduler hookup arrive
//! in later milestones (see AGENTS.md section 5).

pub mod config;
pub mod metrics;
pub mod routes;

pub use config::Config;
pub use routes::{router, AppState};
