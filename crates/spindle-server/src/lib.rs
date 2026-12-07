//! Spindle HTTP gateway, SSE delivery and model-worker client.

mod chat;
mod engine;
mod worker;

pub mod config;
pub mod metrics;
pub mod routes;

pub use config::Config;
pub use routes::{router, AppState};
