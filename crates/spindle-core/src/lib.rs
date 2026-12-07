//! Spindle's KV block ownership and continuous-batching scheduler.

pub mod allocator;
pub mod scheduler;

/// Returns the version of this crate, as set in Cargo.toml.
pub fn version() -> &'static str {
    env!("CARGO_PKG_VERSION")
}
