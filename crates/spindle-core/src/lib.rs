//! Spindle core.
//!
//! This crate will hold the engine's memory and scheduling logic:
//!
//! - the continuous-batching scheduler (milestone M2, ported to Rust in M4),
//! - the paged KV block manager (milestone M4),
//! - the radix-tree prefix cache (milestone M6).
//!
//! In M0 it only exposes the crate version so the workspace has a real
//! library to build, lint and test.

/// Returns the version of this crate, as set in `Cargo.toml`.
pub fn version() -> &'static str {
    env!("CARGO_PKG_VERSION")
}

#[cfg(test)]
mod tests {
    use super::version;

    #[test]
    fn version_matches_cargo_manifest() {
        assert_eq!(version(), env!("CARGO_PKG_VERSION"));
        assert!(!version().is_empty());
    }
}
