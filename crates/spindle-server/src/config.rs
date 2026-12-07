//! Startup configuration for the gateway.
//!
//! Every value is read once, at startup, through an injected lookup function.
//! The binary passes a lookup backed by the process environment; tests pass a
//! map, so no test ever mutates the real environment.
//!
//! Invalid values fail fast with an error that names the variable and the
//! expected format. The offending value is echoed back only when the variable
//! name does not look secret (see [`is_secret_name`]).

use std::collections::HashMap;
use std::fmt;
use std::net::IpAddr;

/// Bind address variable name.
pub const BIND_ADDR_VAR: &str = "SPINDLE_BIND_ADDR";
/// Gateway port variable name.
pub const GATEWAY_PORT_VAR: &str = "SPINDLE_GATEWAY_PORT";
/// Provider selection variable name.
pub const PROVIDERS_VAR: &str = "SPINDLE_PROVIDERS";
/// Log filter variable name.
pub const LOG_VAR: &str = "SPINDLE_LOG";

const DEFAULT_BIND_ADDR: &str = "127.0.0.1";
const DEFAULT_GATEWAY_PORT: u16 = 8801;
const DEFAULT_LOG: &str = "info";

/// Substrings that mark a variable name as holding a secret.
const SECRET_MARKERS: [&str; 4] = ["KEY", "TOKEN", "SECRET", "PASSWORD"];

/// Which backend implementations the engine uses.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Providers {
    /// Deterministic fakes: no model weights, no network, no cost.
    Fake,
    /// The real model, run by the Python model runner. The gateway behaves the same
    /// either way until it starts forwarding requests; accepting the value lets one
    /// shared `.env` configure both processes.
    Local,
}

impl Providers {
    /// The canonical spelling of this provider set.
    pub fn as_str(self) -> &'static str {
        match self {
            Providers::Fake => "fake",
            Providers::Local => "local",
        }
    }
}

/// Fully parsed gateway configuration.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Config {
    /// Address the HTTP listener binds to.
    pub bind_addr: IpAddr,
    /// Port the HTTP listener binds to.
    pub gateway_port: u16,
    /// Provider set: `fake` (default) or `local`.
    pub providers: Providers,
    /// `tracing` filter directive, for example `info` or `spindle_server=debug`.
    pub log: String,
}

/// A configuration variable held a value that could not be parsed.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ConfigError {
    /// Name of the offending variable.
    pub var: String,
    /// Human-readable description of the accepted format.
    pub expected: &'static str,
    /// The rejected value, or `None` when the variable name looks secret.
    shown_value: Option<String>,
}

impl ConfigError {
    fn new(var: &str, expected: &'static str, raw: &str) -> Self {
        let shown_value = if is_secret_name(var) {
            None
        } else {
            Some(raw.to_owned())
        };
        Self {
            var: var.to_owned(),
            expected,
            shown_value,
        }
    }
}

impl fmt::Display for ConfigError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "invalid {}: expected {}", self.var, self.expected)?;
        match &self.shown_value {
            Some(v) => write!(f, ", got {v:?}"),
            None => write!(f, " (value redacted)"),
        }
    }
}

impl std::error::Error for ConfigError {}

/// True when a variable name suggests it holds a credential.
pub fn is_secret_name(name: &str) -> bool {
    let upper = name.to_ascii_uppercase();
    SECRET_MARKERS.iter().any(|m| upper.contains(m))
}

/// Reads `var` through `lookup` and parses it, or returns `None` when unset or
/// empty. A parse failure becomes a [`ConfigError`] naming `var`.
pub fn parse_var<T, L, P>(
    lookup: &L,
    var: &str,
    expected: &'static str,
    parse: P,
) -> Result<Option<T>, ConfigError>
where
    L: Fn(&str) -> Option<String>,
    P: FnOnce(&str) -> Option<T>,
{
    match lookup(var) {
        None => Ok(None),
        Some(raw) if raw.trim().is_empty() => Ok(None),
        Some(raw) => parse(raw.trim())
            .map(Some)
            .ok_or_else(|| ConfigError::new(var, expected, &raw)),
    }
}

impl Config {
    /// Parses configuration from an arbitrary lookup function.
    pub fn from_lookup<L>(lookup: L) -> Result<Self, ConfigError>
    where
        L: Fn(&str) -> Option<String>,
    {
        let bind_addr = parse_var(
            &lookup,
            BIND_ADDR_VAR,
            "an IPv4 or IPv6 address such as 127.0.0.1",
            |s| s.parse::<IpAddr>().ok(),
        )?
        .unwrap_or_else(|| DEFAULT_BIND_ADDR.parse().expect("valid default address"));

        let gateway_port = parse_var(
            &lookup,
            GATEWAY_PORT_VAR,
            "an integer port between 1 and 65535",
            |s| s.parse::<u16>().ok().filter(|p| *p != 0),
        )?
        .unwrap_or(DEFAULT_GATEWAY_PORT);

        let providers = parse_var(
            &lookup,
            PROVIDERS_VAR,
            "one of \"fake\" or \"local\"",
            |s| match s {
                "fake" => Some(Providers::Fake),
                "local" => Some(Providers::Local),
                _ => None,
            },
        )?
        .unwrap_or(Providers::Fake);

        let log = parse_var(
            &lookup,
            LOG_VAR,
            "a tracing filter directive such as info or spindle_server=debug",
            |s| {
                tracing_subscriber::EnvFilter::try_new(s)
                    .ok()
                    .map(|_| s.to_owned())
            },
        )?
        .unwrap_or_else(|| DEFAULT_LOG.to_owned());

        Ok(Self {
            bind_addr,
            gateway_port,
            providers,
            log,
        })
    }

    /// Parses configuration from a map (convenient for tests).
    pub fn from_map(map: &HashMap<String, String>) -> Result<Self, ConfigError> {
        Self::from_lookup(|k| map.get(k).cloned())
    }

    /// Parses configuration from the process environment.
    pub fn from_env() -> Result<Self, ConfigError> {
        Self::from_lookup(|k| std::env::var(k).ok())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn map(pairs: &[(&str, &str)]) -> HashMap<String, String> {
        pairs
            .iter()
            .map(|(k, v)| ((*k).to_owned(), (*v).to_owned()))
            .collect()
    }

    #[test]
    fn defaults_when_nothing_is_set() {
        let cfg = Config::from_map(&HashMap::new()).unwrap();
        assert_eq!(cfg.bind_addr.to_string(), "127.0.0.1");
        assert_eq!(cfg.gateway_port, 8801);
        assert_eq!(cfg.providers, Providers::Fake);
        assert_eq!(cfg.log, "info");
    }

    #[test]
    fn explicit_values_are_used() {
        let cfg = Config::from_map(&map(&[
            ("SPINDLE_BIND_ADDR", "::1"),
            ("SPINDLE_GATEWAY_PORT", "18801"),
            ("SPINDLE_PROVIDERS", "fake"),
            ("SPINDLE_LOG", "spindle_server=debug"),
        ]))
        .unwrap();
        assert_eq!(cfg.bind_addr.to_string(), "::1");
        assert_eq!(cfg.gateway_port, 18801);
        assert_eq!(cfg.log, "spindle_server=debug");
    }

    #[test]
    fn bad_port_names_the_variable() {
        for bad in ["abc", "0", "70000", "-1"] {
            let err = Config::from_map(&map(&[("SPINDLE_GATEWAY_PORT", bad)])).unwrap_err();
            let msg = err.to_string();
            assert_eq!(err.var, "SPINDLE_GATEWAY_PORT");
            assert!(msg.contains("SPINDLE_GATEWAY_PORT"), "{msg}");
            assert!(msg.contains("between 1 and 65535"), "{msg}");
        }
    }

    #[test]
    fn unknown_provider_names_the_variable() {
        let err = Config::from_map(&map(&[("SPINDLE_PROVIDERS", "openai")])).unwrap_err();
        let msg = err.to_string();
        assert!(msg.contains("SPINDLE_PROVIDERS"), "{msg}");
        assert!(msg.contains("\"fake\""), "{msg}");
        assert!(msg.contains("\"local\""), "{msg}");
    }

    #[test]
    fn local_provider_is_accepted() {
        let cfg = Config::from_map(&map(&[("SPINDLE_PROVIDERS", "local")])).unwrap();
        assert_eq!(cfg.providers, Providers::Local);
        assert_eq!(cfg.providers.as_str(), "local");
    }

    #[test]
    fn bad_bind_addr_names_the_variable() {
        let err = Config::from_map(&map(&[("SPINDLE_BIND_ADDR", "localhost:1")])).unwrap_err();
        assert!(err.to_string().contains("SPINDLE_BIND_ADDR"));
    }

    #[test]
    fn secret_like_variable_value_never_appears_in_error() {
        let secret = "sk-super-secret-value-123";
        let lookup = |k: &str| (k == "SPINDLE_FAKE_TOKEN").then(|| secret.to_owned());
        let err = parse_var(
            &lookup,
            "SPINDLE_FAKE_TOKEN",
            "a valid token",
            |_| None::<()>,
        )
        .unwrap_err();
        let msg = err.to_string();
        assert!(msg.contains("SPINDLE_FAKE_TOKEN"), "{msg}");
        assert!(!msg.contains(secret), "secret leaked: {msg}");
        assert!(
            !format!("{err:?}").contains(secret),
            "secret leaked via Debug"
        );
    }

    #[test]
    fn secret_value_set_alongside_bad_config_is_not_printed() {
        let secret = "hunter2-token-value";
        let err = Config::from_map(&map(&[
            ("SPINDLE_FAKE_TOKEN", secret),
            ("SPINDLE_GATEWAY_PORT", "abc"),
        ]))
        .unwrap_err();
        assert!(!err.to_string().contains(secret));
    }

    #[test]
    fn secret_name_detection() {
        for name in ["OPENAI_API_KEY", "HF_TOKEN", "db_password", "CLIENT_SECRET"] {
            assert!(is_secret_name(name), "{name}");
        }
        for name in ["SPINDLE_GATEWAY_PORT", "SPINDLE_LOG"] {
            assert!(!is_secret_name(name), "{name}");
        }
    }
}
