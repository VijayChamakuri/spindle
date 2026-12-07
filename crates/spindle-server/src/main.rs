//! `spindle-server` binary: parses config, starts the gateway, shuts down
//! cleanly on SIGINT or SIGTERM.

use std::net::SocketAddr;
use std::process::ExitCode;

use spindle_server::{router, AppState, Config};
use tracing_subscriber::EnvFilter;

#[tokio::main]
async fn main() -> ExitCode {
    let config = match Config::from_env() {
        Ok(c) => c,
        Err(err) => {
            eprintln!("spindle-server: configuration error: {err}");
            return ExitCode::from(2);
        }
    };

    tracing_subscriber::fmt()
        .with_env_filter(EnvFilter::new(&config.log))
        .init();

    let addr = SocketAddr::new(config.bind_addr, config.gateway_port);
    let listener = match tokio::net::TcpListener::bind(addr).await {
        Ok(l) => l,
        Err(err) => {
            tracing::error!(%addr, error = %err, "failed to bind gateway listener");
            return ExitCode::FAILURE;
        }
    };

    let (state, engine) = match AppState::start(&config).await {
        Ok(started) => started,
        Err(err) => {
            tracing::error!(error = %err, "failed to initialize gateway");
            return ExitCode::FAILURE;
        }
    };

    tracing::info!(
        %addr,
        version = env!("CARGO_PKG_VERSION"),
        git_sha = spindle_server::metrics::GIT_SHA,
        providers = config.providers.as_str(),
        "spindle gateway listening"
    );

    let app = router(state.clone());
    let signal_state = state.clone();
    let served = axum::serve(listener, app)
        .with_graceful_shutdown(async move {
            shutdown_signal().await;
            signal_state.shutdown();
        })
        .await;
    state.shutdown();
    if tokio::task::spawn_blocking(move || engine.join())
        .await
        .map_or(true, |joined| joined.is_err())
    {
        tracing::error!("engine thread exited unexpectedly");
        return ExitCode::FAILURE;
    }
    if let Err(err) = served {
        tracing::error!(error = %err, "server error");
        return ExitCode::FAILURE;
    }

    tracing::info!("spindle gateway stopped");
    ExitCode::SUCCESS
}

/// Resolves when the process receives SIGINT (Ctrl+C) or SIGTERM.
async fn shutdown_signal() {
    let ctrl_c = async {
        if let Err(err) = tokio::signal::ctrl_c().await {
            tracing::error!(error = %err, "failed to listen for SIGINT");
            std::future::pending::<()>().await;
        }
    };

    #[cfg(unix)]
    let terminate = async {
        match tokio::signal::unix::signal(tokio::signal::unix::SignalKind::terminate()) {
            Ok(mut sig) => {
                sig.recv().await;
            }
            Err(err) => {
                tracing::error!(error = %err, "failed to listen for SIGTERM");
                std::future::pending::<()>().await;
            }
        }
    };

    #[cfg(not(unix))]
    let terminate = std::future::pending::<()>();

    tokio::select! {
        () = ctrl_c => tracing::info!("received SIGINT, shutting down"),
        () = terminate => tracing::info!("received SIGTERM, shutting down"),
    }
}
