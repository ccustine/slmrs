//! Daemon server entry point - starts the engine, event bus, socket listener,
//! and web dashboard.

use anyhow::{Context, Result};
use std::sync::Arc;
use tracing::info;
use tracing_subscriber;

use super::client::{pid_path, socket_path};
use super::socket::DaemonState;
use crate::config::SLMConfig;
use crate::engine::MemoryEngine;
use crate::server::event_bus::EventBus;

/// Start the daemon. This function blocks forever.
pub async fn run_daemon(web_port: u16) -> Result<()> {
    // Initialize tracing for daemon logging
    tracing_subscriber::fmt()
        .with_env_filter(
            tracing_subscriber::EnvFilter::from_default_env()
                .add_directive(tracing::Level::INFO.into()),
        )
        .with_writer(std::io::stderr)
        .init();

    info!("Starting slmrs daemon (pid {})", std::process::id());

    // Write PID file
    let pid_file = pid_path();
    if let Some(parent) = pid_file.parent() {
        std::fs::create_dir_all(parent)?;
    }
    std::fs::write(&pid_file, std::process::id().to_string())
        .context("write PID file")?;

    // Initialize engine
    let config = SLMConfig::load(None)?;
    let mut engine = MemoryEngine::initialize(config)?;

    let event_bus = Arc::new(EventBus::new(None));
    engine.set_event_bus(event_bus.clone());

    let engine = Arc::new(tokio::sync::Mutex::new(engine));

    let state = Arc::new(DaemonState {
        engine: engine.clone(),
        event_bus: event_bus.clone(),
    });

    // Start Unix socket listener
    let socket_state = state.clone();
    let socket_handle = tokio::spawn(async move {
        if let Err(e) = super::socket::listen(socket_state).await {
            tracing::error!("Socket listener error: {:#}", e);
        }
    });

    // Start web dashboard on TCP (shares the same engine)
    let web_engine = engine.clone();
    let web_event_bus = event_bus.clone();
    let web_handle = tokio::spawn(async move {
        if let Err(e) = crate::server::start_server_with_engine(
            web_engine, web_event_bus, web_port,
        ).await {
            tracing::error!("Web server error: {:#}", e);
        }
    });

    info!("Daemon ready - socket: {}, web: http://localhost:{}",
          socket_path().display(), web_port);

    // Web server failure is non-fatal (port may be in use).
    // Socket listener is the essential service.
    //
    // We use a simple loop: if the web server exits first (e.g. port conflict),
    // we log and continue waiting on the socket listener.
    tokio::pin!(socket_handle);
    tokio::pin!(web_handle);

    loop {
        tokio::select! {
            result = &mut socket_handle => {
                info!("Socket listener exited");
                if let Err(e) = result {
                    tracing::error!("Socket listener panicked: {:#}", e);
                }
                break; // Socket is essential, exit daemon
            }
            result = &mut web_handle => {
                if let Err(e) = result {
                    tracing::error!("Web server panicked: {:#}", e);
                }
                tracing::warn!("Web server exited, daemon continuing with socket listener only");
                // Keep looping - socket_handle is still running
                // But web_handle is done, so future selects only wait on socket
                socket_handle.await.ok();
                break;
            }
        }
    }

    // Cleanup
    let _ = std::fs::remove_file(pid_path());
    let _ = std::fs::remove_file(socket_path());

    Ok(())
}

/// Stop a running daemon by sending SIGTERM to its PID.
pub fn stop_daemon() -> Result<()> {
    let pid_file = pid_path();
    if !pid_file.exists() {
        anyhow::bail!("No daemon PID file found. Is the daemon running?");
    }

    let pid_str = std::fs::read_to_string(&pid_file).context("read PID file")?;
    let pid: i32 = pid_str.trim().parse().context("parse PID")?;

    unsafe {
        if libc::kill(pid, 0) != 0 {
            let _ = std::fs::remove_file(&pid_file);
            let _ = std::fs::remove_file(socket_path());
            anyhow::bail!("Daemon (pid {}) is not running. Cleaned up stale files.", pid);
        }

        if libc::kill(pid, libc::SIGTERM) != 0 {
            anyhow::bail!("Failed to send SIGTERM to daemon (pid {})", pid);
        }
    }

    println!("Sent SIGTERM to daemon (pid {})", pid);

    std::thread::sleep(std::time::Duration::from_millis(500));
    let _ = std::fs::remove_file(&pid_file);
    let _ = std::fs::remove_file(socket_path());

    Ok(())
}

/// Get daemon status.
pub fn daemon_status() -> Result<()> {
    let pid_file = pid_path();
    let sock = socket_path();

    if !pid_file.exists() {
        println!("Daemon: not running (no PID file)");
        return Ok(());
    }

    let pid_str = std::fs::read_to_string(&pid_file).context("read PID file")?;
    let pid: i32 = pid_str.trim().parse().context("parse PID")?;

    let alive = unsafe { libc::kill(pid, 0) == 0 };
    let socket_exists = sock.exists();

    if alive {
        println!("Daemon: running (pid {})", pid);
        println!("Socket: {}", sock.display());
        println!("Socket exists: {}", socket_exists);
    } else {
        println!("Daemon: not running (stale PID file for pid {})", pid);
        let _ = std::fs::remove_file(&pid_file);
        let _ = std::fs::remove_file(&sock);
    }

    Ok(())
}
