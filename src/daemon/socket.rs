//! Unix domain socket listener for the daemon.
//!
//! Accepts connections from MCP shims and TUI event subscribers.
//! Each connection is handled in a spawned tokio task.

use anyhow::{Context, Result};
use std::sync::Arc;
use tokio::net::UnixListener;
use tokio::io;
use tracing::{info, warn, error};

use super::client::socket_path;
use super::protocol::{self, ClientMessage, DaemonMessage};
use crate::engine::MemoryEngine;
use crate::server::event_bus::EventBus;

/// Shared daemon state accessible by all connection handlers.
pub struct DaemonState {
    pub engine: Arc<tokio::sync::Mutex<MemoryEngine>>,
    pub event_bus: Arc<EventBus>,
}

/// Start listening on the Unix domain socket.
/// This function runs forever, accepting connections.
pub async fn listen(state: Arc<DaemonState>) -> Result<()> {
    let sock = socket_path();

    // Remove stale socket file if it exists
    if sock.exists() {
        std::fs::remove_file(&sock).context("remove stale socket")?;
    }

    // Ensure parent directory exists
    if let Some(parent) = sock.parent() {
        std::fs::create_dir_all(parent).context("create socket directory")?;
    }

    let listener = UnixListener::bind(&sock).context("bind Unix socket")?;
    info!("Daemon listening on {}", sock.display());

    loop {
        match listener.accept().await {
            Ok((stream, _addr)) => {
                let state = state.clone();
                tokio::spawn(async move {
                    if let Err(e) = handle_connection(stream, state).await {
                        warn!("Client connection error: {:#}", e);
                    }
                });
            }
            Err(e) => {
                error!("Accept error: {}", e);
            }
        }
    }
}

/// Handle a single client connection.
/// The first message determines the client type:
/// - McpSession -> upgrade to raw MCP transport, spawn rmcp server
/// - McpRequest -> MCP shim (legacy), enter request/response loop
/// - Subscribe -> Event subscriber (TUI), enter event streaming loop
async fn handle_connection(
    stream: tokio::net::UnixStream,
    state: Arc<DaemonState>,
) -> Result<()> {
    let (mut read, mut write) = io::split(stream);

    loop {
        let msg: Option<ClientMessage> = protocol::read_frame(&mut read).await?;
        let Some(msg) = msg else {
            // Client disconnected cleanly
            return Ok(());
        };

        match msg {
            ClientMessage::McpSession => {
                // Upgrade to raw MCP mode. From this point on, the socket
                // carries newline-delimited JSON-RPC directly (no length
                // prefix framing). We spawn an rmcp SlmrsServer on the
                // stream, giving it its own MemoryEngine (cheap - just
                // opens SQLite with WAL mode, shares the same DB file).
                // The daemon's event bus is passed through so MCP operations
                // emit events visible to TUI and other subscribers.
                info!("Client upgrading to MCP session");
                let bus = Some(state.event_bus.clone());
                if let Err(e) = crate::mcp::server::run_on_stream(read, write, bus).await {
                    warn!("MCP session ended with error: {:#}", e);
                }
                return Ok(());
            }

            ClientMessage::McpRequest { payload } => {
                let response = handle_mcp_request(&state, payload).await;
                protocol::write_frame(&mut write, &response).await?;
            }

            ClientMessage::Subscribe => {
                // Enter event streaming mode - forward all events to this client
                info!("Client subscribed to event stream");
                let mut rx = state.event_bus.subscribe();
                loop {
                    // Also check for incoming messages (e.g., PublishEvent or disconnect)
                    tokio::select! {
                        event = rx.recv() => {
                            match event {
                                Ok(event) => {
                                    let msg = DaemonMessage::Event { event };
                                    if let Err(e) = protocol::write_frame(&mut write, &msg).await {
                                        warn!("Event write failed, client likely disconnected: {}", e);
                                        return Ok(());
                                    }
                                }
                                Err(tokio::sync::broadcast::error::RecvError::Lagged(n)) => {
                                    warn!("Event subscriber lagged, skipped {} events", n);
                                }
                                Err(tokio::sync::broadcast::error::RecvError::Closed) => {
                                    return Ok(());
                                }
                            }
                        }
                        incoming = protocol::read_frame::<_, ClientMessage>(&mut read) => {
                            match incoming? {
                                Some(ClientMessage::PublishEvent { event }) => {
                                    state.event_bus.emit(event);
                                }
                                Some(_) => {
                                    // Unexpected message type in subscribe mode
                                    warn!("Unexpected message in subscribe mode");
                                }
                                None => {
                                    // Client disconnected
                                    return Ok(());
                                }
                            }
                        }
                    }
                }
            }

            ClientMessage::PublishEvent { event } => {
                state.event_bus.emit(event);
            }
        }
    }
}

/// Handle an MCP JSON-RPC request by delegating to the engine (legacy path).
///
/// This is the old request/response approach where each JSON-RPC message
/// was wrapped in a ClientMessage frame. Kept for backward compatibility
/// but new connections should use McpSession for raw MCP transport.
async fn handle_mcp_request(
    _state: &DaemonState,
    payload: serde_json::Value,
) -> DaemonMessage {
    // Echo back the payload - legacy path, not actively used
    DaemonMessage::McpResponse { payload }
}
