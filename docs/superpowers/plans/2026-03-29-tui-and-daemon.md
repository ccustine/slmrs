# slmrs TUI and Persistent Daemon Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add a persistent daemon that centralizes MCP server handling and event broadcasting, plus a ratatui-based terminal UI that becomes the default interface when `slmrs` is run interactively.

**Architecture:** The daemon owns a single MemoryEngine, EventBus, and web dashboard server. MCP shims (spawned by IDEs) forward requests to the daemon over a Unix domain socket. The TUI runs its own MemoryEngine with direct SQLite access (WAL) and connects to the daemon only for real-time event streaming. All clients share one event bus through the daemon.

**Tech Stack:** Rust, ratatui 0.30, crossterm, tokio, axum, Unix domain sockets, launchd/systemd

**Spec:** `docs/superpowers/specs/2026-03-29-tui-and-daemon-design.md`

---

## Phase 1: Daemon Infrastructure

### Task 1: Add new dependencies to Cargo.toml

**Files:**
- Modify: `Cargo.toml`

- [ ] **Step 1: Add ratatui, crossterm, tui-textarea, and atty dependencies**

```toml
# TUI
ratatui = "0.30"
crossterm = "0.28"
tui-textarea = "0.7"

# Terminal detection
atty = "0.2"
```

Add these under the existing dependency sections in `Cargo.toml`. Place the TUI deps after the CLI section and `atty` after the System section.

- [ ] **Step 2: Verify it compiles**

Run: `cargo check`
Expected: Compiles with no errors (just unused dependency warnings)

- [ ] **Step 3: Commit**

```bash
git add Cargo.toml Cargo.lock
git commit -m "Add ratatui, crossterm, tui-textarea, atty dependencies"
```

---

### Task 2: Daemon socket protocol - message framing

**Files:**
- Create: `src/daemon/mod.rs`
- Create: `src/daemon/protocol.rs`
- Modify: `src/lib.rs` (add `pub mod daemon;`)

This task defines the wire protocol used by all daemon socket communication. Messages are length-prefixed JSON frames: 4-byte big-endian length prefix followed by UTF-8 JSON bytes.

- [ ] **Step 1: Create daemon module declaration**

Create `src/daemon/mod.rs`:

```rust
//! Persistent daemon for centralized MCP handling and event broadcasting.
//!
//! The daemon owns a single MemoryEngine and EventBus. MCP shims connect
//! via Unix domain socket to forward requests. The TUI connects for event
//! streaming only. The web dashboard is served over TCP/HTTP.

pub mod protocol;
```

- [ ] **Step 2: Write failing test for message framing**

Create `src/daemon/protocol.rs`:

```rust
//! Length-prefixed JSON frame protocol for Unix domain socket communication.
//!
//! Wire format: [4-byte big-endian length][UTF-8 JSON payload]
//!
//! Used by both MCP shim <-> daemon and TUI <-> daemon connections.

use anyhow::{Context, Result};
use serde::{Deserialize, Serialize};
use tokio::io::{AsyncReadExt, AsyncWriteExt};

/// Messages from clients to the daemon.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "type")]
pub enum ClientMessage {
    /// MCP shim forwarding a JSON-RPC request.
    #[serde(rename = "mcp_request")]
    McpRequest { payload: serde_json::Value },

    /// Subscribe to the event bus stream.
    #[serde(rename = "subscribe")]
    Subscribe,

    /// Publish an event (e.g., TUI reporting its own writes).
    #[serde(rename = "publish_event")]
    PublishEvent { event: crate::server::event_bus::Event },
}

/// Messages from the daemon to clients.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "type")]
pub enum DaemonMessage {
    /// Response to an MCP request.
    #[serde(rename = "mcp_response")]
    McpResponse { payload: serde_json::Value },

    /// An event from the event bus.
    #[serde(rename = "event")]
    Event { event: crate::server::event_bus::Event },

    /// Error response.
    #[serde(rename = "error")]
    Error { message: String },
}

/// Write a length-prefixed JSON frame to an async writer.
pub async fn write_frame<W, T>(writer: &mut W, msg: &T) -> Result<()>
where
    W: AsyncWriteExt + Unpin,
    T: Serialize,
{
    let json = serde_json::to_vec(msg).context("serialize frame")?;
    let len = json.len() as u32;
    writer.write_all(&len.to_be_bytes()).await.context("write length prefix")?;
    writer.write_all(&json).await.context("write payload")?;
    writer.flush().await.context("flush")?;
    Ok(())
}

/// Read a length-prefixed JSON frame from an async reader.
/// Returns None on clean EOF.
pub async fn read_frame<R, T>(reader: &mut R) -> Result<Option<T>>
where
    R: AsyncReadExt + Unpin,
    T: for<'de> Deserialize<'de>,
{
    let mut len_buf = [0u8; 4];
    match reader.read_exact(&mut len_buf).await {
        Ok(_) => {}
        Err(e) if e.kind() == std::io::ErrorKind::UnexpectedEof => return Ok(None),
        Err(e) => return Err(e).context("read length prefix"),
    }
    let len = u32::from_be_bytes(len_buf) as usize;

    // Guard against absurdly large frames (16 MB max)
    if len > 16 * 1024 * 1024 {
        anyhow::bail!("frame too large: {} bytes", len);
    }

    let mut buf = vec![0u8; len];
    reader.read_exact(&mut buf).await.context("read payload")?;
    let msg: T = serde_json::from_slice(&buf).context("deserialize frame")?;
    Ok(Some(msg))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Cursor;

    #[tokio::test]
    async fn test_roundtrip_client_message() {
        let msg = ClientMessage::Subscribe;
        let mut buf = Vec::new();
        write_frame(&mut buf, &msg).await.unwrap();

        let mut cursor = Cursor::new(buf);
        let decoded: Option<ClientMessage> = read_frame(&mut cursor).await.unwrap();
        assert!(decoded.is_some());
        match decoded.unwrap() {
            ClientMessage::Subscribe => {} // correct
            other => panic!("expected Subscribe, got {:?}", other),
        }
    }

    #[tokio::test]
    async fn test_roundtrip_daemon_message() {
        let msg = DaemonMessage::Error {
            message: "test error".to_string(),
        };
        let mut buf = Vec::new();
        write_frame(&mut buf, &msg).await.unwrap();

        let mut cursor = Cursor::new(buf);
        let decoded: Option<DaemonMessage> = read_frame(&mut cursor).await.unwrap();
        assert!(decoded.is_some());
        match decoded.unwrap() {
            DaemonMessage::Error { message } => assert_eq!(message, "test error"),
            other => panic!("expected Error, got {:?}", other),
        }
    }

    #[tokio::test]
    async fn test_eof_returns_none() {
        let mut cursor = Cursor::new(Vec::<u8>::new());
        let result: Option<ClientMessage> = read_frame(&mut cursor).await.unwrap();
        assert!(result.is_none());
    }

    #[tokio::test]
    async fn test_frame_too_large() {
        // Write a length prefix of 32MB
        let mut buf = Vec::new();
        buf.extend_from_slice(&(32 * 1024 * 1024u32).to_be_bytes());
        buf.extend_from_slice(b"{}"); // minimal payload
        let mut cursor = Cursor::new(buf);
        let result: Result<Option<ClientMessage>> = read_frame(&mut cursor).await;
        assert!(result.is_err());
        assert!(result.unwrap_err().to_string().contains("frame too large"));
    }
}
```

- [ ] **Step 3: Register daemon module in lib.rs**

Add `pub mod daemon;` to `src/lib.rs` alongside the other module declarations.

- [ ] **Step 4: Run tests to verify**

Run: `cargo test daemon::protocol`
Expected: All 4 tests pass

- [ ] **Step 5: Commit**

```bash
git add src/daemon/ src/lib.rs
git commit -m "Add daemon socket protocol with length-prefixed JSON framing"
```

---

### Task 3: Daemon client - connecting to the daemon

**Files:**
- Create: `src/daemon/client.rs`
- Modify: `src/daemon/mod.rs` (add `pub mod client;`)

The daemon client is used by both the MCP shim and the TUI to connect to the daemon's Unix domain socket. It handles auto-start if the daemon isn't running.

- [ ] **Step 1: Write the daemon client**

Create `src/daemon/client.rs`:

```rust
//! Client for connecting to the slmrs daemon over Unix domain socket.
//!
//! Used by:
//! - MCP shims: forward MCP JSON-RPC requests/responses
//! - TUI: subscribe to event stream, publish events

use anyhow::{Context, Result};
use std::path::PathBuf;
use tokio::net::UnixStream;
use tokio::io::{ReadHalf, WriteHalf};

use super::protocol::{self, ClientMessage, DaemonMessage};

/// Path to the daemon Unix socket.
pub fn socket_path() -> PathBuf {
    let base = dirs::home_dir().expect("home directory not found");
    base.join(".slmrs").join("daemon.sock")
}

/// Path to the daemon PID file.
pub fn pid_path() -> PathBuf {
    let base = dirs::home_dir().expect("home directory not found");
    base.join(".slmrs").join("daemon.pid")
}

/// Check if the daemon is running by testing the socket.
pub async fn is_daemon_running() -> bool {
    UnixStream::connect(socket_path()).await.is_ok()
}

/// Start the daemon as a background process.
/// Returns Ok once the daemon socket is accepting connections.
pub async fn auto_start_daemon() -> Result<()> {
    use std::process::Command;

    let exe = std::env::current_exe().context("find current executable")?;
    Command::new(&exe)
        .args(["daemon", "start"])
        .stdin(std::process::Stdio::null())
        .stdout(std::process::Stdio::null())
        .stderr(std::process::Stdio::piped())
        .spawn()
        .context("spawn daemon process")?;

    // Wait for socket to appear (up to 2 seconds)
    let sock = socket_path();
    for _ in 0..20 {
        tokio::time::sleep(std::time::Duration::from_millis(100)).await;
        if UnixStream::connect(&sock).await.is_ok() {
            return Ok(());
        }
    }

    anyhow::bail!("daemon did not start within 2 seconds")
}

/// Connect to the daemon, auto-starting if needed.
pub async fn connect() -> Result<DaemonConnection> {
    if !is_daemon_running().await {
        auto_start_daemon().await?;
    }

    let stream = UnixStream::connect(socket_path())
        .await
        .context("connect to daemon socket")?;

    let (read, write) = tokio::io::split(stream);
    Ok(DaemonConnection { read, write })
}

/// A connection to the daemon.
pub struct DaemonConnection {
    read: ReadHalf<UnixStream>,
    write: WriteHalf<UnixStream>,
}

impl DaemonConnection {
    /// Send a message to the daemon.
    pub async fn send(&mut self, msg: &ClientMessage) -> Result<()> {
        protocol::write_frame(&mut self.write, msg).await
    }

    /// Read a message from the daemon. Returns None on disconnect.
    pub async fn recv(&mut self) -> Result<Option<DaemonMessage>> {
        protocol::read_frame(&mut self.read).await
    }

    /// Send a message and wait for a single response.
    pub async fn request(&mut self, msg: &ClientMessage) -> Result<DaemonMessage> {
        self.send(msg).await?;
        self.recv()
            .await?
            .ok_or_else(|| anyhow::anyhow!("daemon disconnected"))
    }

    /// Subscribe to the event bus. After this call, recv() will
    /// yield Event messages as they arrive.
    pub async fn subscribe(&mut self) -> Result<()> {
        self.send(&ClientMessage::Subscribe).await
    }

    /// Publish an event to the daemon's event bus.
    pub async fn publish_event(&mut self, event: crate::server::event_bus::Event) -> Result<()> {
        self.send(&ClientMessage::PublishEvent { event }).await
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_socket_path() {
        let path = socket_path();
        assert!(path.to_string_lossy().contains(".slmrs"));
        assert!(path.to_string_lossy().ends_with("daemon.sock"));
    }

    #[test]
    fn test_pid_path() {
        let path = pid_path();
        assert!(path.to_string_lossy().ends_with("daemon.pid"));
    }
}
```

- [ ] **Step 2: Add client module to daemon/mod.rs**

Add `pub mod client;` to `src/daemon/mod.rs`.

- [ ] **Step 3: Run tests**

Run: `cargo test daemon::client`
Expected: 2 tests pass

- [ ] **Step 4: Commit**

```bash
git add src/daemon/client.rs src/daemon/mod.rs
git commit -m "Add daemon client with auto-start and connection management"
```

---

### Task 4: Daemon socket listener

**Files:**
- Create: `src/daemon/socket.rs`
- Modify: `src/daemon/mod.rs` (add `pub mod socket;`)

The daemon's Unix socket listener accepts connections from MCP shims and TUI clients, dispatching based on the first message received.

- [ ] **Step 1: Write the socket listener**

Create `src/daemon/socket.rs`:

```rust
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
use crate::server::event_bus::{Event, EventBus};

/// Shared daemon state accessible by all connection handlers.
pub struct DaemonState {
    pub engine: tokio::sync::Mutex<MemoryEngine>,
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
/// - McpRequest -> MCP shim, enter request/response loop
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

/// Handle an MCP JSON-RPC request by delegating to the engine.
/// This is a placeholder - Task 6 (mcp_proxy) will implement the full routing.
async fn handle_mcp_request(
    state: &DaemonState,
    payload: serde_json::Value,
) -> DaemonMessage {
    // Forward the JSON-RPC request to the engine
    let engine = state.engine.lock().await;
    // Use the MCP server's tool dispatch logic to handle the request
    // For now, return an error - Task 8 implements the full MCP shim flow
    // where the shim sends requests and the daemon routes them to the engine
    drop(engine);
    DaemonMessage::McpResponse { payload }
}
```

- [ ] **Step 2: Add socket module to daemon/mod.rs**

Add `pub mod socket;` to `src/daemon/mod.rs`.

- [ ] **Step 3: Verify it compiles**

Run: `cargo check`
Expected: Compiles (warning about unused handle_mcp_request is fine)

- [ ] **Step 4: Commit**

```bash
git add src/daemon/socket.rs src/daemon/mod.rs
git commit -m "Add daemon Unix socket listener with MCP and event streaming handlers"
```

---

### Task 5: Daemon entry point and CLI commands

**Files:**
- Create: `src/daemon/server.rs`
- Modify: `src/daemon/mod.rs` (add `pub mod server;`)
- Modify: `src/cli/app.rs` (add Daemon subcommand)
- Modify: `src/main.rs` (dispatch Daemon subcommand)

- [ ] **Step 1: Write the daemon server entry point**

Create `src/daemon/server.rs`:

```rust
//! Daemon server entry point - starts the engine, event bus, socket listener,
//! and web dashboard.

use anyhow::{Context, Result};
use std::sync::Arc;
use tracing::info;

use super::client::{pid_path, socket_path};
use super::socket::DaemonState;
use crate::config::SLMConfig;
use crate::engine::MemoryEngine;
use crate::server::event_bus::EventBus;

/// Start the daemon. This function blocks forever.
pub async fn run_daemon(web_port: u16) -> Result<()> {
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

    let state = Arc::new(DaemonState {
        engine: tokio::sync::Mutex::new(engine),
        event_bus: event_bus.clone(),
    });

    // Start Unix socket listener
    let socket_state = state.clone();
    let socket_handle = tokio::spawn(async move {
        if let Err(e) = super::socket::listen(socket_state).await {
            tracing::error!("Socket listener error: {:#}", e);
        }
    });

    // Start web dashboard on TCP
    let web_state = state.clone();
    let web_handle = tokio::spawn(async move {
        if let Err(e) = crate::server::start_server_with_state(web_state, web_port).await {
            tracing::error!("Web server error: {:#}", e);
        }
    });

    info!("Daemon ready - socket: {}, web: http://localhost:{}",
          socket_path().display(), web_port);

    // Wait for either task to complete (shouldn't happen normally)
    tokio::select! {
        _ = socket_handle => { info!("Socket listener exited"); }
        _ = web_handle => { info!("Web server exited"); }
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

    // Check if process is alive
    unsafe {
        if libc::kill(pid, 0) != 0 {
            // Process is not running, clean up stale files
            let _ = std::fs::remove_file(&pid_file);
            let _ = std::fs::remove_file(socket_path());
            anyhow::bail!("Daemon (pid {}) is not running. Cleaned up stale files.", pid);
        }

        // Send SIGTERM
        if libc::kill(pid, libc::SIGTERM) != 0 {
            anyhow::bail!("Failed to send SIGTERM to daemon (pid {})", pid);
        }
    }

    println!("Sent SIGTERM to daemon (pid {})", pid);

    // Wait briefly and clean up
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
        // Clean up
        let _ = std::fs::remove_file(&pid_file);
        let _ = std::fs::remove_file(&sock);
    }

    Ok(())
}
```

- [ ] **Step 2: Add server module and re-export to daemon/mod.rs**

Update `src/daemon/mod.rs`:

```rust
//! Persistent daemon for centralized MCP handling and event broadcasting.

pub mod client;
pub mod protocol;
pub mod server;
pub mod socket;
```

- [ ] **Step 3: Add Daemon subcommand to CLI**

In `src/cli/app.rs`, add a new variant to the `Command` enum:

```rust
    /// Persistent daemon management
    Daemon {
        /// Action: start, stop, status, install, uninstall, logs
        #[arg(default_value = "status")]
        action: String,

        /// Web dashboard port (for 'start' action)
        #[arg(long, default_value = "8765")]
        port: u16,
    },
```

- [ ] **Step 4: Add Daemon dispatch to main.rs**

In `src/main.rs`, add the Daemon command handling. The `start` action needs an async runtime like MCP does. Add this block right after the MCP block at the top:

```rust
    // Daemon subcommand - async runtime needed for 'start'
    if let Command::Daemon { ref action, port } = cli.command {
        match action.as_str() {
            "start" => {
                let rt = tokio::runtime::Runtime::new().expect("failed to create tokio runtime");
                if let Err(e) = rt.block_on(slmrs::daemon::server::run_daemon(port)) {
                    eprintln!("Daemon error: {:#}", e);
                    process::exit(1);
                }
                return;
            }
            "stop" => {
                if let Err(e) = slmrs::daemon::server::stop_daemon() {
                    eprintln!("Error: {:#}", e);
                    process::exit(1);
                }
                return;
            }
            "status" => {
                if let Err(e) = slmrs::daemon::server::daemon_status() {
                    eprintln!("Error: {:#}", e);
                    process::exit(1);
                }
                return;
            }
            "logs" => {
                let log_path = dirs::home_dir()
                    .expect("home dir")
                    .join(".slmrs/daemon.log");
                if log_path.exists() {
                    // Tail the log file
                    let _ = std::process::Command::new("tail")
                        .args(["-f", "-n", "50"])
                        .arg(&log_path)
                        .status();
                } else {
                    eprintln!("No daemon log found at {}", log_path.display());
                    process::exit(1);
                }
                return;
            }
            other => {
                eprintln!("Unknown daemon action: {}. Use: start, stop, status, install, uninstall, logs", other);
                process::exit(1);
            }
        }
    }
```

Also add the `Command::Daemon { .. } => unreachable!()` to the match at the bottom alongside the MCP unreachable.

- [ ] **Step 5: Add start_server_with_state to server/mod.rs**

The daemon needs to pass its own shared state to the web server instead of creating a new engine. Add this function to `src/server/mod.rs`:

```rust
/// Start the web server using an externally provided DaemonState.
/// Used when the daemon runs the web dashboard.
pub async fn start_server_with_state(
    daemon_state: std::sync::Arc<crate::daemon::socket::DaemonState>,
    port: u16,
) -> anyhow::Result<()> {
    let ws_manager = std::sync::Arc::new(WsManager::new(daemon_state.event_bus.clone()));

    let state = std::sync::Arc::new(AppState {
        engine: std::sync::Arc::new(tokio::sync::Mutex::new(
            // We need to share the engine reference. For now, create a wrapper
            // that locks the daemon's engine.
            // This will be refined in a follow-up task.
        )),
        event_bus: daemon_state.event_bus.clone(),
        ws_manager,
    });

    // ... rest of server setup identical to start_server but using provided state
    todo!("Wire up shared engine - see Task 6")
}
```

Note: This is a stub that will be completed in Task 7 when we refactor the server to accept shared state.

- [ ] **Step 6: Verify it compiles**

Run: `cargo check`
Expected: Compiles (with warnings about the todo! in start_server_with_state)

- [ ] **Step 7: Commit**

```bash
git add src/daemon/ src/cli/app.rs src/main.rs src/server/mod.rs
git commit -m "Add daemon entry point with start, stop, status commands"
```

---

### Task 6: Refactor server/mod.rs to accept shared engine state

**Files:**
- Modify: `src/server/mod.rs`

The current `start_server()` creates its own `MemoryEngine`. Refactor it so the daemon can pass in a shared engine, while the standalone `slmrs dashboard` command still works.

- [ ] **Step 1: Read the current server/mod.rs**

Read the full file to understand the current `start_server` function, `AppState`, and all routes.

- [ ] **Step 2: Refactor AppState to accept an engine from outside**

Change the `start_server` function to accept an optional pre-built engine and event bus. If none provided, it creates its own (backward compat for `slmrs dashboard`):

```rust
pub async fn start_server(port: u16) -> anyhow::Result<()> {
    let config = SLMConfig::load(None)?;
    let mut engine = MemoryEngine::initialize(config)?;
    let event_bus = Arc::new(EventBus::new(None));
    engine.set_event_bus(event_bus.clone());

    start_server_with_engine(
        Arc::new(tokio::sync::Mutex::new(engine)),
        event_bus,
        port,
    ).await
}

pub async fn start_server_with_engine(
    engine: Arc<tokio::sync::Mutex<MemoryEngine>>,
    event_bus: Arc<EventBus>,
    port: u16,
) -> anyhow::Result<()> {
    let ws_manager = Arc::new(WsManager::new(event_bus.clone()));

    let state = Arc::new(AppState {
        engine,
        event_bus,
        ws_manager,
    });

    // ... all the existing route setup and axum::serve code
}
```

- [ ] **Step 3: Update daemon/server.rs to use start_server_with_engine**

Replace the `todo!()` stub in `daemon/server.rs`:

```rust
    let web_handle = tokio::spawn(async move {
        let engine = Arc::new(tokio::sync::Mutex::new(
            // The daemon state's engine needs to be shared.
            // We create a separate reference for the web server.
        ));
        // Actually, share the daemon's engine directly:
        if let Err(e) = crate::server::start_server_with_engine(
            // We need to extract the engine from DaemonState and wrap it
            // in the Arc<tokio::sync::Mutex> the server expects.
            // Since DaemonState already uses tokio::sync::Mutex, we can
            // restructure to share the Arc directly.
        ).await {
            tracing::error!("Web server error: {:#}", e);
        }
    });
```

The key refactor: `DaemonState.engine` should be `Arc<tokio::sync::Mutex<MemoryEngine>>` so both the socket handler and web server share the same Arc.

Update `src/daemon/socket.rs`:

```rust
pub struct DaemonState {
    pub engine: Arc<tokio::sync::Mutex<MemoryEngine>>,
    pub event_bus: Arc<EventBus>,
}
```

Then in `daemon/server.rs`:

```rust
    let engine = Arc::new(tokio::sync::Mutex::new(engine));

    let state = Arc::new(DaemonState {
        engine: engine.clone(),
        event_bus: event_bus.clone(),
    });

    // Web server shares the same engine Arc
    let web_engine = engine.clone();
    let web_event_bus = event_bus.clone();
    let web_handle = tokio::spawn(async move {
        if let Err(e) = crate::server::start_server_with_engine(
            web_engine, web_event_bus, web_port
        ).await {
            tracing::error!("Web server error: {:#}", e);
        }
    });
```

- [ ] **Step 4: Verify both paths compile**

Run: `cargo check`
Expected: No errors

- [ ] **Step 5: Run existing server tests**

Run: `cargo test server`
Expected: All existing tests pass

- [ ] **Step 6: Commit**

```bash
git add src/server/mod.rs src/daemon/server.rs src/daemon/socket.rs
git commit -m "Refactor web server to accept shared engine state for daemon integration"
```

---

### Task 7: Service management - launchd and systemd

**Files:**
- Create: `src/daemon/service.rs`
- Modify: `src/daemon/mod.rs` (add `pub mod service;`)
- Modify: `src/main.rs` (wire up install/uninstall actions)

- [ ] **Step 1: Write service management module**

Create `src/daemon/service.rs`:

```rust
//! Service installation and management for launchd (macOS) and systemd (Linux).

use anyhow::{Context, Result};
use std::path::PathBuf;

/// Install the daemon as a system service.
pub fn install() -> Result<()> {
    #[cfg(target_os = "macos")]
    install_launchd()?;

    #[cfg(target_os = "linux")]
    install_systemd()?;

    #[cfg(not(any(target_os = "macos", target_os = "linux")))]
    anyhow::bail!("Service installation not supported on this OS");

    Ok(())
}

/// Uninstall the daemon service.
pub fn uninstall() -> Result<()> {
    #[cfg(target_os = "macos")]
    uninstall_launchd()?;

    #[cfg(target_os = "linux")]
    uninstall_systemd()?;

    #[cfg(not(any(target_os = "macos", target_os = "linux")))]
    anyhow::bail!("Service uninstallation not supported on this OS");

    Ok(())
}

#[cfg(target_os = "macos")]
fn launchd_plist_path() -> PathBuf {
    let home = dirs::home_dir().expect("home dir");
    home.join("Library/LaunchAgents/com.slmrs.daemon.plist")
}

#[cfg(target_os = "macos")]
fn install_launchd() -> Result<()> {
    let exe = std::env::current_exe().context("find current executable")?;
    let log_dir = dirs::home_dir().expect("home dir").join(".slmrs");
    std::fs::create_dir_all(&log_dir)?;

    let plist = format!(
        r#"<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
    <key>Label</key>
    <string>com.slmrs.daemon</string>
    <key>ProgramArguments</key>
    <array>
        <string>{exe}</string>
        <string>daemon</string>
        <string>start</string>
    </array>
    <key>RunAtLoad</key>
    <true/>
    <key>KeepAlive</key>
    <true/>
    <key>StandardOutPath</key>
    <string>{log_dir}/daemon.log</string>
    <key>StandardErrorPath</key>
    <string>{log_dir}/daemon.log</string>
    <key>EnvironmentVariables</key>
    <dict>
        <key>PATH</key>
        <string>/usr/local/bin:/usr/bin:/bin:/opt/homebrew/bin</string>
    </dict>
</dict>
</plist>"#,
        exe = exe.display(),
        log_dir = log_dir.display(),
    );

    let plist_path = launchd_plist_path();
    if let Some(parent) = plist_path.parent() {
        std::fs::create_dir_all(parent)?;
    }
    std::fs::write(&plist_path, &plist).context("write plist")?;

    // Load the service
    let status = std::process::Command::new("launchctl")
        .args(["load", "-w"])
        .arg(&plist_path)
        .status()
        .context("run launchctl load")?;

    if status.success() {
        println!("Installed launchd service: {}", plist_path.display());
        println!("Daemon will start automatically on login.");
    } else {
        anyhow::bail!("launchctl load failed");
    }

    Ok(())
}

#[cfg(target_os = "macos")]
fn uninstall_launchd() -> Result<()> {
    let plist_path = launchd_plist_path();

    if plist_path.exists() {
        let _ = std::process::Command::new("launchctl")
            .args(["unload", "-w"])
            .arg(&plist_path)
            .status();

        std::fs::remove_file(&plist_path).context("remove plist")?;
        println!("Uninstalled launchd service.");
    } else {
        println!("No launchd service found.");
    }

    Ok(())
}

#[cfg(target_os = "linux")]
fn systemd_unit_path() -> PathBuf {
    let home = dirs::home_dir().expect("home dir");
    home.join(".config/systemd/user/slmrs-daemon.service")
}

#[cfg(target_os = "linux")]
fn install_systemd() -> Result<()> {
    let exe = std::env::current_exe().context("find current executable")?;

    let unit = format!(
        r#"[Unit]
Description=slmrs daemon - SuperLocalMemory persistent server
After=default.target

[Service]
Type=simple
ExecStart={exe} daemon start
Restart=on-failure
RestartSec=5

[Install]
WantedBy=default.target
"#,
        exe = exe.display(),
    );

    let unit_path = systemd_unit_path();
    if let Some(parent) = unit_path.parent() {
        std::fs::create_dir_all(parent)?;
    }
    std::fs::write(&unit_path, &unit).context("write systemd unit")?;

    let reload = std::process::Command::new("systemctl")
        .args(["--user", "daemon-reload"])
        .status()
        .context("systemctl daemon-reload")?;

    if !reload.success() {
        anyhow::bail!("systemctl daemon-reload failed");
    }

    let enable = std::process::Command::new("systemctl")
        .args(["--user", "enable", "--now", "slmrs-daemon"])
        .status()
        .context("systemctl enable")?;

    if enable.success() {
        println!("Installed systemd user service: {}", unit_path.display());
        println!("Daemon will start automatically on login.");
    } else {
        anyhow::bail!("systemctl enable failed");
    }

    Ok(())
}

#[cfg(target_os = "linux")]
fn uninstall_systemd() -> Result<()> {
    let unit_path = systemd_unit_path();

    let _ = std::process::Command::new("systemctl")
        .args(["--user", "disable", "--now", "slmrs-daemon"])
        .status();

    if unit_path.exists() {
        std::fs::remove_file(&unit_path).context("remove unit file")?;
        let _ = std::process::Command::new("systemctl")
            .args(["--user", "daemon-reload"])
            .status();
        println!("Uninstalled systemd user service.");
    } else {
        println!("No systemd service found.");
    }

    Ok(())
}
```

- [ ] **Step 2: Add service module to daemon/mod.rs**

Add `pub mod service;` to `src/daemon/mod.rs`.

- [ ] **Step 3: Wire install/uninstall in main.rs**

Add to the Daemon match in main.rs:

```rust
            "install" => {
                if let Err(e) = slmrs::daemon::service::install() {
                    eprintln!("Error: {:#}", e);
                    process::exit(1);
                }
                return;
            }
            "uninstall" => {
                if let Err(e) = slmrs::daemon::service::uninstall() {
                    eprintln!("Error: {:#}", e);
                    process::exit(1);
                }
                return;
            }
```

- [ ] **Step 4: Verify it compiles**

Run: `cargo check`
Expected: No errors

- [ ] **Step 5: Commit**

```bash
git add src/daemon/service.rs src/daemon/mod.rs src/main.rs
git commit -m "Add launchd and systemd service installation for daemon"
```

---

### Task 8: MCP shim mode

**Files:**
- Modify: `src/mcp/server.rs` (add shim mode)
- Modify: `src/main.rs` (use shim when daemon is available)

This converts `slmrs mcp` from a full engine to a thin proxy that forwards MCP requests to the daemon. Falls back to full engine mode if the daemon isn't running (backward compatibility).

- [ ] **Step 1: Add shim entry point to mcp/server.rs**

Add a new function alongside the existing `run_stdio()`:

```rust
/// Run MCP server in shim mode - forward all requests to the daemon.
pub async fn run_stdio_shim() -> anyhow::Result<()> {
    use crate::daemon::client;
    use crate::daemon::protocol::{ClientMessage, DaemonMessage};
    use tokio::io::{AsyncBufReadExt, AsyncWriteExt, BufReader};

    tracing_subscriber::fmt()
        .with_env_filter(
            tracing_subscriber::EnvFilter::from_default_env()
                .add_directive(tracing::Level::INFO.into()),
        )
        .with_writer(std::io::stderr)
        .init();

    tracing::info!("Starting slmrs MCP shim (forwarding to daemon)");

    let mut conn = client::connect().await?;

    let stdin = tokio::io::stdin();
    let mut stdout = tokio::io::stdout();
    let mut reader = BufReader::new(stdin);
    let mut line = String::new();

    // MCP uses JSON-RPC over stdin/stdout, one JSON object per line
    loop {
        line.clear();
        let bytes_read = reader.read_line(&mut line).await?;
        if bytes_read == 0 {
            break; // EOF - IDE closed the pipe
        }

        let payload: serde_json::Value = match serde_json::from_str(line.trim()) {
            Ok(v) => v,
            Err(e) => {
                tracing::warn!("Invalid JSON from stdin: {}", e);
                continue;
            }
        };

        // Forward to daemon
        let response = conn
            .request(&ClientMessage::McpRequest { payload })
            .await?;

        match response {
            DaemonMessage::McpResponse { payload } => {
                let mut out = serde_json::to_vec(&payload)?;
                out.push(b'\n');
                stdout.write_all(&out).await?;
                stdout.flush().await?;
            }
            DaemonMessage::Error { message } => {
                tracing::error!("Daemon error: {}", message);
                // Send JSON-RPC error back to IDE
                let error_response = serde_json::json!({
                    "jsonrpc": "2.0",
                    "error": {
                        "code": -32000,
                        "message": message,
                    }
                });
                let mut out = serde_json::to_vec(&error_response)?;
                out.push(b'\n');
                stdout.write_all(&out).await?;
                stdout.flush().await?;
            }
            _ => {
                tracing::warn!("Unexpected response from daemon");
            }
        }
    }

    Ok(())
}
```

- [ ] **Step 2: Update main.rs to try shim mode first**

Change the MCP dispatch in main.rs:

```rust
    if matches!(cli.command, Command::Mcp) {
        let rt = tokio::runtime::Runtime::new().expect("failed to create tokio runtime");
        if let Err(e) = rt.block_on(async {
            // Try shim mode first (daemon available)
            if slmrs::daemon::client::is_daemon_running().await {
                tracing::info!("Daemon detected, running in shim mode");
                slmrs::mcp::server::run_stdio_shim().await
            } else {
                // Fallback to full engine mode
                tracing::info!("No daemon detected, running with full engine");
                slmrs::mcp::server::run_stdio().await
            }
        }) {
            eprintln!("MCP server error: {:#}", e);
            process::exit(1);
        }
        return;
    }
```

- [ ] **Step 3: Verify it compiles**

Run: `cargo check`
Expected: No errors

- [ ] **Step 4: Commit**

```bash
git add src/mcp/server.rs src/main.rs
git commit -m "Add MCP shim mode that forwards requests to daemon"
```

---

## Phase 2: TUI

### Task 9: TUI module skeleton and app structure

**Files:**
- Create: `src/tui/mod.rs`
- Create: `src/tui/app.rs`
- Create: `src/tui/theme.rs`
- Modify: `src/lib.rs` (add `pub mod tui;`)

- [ ] **Step 1: Create the TUI module**

Create `src/tui/mod.rs`:

```rust
//! Ratatui-based terminal user interface for slmrs.
//!
//! The TUI runs its own MemoryEngine with direct SQLite access (WAL)
//! and connects to the daemon via Unix domain socket for real-time
//! event streaming.

pub mod app;
pub mod theme;

use anyhow::Result;

/// Entry point for the TUI. Called when `slmrs` is run with no arguments
/// in an interactive terminal.
pub async fn run() -> Result<()> {
    let mut terminal = ratatui::init();
    let result = app::App::new().await?.run(&mut terminal).await;
    ratatui::restore();
    result
}
```

- [ ] **Step 2: Create the theme module**

Create `src/tui/theme.rs`:

```rust
//! GitHub Dark color palette for the TUI.

use ratatui::style::Color;

pub const BG: Color = Color::Rgb(13, 17, 23);           // #0d1117
pub const FG: Color = Color::Rgb(201, 209, 217);        // #c9d1d9
pub const FG_BRIGHT: Color = Color::Rgb(240, 246, 252); // #f0f6fc
pub const BORDER: Color = Color::Rgb(48, 54, 61);       // #30363d
pub const SURFACE: Color = Color::Rgb(22, 27, 34);      // #161b22
pub const SELECTION: Color = Color::Rgb(31, 111, 235);   // #1f6feb
pub const MUTED: Color = Color::Rgb(139, 148, 158);     // #8b949e

pub const BLUE: Color = Color::Rgb(88, 166, 255);       // #58a6ff
pub const GREEN: Color = Color::Rgb(63, 185, 80);       // #3fb950
pub const ORANGE: Color = Color::Rgb(240, 136, 62);     // #f0883e
pub const RED: Color = Color::Rgb(248, 81, 73);         // #f85149
pub const PURPLE: Color = Color::Rgb(188, 140, 255);    // #bc8cff
pub const CYAN: Color = Color::Rgb(121, 192, 255);      // #79c0ff
```

- [ ] **Step 3: Create the App struct**

Create `src/tui/app.rs`:

```rust
//! TUI application state and event loop.

use anyhow::Result;
use ratatui::crossterm::event::{self, Event, KeyCode, KeyEventKind};
use ratatui::{DefaultTerminal, Frame};
use ratatui::layout::{Layout, Constraint};
use ratatui::widgets::{Block, Paragraph};
use ratatui::style::Style;
use std::time::Duration;

use super::theme;
use crate::config::SLMConfig;
use crate::engine::MemoryEngine;
use crate::daemon::client::DaemonConnection;

/// Which sidebar section is active.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Section {
    Memories,
    Knowledge,
    System,
    Learning,
    Compliance,
}

/// Which view is displayed in the main panel.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum ActiveView {
    Recent,
    Recall,
    Search,
    Triage,
    Remember,
    Graph,
    Entities,
    Status,
    Health,
    MathHealth,
    Profiles,
    Mode,
    Settings,
    Patterns,
    Outcomes,
    AuditTrail,
    Lifecycle,
    Export,
}

pub struct App {
    pub engine: MemoryEngine,
    pub daemon_conn: Option<DaemonConnection>,
    pub active_view: ActiveView,
    pub sidebar_index: usize,
    pub should_quit: bool,
}

impl App {
    pub async fn new() -> Result<Self> {
        let config = SLMConfig::load(None)?;
        let engine = MemoryEngine::initialize(config)?;

        // Try to connect to daemon for events (non-fatal if unavailable)
        let daemon_conn = match crate::daemon::client::connect().await {
            Ok(mut conn) => {
                let _ = conn.subscribe().await;
                Some(conn)
            }
            Err(_) => None,
        };

        Ok(Self {
            engine,
            daemon_conn,
            active_view: ActiveView::Recent,
            sidebar_index: 0,
            should_quit: false,
        })
    }

    pub async fn run(&mut self, terminal: &mut DefaultTerminal) -> Result<()> {
        while !self.should_quit {
            terminal.draw(|frame| self.render(frame))?;

            // Poll for keyboard events with a short timeout
            // so we can also check for daemon events
            if event::poll(Duration::from_millis(50))? {
                if let Event::Key(key) = event::read()? {
                    if key.kind == KeyEventKind::Press {
                        self.handle_key(key.code);
                    }
                }
            }

            // Check for daemon events (non-blocking)
            self.poll_daemon_events().await;
        }

        Ok(())
    }

    fn handle_key(&mut self, key: KeyCode) {
        match key {
            KeyCode::Char('q') => self.should_quit = true,
            KeyCode::Char('?') => {} // TODO: help overlay
            _ => {}
        }
    }

    async fn poll_daemon_events(&mut self) {
        // Will be implemented when views are added
    }

    fn render(&self, frame: &mut Frame) {
        let [header, body, footer] = Layout::vertical([
            Constraint::Length(1),
            Constraint::Fill(1),
            Constraint::Length(1),
        ]).areas(frame.area());

        let [sidebar, main] = Layout::horizontal([
            Constraint::Length(26),
            Constraint::Fill(1),
        ]).areas(body);

        // Header
        let header_text = Paragraph::new(" slmrs ")
            .style(Style::new().fg(theme::BG).bg(theme::BLUE));
        frame.render_widget(header_text, header);

        // Sidebar placeholder
        let sidebar_block = Block::bordered()
            .border_style(Style::new().fg(theme::BORDER))
            .style(Style::new().bg(theme::BG));
        frame.render_widget(sidebar_block, sidebar);

        // Main panel placeholder
        let main_block = Block::bordered()
            .border_style(Style::new().fg(theme::BORDER))
            .style(Style::new().bg(theme::BG));
        frame.render_widget(main_block, main);

        // Status bar
        let daemon_status = if self.daemon_conn.is_some() { "● daemon" } else { "○ daemon" };
        let status = format!(
            " Mode: {} | Profile: {} | {} ",
            self.engine.config.mode,
            self.engine.profile_id,
            daemon_status,
        );
        let status_bar = Paragraph::new(status)
            .style(Style::new().fg(theme::MUTED).bg(theme::SURFACE));
        frame.render_widget(status_bar, footer);
    }
}
```

- [ ] **Step 4: Register TUI module in lib.rs**

Add `pub mod tui;` to `src/lib.rs`.

- [ ] **Step 5: Verify it compiles**

Run: `cargo check`
Expected: No errors

- [ ] **Step 6: Commit**

```bash
git add src/tui/ src/lib.rs
git commit -m "Add TUI module skeleton with app structure and GitHub Dark theme"
```

---

### Task 10: Interactive terminal detection and TUI launch

**Files:**
- Modify: `src/cli/app.rs` (make Command optional)
- Modify: `src/main.rs` (detect interactive terminal, launch TUI)

- [ ] **Step 1: Make the subcommand optional in clap**

In `src/cli/app.rs`, change the `command` field to be optional so `slmrs` with no args doesn't error:

```rust
#[derive(Debug, Parser)]
#[command(
    name = "slm",
    about = "SuperLocalMemory V3 - AI agent memory with mathematical foundations",
    version = VERSION.as_str(),
    after_help = HELP_EPILOG,
)]
pub struct SlmCli {
    /// Output structured JSON (agent-native)
    #[arg(long, global = true)]
    pub json: bool,

    /// Override the active profile
    #[arg(long, global = true)]
    pub profile: Option<String>,

    #[command(subcommand)]
    pub command: Option<Command>,
}
```

- [ ] **Step 2: Update main.rs to handle no-args case**

At the top of main(), after parsing, add the interactive terminal check:

```rust
fn main() {
    let cli = SlmCli::parse();

    // No subcommand: launch TUI if interactive, print help otherwise
    if cli.command.is_none() {
        if atty::is(atty::Stream::Stdout) {
            let rt = tokio::runtime::Runtime::new().expect("failed to create tokio runtime");
            if let Err(e) = rt.block_on(slmrs::tui::run()) {
                eprintln!("TUI error: {:#}", e);
                process::exit(1);
            }
        } else {
            // Non-interactive: print help
            use clap::CommandFactory;
            SlmCli::command().print_help().unwrap();
        }
        return;
    }

    let command = cli.command.unwrap();
    // ... rest of the existing dispatch, but now using `command` instead of `cli.command`
```

Update all the `cli.command` references in the match to use `command` instead. Also update the MCP and Daemon early-return blocks to use `command`.

- [ ] **Step 3: Run a quick smoke test**

Run: `cargo build && echo "test" | ./target/debug/slmrs`
Expected: Prints help text (non-interactive pipe). Do NOT run `./target/debug/slmrs` directly in this step as it would launch the TUI.

- [ ] **Step 4: Commit**

```bash
git add src/cli/app.rs src/main.rs
git commit -m "Launch TUI on interactive terminal when no subcommand given"
```

---

### Task 11: Sidebar tree widget

**Files:**
- Create: `src/tui/sidebar.rs`
- Modify: `src/tui/mod.rs` (add `pub mod sidebar;`)
- Modify: `src/tui/app.rs` (integrate sidebar)

- [ ] **Step 1: Write the sidebar tree widget**

Create `src/tui/sidebar.rs`:

```rust
//! Collapsible tree sidebar for navigating TUI views.

use ratatui::buffer::Buffer;
use ratatui::layout::Rect;
use ratatui::style::{Modifier, Style};
use ratatui::text::{Line, Span};
use ratatui::widgets::{Block, List, ListItem, ListState, StatefulWidget, Widget};

use super::app::ActiveView;
use super::theme;

/// A section in the sidebar tree.
pub struct SidebarSection {
    pub name: &'static str,
    pub expanded: bool,
    pub items: Vec<SidebarItem>,
}

pub struct SidebarItem {
    pub label: &'static str,
    pub view: ActiveView,
}

/// The sidebar tree state.
pub struct Sidebar {
    pub sections: Vec<SidebarSection>,
    pub list_state: ListState,
    /// Flattened index of all visible items (sections + expanded items)
    flat_items: Vec<FlatItem>,
}

#[derive(Clone)]
enum FlatItem {
    Section(usize),            // index into sections
    Item(usize, usize),       // section index, item index
}

impl Sidebar {
    pub fn new() -> Self {
        let sections = vec![
            SidebarSection {
                name: "Memories",
                expanded: true,
                items: vec![
                    SidebarItem { label: "Recent", view: ActiveView::Recent },
                    SidebarItem { label: "Recall", view: ActiveView::Recall },
                    SidebarItem { label: "Search", view: ActiveView::Search },
                    SidebarItem { label: "Triage", view: ActiveView::Triage },
                    SidebarItem { label: "Remember", view: ActiveView::Remember },
                ],
            },
            SidebarSection {
                name: "Knowledge",
                expanded: false,
                items: vec![
                    SidebarItem { label: "Graph", view: ActiveView::Graph },
                    SidebarItem { label: "Entities", view: ActiveView::Entities },
                ],
            },
            SidebarSection {
                name: "System",
                expanded: false,
                items: vec![
                    SidebarItem { label: "Status", view: ActiveView::Status },
                    SidebarItem { label: "Health", view: ActiveView::Health },
                    SidebarItem { label: "Math Health", view: ActiveView::MathHealth },
                    SidebarItem { label: "Profiles", view: ActiveView::Profiles },
                    SidebarItem { label: "Mode", view: ActiveView::Mode },
                    SidebarItem { label: "Settings", view: ActiveView::Settings },
                ],
            },
            SidebarSection {
                name: "Learning",
                expanded: false,
                items: vec![
                    SidebarItem { label: "Patterns", view: ActiveView::Patterns },
                    SidebarItem { label: "Outcomes", view: ActiveView::Outcomes },
                ],
            },
            SidebarSection {
                name: "Compliance",
                expanded: false,
                items: vec![
                    SidebarItem { label: "Audit Trail", view: ActiveView::AuditTrail },
                    SidebarItem { label: "Lifecycle", view: ActiveView::Lifecycle },
                    SidebarItem { label: "Export", view: ActiveView::Export },
                ],
            },
        ];

        let mut sidebar = Self {
            sections,
            list_state: ListState::default(),
            flat_items: Vec::new(),
        };
        sidebar.rebuild_flat();
        sidebar.list_state.select(Some(0));
        sidebar
    }

    /// Rebuild the flat list of visible items.
    fn rebuild_flat(&mut self) {
        self.flat_items.clear();
        for (si, section) in self.sections.iter().enumerate() {
            self.flat_items.push(FlatItem::Section(si));
            if section.expanded {
                for (ii, _item) in section.items.iter().enumerate() {
                    self.flat_items.push(FlatItem::Item(si, ii));
                }
            }
        }
    }

    /// Move selection down.
    pub fn next(&mut self) {
        let total = self.flat_items.len();
        if total == 0 { return; }
        let i = self.list_state.selected().unwrap_or(0);
        self.list_state.select(Some((i + 1) % total));
    }

    /// Move selection up.
    pub fn previous(&mut self) {
        let total = self.flat_items.len();
        if total == 0 { return; }
        let i = self.list_state.selected().unwrap_or(0);
        self.list_state.select(Some(if i == 0 { total - 1 } else { i - 1 }));
    }

    /// Toggle expand/collapse on a section, or return the ActiveView for an item.
    pub fn select(&mut self) -> Option<ActiveView> {
        let idx = self.list_state.selected()?;
        let flat = self.flat_items.get(idx)?.clone();

        match flat {
            FlatItem::Section(si) => {
                self.sections[si].expanded = !self.sections[si].expanded;
                self.rebuild_flat();
                None
            }
            FlatItem::Item(si, ii) => {
                Some(self.sections[si].items[ii].view)
            }
        }
    }

    /// Expand the selected section (or parent section of selected item).
    pub fn expand(&mut self) {
        if let Some(idx) = self.list_state.selected() {
            if let Some(flat) = self.flat_items.get(idx) {
                let si = match flat {
                    FlatItem::Section(si) => *si,
                    FlatItem::Item(si, _) => *si,
                };
                if !self.sections[si].expanded {
                    self.sections[si].expanded = true;
                    self.rebuild_flat();
                }
            }
        }
    }

    /// Collapse the selected section (or parent section of selected item).
    pub fn collapse(&mut self) {
        if let Some(idx) = self.list_state.selected() {
            if let Some(flat) = self.flat_items.get(idx) {
                let si = match flat {
                    FlatItem::Section(si) => *si,
                    FlatItem::Item(si, _) => *si,
                };
                if self.sections[si].expanded {
                    self.sections[si].expanded = false;
                    self.rebuild_flat();
                    // Move selection to the section header
                    for (i, item) in self.flat_items.iter().enumerate() {
                        if matches!(item, FlatItem::Section(s) if *s == si) {
                            self.list_state.select(Some(i));
                            break;
                        }
                    }
                }
            }
        }
    }

    /// Jump to section by number (1-5).
    pub fn jump_to_section(&mut self, num: usize) {
        if num == 0 || num > self.sections.len() { return; }
        let target_si = num - 1;
        for (i, item) in self.flat_items.iter().enumerate() {
            if matches!(item, FlatItem::Section(s) if *s == target_si) {
                self.list_state.select(Some(i));
                return;
            }
        }
    }

    /// Get the currently selected ActiveView (if an item is selected).
    pub fn selected_view(&self) -> Option<ActiveView> {
        let idx = self.list_state.selected()?;
        match self.flat_items.get(idx)? {
            FlatItem::Item(si, ii) => Some(self.sections[*si].items[*ii].view),
            FlatItem::Section(_) => None,
        }
    }

    /// Render the sidebar.
    pub fn render(&mut self, frame: &mut ratatui::Frame, area: Rect, active_view: ActiveView) {
        let items: Vec<ListItem> = self.flat_items.iter().map(|flat| {
            match flat {
                FlatItem::Section(si) => {
                    let section = &self.sections[*si];
                    let arrow = if section.expanded { "▼" } else { "▶" };
                    let line = Line::from(vec![
                        Span::styled(
                            format!(" {} {}", arrow, section.name),
                            Style::new().fg(theme::BLUE).add_modifier(Modifier::BOLD),
                        ),
                    ]);
                    ListItem::new(line)
                }
                FlatItem::Item(si, ii) => {
                    let item = &self.sections[*si].items[*ii];
                    let is_active = item.view == active_view;
                    let style = if is_active {
                        Style::new().fg(theme::FG_BRIGHT).bg(theme::SELECTION)
                    } else {
                        Style::new().fg(theme::FG)
                    };
                    let line = Line::from(vec![
                        Span::styled(format!("   {}", item.label), style),
                    ]);
                    ListItem::new(line)
                }
            }
        }).collect();

        let list = List::new(items)
            .block(Block::default().style(Style::new().bg(theme::BG)))
            .highlight_style(Style::new().add_modifier(Modifier::REVERSED));

        frame.render_stateful_widget(list, area, &mut self.list_state);
    }
}
```

- [ ] **Step 2: Integrate sidebar into app.rs**

Replace the sidebar placeholder in `app.rs`:
- Add `sidebar: Sidebar` field to `App`
- Initialize with `Sidebar::new()` in `App::new()`
- In `handle_key`, add: `j`/`k` for next/prev, `Enter` for select, `h`/`l` for collapse/expand, `1-5` for jump
- In `render`, call `self.sidebar.render(frame, sidebar_area, self.active_view)`

Update the `handle_key` method:

```rust
    fn handle_key(&mut self, key: KeyCode) {
        match key {
            KeyCode::Char('q') => self.should_quit = true,
            KeyCode::Char('j') | KeyCode::Down => self.sidebar.next(),
            KeyCode::Char('k') | KeyCode::Up => self.sidebar.previous(),
            KeyCode::Enter => {
                if let Some(view) = self.sidebar.select() {
                    self.active_view = view;
                }
            }
            KeyCode::Char('l') | KeyCode::Right => self.sidebar.expand(),
            KeyCode::Char('h') | KeyCode::Left => self.sidebar.collapse(),
            KeyCode::Char(c) if c.is_ascii_digit() => {
                let num = c.to_digit(10).unwrap() as usize;
                if num >= 1 && num <= 5 {
                    self.sidebar.jump_to_section(num);
                }
            }
            _ => {}
        }
    }
```

- [ ] **Step 3: Add sidebar module to tui/mod.rs**

Add `pub mod sidebar;` to `src/tui/mod.rs`.

- [ ] **Step 4: Verify it compiles**

Run: `cargo check`
Expected: No errors

- [ ] **Step 5: Commit**

```bash
git add src/tui/sidebar.rs src/tui/mod.rs src/tui/app.rs
git commit -m "Add collapsible sidebar tree widget with keyboard navigation"
```

---

### Task 12: Status bar widget

**Files:**
- Create: `src/tui/status_bar.rs`
- Modify: `src/tui/mod.rs` (add `pub mod status_bar;`)
- Modify: `src/tui/app.rs` (use status bar)

- [ ] **Step 1: Write the status bar**

Create `src/tui/status_bar.rs`:

```rust
//! Bottom status bar showing mode, profile, fact count, daemon status.

use ratatui::layout::Rect;
use ratatui::style::Style;
use ratatui::text::{Line, Span};
use ratatui::widgets::Paragraph;

use super::theme;
use crate::models::Mode;

pub struct StatusBarData {
    pub mode: Mode,
    pub profile: String,
    pub fact_count: i64,
    pub daemon_connected: bool,
    pub pending_events: usize,
}

pub fn render(frame: &mut ratatui::Frame, area: Rect, data: &StatusBarData) {
    let mode_str = match data.mode {
        Mode::A => "A",
        Mode::B => "B",
        Mode::C => "C",
    };

    let daemon_indicator = if data.daemon_connected {
        Span::styled(" ● daemon ", Style::new().fg(theme::GREEN).bg(theme::SURFACE))
    } else {
        Span::styled(" ○ daemon ", Style::new().fg(theme::MUTED).bg(theme::SURFACE))
    };

    let line = Line::from(vec![
        Span::styled(
            format!(" Mode: {} ", mode_str),
            Style::new().fg(theme::MUTED).bg(theme::SURFACE),
        ),
        Span::styled(
            format!(" Profile: {} ", data.profile),
            Style::new().fg(theme::MUTED).bg(theme::SURFACE),
        ),
        Span::styled(
            format!(" {} facts ", data.fact_count),
            Style::new().fg(theme::MUTED).bg(theme::SURFACE),
        ),
        daemon_indicator,
        Span::styled(
            format!(" {} events ", data.pending_events),
            Style::new().fg(theme::MUTED).bg(theme::SURFACE),
        ),
        Span::styled(
            " ?: help  /: cmd ",
            Style::new().fg(theme::MUTED).bg(theme::SURFACE),
        ),
    ]);

    let bar = Paragraph::new(line).style(Style::new().bg(theme::SURFACE));
    frame.render_widget(bar, area);
}
```

- [ ] **Step 2: Integrate into app.rs render method**

Replace the inline status bar in `app.rs` with:

```rust
    let fact_count = self.engine.db.count_facts(&self.engine.profile_id).unwrap_or(0);
    status_bar::render(frame, footer, &status_bar::StatusBarData {
        mode: self.engine.config.mode.clone(),
        profile: self.engine.profile_id.clone(),
        fact_count,
        daemon_connected: self.daemon_conn.is_some(),
        pending_events: 0,
    });
```

- [ ] **Step 3: Add module declaration and verify**

Add `pub mod status_bar;` to `src/tui/mod.rs`.

Run: `cargo check`
Expected: No errors

- [ ] **Step 4: Commit**

```bash
git add src/tui/status_bar.rs src/tui/mod.rs src/tui/app.rs
git commit -m "Add TUI status bar with mode, profile, facts, daemon indicator"
```

---

### Task 13: Recall view - the primary view

**Files:**
- Create: `src/tui/views/mod.rs`
- Create: `src/tui/views/recall.rs`
- Create: `src/tui/widgets/mod.rs`
- Create: `src/tui/widgets/detail_pane.rs`
- Modify: `src/tui/mod.rs` (add view and widget modules)
- Modify: `src/tui/app.rs` (render recall view)

This is the most important view. It includes a query input, results list with channel scores, and a detail pane.

- [ ] **Step 1: Create views and widgets module declarations**

Create `src/tui/views/mod.rs`:

```rust
pub mod recall;
```

Create `src/tui/widgets/mod.rs`:

```rust
pub mod detail_pane;
```

Add to `src/tui/mod.rs`:

```rust
pub mod views;
pub mod widgets;
```

- [ ] **Step 2: Write the detail pane widget**

Create `src/tui/widgets/detail_pane.rs`:

```rust
//! Reusable memory detail display widget.
//! Shows full content, metadata, entities, timestamps for a selected AtomicFact.

use ratatui::layout::{Constraint, Layout, Rect};
use ratatui::style::{Modifier, Style};
use ratatui::text::{Line, Span};
use ratatui::widgets::{Block, Paragraph, Wrap};

use crate::models::{AtomicFact, MemoryLifecycle};
use crate::tui::theme;

pub fn render(frame: &mut ratatui::Frame, area: Rect, fact: &AtomicFact) {
    let [content_area, meta_area, action_area] = Layout::vertical([
        Constraint::Fill(1),
        Constraint::Length(4),
        Constraint::Length(1),
    ]).areas(area);

    // Content
    let content = Paragraph::new(fact.content.as_str())
        .style(Style::new().fg(theme::FG_BRIGHT))
        .wrap(Wrap { trim: false })
        .block(Block::default());
    frame.render_widget(content, content_area);

    // Metadata
    let lifecycle_color = match fact.lifecycle {
        MemoryLifecycle::Active => theme::GREEN,
        MemoryLifecycle::Warm => theme::ORANGE,
        MemoryLifecycle::Cold => theme::CYAN,
        MemoryLifecycle::Archived => theme::MUTED,
    };

    let entities_str = if fact.canonical_entities.is_empty() {
        fact.entities.join(" ")
    } else {
        fact.canonical_entities.join(" ")
    };

    let meta_lines = vec![
        Line::from(vec![
            Span::styled("Entities: ", Style::new().fg(theme::MUTED)),
            Span::styled(&entities_str, Style::new().fg(theme::PURPLE)),
        ]),
        Line::from(vec![
            Span::styled("Lifecycle: ", Style::new().fg(theme::MUTED)),
            Span::styled(format!("{:?}", fact.lifecycle), Style::new().fg(lifecycle_color)),
            Span::styled("  Importance: ", Style::new().fg(theme::MUTED)),
            Span::styled(format!("{:.1}", fact.importance), Style::new().fg(theme::ORANGE)),
            Span::styled("  Confidence: ", Style::new().fg(theme::MUTED)),
            Span::styled(format!("{:.2}", fact.confidence), Style::new().fg(theme::CYAN)),
        ]),
        Line::from(vec![
            Span::styled("ID: ", Style::new().fg(theme::MUTED)),
            Span::styled(&fact.fact_id, Style::new().fg(theme::FG)),
            Span::styled("  Type: ", Style::new().fg(theme::MUTED)),
            Span::styled(format!("{:?}", fact.fact_type), Style::new().fg(theme::FG)),
            Span::styled("  ", Style::new()),
            Span::styled(&fact.created_at, Style::new().fg(theme::MUTED)),
        ]),
    ];

    let meta = Paragraph::new(meta_lines);
    frame.render_widget(meta, meta_area);

    // Action hints
    let actions = Line::from(vec![
        Span::styled("[e]", Style::new().fg(theme::CYAN)),
        Span::styled("dit  ", Style::new().fg(theme::MUTED)),
        Span::styled("[d]", Style::new().fg(theme::RED)),
        Span::styled("elete  ", Style::new().fg(theme::MUTED)),
        Span::styled("[f]", Style::new().fg(theme::GREEN)),
        Span::styled("eedback  ", Style::new().fg(theme::MUTED)),
        Span::styled("[o]", Style::new().fg(theme::ORANGE)),
        Span::styled("utcome  ", Style::new().fg(theme::MUTED)),
        Span::styled("[y]", Style::new().fg(theme::PURPLE)),
        Span::styled("ank", Style::new().fg(theme::MUTED)),
    ]);
    let action_bar = Paragraph::new(actions);
    frame.render_widget(action_bar, action_area);
}
```

- [ ] **Step 3: Write the recall view**

Create `src/tui/views/recall.rs`:

```rust
//! Recall view - semantic search with 4-channel retrieval.
//! Query input at top, results list with channel scores, detail pane below.

use ratatui::layout::{Constraint, Layout, Rect};
use ratatui::style::{Modifier, Style};
use ratatui::text::{Line, Span};
use ratatui::widgets::{Block, List, ListItem, ListState, Paragraph};

use crate::engine::MemoryEngine;
use crate::models::RetrievalResult;
use crate::tui::theme;
use crate::tui::widgets::detail_pane;

pub struct RecallView {
    pub query: String,
    pub results: Vec<RetrievalResult>,
    pub list_state: ListState,
    pub input_focused: bool,
    pub trace_mode: bool,
}

impl RecallView {
    pub fn new() -> Self {
        Self {
            query: String::new(),
            results: Vec::new(),
            list_state: ListState::default(),
            input_focused: false,
            trace_mode: false,
        }
    }

    pub fn handle_key(&mut self, key: ratatui::crossterm::event::KeyCode, engine: &MemoryEngine) {
        use ratatui::crossterm::event::KeyCode;

        if self.input_focused {
            match key {
                KeyCode::Esc => self.input_focused = false,
                KeyCode::Enter => {
                    self.input_focused = false;
                    self.execute_query(engine);
                }
                KeyCode::Char(c) => self.query.push(c),
                KeyCode::Backspace => { self.query.pop(); }
                _ => {}
            }
            return;
        }

        match key {
            KeyCode::Char('i') => self.input_focused = true,
            KeyCode::Char('j') | KeyCode::Down => self.next_result(),
            KeyCode::Char('k') | KeyCode::Up => self.prev_result(),
            KeyCode::Char('t') => self.trace_mode = !self.trace_mode,
            _ => {}
        }
    }

    fn execute_query(&mut self, engine: &MemoryEngine) {
        if self.query.is_empty() { return; }

        // Run recall synchronously using a tokio runtime
        // (The TUI event loop is async, but engine.recall is also async)
        let rt = tokio::runtime::Handle::current();
        match rt.block_on(engine.recall(&self.query, 10)) {
            Ok(result) => {
                self.results = result.response.results;
                if !self.results.is_empty() {
                    self.list_state.select(Some(0));
                }
            }
            Err(e) => {
                tracing::error!("Recall error: {}", e);
                self.results.clear();
            }
        }
    }

    fn next_result(&mut self) {
        if self.results.is_empty() { return; }
        let i = self.list_state.selected().unwrap_or(0);
        self.list_state.select(Some((i + 1) % self.results.len()));
    }

    fn prev_result(&mut self) {
        if self.results.is_empty() { return; }
        let i = self.list_state.selected().unwrap_or(0);
        self.list_state.select(Some(if i == 0 { self.results.len() - 1 } else { i - 1 }));
    }

    pub fn render(&mut self, frame: &mut ratatui::Frame, area: Rect) {
        let [query_area, results_area, detail_area] = Layout::vertical([
            Constraint::Length(3),
            Constraint::Percentage(40),
            Constraint::Fill(1),
        ]).areas(area);

        // Query input
        let input_style = if self.input_focused {
            Style::new().fg(theme::FG_BRIGHT)
        } else {
            Style::new().fg(theme::MUTED)
        };
        let cursor_hint = if self.input_focused { "_ " } else { "" };
        let input_text = if self.query.is_empty() && !self.input_focused {
            "Press 'i' to search...".to_string()
        } else {
            format!("{}{}", self.query, cursor_hint)
        };
        let input = Paragraph::new(input_text)
            .style(input_style)
            .block(
                Block::bordered()
                    .title("Recall")
                    .border_style(Style::new().fg(if self.input_focused { theme::BLUE } else { theme::BORDER }))
            );
        frame.render_widget(input, query_area);

        // Results list
        let items: Vec<ListItem> = self.results.iter().enumerate().map(|(i, r)| {
            let semantic = r.channel_scores.get("semantic").copied().unwrap_or(0.0);
            let bm25 = r.channel_scores.get("bm25").copied().unwrap_or(0.0);
            let graph = r.channel_scores.get("entity_graph").copied().unwrap_or(0.0);
            let temporal = r.channel_scores.get("temporal").copied().unwrap_or(0.0);

            let score_color = |v: f64| if v >= 0.7 { theme::GREEN } else { theme::CYAN };

            let mut spans = vec![
                Span::styled(format!("{}. ", i + 1), Style::new().fg(theme::GREEN)),
                Span::styled(
                    truncate(&r.fact.content, 60),
                    Style::new().fg(theme::FG_BRIGHT),
                ),
            ];

            let score_line = Line::from(vec![
                Span::styled("   sem:", Style::new().fg(theme::MUTED)),
                Span::styled(format!("{:.2}", semantic), Style::new().fg(score_color(semantic))),
                Span::styled(" bm25:", Style::new().fg(theme::MUTED)),
                Span::styled(format!("{:.2}", bm25), Style::new().fg(score_color(bm25))),
                Span::styled(" graph:", Style::new().fg(theme::MUTED)),
                Span::styled(format!("{:.2}", graph), Style::new().fg(score_color(graph))),
                Span::styled(" temp:", Style::new().fg(theme::MUTED)),
                Span::styled(format!("{:.2}", temporal), Style::new().fg(score_color(temporal))),
            ]);

            ListItem::new(vec![
                Line::from(spans),
                score_line,
            ])
        }).collect();

        let list = List::new(items)
            .block(Block::bordered().border_style(Style::new().fg(theme::BORDER)))
            .highlight_style(Style::new().bg(theme::SURFACE).add_modifier(Modifier::BOLD));

        frame.render_stateful_widget(list, results_area, &mut self.list_state);

        // Detail pane
        if let Some(idx) = self.list_state.selected() {
            if let Some(result) = self.results.get(idx) {
                let detail_block = Block::bordered()
                    .title("Detail")
                    .border_style(Style::new().fg(theme::BORDER));
                let inner = detail_block.inner(detail_area);
                frame.render_widget(detail_block, detail_area);
                detail_pane::render(frame, inner, &result.fact);
            }
        }
    }
}

fn truncate(s: &str, max: usize) -> String {
    if s.len() <= max {
        s.to_string()
    } else {
        format!("{}...", &s[..max - 3])
    }
}
```

- [ ] **Step 4: Integrate recall view into app.rs**

Add `recall_view: views::recall::RecallView` to the `App` struct. Initialize in `new()`. In `handle_key`, when `active_view == ActiveView::Recall`, delegate to `self.recall_view.handle_key()`. In `render`, when `active_view == ActiveView::Recall`, call `self.recall_view.render(frame, main_area)`.

- [ ] **Step 5: Verify it compiles**

Run: `cargo check`
Expected: No errors

- [ ] **Step 6: Commit**

```bash
git add src/tui/views/ src/tui/widgets/ src/tui/mod.rs src/tui/app.rs
git commit -m "Add recall view with query input, results list, and detail pane"
```

---

### Task 14: Recent view

**Files:**
- Create: `src/tui/views/recent.rs`
- Modify: `src/tui/views/mod.rs` (add `pub mod recent;`)
- Modify: `src/tui/app.rs` (integrate recent view)

- [ ] **Step 1: Write the recent view**

Create `src/tui/views/recent.rs`. This is simpler than recall - it loads facts from `engine.db.get_facts_by_profile()` and displays them in a list with the same detail pane. Key differences from recall:
- No query input
- Loads on view switch (and on live events)
- `R` to refresh

```rust
//! Recent memories view - chronological list with detail pane.

use ratatui::layout::{Constraint, Layout, Rect};
use ratatui::style::{Modifier, Style};
use ratatui::text::{Line, Span};
use ratatui::widgets::{Block, List, ListItem, ListState, Paragraph};

use crate::engine::MemoryEngine;
use crate::models::AtomicFact;
use crate::tui::theme;
use crate::tui::widgets::detail_pane;

pub struct RecentView {
    pub facts: Vec<AtomicFact>,
    pub list_state: ListState,
}

impl RecentView {
    pub fn new() -> Self {
        Self {
            facts: Vec::new(),
            list_state: ListState::default(),
        }
    }

    pub fn load(&mut self, engine: &MemoryEngine) {
        match engine.db.get_facts_by_profile(&engine.profile_id, 50) {
            Ok(facts) => {
                self.facts = facts;
                if !self.facts.is_empty() && self.list_state.selected().is_none() {
                    self.list_state.select(Some(0));
                }
            }
            Err(e) => tracing::error!("Failed to load recent facts: {}", e),
        }
    }

    pub fn handle_key(&mut self, key: ratatui::crossterm::event::KeyCode, engine: &MemoryEngine) {
        use ratatui::crossterm::event::KeyCode;
        match key {
            KeyCode::Char('j') | KeyCode::Down => self.next(),
            KeyCode::Char('k') | KeyCode::Up => self.prev(),
            KeyCode::Char('R') => self.load(engine),
            _ => {}
        }
    }

    fn next(&mut self) {
        if self.facts.is_empty() { return; }
        let i = self.list_state.selected().unwrap_or(0);
        self.list_state.select(Some((i + 1) % self.facts.len()));
    }

    fn prev(&mut self) {
        if self.facts.is_empty() { return; }
        let i = self.list_state.selected().unwrap_or(0);
        self.list_state.select(Some(if i == 0 { self.facts.len() - 1 } else { i - 1 }));
    }

    pub fn render(&mut self, frame: &mut ratatui::Frame, area: Rect) {
        let [list_area, detail_area] = Layout::vertical([
            Constraint::Percentage(50),
            Constraint::Fill(1),
        ]).areas(area);

        // Fact list
        let items: Vec<ListItem> = self.facts.iter().enumerate().map(|(i, fact)| {
            let content_preview = if fact.content.len() > 70 {
                format!("{}...", &fact.content[..67])
            } else {
                fact.content.clone()
            };

            ListItem::new(vec![
                Line::from(vec![
                    Span::styled(format!("{}. ", i + 1), Style::new().fg(theme::GREEN)),
                    Span::styled(content_preview, Style::new().fg(theme::FG_BRIGHT)),
                ]),
                Line::from(vec![
                    Span::styled(
                        format!("   {:?} | {} | {}", fact.fact_type, fact.lifecycle, fact.created_at),
                        Style::new().fg(theme::MUTED),
                    ),
                ]),
            ])
        }).collect();

        let list = List::new(items)
            .block(
                Block::bordered()
                    .title("Recent Memories")
                    .border_style(Style::new().fg(theme::BORDER))
            )
            .highlight_style(Style::new().bg(theme::SURFACE).add_modifier(Modifier::BOLD));

        frame.render_stateful_widget(list, list_area, &mut self.list_state);

        // Detail pane
        if let Some(idx) = self.list_state.selected() {
            if let Some(fact) = self.facts.get(idx) {
                let detail_block = Block::bordered()
                    .title("Detail")
                    .border_style(Style::new().fg(theme::BORDER));
                let inner = detail_block.inner(detail_area);
                frame.render_widget(detail_block, detail_area);
                detail_pane::render(frame, inner, fact);
            }
        }
    }
}
```

- [ ] **Step 2: Register and integrate**

Add `pub mod recent;` to `src/tui/views/mod.rs`. Add `recent_view: views::recent::RecentView` to `App`. Initialize in `new()`, load data when switching to Recent view, delegate input and render.

- [ ] **Step 3: Verify and commit**

Run: `cargo check`

```bash
git add src/tui/views/recent.rs src/tui/views/mod.rs src/tui/app.rs
git commit -m "Add recent memories view with chronological list and detail pane"
```

---

### Task 15: Triage view

**Files:**
- Create: `src/tui/views/triage.rs`
- Modify: `src/tui/views/mod.rs` (add `pub mod triage;`)
- Modify: `src/tui/app.rs` (integrate triage view)

- [ ] **Step 1: Write the triage view**

Create `src/tui/views/triage.rs`. This view shows one memory at a time with a progress bar. Actions: `r` relevant, `i` irrelevant, `p` partial, `e` edit, `d` delete, `s` skip, `q` quit triage. After marking, auto-advance to next.

```rust
//! Triage view - sequential one-at-a-time review workflow.

use ratatui::layout::{Constraint, Layout, Rect};
use ratatui::style::Style;
use ratatui::text::{Line, Span};
use ratatui::widgets::{Block, Gauge, Paragraph, Wrap};

use crate::engine::MemoryEngine;
use crate::models::AtomicFact;
use crate::tui::theme;

pub struct TriageView {
    pub facts: Vec<AtomicFact>,
    pub current: usize,
    pub completed: usize,
}

impl TriageView {
    pub fn new() -> Self {
        Self {
            facts: Vec::new(),
            current: 0,
            completed: 0,
        }
    }

    pub fn load(&mut self, engine: &MemoryEngine) {
        // Load recent facts that haven't been triaged
        // For now, load all recent facts - triage filtering will be refined later
        match engine.db.get_facts_by_profile(&engine.profile_id, 50) {
            Ok(facts) => {
                self.facts = facts;
                self.current = 0;
                self.completed = 0;
            }
            Err(e) => tracing::error!("Failed to load triage facts: {}", e),
        }
    }

    pub fn handle_key(&mut self, key: ratatui::crossterm::event::KeyCode, engine: &MemoryEngine) {
        use ratatui::crossterm::event::KeyCode;

        if self.facts.is_empty() || self.current >= self.facts.len() {
            return;
        }

        match key {
            KeyCode::Char('r') => {
                // Mark as relevant
                let fact = &self.facts[self.current];
                let _ = engine.db.record_feedback(
                    &fact.fact_id, "relevant", "", &engine.profile_id,
                );
                self.advance();
            }
            KeyCode::Char('i') => {
                // Mark as irrelevant
                let fact = &self.facts[self.current];
                let _ = engine.db.record_feedback(
                    &fact.fact_id, "irrelevant", "", &engine.profile_id,
                );
                self.advance();
            }
            KeyCode::Char('p') => {
                // Mark as partial
                let fact = &self.facts[self.current];
                let _ = engine.db.record_feedback(
                    &fact.fact_id, "partial", "", &engine.profile_id,
                );
                self.advance();
            }
            KeyCode::Char('s') => {
                // Skip without marking
                self.advance();
            }
            KeyCode::Char('d') => {
                // Delete
                let fact = &self.facts[self.current];
                let _ = engine.db.delete_fact(&fact.fact_id);
                self.facts.remove(self.current);
                if self.current >= self.facts.len() && !self.facts.is_empty() {
                    self.current = self.facts.len() - 1;
                }
                self.completed += 1;
            }
            _ => {}
        }
    }

    fn advance(&mut self) {
        self.completed += 1;
        if self.current + 1 < self.facts.len() {
            self.current += 1;
        }
    }

    pub fn render(&self, frame: &mut ratatui::Frame, area: Rect) {
        if self.facts.is_empty() {
            let empty = Paragraph::new("No memories to triage.")
                .style(Style::new().fg(theme::MUTED))
                .block(Block::bordered().title("Triage").border_style(Style::new().fg(theme::BORDER)));
            frame.render_widget(empty, area);
            return;
        }

        let [header_area, content_area, meta_area, actions_area, progress_area] = Layout::vertical([
            Constraint::Length(1),
            Constraint::Fill(1),
            Constraint::Length(3),
            Constraint::Length(2),
            Constraint::Length(1),
        ]).areas(area);

        // Header
        let header = Line::from(vec![
            Span::styled("Triage", Style::new().fg(theme::FG_BRIGHT)),
            Span::styled(
                format!("  reviewing {} memories", self.facts.len()),
                Style::new().fg(theme::MUTED),
            ),
        ]);
        frame.render_widget(Paragraph::new(header), header_area);

        // Current memory content
        if let Some(fact) = self.facts.get(self.current) {
            let content = Paragraph::new(fact.content.as_str())
                .style(Style::new().fg(theme::FG_BRIGHT))
                .wrap(Wrap { trim: false })
                .block(
                    Block::bordered()
                        .title(format!("{} / {}", self.current + 1, self.facts.len()))
                        .border_style(Style::new().fg(theme::BORDER))
                );
            frame.render_widget(content, content_area);

            // Metadata
            let meta = Paragraph::new(vec![
                Line::from(vec![
                    Span::styled("Type: ", Style::new().fg(theme::MUTED)),
                    Span::styled(format!("{:?}", fact.fact_type), Style::new().fg(theme::FG)),
                    Span::styled("   Confidence: ", Style::new().fg(theme::MUTED)),
                    Span::styled(format!("{:.2}", fact.confidence), Style::new().fg(theme::ORANGE)),
                ]),
                Line::from(vec![
                    Span::styled("Entities: ", Style::new().fg(theme::MUTED)),
                    Span::styled(
                        fact.canonical_entities.join(" "),
                        Style::new().fg(theme::PURPLE),
                    ),
                ]),
                Line::from(vec![
                    Span::styled("Importance: ", Style::new().fg(theme::MUTED)),
                    Span::styled(format!("{:.1}", fact.importance), Style::new().fg(theme::CYAN)),
                    Span::styled("   Created: ", Style::new().fg(theme::MUTED)),
                    Span::styled(&fact.created_at, Style::new().fg(theme::FG)),
                ]),
            ]);
            frame.render_widget(meta, meta_area);
        }

        // Action hints
        let actions = Paragraph::new(vec![
            Line::from(vec![
                Span::styled(" [r]", Style::new().fg(theme::GREEN)),
                Span::styled("elevant  ", Style::new().fg(theme::MUTED)),
                Span::styled("[i]", Style::new().fg(theme::RED)),
                Span::styled("rrelevant  ", Style::new().fg(theme::MUTED)),
                Span::styled("[p]", Style::new().fg(theme::ORANGE)),
                Span::styled("artial  ", Style::new().fg(theme::MUTED)),
                Span::styled("[e]", Style::new().fg(theme::CYAN)),
                Span::styled("dit  ", Style::new().fg(theme::MUTED)),
                Span::styled("[d]", Style::new().fg(theme::RED)),
                Span::styled("elete  ", Style::new().fg(theme::MUTED)),
                Span::styled("[s]", Style::new().fg(theme::MUTED)),
                Span::styled("kip  ", Style::new().fg(theme::MUTED)),
            ]),
        ]);
        frame.render_widget(actions, actions_area);

        // Progress bar
        let ratio = if self.facts.is_empty() {
            0.0
        } else {
            self.completed as f64 / self.facts.len() as f64
        };
        let gauge = Gauge::default()
            .gauge_style(Style::new().fg(theme::GREEN).bg(theme::SURFACE))
            .ratio(ratio.min(1.0))
            .label(format!("{}/{}", self.completed, self.facts.len()));
        frame.render_widget(gauge, progress_area);
    }
}
```

- [ ] **Step 2: Register and integrate**

Add `pub mod triage;` to `src/tui/views/mod.rs`. Add `triage_view` to `App`. Wire input and render.

- [ ] **Step 3: Verify and commit**

Run: `cargo check`

```bash
git add src/tui/views/triage.rs src/tui/views/mod.rs src/tui/app.rs
git commit -m "Add triage view with sequential review, feedback, and progress bar"
```

---

### Task 16: Search view

**Files:**
- Create: `src/tui/views/search.rs`
- Modify: `src/tui/views/mod.rs`
- Modify: `src/tui/app.rs`

- [ ] **Step 1: Write the search view**

Create `src/tui/views/search.rs`. Very similar to recall but uses `engine.db.search_fts()` instead of 4-channel retrieval. Shows BM25 rank only, not per-channel scores. Reuse the same detail pane widget. Follow the same patterns as recall.rs but simplified - no trace mode, simpler score display.

- [ ] **Step 2: Register and integrate**

Add `pub mod search;` to views/mod.rs. Add to App. Wire input and render.

- [ ] **Step 3: Verify and commit**

Run: `cargo check`

```bash
git add src/tui/views/search.rs src/tui/views/mod.rs src/tui/app.rs
git commit -m "Add FTS5 search view"
```

---

### Task 17: Status and health views

**Files:**
- Create: `src/tui/views/status.rs`
- Create: `src/tui/views/health.rs`
- Modify: `src/tui/views/mod.rs`
- Modify: `src/tui/app.rs`

- [ ] **Step 1: Write the status view**

Create `src/tui/views/status.rs`. Displays system overview: mode, profile, DB size, fact count, entity count, edge count, daemon connection. Read data from `engine.db` methods. Static view, no interactivity beyond `R` to refresh.

- [ ] **Step 2: Write the health view**

Create `src/tui/views/health.rs`. Shows component health matrix with green/yellow/red indicators. Read from `engine.db` health-related methods. Display as a table with columns: Component, Status, Details.

- [ ] **Step 3: Register and integrate**

Add `pub mod status;` and `pub mod health;` to views/mod.rs. Add to App. Wire render.

- [ ] **Step 4: Verify and commit**

Run: `cargo check`

```bash
git add src/tui/views/status.rs src/tui/views/health.rs src/tui/views/mod.rs src/tui/app.rs
git commit -m "Add status and health views"
```

---

### Task 18: Profiles and mode views

**Files:**
- Create: `src/tui/views/profiles.rs`
- Create: `src/tui/views/mode.rs`
- Modify: `src/tui/views/mod.rs`
- Modify: `src/tui/app.rs`

- [ ] **Step 1: Write the profiles view**

List profiles from `engine.db.get_profiles()`. Show as navigable list. Keys: `Enter` to switch, `n` to create, `d` to delete, `r` to rename.

- [ ] **Step 2: Write the mode view**

Show current mode with capability matrix table. Keys: `a`/`b`/`c` to switch mode. Calls `engine.config.set_mode()` and saves.

- [ ] **Step 3: Register, integrate, verify, commit**

```bash
git add src/tui/views/profiles.rs src/tui/views/mode.rs src/tui/views/mod.rs src/tui/app.rs
git commit -m "Add profiles and mode management views"
```

---

### Task 19: Command palette overlay

**Files:**
- Create: `src/tui/command_palette.rs`
- Modify: `src/tui/mod.rs`
- Modify: `src/tui/app.rs`

- [ ] **Step 1: Write the command palette**

Create `src/tui/command_palette.rs`. Fuzzy-match overlay triggered by `/`. Contains a text input and a filtered list of all view names and commands. Uses `strsim::jaro_winkler` (already a dependency) for fuzzy matching. Rendered as a centered popup over the current view.

```rust
//! Command palette - fuzzy-match overlay for quick navigation.

use ratatui::layout::{Constraint, Layout, Rect, Alignment};
use ratatui::style::{Modifier, Style};
use ratatui::text::{Line, Span};
use ratatui::widgets::{Block, Clear, List, ListItem, ListState, Paragraph};

use super::app::ActiveView;
use super::theme;

pub struct CommandPalette {
    pub visible: bool,
    pub input: String,
    pub matches: Vec<PaletteEntry>,
    pub list_state: ListState,
}

pub struct PaletteEntry {
    pub label: String,
    pub view: ActiveView,
    pub score: f64,
}

const ALL_ENTRIES: &[(&str, ActiveView)] = &[
    ("Recent", ActiveView::Recent),
    ("Recall", ActiveView::Recall),
    ("Search", ActiveView::Search),
    ("Triage", ActiveView::Triage),
    ("Remember", ActiveView::Remember),
    ("Graph", ActiveView::Graph),
    ("Entities", ActiveView::Entities),
    ("Status", ActiveView::Status),
    ("Health", ActiveView::Health),
    ("Math Health", ActiveView::MathHealth),
    ("Profiles", ActiveView::Profiles),
    ("Mode", ActiveView::Mode),
    ("Settings", ActiveView::Settings),
    ("Patterns", ActiveView::Patterns),
    ("Outcomes", ActiveView::Outcomes),
    ("Audit Trail", ActiveView::AuditTrail),
    ("Lifecycle", ActiveView::Lifecycle),
    ("Export", ActiveView::Export),
];

impl CommandPalette {
    pub fn new() -> Self {
        Self {
            visible: false,
            input: String::new(),
            matches: Vec::new(),
            list_state: ListState::default(),
        }
    }

    pub fn open(&mut self) {
        self.visible = true;
        self.input.clear();
        self.update_matches();
        self.list_state.select(Some(0));
    }

    pub fn close(&mut self) {
        self.visible = false;
        self.input.clear();
        self.matches.clear();
    }

    pub fn handle_key(&mut self, key: ratatui::crossterm::event::KeyCode) -> Option<ActiveView> {
        use ratatui::crossterm::event::KeyCode;
        match key {
            KeyCode::Esc => { self.close(); None }
            KeyCode::Enter => {
                let view = self.list_state.selected()
                    .and_then(|i| self.matches.get(i))
                    .map(|e| e.view);
                self.close();
                view
            }
            KeyCode::Char(c) => {
                self.input.push(c);
                self.update_matches();
                self.list_state.select(Some(0));
                None
            }
            KeyCode::Backspace => {
                self.input.pop();
                self.update_matches();
                self.list_state.select(Some(0));
                None
            }
            KeyCode::Down | KeyCode::Tab => {
                if !self.matches.is_empty() {
                    let i = self.list_state.selected().unwrap_or(0);
                    self.list_state.select(Some((i + 1) % self.matches.len()));
                }
                None
            }
            KeyCode::Up => {
                if !self.matches.is_empty() {
                    let i = self.list_state.selected().unwrap_or(0);
                    self.list_state.select(Some(
                        if i == 0 { self.matches.len() - 1 } else { i - 1 }
                    ));
                }
                None
            }
            _ => None,
        }
    }

    fn update_matches(&mut self) {
        if self.input.is_empty() {
            self.matches = ALL_ENTRIES.iter().map(|(label, view)| {
                PaletteEntry { label: label.to_string(), view: *view, score: 1.0 }
            }).collect();
            return;
        }

        let query = self.input.to_lowercase();
        let mut scored: Vec<PaletteEntry> = ALL_ENTRIES.iter().filter_map(|(label, view)| {
            let score = strsim::jaro_winkler(&query, &label.to_lowercase());
            if score > 0.5 {
                Some(PaletteEntry { label: label.to_string(), view: *view, score })
            } else {
                None
            }
        }).collect();

        scored.sort_by(|a, b| b.score.partial_cmp(&a.score).unwrap());
        self.matches = scored;
    }

    pub fn render(&mut self, frame: &mut ratatui::Frame, area: Rect) {
        if !self.visible { return; }

        // Center a popup
        let popup_width = 40.min(area.width.saturating_sub(4));
        let popup_height = 14.min(area.height.saturating_sub(4));
        let x = (area.width - popup_width) / 2 + area.x;
        let y = (area.height - popup_height) / 3 + area.y;
        let popup_area = Rect::new(x, y, popup_width, popup_height);

        // Clear the area behind the popup
        frame.render_widget(Clear, popup_area);

        let [input_area, list_area] = Layout::vertical([
            Constraint::Length(3),
            Constraint::Fill(1),
        ]).areas(popup_area);

        // Input
        let input = Paragraph::new(format!(" {}_", self.input))
            .style(Style::new().fg(theme::FG_BRIGHT))
            .block(
                Block::bordered()
                    .title(" / Command ")
                    .border_style(Style::new().fg(theme::BLUE))
                    .style(Style::new().bg(theme::SURFACE))
            );
        frame.render_widget(input, input_area);

        // Results
        let items: Vec<ListItem> = self.matches.iter().map(|entry| {
            ListItem::new(Line::from(vec![
                Span::styled(format!("  {}", entry.label), Style::new().fg(theme::FG)),
            ]))
        }).collect();

        let list = List::new(items)
            .block(
                Block::bordered()
                    .border_style(Style::new().fg(theme::BORDER))
                    .style(Style::new().bg(theme::SURFACE))
            )
            .highlight_style(Style::new().fg(theme::FG_BRIGHT).bg(theme::SELECTION));

        frame.render_stateful_widget(list, list_area, &mut self.list_state);
    }
}
```

- [ ] **Step 2: Integrate into app**

Add `command_palette: CommandPalette` to App. In `handle_key`:
- If palette is visible, delegate to it. If it returns a view, switch to it.
- If `/` is pressed and palette is not visible, open it.

In `render`, call `self.command_palette.render(frame, frame.area())` last (overlay on top).

- [ ] **Step 3: Add module, verify, commit**

Add `pub mod command_palette;` to `src/tui/mod.rs`.

Run: `cargo check`

```bash
git add src/tui/command_palette.rs src/tui/mod.rs src/tui/app.rs
git commit -m "Add fuzzy-match command palette overlay"
```

---

### Task 20: Live event overlay and daemon event polling

**Files:**
- Create: `src/tui/views/events.rs`
- Modify: `src/tui/views/mod.rs`
- Modify: `src/tui/app.rs` (implement poll_daemon_events, add events overlay)

- [ ] **Step 1: Write the events overlay**

Create `src/tui/views/events.rs`. A toggleable slide-in panel showing live events from the daemon. Events stored in a ring buffer (last 100). Rendered as a list at the bottom of the screen.

```rust
//! Live event stream overlay.

use ratatui::layout::Rect;
use ratatui::style::Style;
use ratatui::text::{Line, Span};
use ratatui::widgets::{Block, Clear, List, ListItem, Paragraph};
use std::collections::VecDeque;

use crate::server::event_bus::Event;
use crate::tui::theme;

const MAX_EVENTS: usize = 100;

pub struct EventsOverlay {
    pub visible: bool,
    pub events: VecDeque<Event>,
}

impl EventsOverlay {
    pub fn new() -> Self {
        Self {
            visible: false,
            events: VecDeque::new(),
        }
    }

    pub fn toggle(&mut self) {
        self.visible = !self.visible;
    }

    pub fn push(&mut self, event: Event) {
        self.events.push_front(event);
        if self.events.len() > MAX_EVENTS {
            self.events.pop_back();
        }
    }

    pub fn pending_count(&self) -> usize {
        self.events.len()
    }

    pub fn render(&self, frame: &mut ratatui::Frame, area: Rect) {
        if !self.visible { return; }

        // Take bottom 30% of screen
        let height = (area.height * 30 / 100).max(5);
        let overlay_area = Rect::new(
            area.x,
            area.y + area.height - height,
            area.width,
            height,
        );

        frame.render_widget(Clear, overlay_area);

        let items: Vec<ListItem> = self.events.iter().take(height as usize - 2).map(|event| {
            let type_color = match event.event_type.as_str() {
                s if s.starts_with("memory.") => theme::GREEN,
                s if s.starts_with("trust.") => theme::ORANGE,
                s if s.starts_with("pattern.") => theme::PURPLE,
                _ => theme::FG,
            };

            ListItem::new(Line::from(vec![
                Span::styled(&event.timestamp[11..19], Style::new().fg(theme::MUTED)),
                Span::styled(" ", Style::new()),
                Span::styled(&event.event_type, Style::new().fg(type_color)),
                Span::styled(" ", Style::new()),
                Span::styled(
                    event.payload.to_string().chars().take(60).collect::<String>(),
                    Style::new().fg(theme::FG),
                ),
            ]))
        }).collect();

        let list = List::new(items)
            .block(
                Block::bordered()
                    .title(" Events (e to close) ")
                    .border_style(Style::new().fg(theme::BLUE))
                    .style(Style::new().bg(theme::SURFACE))
            );

        frame.render_widget(list, overlay_area);
    }
}
```

- [ ] **Step 2: Implement daemon event polling in app.rs**

Fill in the `poll_daemon_events` method:

```rust
    async fn poll_daemon_events(&mut self) {
        if let Some(ref mut conn) = self.daemon_conn {
            // Non-blocking check for events
            match tokio::time::timeout(
                std::time::Duration::from_millis(1),
                conn.recv(),
            ).await {
                Ok(Ok(Some(DaemonMessage::Event { event }))) => {
                    self.events_overlay.push(event);
                }
                Ok(Ok(None)) => {
                    // Daemon disconnected
                    self.daemon_conn = None;
                }
                Ok(Err(_)) => {
                    self.daemon_conn = None;
                }
                Err(_) => {} // Timeout - no event available, that's fine
            }
        }
    }
```

Add the `e` global key to toggle the events overlay. Wire `events_overlay.pending_count()` into the status bar.

- [ ] **Step 3: Register, verify, commit**

Add `pub mod events;` to views/mod.rs.

Run: `cargo check`

```bash
git add src/tui/views/events.rs src/tui/views/mod.rs src/tui/app.rs
git commit -m "Add live event overlay with daemon event polling"
```

---

### Task 21: Remaining views (Knowledge, Learning, Compliance, System extras)

**Files:**
- Create: `src/tui/views/graph.rs`
- Create: `src/tui/views/entities.rs`
- Create: `src/tui/views/patterns.rs`
- Create: `src/tui/views/outcomes.rs`
- Create: `src/tui/views/audit.rs`
- Create: `src/tui/views/lifecycle.rs`
- Create: `src/tui/views/math_health.rs`
- Create: `src/tui/views/settings.rs`
- Create: `src/tui/views/export.rs`
- Create: `src/tui/widgets/braille.rs`
- Modify: `src/tui/views/mod.rs`
- Modify: `src/tui/widgets/mod.rs`
- Modify: `src/tui/app.rs`

This task covers all remaining views. Each is simpler than recall/triage and follows established patterns.

- [ ] **Step 1: Write braille rendering utilities**

Create `src/tui/widgets/braille.rs`. Unicode braille characters map 2x4 dot grids. Provide a `BrailleCanvas` that maps (x, y) float coordinates to braille character cells. Use Langevin positions as coordinates.

- [ ] **Step 2: Write graph view**

Create `src/tui/views/graph.rs`. Loads facts with `langevin_position`, maps to braille canvas. Color by fact type. Keys: `+`/`-` zoom, arrows pan, `Enter` inspect nearest, `f` filter.

- [ ] **Step 3: Write entities view**

Create `src/tui/views/entities.rs`. Lists canonical entities grouped by type. Select to see aliases, related facts, graph neighbors. Uses `engine.db.get_canonical_entities()`.

- [ ] **Step 4: Write patterns view**

Create `src/tui/views/patterns.rs`. Table of behavioral patterns: type, key, value, confidence, observation count. `c` to correct a pattern.

- [ ] **Step 5: Write outcomes view**

Create `src/tui/views/outcomes.rs`. Table of recent outcome reports (success/failure/partial) from `engine.db`. Shows memory IDs, outcome type, context, and effect on adaptive weights.

- [ ] **Step 6: Write audit trail view**

Create `src/tui/views/audit.rs`. Scrollable log from `engine.db.get_audit_trail()`. Filterable by action type.

- [ ] **Step 7: Write lifecycle view**

Create `src/tui/views/lifecycle.rs`. Block-character bar chart showing active/warm/cold/archived distribution. Sample memories from each state. `c` to trigger compaction with confirmation.

- [ ] **Step 8: Write math health view**

Create `src/tui/views/math_health.rs`. Shows Fisher-Rao indexing coverage, Langevin positioning stats, sheaf consistency score, contradiction count. Read from engine's math layer methods.

- [ ] **Step 9: Write settings view**

Create `src/tui/views/settings.rs`. Display and edit retention policy thresholds (cold_after_days, archive_after_days), embedding provider, LLM provider. Keys: `Enter` to edit a field, `Esc` to cancel, `s` to save.

- [ ] **Step 10: Write export view**

Create `src/tui/views/export.rs`. GDPR Article 15 export. Press `Enter` to generate, shows output file path when complete. Calls `engine.db.export_all()`.

- [ ] **Step 11: Register all views, integrate, verify**

Add all new modules to views/mod.rs and widgets/mod.rs. Add view instances to App. Wire routing.

Run: `cargo test`
Expected: All tests pass

- [ ] **Step 12: Commit**

```bash
git add src/tui/views/ src/tui/widgets/ src/tui/app.rs
git commit -m "Add knowledge graph, entities, patterns, outcomes, audit, lifecycle, math health, settings, export views"
```

---

### Task 22: Remember view (text input)

**Files:**
- Create: `src/tui/views/remember.rs`
- Modify: `src/tui/views/mod.rs`
- Modify: `src/tui/app.rs`

- [ ] **Step 1: Write the remember view**

Create `src/tui/views/remember.rs`. Full-screen text input using `tui-textarea` for multi-line content entry. Optional fields for tags and importance. `Ctrl+S` to store, `Esc` to cancel. After storing, show confirmation with extracted fact IDs.

- [ ] **Step 2: Register, integrate, verify, commit**

```bash
git add src/tui/views/remember.rs src/tui/views/mod.rs src/tui/app.rs
git commit -m "Add remember view with multi-line text input"
```

---

### Task 23: Integration test - daemon + TUI smoke test

**Files:**
- Create: `tests/daemon_integration.rs`

- [ ] **Step 1: Write integration test**

```rust
//! Integration test verifying daemon start, client connection, and event flow.

#[tokio::test]
async fn test_daemon_protocol_roundtrip() {
    use slmrs::daemon::protocol::{self, ClientMessage, DaemonMessage};
    use std::io::Cursor;

    // Test all message types serialize/deserialize correctly
    let messages: Vec<ClientMessage> = vec![
        ClientMessage::Subscribe,
        ClientMessage::McpRequest {
            payload: serde_json::json!({"jsonrpc": "2.0", "method": "tools/list"}),
        },
        ClientMessage::PublishEvent {
            event: slmrs::server::event_bus::Event {
                event_id: "test".into(),
                event_type: "memory.stored".into(),
                payload: serde_json::json!({}),
                source_agent: "test".into(),
                timestamp: "2026-03-29T00:00:00Z".into(),
            },
        },
    ];

    for msg in &messages {
        let mut buf = Vec::new();
        protocol::write_frame(&mut buf, msg).await.unwrap();
        let mut cursor = Cursor::new(buf);
        let decoded: Option<ClientMessage> = protocol::read_frame(&mut cursor).await.unwrap();
        assert!(decoded.is_some());
    }
}
```

- [ ] **Step 2: Run tests**

Run: `cargo test daemon_integration`
Expected: Pass

- [ ] **Step 3: Run full test suite**

Run: `cargo test`
Expected: All tests pass (existing 123 + new tests)

- [ ] **Step 4: Commit**

```bash
git add tests/daemon_integration.rs
git commit -m "Add daemon integration test"
```

---

### Task 24: Update CLAUDE.md and help text

**Files:**
- Modify: `CLAUDE.md`
- Modify: `src/cli/app.rs` (update help epilog)

- [ ] **Step 1: Update CLAUDE.md**

Add the daemon architecture to the Architecture section and TUI to the module map. Add `slmrs daemon` to the Building and Testing section.

- [ ] **Step 2: Update CLI help epilog**

Update the `HELP_EPILOG` in `src/cli/app.rs` to include daemon and TUI:

```
quick start:
  slm                        Launch terminal UI (interactive)
  slm warmup                 Download ONNX embedding model (~137MB)
  slm doctor                 Verify everything is configured correctly
  slm remember "some fact"   Store a memory
  slm recall "search query"  Semantic search across memories
  slm dashboard              Start the web dashboard
  slm daemon status          Check daemon status
  slm daemon install         Install as system service
```

- [ ] **Step 3: Commit**

```bash
git add CLAUDE.md src/cli/app.rs
git commit -m "Update documentation for daemon and TUI"
```

---

## Summary

| Phase | Tasks | Description |
|-------|-------|-------------|
| Phase 1: Daemon | Tasks 1-8 | Dependencies, protocol, client, socket listener, daemon entry point, server refactor, service management, MCP shim |
| Phase 2: TUI | Tasks 9-22 | App skeleton, terminal detection, sidebar, status bar, recall/recent/triage/search views, command palette, events overlay, remaining views |
| Integration | Tasks 23-24 | Integration tests, documentation |

**Total: 24 tasks**

Critical path: Tasks 1-5 (daemon infrastructure) must complete before Task 8 (MCP shim) and Task 9+ (TUI). Tasks 9-22 are mostly independent of each other and can be parallelized after Task 11 (sidebar).
