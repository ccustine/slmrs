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
    /// Consume the connection and return the raw read/write halves.
    /// Used by the MCP shim to do raw bidirectional relay after sending
    /// the McpSession upgrade message.
    pub fn into_parts(self) -> (ReadHalf<UnixStream>, WriteHalf<UnixStream>) {
        (self.read, self.write)
    }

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
