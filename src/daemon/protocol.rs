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

    /// Upgrade this connection to raw MCP mode.
    /// After the daemon receives this, the socket becomes a raw MCP
    /// stdio transport (newline-delimited JSON-RPC) with no framing.
    #[serde(rename = "mcp_session")]
    McpSession,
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
