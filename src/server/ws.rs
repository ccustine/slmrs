//! WebSocket manager - forwards EventBus events to connected clients.
//!
//! Python source: server/websocket.py (WebSocketManager)
//!
//! Subscribes to the EventBus broadcast channel and relays every event
//! as a JSON message to each connected WebSocket client.

use axum::extract::ws::{Message, WebSocket};
use futures::{SinkExt, StreamExt};
use tracing::{debug, warn};

use super::event_bus::EventBus;

/// Manages WebSocket connections and event forwarding.
pub struct WsManager {
    event_bus: std::sync::Arc<EventBus>,
}

impl WsManager {
    /// Create a new WsManager subscribed to the given EventBus.
    pub fn new(event_bus: std::sync::Arc<EventBus>) -> Self {
        Self { event_bus }
    }

    /// Handle a single WebSocket connection.
    ///
    /// Sends an initial "connected" message, then forwards all EventBus
    /// events as JSON until the client disconnects.
    pub async fn handle_socket(&self, socket: WebSocket) {
        let (mut sender, mut receiver) = socket.split();
        let mut event_rx = self.event_bus.subscribe();

        // Send initial connected message
        let connected_msg = serde_json::json!({
            "type": "connected",
            "server_version": crate::build_version(),
        });
        if let Err(e) = sender
            .send(Message::Text(connected_msg.to_string().into()))
            .await
        {
            debug!("WebSocket send error on connect: {}", e);
            return;
        }

        // Spawn a task to drain incoming client messages (we don't use them,
        // but we need to consume them to detect disconnect).
        let close_signal = tokio::sync::watch::channel(false);
        let (close_tx, close_rx) = close_signal;

        tokio::spawn(async move {
            while let Some(msg) = receiver.next().await {
                match msg {
                    Ok(Message::Close(_)) | Err(_) => {
                        let _ = close_tx.send(true);
                        return;
                    }
                    _ => {}
                }
            }
            let _ = close_tx.send(true);
        });

        let mut close_rx = close_rx;

        loop {
            tokio::select! {
                result = event_rx.recv() => {
                    match result {
                        Ok(event) => {
                            let json = serde_json::json!({
                                "type": "event",
                                "event": event,
                            });
                            if let Err(e) = sender.send(Message::Text(json.to_string().into())).await {
                                debug!("WebSocket send error: {}", e);
                                break;
                            }
                        }
                        Err(tokio::sync::broadcast::error::RecvError::Lagged(n)) => {
                            warn!("WebSocket client lagged, skipped {} events", n);
                        }
                        Err(tokio::sync::broadcast::error::RecvError::Closed) => {
                            debug!("Event bus closed");
                            break;
                        }
                    }
                }
                _ = close_rx.changed() => {
                    debug!("WebSocket client disconnected");
                    break;
                }
            }
        }
    }
}
