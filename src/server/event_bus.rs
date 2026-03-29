//! Event bus - in-memory pub/sub with optional SQLite persistence.
//!
//! Python source: infra/event_bus.py
//!
//! EventBus struct -> class EventBus (infra/event_bus.py)
//!
//! Uses tokio::sync::broadcast for fan-out to multiple subscribers.
//! Events are optionally persisted to the `events` table for replay/audit.

use std::sync::Mutex;

use serde::{Deserialize, Serialize};
use tokio::sync::broadcast;
use tracing::debug;

use crate::storage::database::DatabaseManager;

/// Broadcast channel capacity.
/// SYNC: Python EVENT_BUS_CAPACITY in infra/event_bus.py
const CHANNEL_CAPACITY: usize = 256;

/// A single event flowing through the bus.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Event {
    pub event_id: String,
    pub event_type: String,
    pub payload: serde_json::Value,
    pub source_agent: String,
    pub timestamp: String,
}

/// In-memory event bus backed by `tokio::sync::broadcast`.
///
/// Optionally persists every emitted event to SQLite when a
/// `DatabaseManager` is attached. The `DatabaseManager` is wrapped
/// in a `Mutex` because `rusqlite::Connection` is not `Sync`.
pub struct EventBus {
    sender: broadcast::Sender<Event>,
    db: Option<Mutex<DatabaseManager>>,
}

impl EventBus {
    /// Create a new event bus. Pass `None` for fire-and-forget (no persistence).
    pub fn new(db: Option<DatabaseManager>) -> Self {
        let (sender, _) = broadcast::channel(CHANNEL_CAPACITY);
        Self {
            sender,
            db: db.map(Mutex::new),
        }
    }

    /// Subscribe to the event stream.
    pub fn subscribe(&self) -> broadcast::Receiver<Event> {
        self.sender.subscribe()
    }

    /// Emit an event: broadcast to all subscribers and persist if db is set.
    pub fn emit(&self, event: Event) {
        // Persist first so the row exists even if no subscribers are active.
        if let Some(db) = &self.db {
            if let Ok(db) = db.lock() {
                if let Err(e) = db.store_event(&event) {
                    debug!("Failed to persist event {}: {}", event.event_id, e);
                }
            }
        }

        // Broadcast - ignore SendError (means no active receivers).
        let _ = self.sender.send(event);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::models::*;

    #[tokio::test]
    async fn test_emit_and_receive() {
        let bus = EventBus::new(None);
        let mut rx = bus.subscribe();

        let event = Event {
            event_id: new_id(),
            event_type: "test.ping".into(),
            payload: serde_json::json!({"msg": "hello"}),
            source_agent: "test".into(),
            timestamp: now_iso(),
        };

        bus.emit(event.clone());

        let received = rx.recv().await.unwrap();
        assert_eq!(received.event_type, "test.ping");
        assert_eq!(received.payload["msg"], "hello");
    }

    #[tokio::test]
    async fn test_multiple_subscribers() {
        let bus = EventBus::new(None);
        let mut rx1 = bus.subscribe();
        let mut rx2 = bus.subscribe();

        let event = Event {
            event_id: new_id(),
            event_type: "test.multi".into(),
            payload: serde_json::json!({}),
            source_agent: "test".into(),
            timestamp: now_iso(),
        };

        bus.emit(event);

        let e1 = rx1.recv().await.unwrap();
        let e2 = rx2.recv().await.unwrap();
        assert_eq!(e1.event_type, "test.multi");
        assert_eq!(e2.event_type, "test.multi");
    }

    #[tokio::test]
    async fn test_emit_with_db_persistence() {
        let db_path = std::env::temp_dir().join(format!("slmrs_test_events_{}.db", new_id()));
        let db = DatabaseManager::new(&db_path).unwrap();

        // Use a separate db connection to query, since the bus owns the writer.
        let query_db = DatabaseManager::new(&db_path).unwrap();

        let bus = EventBus::new(Some(db));

        let event = Event {
            event_id: new_id(),
            event_type: "memory.stored".into(),
            payload: serde_json::json!({"fact_ids": ["f1", "f2"]}),
            source_agent: "engine".into(),
            timestamp: now_iso(),
        };
        let eid = event.event_id.clone();

        bus.emit(event);

        let events = query_db.get_events(10, None).unwrap();
        assert_eq!(events.len(), 1);
        assert_eq!(events[0].event_id, eid);
        assert_eq!(events[0].event_type, "memory.stored");

        // Filter by type
        let filtered = query_db.get_events(10, Some("memory.stored")).unwrap();
        assert_eq!(filtered.len(), 1);

        let empty = query_db.get_events(10, Some("nonexistent")).unwrap();
        assert!(empty.is_empty());

        // Cleanup
        let _ = std::fs::remove_file(&db_path);
        let _ = std::fs::remove_file(db_path.with_extension("db-wal"));
        let _ = std::fs::remove_file(db_path.with_extension("db-shm"));
    }
}
