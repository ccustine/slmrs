// src/storage/schema_learning.rs
//! Schema for learning subsystem tables.
//!
//! Python source: learning/database.py, learning/signals.py,
//!                learning/engagement.py, learning/workflows.py,
//!                learning/source_quality.py, learning/cross_project.py
//!
//! 10 tables for the learning pipeline:
//!   learning_signals, learning_features, learning_model_state,
//!   engagement_metrics, channel_credits, co_retrieval_edges,
//!   workflow_actions, workflow_patterns, source_quality, transferable_patterns

use rusqlite::Connection;

/// Create all learning tables. Idempotent (IF NOT EXISTS).
pub fn create_learning_tables(conn: &Connection) -> rusqlite::Result<()> {
    conn.execute_batch("
        -- From database.py: signal storage for ranker phase detection
        CREATE TABLE IF NOT EXISTS learning_signals (
            id              INTEGER PRIMARY KEY AUTOINCREMENT,
            profile_id      TEXT NOT NULL,
            query           TEXT NOT NULL DEFAULT '',
            fact_id         TEXT NOT NULL DEFAULT '',
            signal_type     TEXT NOT NULL,
            value           REAL NOT NULL DEFAULT 1.0,
            created_at      TEXT NOT NULL DEFAULT (datetime('now')),
            FOREIGN KEY (profile_id) REFERENCES profiles(profile_id) ON DELETE CASCADE
        );
        CREATE INDEX IF NOT EXISTS idx_lsignals_profile
            ON learning_signals(profile_id, created_at DESC);

        -- From database.py: feature vectors for ML training
        CREATE TABLE IF NOT EXISTS learning_features (
            id              INTEGER PRIMARY KEY AUTOINCREMENT,
            profile_id      TEXT NOT NULL,
            query_id        TEXT NOT NULL DEFAULT '',
            fact_id         TEXT NOT NULL DEFAULT '',
            features_json   TEXT NOT NULL DEFAULT '{}',
            label           REAL,
            created_at      TEXT NOT NULL DEFAULT (datetime('now')),
            FOREIGN KEY (profile_id) REFERENCES profiles(profile_id) ON DELETE CASCADE
        );
        CREATE INDEX IF NOT EXISTS idx_lfeatures_profile
            ON learning_features(profile_id);

        -- From database.py: serialized LightGBM model per profile
        CREATE TABLE IF NOT EXISTS learning_model_state (
            id              INTEGER PRIMARY KEY AUTOINCREMENT,
            profile_id      TEXT NOT NULL UNIQUE,
            state_bytes     BLOB,
            updated_at      TEXT NOT NULL DEFAULT (datetime('now')),
            FOREIGN KEY (profile_id) REFERENCES profiles(profile_id) ON DELETE CASCADE
        );

        -- From engagement.py: event counts by type
        CREATE TABLE IF NOT EXISTS engagement_metrics (
            id              INTEGER PRIMARY KEY AUTOINCREMENT,
            profile_id      TEXT NOT NULL,
            metric_type     TEXT NOT NULL,
            value           REAL NOT NULL DEFAULT 1.0,
            updated_at      TEXT NOT NULL DEFAULT (datetime('now')),
            FOREIGN KEY (profile_id) REFERENCES profiles(profile_id) ON DELETE CASCADE
        );
        CREATE INDEX IF NOT EXISTS idx_engagement_profile
            ON engagement_metrics(profile_id, metric_type);

        -- From signals.py: per-channel hit/miss tracking
        CREATE TABLE IF NOT EXISTS channel_credits (
            id              INTEGER PRIMARY KEY AUTOINCREMENT,
            profile_id      TEXT NOT NULL,
            query_type      TEXT NOT NULL,
            channel         TEXT NOT NULL,
            hits            INTEGER NOT NULL DEFAULT 0,
            total           INTEGER NOT NULL DEFAULT 0,
            updated_at      TEXT NOT NULL DEFAULT (datetime('now')),
            FOREIGN KEY (profile_id) REFERENCES profiles(profile_id) ON DELETE CASCADE
        );
        CREATE INDEX IF NOT EXISTS idx_ccredits_profile
            ON channel_credits(profile_id, query_type);

        -- From signals.py: co-retrieved fact pairs
        CREATE TABLE IF NOT EXISTS co_retrieval_edges (
            id              INTEGER PRIMARY KEY AUTOINCREMENT,
            profile_id      TEXT NOT NULL,
            fact_id_a       TEXT NOT NULL,
            fact_id_b       TEXT NOT NULL,
            co_count        INTEGER NOT NULL DEFAULT 1,
            updated_at      TEXT NOT NULL DEFAULT (datetime('now')),
            FOREIGN KEY (profile_id) REFERENCES profiles(profile_id) ON DELETE CASCADE
        );
        CREATE INDEX IF NOT EXISTS idx_coret_profile
            ON co_retrieval_edges(profile_id);

        -- From workflows.py: action event log
        CREATE TABLE IF NOT EXISTS workflow_actions (
            id              INTEGER PRIMARY KEY AUTOINCREMENT,
            profile_id      TEXT NOT NULL,
            action          TEXT NOT NULL,
            metadata        TEXT NOT NULL DEFAULT '{}',
            created_at      TEXT NOT NULL DEFAULT (datetime('now')),
            FOREIGN KEY (profile_id) REFERENCES profiles(profile_id) ON DELETE CASCADE
        );
        CREATE INDEX IF NOT EXISTS idx_wfactions_profile
            ON workflow_actions(profile_id, created_at DESC);

        -- From workflows.py: mined workflow patterns
        CREATE TABLE IF NOT EXISTS workflow_patterns (
            id              INTEGER PRIMARY KEY AUTOINCREMENT,
            profile_id      TEXT NOT NULL,
            pattern_type    TEXT NOT NULL,
            pattern_key     TEXT NOT NULL,
            pattern_value   TEXT NOT NULL DEFAULT '',
            confidence      REAL NOT NULL DEFAULT 0.0,
            evidence_count  INTEGER NOT NULL DEFAULT 0,
            created_at      TEXT NOT NULL DEFAULT (datetime('now')),
            FOREIGN KEY (profile_id) REFERENCES profiles(profile_id) ON DELETE CASCADE
        );
        CREATE INDEX IF NOT EXISTS idx_wfpatterns_profile
            ON workflow_patterns(profile_id, pattern_type);

        -- From source_quality.py: beta-binomial alpha/beta per source
        CREATE TABLE IF NOT EXISTS source_quality (
            id              INTEGER PRIMARY KEY AUTOINCREMENT,
            profile_id      TEXT NOT NULL,
            source_id       TEXT NOT NULL,
            alpha           REAL NOT NULL DEFAULT 1.0,
            beta            REAL NOT NULL DEFAULT 1.0,
            updated_at      TEXT NOT NULL DEFAULT (datetime('now')),
            FOREIGN KEY (profile_id) REFERENCES profiles(profile_id) ON DELETE CASCADE,
            UNIQUE(profile_id, source_id)
        );

        -- From cross_project.py: cross-profile pattern transfer
        CREATE TABLE IF NOT EXISTS transferable_patterns (
            id              INTEGER PRIMARY KEY AUTOINCREMENT,
            profile_id      TEXT NOT NULL,
            pattern_type    TEXT NOT NULL,
            pattern_key     TEXT NOT NULL,
            pattern_value   TEXT NOT NULL DEFAULT '',
            confidence      REAL NOT NULL DEFAULT 0.0,
            decay_factor    REAL NOT NULL DEFAULT 1.0,
            evidence_count  INTEGER NOT NULL DEFAULT 0,
            contradictions  INTEGER NOT NULL DEFAULT 0,
            created_at      TEXT NOT NULL DEFAULT (datetime('now')),
            FOREIGN KEY (profile_id) REFERENCES profiles(profile_id) ON DELETE CASCADE
        );
        CREATE INDEX IF NOT EXISTS idx_tpatterns_profile
            ON transferable_patterns(profile_id, pattern_type);
    ")
}

/// Drop all learning tables (for rollback/testing).
pub fn drop_learning_tables(conn: &Connection) -> rusqlite::Result<()> {
    conn.execute_batch("
        DROP TABLE IF EXISTS transferable_patterns;
        DROP TABLE IF EXISTS source_quality;
        DROP TABLE IF EXISTS workflow_patterns;
        DROP TABLE IF EXISTS workflow_actions;
        DROP TABLE IF EXISTS co_retrieval_edges;
        DROP TABLE IF EXISTS channel_credits;
        DROP TABLE IF EXISTS engagement_metrics;
        DROP TABLE IF EXISTS learning_model_state;
        DROP TABLE IF EXISTS learning_features;
        DROP TABLE IF EXISTS learning_signals;
    ")
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::storage::schema;

    #[test]
    fn test_create_learning_tables() {
        let conn = Connection::open_in_memory().unwrap();
        schema::create_all_tables(&conn).unwrap();

        // Verify all 10 tables exist
        let tables: Vec<String> = conn
            .prepare("SELECT name FROM sqlite_master WHERE type='table' ORDER BY name")
            .unwrap()
            .query_map([], |row| row.get(0))
            .unwrap()
            .filter_map(|r| r.ok())
            .collect();

        for expected in &[
            "learning_signals", "learning_features", "learning_model_state",
            "engagement_metrics", "channel_credits", "co_retrieval_edges",
            "workflow_actions", "workflow_patterns", "source_quality",
            "transferable_patterns",
        ] {
            assert!(tables.contains(&expected.to_string()), "missing table: {expected}");
        }
    }

    #[test]
    fn test_idempotent() {
        let conn = Connection::open_in_memory().unwrap();
        schema::create_all_tables(&conn).unwrap();
        // Second call should not error
        create_learning_tables(&conn).unwrap();
    }

    #[test]
    fn test_drop_learning_tables() {
        let conn = Connection::open_in_memory().unwrap();
        schema::create_all_tables(&conn).unwrap();
        drop_learning_tables(&conn).unwrap();

        let count: i64 = conn.query_row(
            "SELECT COUNT(*) FROM sqlite_master WHERE type='table' AND name LIKE 'learning_%'",
            [], |row| row.get(0),
        ).unwrap();
        assert_eq!(count, 0);

        // Also verify non-learning_ prefixed tables are dropped
        for table in &["engagement_metrics", "channel_credits", "co_retrieval_edges",
                       "workflow_actions", "workflow_patterns", "source_quality",
                       "transferable_patterns"] {
            let exists: i64 = conn.query_row(
                &format!("SELECT COUNT(*) FROM sqlite_master WHERE type='table' AND name='{table}'"),
                [], |row| row.get(0),
            ).unwrap();
            assert_eq!(exists, 0, "table {table} should be dropped");
        }
    }
}
