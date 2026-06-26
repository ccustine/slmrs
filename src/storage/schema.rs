//! Database schema (DDL) - all table definitions, indexes, FTS5, and triggers.
//!
//! Python source: storage/schema.py
//!
//! create_all_tables() -> create_all_tables() in storage/schema.py
//!
//! Tables mirror the Python schema exactly. Safe to call repeatedly (IF NOT EXISTS).
//! Seeds schema_version row and default profile on first run.

use rusqlite::Connection;

/// Schema version for migration tracking.
/// SYNC: schema must be compatible with Python storage/schema.py tables
/// Version 1: Initial v3.1.x schema
/// Version 2: v3.2 associative memory extension (8 new tables)
/// Version 3: v3.3 schema migration (6 new tables)
pub const SCHEMA_VERSION: i32 = 3;

/// Create every table, index, trigger, and FTS5 virtual table.
///
/// Safe to call repeatedly - all statements use IF NOT EXISTS.
/// Seeds the schema_version row and default profile on first run.
pub fn create_all_tables(conn: &Connection) -> anyhow::Result<()> {
    conn.execute_batch(
        "CREATE TABLE IF NOT EXISTS schema_version (
            version     INTEGER NOT NULL,
            applied_at  TEXT    NOT NULL DEFAULT (datetime('now')),
            description TEXT    NOT NULL DEFAULT ''
        );",
    )?;

    conn.execute_batch(
        "CREATE TABLE IF NOT EXISTS profiles (
            profile_id   TEXT PRIMARY KEY,
            name         TEXT NOT NULL,
            description  TEXT NOT NULL DEFAULT '',
            personality  TEXT NOT NULL DEFAULT '',
            mode         TEXT NOT NULL DEFAULT 'a'
                              CHECK (mode IN ('a', 'b', 'c')),
            created_at   TEXT NOT NULL DEFAULT (datetime('now')),
            last_used    TEXT,
            config_json  TEXT NOT NULL DEFAULT '{}'
        );",
    )?;

    conn.execute_batch(
        "CREATE TABLE IF NOT EXISTS memories (
            memory_id    TEXT PRIMARY KEY,
            profile_id   TEXT NOT NULL DEFAULT 'default',
            content      TEXT NOT NULL,
            session_id   TEXT NOT NULL DEFAULT '',
            speaker      TEXT NOT NULL DEFAULT '',
            role         TEXT NOT NULL DEFAULT '',
            session_date TEXT,
            created_at   TEXT NOT NULL DEFAULT (datetime('now')),
            metadata_json TEXT NOT NULL DEFAULT '{}',

            FOREIGN KEY (profile_id) REFERENCES profiles (profile_id)
                ON DELETE CASCADE
        );

        CREATE INDEX IF NOT EXISTS idx_memories_profile
            ON memories (profile_id);
        CREATE INDEX IF NOT EXISTS idx_memories_session
            ON memories (profile_id, session_id);
        CREATE INDEX IF NOT EXISTS idx_memories_created
            ON memories (created_at);",
    )?;

    conn.execute_batch(
        "CREATE TABLE IF NOT EXISTS atomic_facts (
            fact_id            TEXT PRIMARY KEY,
            memory_id          TEXT NOT NULL,
            profile_id         TEXT NOT NULL DEFAULT 'default',
            content            TEXT NOT NULL,
            fact_type          TEXT NOT NULL DEFAULT 'semantic'
                                    CHECK (fact_type IN (
                                        'episodic', 'semantic', 'opinion', 'temporal'
                                    )),
            entities_json           TEXT NOT NULL DEFAULT '[]',
            canonical_entities_json TEXT NOT NULL DEFAULT '[]',
            observation_date   TEXT,
            referenced_date    TEXT,
            interval_start     TEXT,
            interval_end       TEXT,
            confidence         REAL NOT NULL DEFAULT 1.0,
            importance         REAL NOT NULL DEFAULT 0.5,
            evidence_count     INTEGER NOT NULL DEFAULT 1,
            access_count       INTEGER NOT NULL DEFAULT 0,
            source_turn_ids_json TEXT NOT NULL DEFAULT '[]',
            session_id           TEXT NOT NULL DEFAULT '',
            embedding          TEXT,
            fisher_mean        TEXT,
            fisher_variance    TEXT,
            lifecycle          TEXT NOT NULL DEFAULT 'active'
                                    CHECK (lifecycle IN (
                                        'active', 'warm', 'cold', 'archived'
                                    )),
            langevin_position  TEXT,
            emotional_valence  REAL NOT NULL DEFAULT 0.0,
            emotional_arousal  REAL NOT NULL DEFAULT 0.0,
            signal_type        TEXT NOT NULL DEFAULT 'factual',
            created_at         TEXT NOT NULL DEFAULT (datetime('now')),

            FOREIGN KEY (memory_id) REFERENCES memories (memory_id)
                ON DELETE CASCADE,
            FOREIGN KEY (profile_id) REFERENCES profiles (profile_id)
                ON DELETE CASCADE
        );

        CREATE INDEX IF NOT EXISTS idx_facts_profile
            ON atomic_facts (profile_id);
        CREATE INDEX IF NOT EXISTS idx_facts_memory
            ON atomic_facts (memory_id);
        CREATE INDEX IF NOT EXISTS idx_facts_type
            ON atomic_facts (profile_id, fact_type);
        CREATE INDEX IF NOT EXISTS idx_facts_lifecycle
            ON atomic_facts (profile_id, lifecycle);
        CREATE INDEX IF NOT EXISTS idx_facts_session
            ON atomic_facts (profile_id, session_id);
        CREATE INDEX IF NOT EXISTS idx_facts_referenced_date
            ON atomic_facts (profile_id, referenced_date)
            WHERE referenced_date IS NOT NULL;
        CREATE INDEX IF NOT EXISTS idx_facts_interval
            ON atomic_facts (profile_id, interval_start, interval_end)
            WHERE interval_start IS NOT NULL;",
    )?;

    conn.execute_batch(
        "CREATE TABLE IF NOT EXISTS canonical_entities (
            entity_id       TEXT PRIMARY KEY,
            profile_id      TEXT NOT NULL DEFAULT 'default',
            canonical_name  TEXT NOT NULL,
            entity_type     TEXT NOT NULL DEFAULT '',
            first_seen      TEXT NOT NULL DEFAULT (datetime('now')),
            last_seen       TEXT NOT NULL DEFAULT (datetime('now')),
            fact_count      INTEGER NOT NULL DEFAULT 0,

            FOREIGN KEY (profile_id) REFERENCES profiles (profile_id)
                ON DELETE CASCADE
        );

        CREATE INDEX IF NOT EXISTS idx_entities_profile
            ON canonical_entities (profile_id);
        CREATE INDEX IF NOT EXISTS idx_entities_name_lower
            ON canonical_entities (profile_id, canonical_name COLLATE NOCASE);
        CREATE INDEX IF NOT EXISTS idx_entities_type
            ON canonical_entities (profile_id, entity_type);",
    )?;

    conn.execute_batch(
        "CREATE TABLE IF NOT EXISTS entity_aliases (
            alias_id    TEXT PRIMARY KEY,
            entity_id   TEXT NOT NULL,
            alias       TEXT NOT NULL,
            confidence  REAL NOT NULL DEFAULT 1.0,
            source      TEXT NOT NULL DEFAULT '',

            FOREIGN KEY (entity_id) REFERENCES canonical_entities (entity_id)
                ON DELETE CASCADE
        );

        CREATE INDEX IF NOT EXISTS idx_aliases_entity
            ON entity_aliases (entity_id);
        CREATE INDEX IF NOT EXISTS idx_aliases_lookup
            ON entity_aliases (alias COLLATE NOCASE);",
    )?;

    conn.execute_batch(
        "CREATE TABLE IF NOT EXISTS entity_profiles (
            profile_entry_id   TEXT PRIMARY KEY,
            entity_id          TEXT NOT NULL,
            profile_id         TEXT NOT NULL DEFAULT 'default',
            knowledge_summary  TEXT NOT NULL DEFAULT '',
            fact_ids_json      TEXT NOT NULL DEFAULT '[]',
            last_updated       TEXT NOT NULL DEFAULT (datetime('now')),

            FOREIGN KEY (entity_id) REFERENCES canonical_entities (entity_id)
                ON DELETE CASCADE,
            FOREIGN KEY (profile_id) REFERENCES profiles (profile_id)
                ON DELETE CASCADE
        );

        CREATE INDEX IF NOT EXISTS idx_eprofiles_entity
            ON entity_profiles (entity_id);
        CREATE INDEX IF NOT EXISTS idx_eprofiles_profile
            ON entity_profiles (profile_id);",
    )?;

    conn.execute_batch(
        "CREATE TABLE IF NOT EXISTS memory_scenes (
            scene_id        TEXT PRIMARY KEY,
            profile_id      TEXT NOT NULL DEFAULT 'default',
            theme           TEXT NOT NULL DEFAULT '',
            fact_ids_json   TEXT NOT NULL DEFAULT '[]',
            entity_ids_json TEXT NOT NULL DEFAULT '[]',
            created_at      TEXT NOT NULL DEFAULT (datetime('now')),
            last_updated    TEXT NOT NULL DEFAULT (datetime('now')),

            FOREIGN KEY (profile_id) REFERENCES profiles (profile_id)
                ON DELETE CASCADE
        );

        CREATE INDEX IF NOT EXISTS idx_scenes_profile
            ON memory_scenes (profile_id);",
    )?;

    conn.execute_batch(
        "CREATE TABLE IF NOT EXISTS temporal_events (
            event_id         TEXT PRIMARY KEY,
            profile_id       TEXT NOT NULL DEFAULT 'default',
            entity_id        TEXT NOT NULL,
            fact_id          TEXT NOT NULL,
            observation_date TEXT,
            referenced_date  TEXT,
            interval_start   TEXT,
            interval_end     TEXT,
            description      TEXT NOT NULL DEFAULT '',

            FOREIGN KEY (profile_id) REFERENCES profiles (profile_id)
                ON DELETE CASCADE,
            FOREIGN KEY (entity_id) REFERENCES canonical_entities (entity_id)
                ON DELETE CASCADE,
            FOREIGN KEY (fact_id) REFERENCES atomic_facts (fact_id)
                ON DELETE CASCADE
        );

        CREATE INDEX IF NOT EXISTS idx_tevents_profile
            ON temporal_events (profile_id);
        CREATE INDEX IF NOT EXISTS idx_tevents_entity
            ON temporal_events (profile_id, entity_id);
        CREATE INDEX IF NOT EXISTS idx_tevents_date_range
            ON temporal_events (profile_id, referenced_date)
            WHERE referenced_date IS NOT NULL;",
    )?;

    conn.execute_batch(
        "CREATE TABLE IF NOT EXISTS graph_edges (
            edge_id     TEXT PRIMARY KEY,
            profile_id  TEXT NOT NULL DEFAULT 'default',
            source_id   TEXT NOT NULL,
            target_id   TEXT NOT NULL,
            edge_type   TEXT NOT NULL DEFAULT 'entity'
                             CHECK (edge_type IN (
                                 'entity', 'temporal', 'semantic',
                                 'causal', 'contradiction', 'supersedes'
                             )),
            weight      REAL NOT NULL DEFAULT 1.0,
            created_at  TEXT NOT NULL DEFAULT (datetime('now')),

            FOREIGN KEY (profile_id) REFERENCES profiles (profile_id)
                ON DELETE CASCADE
        );

        CREATE INDEX IF NOT EXISTS idx_edges_profile
            ON graph_edges (profile_id);
        CREATE INDEX IF NOT EXISTS idx_edges_source
            ON graph_edges (profile_id, source_id);
        CREATE INDEX IF NOT EXISTS idx_edges_target
            ON graph_edges (profile_id, target_id);
        CREATE INDEX IF NOT EXISTS idx_edges_type
            ON graph_edges (profile_id, edge_type);",
    )?;

    conn.execute_batch(
        "CREATE TABLE IF NOT EXISTS consolidation_log (
            action_id        TEXT PRIMARY KEY,
            profile_id       TEXT NOT NULL DEFAULT 'default',
            action_type      TEXT NOT NULL DEFAULT 'add'
                                  CHECK (action_type IN (
                                      'add', 'update', 'supersede', 'noop'
                                  )),
            new_fact_id      TEXT NOT NULL DEFAULT '',
            existing_fact_id TEXT NOT NULL DEFAULT '',
            reason           TEXT NOT NULL DEFAULT '',
            timestamp        TEXT NOT NULL DEFAULT (datetime('now')),

            FOREIGN KEY (profile_id) REFERENCES profiles (profile_id)
                ON DELETE CASCADE
        );

        CREATE INDEX IF NOT EXISTS idx_conslog_profile
            ON consolidation_log (profile_id);
        CREATE INDEX IF NOT EXISTS idx_conslog_new_fact
            ON consolidation_log (new_fact_id);",
    )?;

    conn.execute_batch(
        "CREATE TABLE IF NOT EXISTS trust_scores (
            trust_id       TEXT PRIMARY KEY,
            profile_id     TEXT NOT NULL DEFAULT 'default',
            target_type    TEXT NOT NULL DEFAULT '',
            target_id      TEXT NOT NULL DEFAULT '',
            trust_score    REAL NOT NULL DEFAULT 0.5,
            evidence_count INTEGER NOT NULL DEFAULT 0,
            last_updated   TEXT NOT NULL DEFAULT (datetime('now')),

            FOREIGN KEY (profile_id) REFERENCES profiles (profile_id)
                ON DELETE CASCADE
        );

        CREATE INDEX IF NOT EXISTS idx_trust_profile
            ON trust_scores (profile_id);
        CREATE INDEX IF NOT EXISTS idx_trust_target
            ON trust_scores (profile_id, target_type, target_id);",
    )?;

    conn.execute_batch(
        "CREATE TABLE IF NOT EXISTS provenance (
            provenance_id TEXT PRIMARY KEY,
            profile_id    TEXT NOT NULL DEFAULT 'default',
            fact_id       TEXT NOT NULL,
            source_type   TEXT NOT NULL DEFAULT '',
            source_id     TEXT NOT NULL DEFAULT '',
            created_by    TEXT NOT NULL DEFAULT '',
            timestamp     TEXT NOT NULL DEFAULT (datetime('now')),

            FOREIGN KEY (profile_id) REFERENCES profiles (profile_id)
                ON DELETE CASCADE,
            FOREIGN KEY (fact_id) REFERENCES atomic_facts (fact_id)
                ON DELETE CASCADE
        );

        CREATE INDEX IF NOT EXISTS idx_prov_profile
            ON provenance (profile_id);
        CREATE INDEX IF NOT EXISTS idx_prov_fact
            ON provenance (fact_id);",
    )?;

    conn.execute_batch(
        "CREATE TABLE IF NOT EXISTS feedback_records (
            feedback_id   TEXT PRIMARY KEY,
            profile_id    TEXT NOT NULL DEFAULT 'default',
            query         TEXT NOT NULL DEFAULT '',
            fact_id       TEXT NOT NULL,
            feedback_type TEXT NOT NULL DEFAULT '',
            dwell_time_ms INTEGER NOT NULL DEFAULT 0,
            timestamp     TEXT NOT NULL DEFAULT (datetime('now')),

            FOREIGN KEY (profile_id) REFERENCES profiles (profile_id)
                ON DELETE CASCADE,
            FOREIGN KEY (fact_id) REFERENCES atomic_facts (fact_id)
                ON DELETE CASCADE
        );

        CREATE INDEX IF NOT EXISTS idx_feedback_profile
            ON feedback_records (profile_id);
        CREATE INDEX IF NOT EXISTS idx_feedback_fact
            ON feedback_records (fact_id);",
    )?;

    conn.execute_batch(
        "CREATE TABLE IF NOT EXISTS behavioral_patterns (
            pattern_id        TEXT PRIMARY KEY,
            profile_id        TEXT NOT NULL DEFAULT 'default',
            pattern_type      TEXT NOT NULL DEFAULT '',
            pattern_key       TEXT NOT NULL DEFAULT '',
            pattern_value     TEXT NOT NULL DEFAULT '',
            confidence        REAL NOT NULL DEFAULT 0.0,
            observation_count INTEGER NOT NULL DEFAULT 0,
            last_updated      TEXT NOT NULL DEFAULT (datetime('now')),

            FOREIGN KEY (profile_id) REFERENCES profiles (profile_id)
                ON DELETE CASCADE
        );

        CREATE INDEX IF NOT EXISTS idx_bpatterns_profile
            ON behavioral_patterns (profile_id);
        CREATE INDEX IF NOT EXISTS idx_bpatterns_type
            ON behavioral_patterns (profile_id, pattern_type);",
    )?;

    conn.execute_batch(
        "CREATE TABLE IF NOT EXISTS action_outcomes (
            outcome_id    TEXT PRIMARY KEY,
            profile_id    TEXT NOT NULL DEFAULT 'default',
            query         TEXT NOT NULL DEFAULT '',
            fact_ids_json TEXT NOT NULL DEFAULT '[]',
            outcome       TEXT NOT NULL DEFAULT '',
            context_json  TEXT NOT NULL DEFAULT '{}',
            timestamp     TEXT NOT NULL DEFAULT (datetime('now')),

            FOREIGN KEY (profile_id) REFERENCES profiles (profile_id)
                ON DELETE CASCADE
        );

        CREATE INDEX IF NOT EXISTS idx_outcomes_profile
            ON action_outcomes (profile_id);",
    )?;

    conn.execute_batch(
        "CREATE TABLE IF NOT EXISTS compliance_audit (
            audit_id    TEXT PRIMARY KEY,
            profile_id  TEXT NOT NULL DEFAULT 'default',
            action      TEXT NOT NULL DEFAULT '',
            target_type TEXT NOT NULL DEFAULT '',
            target_id   TEXT NOT NULL DEFAULT '',
            details     TEXT NOT NULL DEFAULT '',
            timestamp   TEXT NOT NULL DEFAULT (datetime('now')),

            FOREIGN KEY (profile_id) REFERENCES profiles (profile_id)
                ON DELETE CASCADE
        );

        CREATE INDEX IF NOT EXISTS idx_audit_profile
            ON compliance_audit (profile_id);
        CREATE INDEX IF NOT EXISTS idx_audit_action
            ON compliance_audit (profile_id, action);
        CREATE INDEX IF NOT EXISTS idx_audit_target
            ON compliance_audit (profile_id, target_type, target_id);",
    )?;

    conn.execute_batch(
        "CREATE TABLE IF NOT EXISTS bm25_tokens (
            fact_id    TEXT NOT NULL,
            profile_id TEXT NOT NULL DEFAULT 'default',
            tokens     TEXT NOT NULL DEFAULT '[]',

            PRIMARY KEY (fact_id, profile_id),
            FOREIGN KEY (profile_id) REFERENCES profiles (profile_id)
                ON DELETE CASCADE
        );",
    )?;

    conn.execute_batch(
        "CREATE TABLE IF NOT EXISTS config (
            key        TEXT PRIMARY KEY,
            value      TEXT NOT NULL DEFAULT '',
            updated_at TEXT NOT NULL DEFAULT (datetime('now'))
        );",
    )?;

    conn.execute_batch(
        "CREATE TABLE IF NOT EXISTS events (
            event_id     TEXT PRIMARY KEY,
            event_type   TEXT NOT NULL,
            payload      TEXT NOT NULL DEFAULT '{}',
            source_agent TEXT NOT NULL DEFAULT '',
            timestamp    TEXT NOT NULL
        );

        CREATE INDEX IF NOT EXISTS idx_events_type
            ON events (event_type);
        CREATE INDEX IF NOT EXISTS idx_events_timestamp
            ON events (timestamp DESC);",
    )?;

    // FTS5 virtual table + sync triggers
    conn.execute_batch(
        "CREATE VIRTUAL TABLE IF NOT EXISTS atomic_facts_fts
            USING fts5(
                fact_id UNINDEXED,
                content,
                content='atomic_facts',
                content_rowid='rowid'
            );

        CREATE TRIGGER IF NOT EXISTS atomic_facts_fts_insert
            AFTER INSERT ON atomic_facts
        BEGIN
            INSERT INTO atomic_facts_fts (rowid, fact_id, content)
                VALUES (NEW.rowid, NEW.fact_id, NEW.content);
        END;

        CREATE TRIGGER IF NOT EXISTS atomic_facts_fts_delete
            AFTER DELETE ON atomic_facts
        BEGIN
            INSERT INTO atomic_facts_fts (atomic_facts_fts, rowid, fact_id, content)
                VALUES ('delete', OLD.rowid, OLD.fact_id, OLD.content);
        END;

        CREATE TRIGGER IF NOT EXISTS atomic_facts_fts_update
            AFTER UPDATE OF content ON atomic_facts
        BEGIN
            INSERT INTO atomic_facts_fts (atomic_facts_fts, rowid, fact_id, content)
                VALUES ('delete', OLD.rowid, OLD.fact_id, OLD.content);
            INSERT INTO atomic_facts_fts (rowid, fact_id, content)
                VALUES (NEW.rowid, NEW.fact_id, NEW.content);
        END;",
    )?;

    // --- V3.2 schema extension (additive only) ---
    super::schema_v32::create_v32_tables(conn)?;

    // --- V3.3 schema extension (additive only) ---
    super::schema_v33::create_v33_tables(conn)?;

    // --- Learning subsystem tables ---
    super::schema_learning::create_learning_tables(conn)?;

    // Seed schema version on first run
    let count: i64 = conn.query_row("SELECT COUNT(*) FROM schema_version", [], |row| row.get(0))?;
    if count == 0 {
        conn.execute(
            "INSERT INTO schema_version (version, description) VALUES (?1, ?2)",
            rusqlite::params![SCHEMA_VERSION, "Initial schema with v3.3 extensions"],
        )?;
    }

    // Record v3.2 migration if upgrading from v1
    let max_version: i32 = conn.query_row(
        "SELECT COALESCE(MAX(version), 0) FROM schema_version",
        [],
        |row| row.get(0),
    )?;
    if max_version < 2 {
        conn.execute(
            "INSERT INTO schema_version (version, description) VALUES (?1, ?2)",
            rusqlite::params![2, "v3.2 associative memory: 8 new tables, context gen, auto-linker, spreading activation, temporal validator, consolidation, auto-invoker"],
        )?;
    }

    // Ensure the default profile exists
    conn.execute(
        "INSERT OR IGNORE INTO profiles (profile_id, name) VALUES (?1, ?2)",
        rusqlite::params!["default", "Default Profile"],
    )?;

    Ok(())
}
