//! Spike: Prove rusqlite can fully interoperate with the SuperLocalMemory SQLite database.
//!
//! Usage:
//!   cargo run --bin spike-rusqlite [path/to/memory.db]
//!
//! If the DB exists, opens read-only and queries all key tables + FTS5.
//! If the DB does not exist, creates it with the full schema, inserts test data,
//! and verifies FTS5 search works.

use rusqlite::{params, Connection, OpenFlags};
use std::path::PathBuf;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let db_path = std::env::args()
        .nth(1)
        .map(PathBuf::from)
        .unwrap_or_else(|| {
            let home = std::env::var("HOME").expect("HOME not set");
            PathBuf::from(home).join(".superlocalmemory").join("memory.db")
        });

    println!("Database path: {}", db_path.display());

    if db_path.exists() {
        read_existing_db(&db_path)?;
    } else {
        create_and_verify_db(&db_path)?;
    }

    println!("\nSpike complete - rusqlite is fully compatible.");
    Ok(())
}

// ---------------------------------------------------------------------------
// Read-only path: open existing DB and query everything
// ---------------------------------------------------------------------------

fn read_existing_db(path: &PathBuf) -> Result<(), Box<dyn std::error::Error>> {
    println!("\n--- Opening existing database (read-only) ---\n");

    let conn = Connection::open_with_flags(path, OpenFlags::SQLITE_OPEN_READ_ONLY)?;

    // Verify WAL mode
    let journal_mode: String = conn.pragma_query_value(None, "journal_mode", |row| row.get(0))?;
    println!("Journal mode: {}", journal_mode);
    assert!(
        journal_mode.eq_ignore_ascii_case("wal"),
        "Expected WAL mode, got: {}",
        journal_mode
    );
    println!("  WAL mode verified.\n");

    // atomic_facts: count + sample rows
    let fact_count: i64 = conn.query_row(
        "SELECT COUNT(*) FROM atomic_facts",
        [],
        |row| row.get(0),
    )?;
    println!("atomic_facts: {} rows", fact_count);

    if fact_count > 0 {
        let mut stmt = conn.prepare(
            "SELECT fact_id, content, fact_type, confidence, lifecycle \
             FROM atomic_facts LIMIT 5",
        )?;
        let rows = stmt.query_map([], |row| {
            Ok((
                row.get::<_, String>(0)?,
                row.get::<_, String>(1)?,
                row.get::<_, String>(2)?,
                row.get::<_, f64>(3)?,
                row.get::<_, String>(4)?,
            ))
        })?;
        println!("  Sample rows:");
        for row in rows {
            let (id, content, fact_type, confidence, lifecycle) = row?;
            let preview = if content.len() > 80 {
                format!("{}...", &content[..80])
            } else {
                content.clone()
            };
            println!(
                "    [{}] type={} conf={:.2} life={} | {}",
                &id[..8.min(id.len())],
                fact_type,
                confidence,
                lifecycle,
                preview
            );
        }
    }

    // FTS5 search
    println!("\nFTS5 search test (query: 'memory'):");
    let mut fts_stmt = conn.prepare(
        "SELECT f.fact_id, f.content \
         FROM atomic_facts_fts AS fts \
         JOIN atomic_facts AS f ON f.fact_id = fts.fact_id \
         WHERE fts.atomic_facts_fts MATCH ? \
         ORDER BY fts.rank LIMIT 5",
    )?;
    let fts_rows = fts_stmt.query_map(params!["memory"], |row| {
        Ok((row.get::<_, String>(0)?, row.get::<_, String>(1)?))
    })?;
    let mut fts_count = 0;
    for row in fts_rows {
        let (id, content) = row?;
        let preview = if content.len() > 80 {
            format!("{}...", &content[..80])
        } else {
            content
        };
        println!("  [{}] {}", &id[..8.min(id.len())], preview);
        fts_count += 1;
    }
    println!("  FTS5 returned {} results.", fts_count);

    // canonical_entities count
    let entity_count: i64 = conn.query_row(
        "SELECT COUNT(*) FROM canonical_entities",
        [],
        |row| row.get(0),
    )?;
    println!("\ncanonical_entities: {} rows", entity_count);

    // graph_edges count
    let edge_count: i64 = conn.query_row(
        "SELECT COUNT(*) FROM graph_edges",
        [],
        |row| row.get(0),
    )?;
    println!("graph_edges: {} rows", edge_count);

    // trust_scores count
    let trust_count: i64 = conn.query_row(
        "SELECT COUNT(*) FROM trust_scores",
        [],
        |row| row.get(0),
    )?;
    println!("trust_scores: {} rows", trust_count);

    Ok(())
}

// ---------------------------------------------------------------------------
// Create path: build the full schema, insert test data, verify FTS5
// ---------------------------------------------------------------------------

fn create_and_verify_db(path: &PathBuf) -> Result<(), Box<dyn std::error::Error>> {
    println!("\n--- Creating fresh database with full schema ---\n");

    // Ensure parent directory exists
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent)?;
    }

    let conn = Connection::open(path)?;

    // Set pragmas (matching Python: WAL, busy_timeout, foreign_keys)
    conn.pragma_update(None, "journal_mode", "WAL")?;
    conn.pragma_update(None, "busy_timeout", 5000)?;
    conn.pragma_update(None, "foreign_keys", "ON")?;
    println!("Pragmas set: WAL, busy_timeout=5000, foreign_keys=ON");

    // Create all tables in FK-dependency order
    create_all_tables(&conn)?;
    println!("All tables created.");

    // Seed schema version
    conn.execute(
        "INSERT INTO schema_version (version, description) VALUES (?1, ?2)",
        params![1, "Initial schema - zero dead tables"],
    )?;

    // Seed default profile
    conn.execute(
        "INSERT OR IGNORE INTO profiles (profile_id, name) VALUES (?1, ?2)",
        params!["default", "Default Profile"],
    )?;
    println!("Default profile seeded.");

    // Insert a test memory
    conn.execute(
        "INSERT INTO memories (memory_id, profile_id, content, session_id, speaker, role) \
         VALUES (?1, ?2, ?3, ?4, ?5, ?6)",
        params![
            "mem-test-001",
            "default",
            "The user mentioned they prefer Rust over Python for systems programming.",
            "session-001",
            "user",
            "user"
        ],
    )?;
    println!("Test memory inserted.");

    // Insert a test fact (triggers FTS5 sync via trigger)
    conn.execute(
        "INSERT INTO atomic_facts \
         (fact_id, memory_id, profile_id, content, fact_type, \
          entities_json, canonical_entities_json, \
          confidence, importance, lifecycle, signal_type) \
         VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, ?11)",
        params![
            "fact-test-001",
            "mem-test-001",
            "default",
            "User prefers Rust over Python for systems programming",
            "semantic",
            r#"["Rust", "Python"]"#,
            r#"["entity-rust", "entity-python"]"#,
            0.95,
            0.8,
            "active",
            "factual"
        ],
    )?;
    println!("Test fact inserted.");

    // Insert a test entity
    conn.execute(
        "INSERT INTO canonical_entities \
         (entity_id, profile_id, canonical_name, entity_type, fact_count) \
         VALUES (?1, ?2, ?3, ?4, ?5)",
        params!["entity-rust", "default", "Rust", "technology", 1],
    )?;
    println!("Test entity inserted.");

    // Insert a test edge
    conn.execute(
        "INSERT INTO graph_edges \
         (edge_id, profile_id, source_id, target_id, edge_type, weight) \
         VALUES (?1, ?2, ?3, ?4, ?5, ?6)",
        params![
            "edge-test-001",
            "default",
            "fact-test-001",
            "entity-rust",
            "entity",
            1.0
        ],
    )?;
    println!("Test edge inserted.");

    // Insert a test trust score
    conn.execute(
        "INSERT INTO trust_scores \
         (trust_id, profile_id, target_type, target_id, trust_score, evidence_count) \
         VALUES (?1, ?2, ?3, ?4, ?5, ?6)",
        params!["trust-test-001", "default", "entity", "entity-rust", 0.85, 3],
    )?;
    println!("Test trust score inserted.");

    // Verify FTS5 search finds the inserted fact
    println!("\nFTS5 verification (query: 'Rust'):");
    {
        let mut stmt = conn.prepare(
            "SELECT f.fact_id, f.content \
             FROM atomic_facts_fts AS fts \
             JOIN atomic_facts AS f ON f.fact_id = fts.fact_id \
             WHERE fts.atomic_facts_fts MATCH ?1 \
             ORDER BY fts.rank LIMIT 5",
        )?;
        let results: Vec<(String, String)> = stmt
            .query_map(params!["Rust"], |row| {
                Ok((row.get::<_, String>(0)?, row.get::<_, String>(1)?))
            })?
            .collect::<Result<Vec<_>, _>>()?;

        assert!(
            !results.is_empty(),
            "FTS5 search returned no results - sync trigger may not be working"
        );
        for (id, content) in &results {
            println!("  [{}] {}", id, content);
        }
        println!("  FTS5 returned {} result(s) - triggers working.", results.len());
    }

    // Verify counts
    let fact_count: i64 = conn.query_row("SELECT COUNT(*) FROM atomic_facts", [], |r| r.get(0))?;
    let entity_count: i64 =
        conn.query_row("SELECT COUNT(*) FROM canonical_entities", [], |r| r.get(0))?;
    let edge_count: i64 = conn.query_row("SELECT COUNT(*) FROM graph_edges", [], |r| r.get(0))?;
    let trust_count: i64 = conn.query_row("SELECT COUNT(*) FROM trust_scores", [], |r| r.get(0))?;

    println!("\nFinal counts:");
    println!("  atomic_facts:       {}", fact_count);
    println!("  canonical_entities: {}", entity_count);
    println!("  graph_edges:        {}", edge_count);
    println!("  trust_scores:       {}", trust_count);

    // Verify WAL mode stuck
    let journal_mode: String = conn.pragma_query_value(None, "journal_mode", |row| row.get(0))?;
    assert!(
        journal_mode.eq_ignore_ascii_case("wal"),
        "WAL mode not active: {}",
        journal_mode
    );
    println!("\nWAL mode confirmed active.");

    // Clean up test DB
    drop(conn);
    std::fs::remove_file(path)?;
    // Also remove WAL and SHM files if they exist
    let wal_path = path.with_extension("db-wal");
    let shm_path = path.with_extension("db-shm");
    let _ = std::fs::remove_file(wal_path);
    let _ = std::fs::remove_file(shm_path);
    println!("Test database cleaned up.");

    Ok(())
}

// ---------------------------------------------------------------------------
// Schema DDL - mirrors the Python schema.py exactly
// ---------------------------------------------------------------------------

fn create_all_tables(conn: &Connection) -> Result<(), rusqlite::Error> {
    // Execute each DDL block via execute_batch (supports multi-statement SQL)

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

    Ok(())
}
