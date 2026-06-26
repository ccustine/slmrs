//! V3.3 Schema Extensions
//!
//! Python source: storage/schema_v33.py
//!
//! Includes 6 new tables for v3.3 functionality: 
//! fact_retention, polar_embeddings, embedding_quantization_metadata,
//! ccq_consolidated_blocks, ccq_audit_log, soft_prompt_templates

use rusqlite::Connection;

/// All V3.3 table names in creation order.
pub const V33_TABLES: &[&str] = &[
    "fact_retention",
    "polar_embeddings",
    "embedding_quantization_metadata",
    "ccq_consolidated_blocks",
    "ccq_audit_log",
    "soft_prompt_templates",
];

/// DDL statements for V3.3 tables.
const V33_DDL: &[&str] = &[
    "CREATE TABLE IF NOT EXISTS fact_retention (
        fact_id TEXT PRIMARY KEY,
        profile_id TEXT NOT NULL DEFAULT 'default',
        last_accessed_at TEXT NOT NULL DEFAULT (datetime('now')),
        retention_score REAL NOT NULL DEFAULT 1.0,
        decay_rate REAL NOT NULL DEFAULT 0.01,
        
        FOREIGN KEY (fact_id) REFERENCES atomic_facts(fact_id) ON DELETE CASCADE,
        FOREIGN KEY (profile_id) REFERENCES profiles(profile_id) ON DELETE CASCADE
    );
    CREATE INDEX IF NOT EXISTS idx_retention_profile
        ON fact_retention(profile_id);",
        
    "CREATE TABLE IF NOT EXISTS polar_embeddings (
        fact_id TEXT PRIMARY KEY,
        profile_id TEXT NOT NULL DEFAULT 'default',
        polar_data BLOB NOT NULL,
        
        FOREIGN KEY (fact_id) REFERENCES atomic_facts(fact_id) ON DELETE CASCADE,
        FOREIGN KEY (profile_id) REFERENCES profiles(profile_id) ON DELETE CASCADE
    );
    CREATE INDEX IF NOT EXISTS idx_polar_profile 
        ON polar_embeddings(profile_id);",
        
    "CREATE TABLE IF NOT EXISTS embedding_quantization_metadata (
        profile_id TEXT PRIMARY KEY,
        quantization_type TEXT NOT NULL DEFAULT 'turbo_quant',
        parameters_json TEXT NOT NULL DEFAULT '{}',
        last_updated TEXT NOT NULL DEFAULT (datetime('now')),
        
        FOREIGN KEY (profile_id) REFERENCES profiles(profile_id) ON DELETE CASCADE
    );",
    
    "CREATE TABLE IF NOT EXISTS ccq_consolidated_blocks (
        block_id TEXT PRIMARY KEY,
        profile_id TEXT NOT NULL DEFAULT 'default',
        content TEXT NOT NULL,
        source_fact_ids_json TEXT NOT NULL DEFAULT '[]',
        created_at TEXT NOT NULL DEFAULT (datetime('now')),
        
        FOREIGN KEY (profile_id) REFERENCES profiles(profile_id) ON DELETE CASCADE
    );
    CREATE INDEX IF NOT EXISTS idx_ccq_blocks_profile
        ON ccq_consolidated_blocks(profile_id);",
        
    "CREATE TABLE IF NOT EXISTS ccq_audit_log (
        log_id TEXT PRIMARY KEY,
        profile_id TEXT NOT NULL DEFAULT 'default',
        action_type TEXT NOT NULL,
        details_json TEXT NOT NULL DEFAULT '{}',
        created_at TEXT NOT NULL DEFAULT (datetime('now')),
        
        FOREIGN KEY (profile_id) REFERENCES profiles(profile_id) ON DELETE CASCADE
    );
    CREATE INDEX IF NOT EXISTS idx_ccq_audit_profile
        ON ccq_audit_log(profile_id);",
        
    "CREATE TABLE IF NOT EXISTS soft_prompt_templates (
        template_id TEXT PRIMARY KEY,
        profile_id TEXT NOT NULL DEFAULT 'default',
        template_name TEXT NOT NULL,
        prompt_content TEXT NOT NULL,
        created_at TEXT NOT NULL DEFAULT (datetime('now')),
        
        FOREIGN KEY (profile_id) REFERENCES profiles(profile_id) ON DELETE CASCADE
    );
    CREATE INDEX IF NOT EXISTS idx_soft_prompt_profile
        ON soft_prompt_templates(profile_id);",
];

/// Create all V3.3 tables. Safe to call repeatedly (IF NOT EXISTS).
pub fn create_v33_tables(conn: &Connection) -> anyhow::Result<()> {
    for ddl in V33_DDL {
        conn.execute_batch(ddl)?;
    }
    Ok(())
}

/// Drop all V3.3 tables in reverse FK order. For testing/rollback only.
pub fn drop_v33_tables(conn: &Connection) -> anyhow::Result<()> {
    for table in V33_TABLES.iter().rev() {
        conn.execute_batch(&format!("DROP TABLE IF EXISTS {table}"))?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::storage::schema::create_all_tables;

    #[test]
    fn test_v33_tables_created() {
        let conn = Connection::open_in_memory().unwrap();
        create_all_tables(&conn).unwrap();
        create_v33_tables(&conn).unwrap();

        for table in V33_TABLES {
            let count: i64 = conn
                .query_row(
                    &format!(
                        "SELECT COUNT(*) FROM sqlite_master WHERE type='table' AND name='{table}'"
                    ),
                    [],
                    |row| row.get(0),
                )
                .unwrap();
            assert_eq!(count, 1, "table {table} should exist");
        }
    }

    #[test]
    fn test_v33_idempotent() {
        let conn = Connection::open_in_memory().unwrap();
        create_all_tables(&conn).unwrap();
        create_v33_tables(&conn).unwrap();
        // Second call should not error
        create_v33_tables(&conn).unwrap();
    }

    #[test]
    fn test_v33_rollback() {
        let conn = Connection::open_in_memory().unwrap();
        create_all_tables(&conn).unwrap();
        create_v33_tables(&conn).unwrap();
        drop_v33_tables(&conn).unwrap();

        for table in V33_TABLES {
            let count: i64 = conn
                .query_row(
                    &format!(
                        "SELECT COUNT(*) FROM sqlite_master WHERE type='table' AND name='{table}'"
                    ),
                    [],
                    |row| row.get(0),
                )
                .unwrap();
            assert_eq!(count, 0, "table {table} should be dropped");
        }
    }
}
