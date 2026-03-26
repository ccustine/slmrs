//! SuperLocalMemory V3 - Database Manager
//!
//! SQLite with WAL, profile-scoped CRUD, FTS5 search.
//! Wraps rusqlite::Connection with typed CRUD for all core models.

use std::collections::HashMap;
use std::path::Path;

use anyhow::{Context, Result};
use rusqlite::{params, Connection};

use crate::models::*;
use crate::storage::schema;

// ---------------------------------------------------------------------------
// JSON helpers (match Python _jl / _jd)
// ---------------------------------------------------------------------------

fn json_load_vec_string(raw: Option<String>) -> Vec<String> {
    match raw {
        Some(s) if !s.is_empty() => serde_json::from_str(&s).unwrap_or_default(),
        _ => Vec::new(),
    }
}

fn json_load_vec_f32(raw: Option<String>) -> Option<Vec<f32>> {
    match raw {
        Some(s) if !s.is_empty() => serde_json::from_str(&s).ok(),
        _ => None,
    }
}

fn json_dump_vec_f32(v: &Option<Vec<f32>>) -> Option<String> {
    v.as_ref().map(|vec| serde_json::to_string(vec).unwrap_or_default())
}

// ---------------------------------------------------------------------------
// DatabaseManager
// ---------------------------------------------------------------------------

pub struct DatabaseManager {
    conn: Connection,
}

impl DatabaseManager {
    /// Open (or create) the database at `path` with WAL, busy_timeout, and
    /// foreign keys enabled. Runs full schema creation on first use.
    pub fn new(path: &Path) -> Result<Self> {
        if let Some(parent) = path.parent() {
            std::fs::create_dir_all(parent)
                .with_context(|| format!("creating db directory: {}", parent.display()))?;
        }

        let conn = Connection::open(path)
            .with_context(|| format!("opening database: {}", path.display()))?;

        conn.pragma_update(None, "journal_mode", "WAL")?;
        conn.pragma_update(None, "busy_timeout", 5000)?;
        conn.pragma_update(None, "foreign_keys", "ON")?;

        schema::create_all_tables(&conn)?;

        Ok(Self { conn })
    }

    // ------------------------------------------------------------------
    // Memories
    // ------------------------------------------------------------------

    pub fn store_memory(&self, record: &MemoryRecord) -> Result<()> {
        self.conn.execute(
            "INSERT OR REPLACE INTO memories
               (memory_id, profile_id, content, session_id, speaker,
                role, session_date, created_at, metadata_json)
               VALUES (?1,?2,?3,?4,?5,?6,?7,?8,?9)",
            params![
                record.memory_id,
                record.profile_id,
                record.content,
                record.session_id,
                record.speaker,
                record.role,
                record.session_date,
                record.created_at,
                serde_json::to_string(&record.metadata)?,
            ],
        )?;
        Ok(())
    }

    // ------------------------------------------------------------------
    // Atomic Facts
    // ------------------------------------------------------------------

    pub fn store_fact(&self, fact: &AtomicFact) -> Result<()> {
        self.conn.execute(
            "INSERT OR REPLACE INTO atomic_facts
               (fact_id, memory_id, profile_id, content, fact_type,
                entities_json, canonical_entities_json,
                observation_date, referenced_date, interval_start, interval_end,
                confidence, importance, evidence_count, access_count,
                source_turn_ids_json, session_id,
                embedding, fisher_mean, fisher_variance,
                lifecycle, langevin_position,
                emotional_valence, emotional_arousal, signal_type, created_at)
               VALUES (?1,?2,?3,?4,?5,?6,?7,?8,?9,?10,?11,?12,?13,?14,?15,
                       ?16,?17,?18,?19,?20,?21,?22,?23,?24,?25,?26)",
            params![
                fact.fact_id,
                fact.memory_id,
                fact.profile_id,
                fact.content,
                fact.fact_type.as_str(),
                serde_json::to_string(&fact.entities)?,
                serde_json::to_string(&fact.canonical_entities)?,
                fact.observation_date,
                fact.referenced_date,
                fact.interval_start,
                fact.interval_end,
                fact.confidence,
                fact.importance,
                fact.evidence_count,
                fact.access_count,
                serde_json::to_string(&fact.source_turn_ids)?,
                fact.session_id,
                json_dump_vec_f32(&fact.embedding),
                json_dump_vec_f32(&fact.fisher_mean),
                json_dump_vec_f32(&fact.fisher_variance),
                fact.lifecycle.as_str(),
                json_dump_vec_f32(&fact.langevin_position),
                fact.emotional_valence,
                fact.emotional_arousal,
                fact.signal_type.as_str(),
                fact.created_at,
            ],
        )?;
        Ok(())
    }

    fn row_to_fact(row: &rusqlite::Row<'_>) -> rusqlite::Result<AtomicFact> {
        Ok(AtomicFact {
            fact_id: row.get("fact_id")?,
            memory_id: row.get("memory_id")?,
            profile_id: row.get("profile_id")?,
            content: row.get("content")?,
            fact_type: row.get::<_, String>("fact_type")?
                .parse().unwrap_or_default(),
            entities: json_load_vec_string(row.get("entities_json")?),
            canonical_entities: json_load_vec_string(row.get("canonical_entities_json")?),
            observation_date: row.get("observation_date")?,
            referenced_date: row.get("referenced_date")?,
            interval_start: row.get("interval_start")?,
            interval_end: row.get("interval_end")?,
            confidence: row.get("confidence")?,
            importance: row.get("importance")?,
            evidence_count: row.get("evidence_count")?,
            access_count: row.get("access_count")?,
            source_turn_ids: json_load_vec_string(row.get("source_turn_ids_json")?),
            session_id: row.get::<_, Option<String>>("session_id")?
                .unwrap_or_default(),
            embedding: json_load_vec_f32(row.get("embedding")?),
            fisher_mean: json_load_vec_f32(row.get("fisher_mean")?),
            fisher_variance: json_load_vec_f32(row.get("fisher_variance")?),
            lifecycle: row.get::<_, Option<String>>("lifecycle")?
                .and_then(|s| s.parse().ok())
                .unwrap_or_default(),
            langevin_position: json_load_vec_f32(row.get("langevin_position")?),
            emotional_valence: row.get::<_, Option<f64>>("emotional_valence")?
                .unwrap_or(0.0),
            emotional_arousal: row.get::<_, Option<f64>>("emotional_arousal")?
                .unwrap_or(0.0),
            signal_type: row.get::<_, Option<String>>("signal_type")?
                .and_then(|s| s.parse().ok())
                .unwrap_or_default(),
            created_at: row.get("created_at")?,
        })
    }

    pub fn get_facts_by_profile(
        &self,
        profile_id: &str,
        limit: i64,
    ) -> Result<Vec<AtomicFact>> {
        let mut stmt = self.conn.prepare(
            "SELECT * FROM atomic_facts WHERE profile_id = ?1
             ORDER BY created_at DESC LIMIT ?2",
        )?;
        let rows = stmt.query_map(params![profile_id, limit], Self::row_to_fact)?;
        rows.collect::<rusqlite::Result<Vec<_>>>()
            .map_err(Into::into)
    }

    pub fn search_fts(&self, query: &str, limit: i64) -> Result<Vec<AtomicFact>> {
        let mut stmt = self.conn.prepare(
            "SELECT f.* FROM atomic_facts_fts AS fts
               JOIN atomic_facts AS f ON f.fact_id = fts.fact_id
               WHERE fts.atomic_facts_fts MATCH ?1
               ORDER BY fts.rank LIMIT ?2",
        )?;
        let rows = stmt.query_map(params![query, limit], Self::row_to_fact)?;
        rows.collect::<rusqlite::Result<Vec<_>>>()
            .map_err(Into::into)
    }

    pub fn get_fact_by_id(&self, fact_id: &str) -> Result<Option<AtomicFact>> {
        let mut stmt = self.conn.prepare(
            "SELECT * FROM atomic_facts WHERE fact_id = ?1",
        )?;
        let mut rows = stmt.query_map(params![fact_id], Self::row_to_fact)?;
        match rows.next() {
            Some(row) => Ok(Some(row?)),
            None => Ok(None),
        }
    }

    pub fn delete_fact(&self, fact_id: &str) -> Result<bool> {
        let changed = self.conn.execute(
            "DELETE FROM atomic_facts WHERE fact_id = ?1",
            params![fact_id],
        )?;
        Ok(changed > 0)
    }

    pub fn update_fact_content(&self, fact_id: &str, content: &str) -> Result<bool> {
        let changed = self.conn.execute(
            "UPDATE atomic_facts SET content = ?1 WHERE fact_id = ?2",
            params![content, fact_id],
        )?;
        Ok(changed > 0)
    }

    pub fn increment_access_count(&self, fact_id: &str) -> Result<()> {
        self.conn.execute(
            "UPDATE atomic_facts SET access_count = access_count + 1 WHERE fact_id = ?1",
            params![fact_id],
        )?;
        Ok(())
    }

    pub fn get_fact_count(&self, profile_id: &str) -> Result<i64> {
        let count: i64 = self.conn.query_row(
            "SELECT COUNT(*) FROM atomic_facts WHERE profile_id = ?1",
            params![profile_id],
            |row| row.get(0),
        )?;
        Ok(count)
    }

    // ------------------------------------------------------------------
    // Canonical Entities
    // ------------------------------------------------------------------

    pub fn store_entity(&self, entity: &CanonicalEntity) -> Result<()> {
        self.conn.execute(
            "INSERT OR REPLACE INTO canonical_entities
               (entity_id, profile_id, canonical_name, entity_type,
                first_seen, last_seen, fact_count)
               VALUES (?1,?2,?3,?4,?5,?6,?7)",
            params![
                entity.entity_id,
                entity.profile_id,
                entity.canonical_name,
                entity.entity_type,
                entity.first_seen,
                entity.last_seen,
                entity.fact_count,
            ],
        )?;
        Ok(())
    }

    pub fn get_entities_by_profile(
        &self,
        profile_id: &str,
    ) -> Result<Vec<CanonicalEntity>> {
        let mut stmt = self.conn.prepare(
            "SELECT * FROM canonical_entities WHERE profile_id = ?1
             ORDER BY last_seen DESC",
        )?;
        let rows = stmt.query_map(params![profile_id], |row| {
            Ok(CanonicalEntity {
                entity_id: row.get("entity_id")?,
                profile_id: row.get("profile_id")?,
                canonical_name: row.get("canonical_name")?,
                entity_type: row.get("entity_type")?,
                first_seen: row.get("first_seen")?,
                last_seen: row.get("last_seen")?,
                fact_count: row.get("fact_count")?,
            })
        })?;
        rows.collect::<rusqlite::Result<Vec<_>>>()
            .map_err(Into::into)
    }

    pub fn get_entity_count(&self, profile_id: &str) -> Result<i64> {
        let count: i64 = self.conn.query_row(
            "SELECT COUNT(*) FROM canonical_entities WHERE profile_id = ?1",
            params![profile_id],
            |row| row.get(0),
        )?;
        Ok(count)
    }

    // ------------------------------------------------------------------
    // Graph Edges
    // ------------------------------------------------------------------

    pub fn store_edge(&self, edge: &GraphEdge) -> Result<()> {
        self.conn.execute(
            "INSERT OR REPLACE INTO graph_edges
               (edge_id, profile_id, source_id, target_id, edge_type, weight, created_at)
               VALUES (?1,?2,?3,?4,?5,?6,?7)",
            params![
                edge.edge_id,
                edge.profile_id,
                edge.source_id,
                edge.target_id,
                edge.edge_type.as_str(),
                edge.weight,
                edge.created_at,
            ],
        )?;
        Ok(())
    }

    pub fn get_edges_by_profile(&self, profile_id: &str) -> Result<Vec<GraphEdge>> {
        let mut stmt = self.conn.prepare(
            "SELECT * FROM graph_edges WHERE profile_id = ?1
             ORDER BY created_at DESC",
        )?;
        let rows = stmt.query_map(params![profile_id], |row| {
            Ok(GraphEdge {
                edge_id: row.get("edge_id")?,
                profile_id: row.get("profile_id")?,
                source_id: row.get("source_id")?,
                target_id: row.get("target_id")?,
                edge_type: row.get::<_, String>("edge_type")?
                    .parse().unwrap_or_default(),
                weight: row.get("weight")?,
                created_at: row.get("created_at")?,
            })
        })?;
        rows.collect::<rusqlite::Result<Vec<_>>>()
            .map_err(Into::into)
    }

    pub fn get_edge_count(&self, profile_id: &str) -> Result<i64> {
        let count: i64 = self.conn.query_row(
            "SELECT COUNT(*) FROM graph_edges WHERE profile_id = ?1",
            params![profile_id],
            |row| row.get(0),
        )?;
        Ok(count)
    }

    // ------------------------------------------------------------------
    // Trust Scores
    // ------------------------------------------------------------------

    pub fn store_trust_score(&self, score: &TrustScore) -> Result<()> {
        self.conn.execute(
            "INSERT OR REPLACE INTO trust_scores
               (trust_id, profile_id, target_type, target_id,
                trust_score, evidence_count, last_updated)
               VALUES (?1,?2,?3,?4,?5,?6,?7)",
            params![
                score.trust_id,
                score.profile_id,
                score.target_type,
                score.target_id,
                score.trust_score,
                score.evidence_count,
                score.last_updated,
            ],
        )?;
        Ok(())
    }

    pub fn get_trust_scores_by_profile(
        &self,
        profile_id: &str,
    ) -> Result<Vec<TrustScore>> {
        let mut stmt = self.conn.prepare(
            "SELECT * FROM trust_scores WHERE profile_id = ?1
             ORDER BY last_updated DESC",
        )?;
        let rows = stmt.query_map(params![profile_id], |row| {
            Ok(TrustScore {
                trust_id: row.get("trust_id")?,
                profile_id: row.get("profile_id")?,
                target_type: row.get("target_type")?,
                target_id: row.get("target_id")?,
                trust_score: row.get("trust_score")?,
                evidence_count: row.get("evidence_count")?,
                last_updated: row.get("last_updated")?,
            })
        })?;
        rows.collect::<rusqlite::Result<Vec<_>>>()
            .map_err(Into::into)
    }

    // ------------------------------------------------------------------
    // Provenance
    // ------------------------------------------------------------------

    pub fn store_provenance(&self, record: &ProvenanceRecord) -> Result<()> {
        self.conn.execute(
            "INSERT OR REPLACE INTO provenance
               (provenance_id, profile_id, fact_id, source_type,
                source_id, created_by, timestamp)
               VALUES (?1,?2,?3,?4,?5,?6,?7)",
            params![
                record.provenance_id,
                record.profile_id,
                record.fact_id,
                record.source_type,
                record.source_id,
                record.created_by,
                record.timestamp,
            ],
        )?;
        Ok(())
    }

    // ------------------------------------------------------------------
    // Compliance Audit
    // ------------------------------------------------------------------

    pub fn store_audit_entry(&self, entry: &ComplianceAuditEntry) -> Result<()> {
        self.conn.execute(
            "INSERT OR REPLACE INTO compliance_audit
               (audit_id, profile_id, action, target_type,
                target_id, details, timestamp)
               VALUES (?1,?2,?3,?4,?5,?6,?7)",
            params![
                entry.audit_id,
                entry.profile_id,
                entry.action,
                entry.target_type,
                entry.target_id,
                entry.details,
                entry.timestamp,
            ],
        )?;
        Ok(())
    }

    // ------------------------------------------------------------------
    // Profiles
    // ------------------------------------------------------------------

    pub fn store_profile(&self, profile: &Profile) -> Result<()> {
        self.conn.execute(
            "INSERT OR REPLACE INTO profiles
               (profile_id, name, description, personality, mode,
                created_at, last_used, config_json)
               VALUES (?1,?2,?3,?4,?5,?6,?7,?8)",
            params![
                profile.profile_id,
                profile.name,
                profile.description,
                profile.personality,
                profile.mode.as_str(),
                profile.created_at,
                profile.last_used,
                serde_json::to_string(&profile.config)?,
            ],
        )?;
        Ok(())
    }

    pub fn get_profile(&self, profile_id: &str) -> Result<Option<Profile>> {
        let mut stmt = self.conn.prepare(
            "SELECT * FROM profiles WHERE profile_id = ?1",
        )?;
        let mut rows = stmt.query_map(params![profile_id], |row| {
            let config_json: String = row.get("config_json")?;
            let config: HashMap<String, serde_json::Value> =
                serde_json::from_str(&config_json).unwrap_or_default();
            Ok(Profile {
                profile_id: row.get("profile_id")?,
                name: row.get("name")?,
                description: row.get("description")?,
                personality: row.get("personality")?,
                mode: row.get::<_, String>("mode")?
                    .parse().unwrap_or_default(),
                created_at: row.get("created_at")?,
                last_used: row.get("last_used")?,
                config,
            })
        })?;
        match rows.next() {
            Some(row) => Ok(Some(row?)),
            None => Ok(None),
        }
    }

    // ------------------------------------------------------------------
    // Database stats
    // ------------------------------------------------------------------

    pub fn db_size_mb(&self) -> Result<f64> {
        let page_count: i64 = self.conn.pragma_query_value(
            None, "page_count", |row| row.get(0),
        )?;
        let page_size: i64 = self.conn.pragma_query_value(
            None, "page_size", |row| row.get(0),
        )?;
        Ok((page_count * page_size) as f64 / (1024.0 * 1024.0))
    }
}
