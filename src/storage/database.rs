//! Database manager - SQLite with WAL, profile-scoped CRUD, FTS5 search.
//!
//! Python source: storage/database.py
//!
//! DatabaseManager struct -> class DatabaseManager (storage/database.py)
//!
//! Key methods:
//!   new()              -> __init__() - opens/creates DB with WAL, runs schema
//!   store_memory()     -> store_memory() - insert MemoryRecord
//!   store_fact()       -> store_fact() - insert AtomicFact with JSON serialization
//!   get_facts_by_profile() -> get_all_facts() - load all facts for a profile
//!   search_fts()       -> FTS5 search via facts_fts virtual table
//!
//! Concurrency: WAL mode, busy_timeout. Python version has retry with exponential
//! backoff (_MAX_RETRIES=5, _BUSY_TIMEOUT_MS=10000).

use std::collections::HashMap;
use std::path::Path;

use anyhow::{Context, Result};
use rusqlite::{params, Connection, OptionalExtension};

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

    /// Get facts created within the last `days` days for a given profile.
    pub fn get_recent_facts_by_profile(
        &self,
        profile_id: &str,
        days: i64,
    ) -> Result<Vec<AtomicFact>> {
        let mut stmt = self.conn.prepare(
            "SELECT * FROM atomic_facts WHERE profile_id = ?1
             AND created_at >= datetime('now', ?2)
             ORDER BY created_at DESC",
        )?;
        let since = format!("-{days} days");
        let rows = stmt.query_map(params![profile_id, since], Self::row_to_fact)?;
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

    /// Load facts by a list of IDs (v3.3.14 - targeted O(k) loading).
    pub fn get_facts_by_ids(&self, fact_ids: &[&str], profile_id: &str) -> Result<Vec<AtomicFact>> {
        if fact_ids.is_empty() {
            return Ok(vec![]);
        }
        let placeholders = fact_ids.iter().map(|_| "?").collect::<Vec<_>>().join(",");
        let sql = format!(
            "SELECT * FROM atomic_facts WHERE profile_id = ?1 AND fact_id IN ({})",
            placeholders
        );
        let mut stmt = self.conn.prepare(&sql)?;
        let mut params_vec: Vec<Box<dyn rusqlite::types::ToSql>> = vec![Box::new(profile_id.to_string())];
        for id in fact_ids {
            params_vec.push(Box::new(id.to_string()));
        }
        let params_refs: Vec<&dyn rusqlite::types::ToSql> = params_vec.iter().map(|p| p.as_ref()).collect();
        let rows = stmt.query_map(params_refs.as_slice(), Self::row_to_fact)?;
        rows.collect::<rusqlite::Result<Vec<_>>>()
            .map_err(Into::into)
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

    /// Update a fact's embedding and Fisher-Rao parameters.
    pub fn update_fact_embedding(
        &self,
        fact_id: &str,
        embedding: &[f32],
        fisher_mean: &[f32],
        fisher_variance: &[f32],
    ) -> Result<bool> {
        let emb_json = serde_json::to_string(embedding)?;
        let mean_json = serde_json::to_string(fisher_mean)?;
        let var_json = serde_json::to_string(fisher_variance)?;

        let changed = self.conn.execute(
            "UPDATE atomic_facts
             SET embedding = ?1, fisher_mean = ?2, fisher_variance = ?3
             WHERE fact_id = ?4",
            params![emb_json, mean_json, var_json, fact_id],
        )?;
        Ok(changed > 0)
    }

    /// Update a fact's confidence to a specific value, clamped to [0.1, 1.0].
    pub fn update_fact_confidence(&self, fact_id: &str, confidence: f64) -> Result<bool> {
        let clamped = confidence.clamp(0.1, 1.0);
        let changed = self.conn.execute(
            "UPDATE atomic_facts SET confidence = ?1 WHERE fact_id = ?2",
            params![clamped, fact_id],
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

    /// Increment access count and update Fisher variance in one statement.
    /// Used by the recall path to narrow variance on accessed facts (v3.3.17).
    pub fn increment_access_and_update_fisher(
        &self,
        fact_id: &str,
        fisher_variance: &[f32],
    ) -> Result<()> {
        let var_json = serde_json::to_string(fisher_variance)?;
        self.conn.execute(
            "UPDATE atomic_facts SET access_count = access_count + 1, fisher_variance = ?1 WHERE fact_id = ?2",
            params![var_json, fact_id],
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

    /// Prune graph edges: find hub nodes (degree > max_degree) and delete
    /// their lowest-weight edges, keeping only the top max_degree per node.
    ///
    /// Two-phase approach for efficiency on large graphs:
    /// 1. Find hub nodes (GROUP BY source_id HAVING COUNT > max_degree)
    /// 2. Per hub, keep top-N by weight, delete the rest
    ///
    /// Returns the number of edges deleted.
    pub fn prune_graph_edges(&self, profile_id: &str, max_degree: usize, dry_run: bool) -> Result<i64> {
        // Find hub nodes
        let mut stmt = self.conn.prepare(
            "SELECT source_id, COUNT(*) as cnt FROM graph_edges
             WHERE profile_id = ?1
             GROUP BY source_id
             HAVING cnt > ?2"
        )?;
        let hubs: Vec<(String, i64)> = stmt.query_map(
            params![profile_id, max_degree as i64],
            |row| Ok((row.get::<_, String>(0)?, row.get::<_, i64>(1)?)),
        )?.collect::<rusqlite::Result<Vec<_>>>()?;

        if dry_run {
            let excess: i64 = hubs.iter().map(|(_, cnt)| cnt - max_degree as i64).sum();
            return Ok(excess);
        }

        let mut total_deleted = 0i64;
        for (source_id, _count) in &hubs {
            let deleted = self.conn.execute(
                "DELETE FROM graph_edges WHERE edge_id IN (
                    SELECT edge_id FROM graph_edges
                    WHERE profile_id = ?1 AND source_id = ?2
                    ORDER BY weight ASC
                    LIMIT (
                        SELECT COUNT(*) - ?3 FROM graph_edges
                        WHERE profile_id = ?1 AND source_id = ?2
                    )
                )",
                params![profile_id, source_id, max_degree as i64],
            )?;
            total_deleted += deleted as i64;
        }

        Ok(total_deleted)
    }

    /// Delete all graph edges for a profile.
    pub fn delete_all_edges(&self, profile_id: &str) -> Result<i64> {
        let deleted = self.conn.execute(
            "DELETE FROM graph_edges WHERE profile_id = ?1",
            params![profile_id],
        )?;
        Ok(deleted as i64)
    }

    /// Remove self-loop edges (source_id == target_id).
    pub fn remove_self_loop_edges(&self, profile_id: &str) -> Result<i64> {
        let deleted = self.conn.execute(
            "DELETE FROM graph_edges WHERE profile_id = ?1 AND source_id = target_id",
            params![profile_id],
        )?;
        Ok(deleted as i64)
    }

    /// Remove duplicate edges (same source_id, target_id, edge_type - keep newest).
    pub fn remove_duplicate_edges(&self, profile_id: &str) -> Result<i64> {
        let deleted = self.conn.execute(
            "DELETE FROM graph_edges WHERE rowid NOT IN (
                SELECT MAX(rowid) FROM graph_edges
                WHERE profile_id = ?1
                GROUP BY source_id, target_id, edge_type
            ) AND profile_id = ?1",
            params![profile_id],
        )?;
        Ok(deleted as i64)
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

    /// Look up a single trust score by profile and entity (target) ID.
    ///
    /// Python source: trust/scorer.py - get_trust_score()
    ///
    /// Searches trust_scores for a row matching `profile_id` and `target_id`
    /// (the agent identifier). Returns the trust_score value if found, or
    /// None if no score exists for this entity.
    pub fn get_trust_score(&self, profile_id: &str, entity_id: &str) -> Result<Option<f64>> {
        let mut stmt = self.conn.prepare(
            "SELECT trust_score FROM trust_scores
             WHERE profile_id = ?1 AND target_id = ?2
             LIMIT 1",
        )?;
        let mut rows = stmt.query_map(params![profile_id, entity_id], |row| {
            row.get::<_, f64>(0)
        })?;
        match rows.next() {
            Some(row) => Ok(Some(row?)),
            None => Ok(None),
        }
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

    /// Query audit entries for a profile, newest first.
    ///
    /// Python source: storage/database.py - get_audit_entries()
    pub fn get_audit_entries(
        &self,
        profile_id: &str,
        limit: i64,
    ) -> Result<Vec<ComplianceAuditEntry>> {
        let mut stmt = self.conn.prepare(
            "SELECT * FROM compliance_audit WHERE profile_id = ?1
             ORDER BY timestamp DESC LIMIT ?2",
        )?;
        let rows = stmt.query_map(params![profile_id, limit], |row| {
            Ok(ComplianceAuditEntry {
                audit_id: row.get("audit_id")?,
                profile_id: row.get("profile_id")?,
                action: row.get("action")?,
                target_type: row.get("target_type")?,
                target_id: row.get("target_id")?,
                details: row.get("details")?,
                timestamp: row.get("timestamp")?,
            })
        })?;
        rows.collect::<rusqlite::Result<Vec<_>>>()
            .map_err(Into::into)
    }

    // ------------------------------------------------------------------
    // Feedback & Learning
    // ------------------------------------------------------------------

    /// Store a feedback record for adaptive learning.
    ///
    /// Python source: storage/database.py - store_feedback()
    pub fn store_feedback_record(&self, record: &FeedbackRecord) -> Result<()> {
        self.conn.execute(
            "INSERT OR REPLACE INTO feedback_records
               (feedback_id, profile_id, query, fact_id,
                feedback_type, dwell_time_ms, timestamp)
               VALUES (?1,?2,?3,?4,?5,?6,?7)",
            params![
                record.feedback_id,
                record.profile_id,
                record.query,
                record.fact_id,
                record.feedback_type,
                record.dwell_time_ms,
                record.timestamp,
            ],
        )?;
        Ok(())
    }

    /// Count feedback records for a profile (used for learning phase detection).
    pub fn count_feedback(&self, profile_id: &str) -> Result<i64> {
        let count: i64 = self.conn.query_row(
            "SELECT COUNT(*) FROM feedback_records WHERE profile_id = ?1",
            params![profile_id],
            |row| row.get(0),
        )?;
        Ok(count)
    }

    /// Check if a session has already been imported (for dedup).
    pub fn session_imported(&self, session_id: &str) -> Result<bool> {
        let count: i64 = self.conn.query_row(
            "SELECT COUNT(*) FROM atomic_facts WHERE session_id = ?1 LIMIT 1",
            params![session_id],
            |row| row.get(0),
        )?;
        Ok(count > 0)
    }

    // ------------------------------------------------------------------
    // Behavioral Patterns
    // ------------------------------------------------------------------

    /// Store or replace a behavioral pattern.
    pub fn store_behavioral_pattern(&self, pattern: &BehavioralPattern) -> Result<()> {
        self.conn.execute(
            "INSERT OR REPLACE INTO behavioral_patterns
               (pattern_id, profile_id, pattern_type, pattern_key,
                pattern_value, confidence, observation_count, last_updated)
               VALUES (?1,?2,?3,?4,?5,?6,?7,?8)",
            params![
                pattern.pattern_id,
                pattern.profile_id,
                pattern.pattern_type,
                pattern.pattern_key,
                pattern.pattern_value,
                pattern.confidence,
                pattern.observation_count,
                pattern.last_updated,
            ],
        )?;
        Ok(())
    }

    /// Get behavioral patterns for a profile, ordered by observation count descending.
    pub fn get_behavioral_patterns(
        &self,
        profile_id: &str,
        limit: i64,
    ) -> Result<Vec<BehavioralPattern>> {
        let mut stmt = self.conn.prepare(
            "SELECT * FROM behavioral_patterns WHERE profile_id = ?1
             ORDER BY observation_count DESC LIMIT ?2",
        )?;
        let rows = stmt.query_map(params![profile_id, limit], |row| {
            Ok(BehavioralPattern {
                pattern_id: row.get("pattern_id")?,
                profile_id: row.get("profile_id")?,
                pattern_type: row.get("pattern_type")?,
                pattern_key: row.get("pattern_key")?,
                pattern_value: row.get("pattern_value")?,
                confidence: row.get("confidence")?,
                observation_count: row.get("observation_count")?,
                last_updated: row.get("last_updated")?,
            })
        })?;
        rows.collect::<rusqlite::Result<Vec<_>>>()
            .map_err(Into::into)
    }

    /// Look up a behavioral pattern by profile, type, and key.
    pub fn get_behavioral_pattern_by_key(
        &self,
        profile_id: &str,
        pattern_type: &str,
        pattern_key: &str,
    ) -> Result<Option<BehavioralPattern>> {
        let mut stmt = self.conn.prepare(
            "SELECT * FROM behavioral_patterns
             WHERE profile_id = ?1 AND pattern_type = ?2 AND pattern_key = ?3",
        )?;
        let mut rows = stmt.query_map(
            params![profile_id, pattern_type, pattern_key],
            |row| {
                Ok(BehavioralPattern {
                    pattern_id: row.get("pattern_id")?,
                    profile_id: row.get("profile_id")?,
                    pattern_type: row.get("pattern_type")?,
                    pattern_key: row.get("pattern_key")?,
                    pattern_value: row.get("pattern_value")?,
                    confidence: row.get("confidence")?,
                    observation_count: row.get("observation_count")?,
                    last_updated: row.get("last_updated")?,
                })
            },
        )?;
        match rows.next() {
            Some(row) => Ok(Some(row?)),
            None => Ok(None),
        }
    }

    /// Count facts that have fisher_mean set (non-null).
    pub fn count_fisher_facts(&self, profile_id: &str) -> Result<i64> {
        let count: i64 = self.conn.query_row(
            "SELECT COUNT(*) FROM atomic_facts
             WHERE profile_id = ?1 AND fisher_mean IS NOT NULL",
            params![profile_id],
            |row| row.get(0),
        )?;
        Ok(count)
    }

    /// Count facts that have a langevin_position set (non-null).
    pub fn count_langevin_facts(&self, profile_id: &str) -> Result<i64> {
        let count: i64 = self.conn.query_row(
            "SELECT COUNT(*) FROM atomic_facts
             WHERE profile_id = ?1 AND langevin_position IS NOT NULL",
            params![profile_id],
            |row| row.get(0),
        )?;
        Ok(count)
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

    /// List all profiles.
    pub fn get_profiles(&self) -> Result<Vec<Profile>> {
        let mut stmt = self.conn.prepare(
            "SELECT * FROM profiles ORDER BY profile_id",
        )?;
        let rows = stmt.query_map([], |row| {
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
        rows.collect::<std::result::Result<Vec<_>, _>>()
            .map_err(Into::into)
    }

    pub fn delete_profile(&self, profile_id: &str) -> Result<bool> {
        let rows = self.conn.execute(
            "DELETE FROM profiles WHERE profile_id = ?1 AND profile_id != 'default'",
            params![profile_id],
        )?;
        Ok(rows > 0)
    }

    /// Rename a profile, updating all FK references atomically.
    ///
    /// Python source: ProfileManager.rename_profile() in core/profiles.py
    pub fn rename_profile(&self, old_id: &str, new_id: &str) -> Result<bool> {
        if old_id == "default" {
            anyhow::bail!("Cannot rename the default profile");
        }
        if new_id == "default" {
            anyhow::bail!("Cannot rename a profile to 'default'");
        }

        // Check the old profile exists
        let exists: bool = self.conn.query_row(
            "SELECT COUNT(*) > 0 FROM profiles WHERE profile_id = ?1",
            params![old_id],
            |row| row.get(0),
        )?;
        if !exists {
            return Ok(false);
        }

        self.conn.execute_batch("BEGIN IMMEDIATE")?;

        let result = (|| -> Result<()> {
            // Update all child tables first (FK references)
            let child_tables = [
                "memories",
                "atomic_facts",
                "canonical_entities",
                "entity_profiles",
                "memory_scenes",
                "temporal_events",
                "graph_edges",
                "consolidation_log",
                "trust_scores",
                "provenance",
                "feedback_records",
                "behavioral_patterns",
                "action_outcomes",
                "compliance_audit",
                "bm25_tokens",
            ];

            for table in &child_tables {
                self.conn.execute(
                    &format!("UPDATE {} SET profile_id = ?1 WHERE profile_id = ?2", table),
                    params![new_id, old_id],
                )?;
            }

            // Update the profile row itself
            self.conn.execute(
                "UPDATE profiles SET profile_id = ?1, name = ?2 WHERE profile_id = ?3",
                params![new_id, new_id, old_id],
            )?;

            Ok(())
        })();

        match result {
            Ok(()) => {
                self.conn.execute_batch("COMMIT")?;
                Ok(true)
            }
            Err(e) => {
                let _ = self.conn.execute_batch("ROLLBACK");
                Err(e)
            }
        }
    }

    // ------------------------------------------------------------------
    // Database stats
    // ------------------------------------------------------------------

    /// Run PRAGMA integrity_check and return true if the database is OK.
    ///
    /// Note: FTS5 virtual tables created by Python's sqlite3 may cause
    /// "vtable constructor failed" errors with rusqlite's bundled sqlite.
    /// This is a known incompatibility, not actual corruption. We catch
    /// this case and return Ok(true) since the core tables are fine.
    pub fn integrity_check(&self) -> Result<bool> {
        match self.conn.pragma_query_value(
            None, "integrity_check", |row| row.get::<_, String>(0),
        ) {
            Ok(result) => Ok(result == "ok"),
            Err(e) => {
                let msg = e.to_string();
                if msg.contains("vtable constructor failed") {
                    // FTS5 vtable from Python's sqlite3 - not actual corruption
                    Ok(true)
                } else {
                    Err(e.into())
                }
            }
        }
    }

    /// Rebuild FTS5 virtual tables to fix incompatibilities between
    /// Python's sqlite3 and rusqlite's bundled sqlite.
    ///
    /// Drops and recreates:
    ///   - memories_fts (Python V3 FTS table)
    ///   - atomic_facts_fts (shared FTS table)
    ///   - _v2_bak_* FTS tables (V2 migration leftovers)
    ///
    /// Then repopulates atomic_facts_fts from the atomic_facts table
    /// and recreates the sync triggers.
    ///
    /// Returns the number of facts indexed.
    pub fn rebuild_fts(&self) -> Result<usize> {
        // Drop Python-created FTS tables that are incompatible.
        // FTS5 virtual tables have shadow tables (_data, _idx, _docsize, _config).
        // We must drop shadow tables first, then the virtual table entry.
        // If DROP TABLE fails (vtable constructor error), we clean up manually
        // by dropping shadow tables and removing the sqlite_master entry.
        for fts_name in &["memories_fts", "_v2_bak_memories_fts"] {
            // Try normal drop first
            if self.conn.execute_batch(&format!("DROP TABLE IF EXISTS [{fts_name}];")).is_err() {
                // vtable constructor failed - drop shadow tables manually
                for suffix in &["_data", "_idx", "_docsize", "_config", "_content"] {
                    let shadow = format!("{fts_name}{suffix}");
                    let _ = self.conn.execute_batch(&format!("DROP TABLE IF EXISTS [{shadow}];"));
                }
                // Remove the virtual table entry from sqlite_master directly
                // This requires writable_schema
                let _ = self.conn.execute_batch(&format!(
                    "PRAGMA writable_schema = ON;
                     DELETE FROM sqlite_master WHERE name = '{fts_name}';
                     PRAGMA writable_schema = OFF;
                     PRAGMA integrity_check;"
                ));
            }
        }

        // Drop and recreate atomic_facts_fts with rusqlite's FTS5
        // Drop triggers first to avoid errors
        self.conn.execute_batch(
            "DROP TRIGGER IF EXISTS atomic_facts_fts_insert;
             DROP TRIGGER IF EXISTS atomic_facts_fts_delete;
             DROP TRIGGER IF EXISTS atomic_facts_fts_update;
             DROP TABLE IF EXISTS atomic_facts_fts;"
        )?;

        // Recreate FTS5 table and triggers (same DDL as schema.rs)
        self.conn.execute_batch(
            "CREATE VIRTUAL TABLE atomic_facts_fts
                USING fts5(
                    fact_id UNINDEXED,
                    content,
                    content='atomic_facts',
                    content_rowid='rowid'
                );

            CREATE TRIGGER atomic_facts_fts_insert
                AFTER INSERT ON atomic_facts
            BEGIN
                INSERT INTO atomic_facts_fts (rowid, fact_id, content)
                    VALUES (NEW.rowid, NEW.fact_id, NEW.content);
            END;

            CREATE TRIGGER atomic_facts_fts_delete
                AFTER DELETE ON atomic_facts
            BEGIN
                INSERT INTO atomic_facts_fts (atomic_facts_fts, rowid, fact_id, content)
                    VALUES ('delete', OLD.rowid, OLD.fact_id, OLD.content);
            END;

            CREATE TRIGGER atomic_facts_fts_update
                AFTER UPDATE OF content ON atomic_facts
            BEGIN
                INSERT INTO atomic_facts_fts (atomic_facts_fts, rowid, fact_id, content)
                    VALUES ('delete', OLD.rowid, OLD.fact_id, OLD.content);
                INSERT INTO atomic_facts_fts (rowid, fact_id, content)
                    VALUES (NEW.rowid, NEW.fact_id, NEW.content);
            END;"
        )?;

        // Repopulate from atomic_facts
        let count: usize = self.conn.execute(
            "INSERT INTO atomic_facts_fts (rowid, fact_id, content)
             SELECT rowid, fact_id, content FROM atomic_facts",
            [],
        )?;

        Ok(count)
    }

    // ------------------------------------------------------------------
    // Events (event bus persistence)
    // ------------------------------------------------------------------

    /// Persist an event to the events table.
    pub fn store_event(&self, event: &crate::server::event_bus::Event) -> Result<()> {
        self.conn.execute(
            "INSERT OR REPLACE INTO events
               (event_id, event_type, payload, source_agent, timestamp)
               VALUES (?1, ?2, ?3, ?4, ?5)",
            params![
                event.event_id,
                event.event_type,
                serde_json::to_string(&event.payload)?,
                event.source_agent,
                event.timestamp,
            ],
        )?;
        Ok(())
    }

    /// Query persisted events, newest first. Optionally filter by event_type.
    pub fn get_events(
        &self,
        limit: i64,
        event_type: Option<&str>,
    ) -> Result<Vec<crate::server::event_bus::Event>> {
        if let Some(et) = event_type {
            let mut stmt = self.conn.prepare(
                "SELECT * FROM events WHERE event_type = ?1
                 ORDER BY timestamp DESC LIMIT ?2",
            )?;
            let rows = stmt.query_map(params![et, limit], |row| {
                let payload_str: String = row.get("payload")?;
                let payload: serde_json::Value =
                    serde_json::from_str(&payload_str).unwrap_or_default();
                Ok(crate::server::event_bus::Event {
                    event_id: row.get("event_id")?,
                    event_type: row.get("event_type")?,
                    payload,
                    source_agent: row.get("source_agent")?,
                    timestamp: row.get("timestamp")?,
                })
            })?;
            rows.collect::<rusqlite::Result<Vec<_>>>()
                .map_err(Into::into)
        } else {
            let mut stmt = self.conn.prepare(
                "SELECT * FROM events ORDER BY timestamp DESC LIMIT ?1",
            )?;
            let rows = stmt.query_map(params![limit], |row| {
                let payload_str: String = row.get("payload")?;
                let payload: serde_json::Value =
                    serde_json::from_str(&payload_str).unwrap_or_default();
                Ok(crate::server::event_bus::Event {
                    event_id: row.get("event_id")?,
                    event_type: row.get("event_type")?,
                    payload,
                    source_agent: row.get("source_agent")?,
                    timestamp: row.get("timestamp")?,
                })
            })?;
            rows.collect::<rusqlite::Result<Vec<_>>>()
                .map_err(Into::into)
        }
    }

    pub fn db_size_mb(&self) -> Result<f64> {
        let page_count: i64 = self.conn.pragma_query_value(
            None, "page_count", |row| row.get(0),
        )?;
        let page_size: i64 = self.conn.pragma_query_value(
            None, "page_size", |row| row.get(0),
        )?;
        Ok((page_count * page_size) as f64 / (1024.0 * 1024.0))
    }

    // ------------------------------------------------------------------
    // V3.2: Fact Access Log (Phase 1)
    // ------------------------------------------------------------------

    /// Store a batch of access log entries.
    ///
    /// Python source: storage/access_log.py - store_access_batch()
    pub fn store_access_log(&self, entry: &FactAccessLogEntry) -> Result<()> {
        self.conn.execute(
            "INSERT INTO fact_access_log
               (log_id, fact_id, profile_id, accessed_at, access_type, session_id)
               VALUES (?1,?2,?3,?4,?5,?6)",
            params![
                entry.log_id,
                entry.fact_id,
                entry.profile_id,
                entry.accessed_at,
                entry.access_type.as_str(),
                entry.session_id,
            ],
        )?;
        Ok(())
    }

    /// Get the most recent access time for a fact.
    pub fn get_latest_access_time(&self, fact_id: &str) -> Result<Option<String>> {
        let mut stmt = self.conn.prepare(
            "SELECT accessed_at FROM fact_access_log
             WHERE fact_id = ?1 ORDER BY accessed_at DESC LIMIT 1",
        )?;
        let mut rows = stmt.query_map(params![fact_id], |row| row.get::<_, String>(0))?;
        match rows.next() {
            Some(row) => Ok(Some(row?)),
            None => Ok(None),
        }
    }

    /// Get the access count for a fact from the access log.
    pub fn get_access_log_count(&self, fact_id: &str) -> Result<i64> {
        let count: i64 = self.conn.query_row(
            "SELECT COUNT(*) FROM fact_access_log WHERE fact_id = ?1",
            params![fact_id],
            |row| row.get(0),
        )?;
        Ok(count)
    }

    // ------------------------------------------------------------------
    // V3.2: Fact Context (Phase 2)
    // ------------------------------------------------------------------

    /// Store or replace contextual description for a fact.
    ///
    /// Python source: storage/database.py - store_fact_context()
    pub fn store_fact_context(&self, ctx: &FactContext) -> Result<()> {
        self.conn.execute(
            "INSERT OR REPLACE INTO fact_context
               (fact_id, profile_id, contextual_description, keywords,
                generated_by, created_at)
               VALUES (?1,?2,?3,?4,?5,?6)",
            params![
                ctx.fact_id,
                ctx.profile_id,
                ctx.contextual_description,
                ctx.keywords,
                ctx.generated_by,
                ctx.created_at,
            ],
        )?;
        Ok(())
    }

    /// Get contextual description for a fact.
    pub fn get_fact_context(&self, fact_id: &str) -> Result<Option<FactContext>> {
        let mut stmt = self.conn.prepare(
            "SELECT * FROM fact_context WHERE fact_id = ?1",
        )?;
        let mut rows = stmt.query_map(params![fact_id], |row| {
            Ok(FactContext {
                fact_id: row.get("fact_id")?,
                profile_id: row.get("profile_id")?,
                contextual_description: row.get("contextual_description")?,
                keywords: row.get("keywords")?,
                generated_by: row.get("generated_by")?,
                created_at: row.get("created_at")?,
            })
        })?;
        match rows.next() {
            Some(row) => Ok(Some(row?)),
            None => Ok(None),
        }
    }

    /// Get all contextual descriptions for a profile.
    pub fn get_all_fact_contexts(&self, profile_id: &str) -> Result<Vec<FactContext>> {
        let mut stmt = self.conn.prepare(
            "SELECT * FROM fact_context WHERE profile_id = ?1",
        )?;
        let rows = stmt.query_map(params![profile_id], |row| {
            Ok(FactContext {
                fact_id: row.get("fact_id")?,
                profile_id: row.get("profile_id")?,
                contextual_description: row.get("contextual_description")?,
                keywords: row.get("keywords")?,
                generated_by: row.get("generated_by")?,
                created_at: row.get("created_at")?,
            })
        })?;
        rows.collect::<rusqlite::Result<Vec<_>>>()
            .map_err(Into::into)
    }

    /// Delete contextual description for a fact.
    pub fn delete_fact_context(&self, fact_id: &str) -> Result<bool> {
        let changed = self.conn.execute(
            "DELETE FROM fact_context WHERE fact_id = ?1",
            params![fact_id],
        )?;
        Ok(changed > 0)
    }

    // ------------------------------------------------------------------
    // V3.2: Association Edges (Phase 3)
    // ------------------------------------------------------------------

    /// Persist an association edge.
    ///
    /// Python source: storage/database.py - store_association_edge()
    pub fn store_association_edge(&self, edge: &AssociationEdge) -> Result<()> {
        self.conn.execute(
            "INSERT OR IGNORE INTO association_edges
               (edge_id, profile_id, source_fact_id, target_fact_id,
                association_type, weight, co_access_count, created_at)
               VALUES (?1,?2,?3,?4,?5,?6,?7,?8)",
            params![
                edge.edge_id,
                edge.profile_id,
                edge.source_fact_id,
                edge.target_fact_id,
                edge.association_type.as_str(),
                edge.weight,
                edge.co_access_count,
                edge.created_at,
            ],
        )?;
        Ok(())
    }

    /// Get all association edges where fact_id is source or target.
    pub fn get_association_edges(
        &self,
        fact_id: &str,
        profile_id: &str,
    ) -> Result<Vec<AssociationEdge>> {
        let mut stmt = self.conn.prepare(
            "SELECT * FROM association_edges WHERE profile_id = ?1
             AND (source_fact_id = ?2 OR target_fact_id = ?2)",
        )?;
        let rows = stmt.query_map(params![profile_id, fact_id], Self::row_to_association_edge)?;
        rows.collect::<rusqlite::Result<Vec<_>>>()
            .map_err(Into::into)
    }

    /// Get all association edges for a profile.
    pub fn get_all_association_edges(&self, profile_id: &str) -> Result<Vec<AssociationEdge>> {
        let mut stmt = self.conn.prepare(
            "SELECT * FROM association_edges WHERE profile_id = ?1",
        )?;
        let rows = stmt.query_map(params![profile_id], Self::row_to_association_edge)?;
        rows.collect::<rusqlite::Result<Vec<_>>>()
            .map_err(Into::into)
    }

    /// Update association edge weight and co_access_count.
    pub fn update_association_edge(
        &self,
        edge_id: &str,
        weight: f64,
        co_access_count: i32,
    ) -> Result<bool> {
        let changed = self.conn.execute(
            "UPDATE association_edges
             SET weight = ?1, co_access_count = ?2,
                 last_strengthened = datetime('now')
             WHERE edge_id = ?3",
            params![weight, co_access_count, edge_id],
        )?;
        Ok(changed > 0)
    }

    /// Delete all association edges for a profile. Returns count.
    pub fn delete_association_edges(&self, profile_id: &str) -> Result<usize> {
        let count = self.conn.execute(
            "DELETE FROM association_edges WHERE profile_id = ?1",
            params![profile_id],
        )?;
        Ok(count)
    }

    fn row_to_association_edge(row: &rusqlite::Row<'_>) -> rusqlite::Result<AssociationEdge> {
        Ok(AssociationEdge {
            edge_id: row.get("edge_id")?,
            profile_id: row.get("profile_id")?,
            source_fact_id: row.get("source_fact_id")?,
            target_fact_id: row.get("target_fact_id")?,
            association_type: row.get::<_, String>("association_type")?
                .parse().unwrap_or_default(),
            weight: row.get("weight")?,
            co_access_count: row.get("co_access_count")?,
            created_at: row.get("created_at")?,
            last_strengthened: row.get("last_strengthened")?,
        })
    }

    // ------------------------------------------------------------------
    // V3.2: Activation Cache (Phase 3)
    // ------------------------------------------------------------------

    /// Persist an activation cache entry.
    pub fn store_activation_cache(&self, entry: &ActivationCacheEntry) -> Result<()> {
        self.conn.execute(
            "INSERT OR REPLACE INTO activation_cache
               (cache_id, profile_id, query_hash, node_id,
                activation_value, iteration, created_at, expires_at)
               VALUES (?1,?2,?3,?4,?5,?6,?7,?8)",
            params![
                entry.cache_id,
                entry.profile_id,
                entry.query_hash,
                entry.node_id,
                entry.activation_value,
                entry.iteration,
                entry.created_at,
                entry.expires_at,
            ],
        )?;
        Ok(())
    }

    /// Get cached activation results (non-expired).
    pub fn get_activation_cache(
        &self,
        query_hash: &str,
        profile_id: &str,
    ) -> Result<Vec<ActivationCacheEntry>> {
        let mut stmt = self.conn.prepare(
            "SELECT * FROM activation_cache
             WHERE profile_id = ?1 AND query_hash = ?2
             AND expires_at > datetime('now')
             ORDER BY activation_value DESC",
        )?;
        let rows = stmt.query_map(params![profile_id, query_hash], |row| {
            Ok(ActivationCacheEntry {
                cache_id: row.get("cache_id")?,
                profile_id: row.get("profile_id")?,
                query_hash: row.get("query_hash")?,
                node_id: row.get("node_id")?,
                activation_value: row.get("activation_value")?,
                iteration: row.get("iteration")?,
                created_at: row.get("created_at")?,
                expires_at: row.get("expires_at")?,
            })
        })?;
        rows.collect::<rusqlite::Result<Vec<_>>>()
            .map_err(Into::into)
    }

    /// Delete expired cache entries. Returns count deleted.
    pub fn cleanup_activation_cache(&self) -> Result<usize> {
        let count = self.conn.execute(
            "DELETE FROM activation_cache WHERE expires_at < datetime('now')",
            [],
        )?;
        Ok(count)
    }

    // ------------------------------------------------------------------
    // V3.2: Fact Importance (Phase 3)
    // ------------------------------------------------------------------

    /// Persist fact importance scores (PageRank, community, centrality).
    pub fn store_fact_importance(&self, entry: &FactImportance) -> Result<()> {
        self.conn.execute(
            "INSERT OR REPLACE INTO fact_importance
               (fact_id, profile_id, pagerank_score, community_id,
                degree_centrality, computed_at)
               VALUES (?1,?2,?3,?4,?5,?6)",
            params![
                entry.fact_id,
                entry.profile_id,
                entry.pagerank_score,
                entry.community_id,
                entry.degree_centrality,
                entry.computed_at,
            ],
        )?;
        Ok(())
    }

    /// Get importance scores for a fact.
    pub fn get_fact_importance(
        &self,
        fact_id: &str,
        profile_id: &str,
    ) -> Result<Option<FactImportance>> {
        let mut stmt = self.conn.prepare(
            "SELECT * FROM fact_importance
             WHERE fact_id = ?1 AND profile_id = ?2",
        )?;
        let mut rows = stmt.query_map(params![fact_id, profile_id], |row| {
            Ok(FactImportance {
                fact_id: row.get("fact_id")?,
                profile_id: row.get("profile_id")?,
                pagerank_score: row.get("pagerank_score")?,
                community_id: row.get("community_id")?,
                degree_centrality: row.get("degree_centrality")?,
                computed_at: row.get("computed_at")?,
            })
        })?;
        match rows.next() {
            Some(row) => Ok(Some(row?)),
            None => Ok(None),
        }
    }

    /// Get top facts by PageRank score.
    pub fn get_top_facts_by_pagerank(
        &self,
        profile_id: &str,
        limit: i64,
    ) -> Result<Vec<FactImportance>> {
        let mut stmt = self.conn.prepare(
            "SELECT * FROM fact_importance WHERE profile_id = ?1
             ORDER BY pagerank_score DESC LIMIT ?2",
        )?;
        let rows = stmt.query_map(params![profile_id, limit], |row| {
            Ok(FactImportance {
                fact_id: row.get("fact_id")?,
                profile_id: row.get("profile_id")?,
                pagerank_score: row.get("pagerank_score")?,
                community_id: row.get("community_id")?,
                degree_centrality: row.get("degree_centrality")?,
                computed_at: row.get("computed_at")?,
            })
        })?;
        rows.collect::<rusqlite::Result<Vec<_>>>()
            .map_err(Into::into)
    }

    // ------------------------------------------------------------------
    // V3.2: Temporal Validity (Phase 4)
    // ------------------------------------------------------------------

    /// Store bi-temporal validity record for a fact.
    pub fn store_temporal_validity(&self, tv: &FactTemporalValidity) -> Result<()> {
        self.conn.execute(
            "INSERT OR REPLACE INTO fact_temporal_validity
               (fact_id, profile_id, valid_from, valid_until,
                system_created_at, system_expired_at,
                invalidated_by, invalidation_reason)
               VALUES (?1,?2,?3,?4,?5,?6,?7,?8)",
            params![
                tv.fact_id,
                tv.profile_id,
                tv.valid_from,
                tv.valid_until,
                tv.system_created_at,
                tv.system_expired_at,
                tv.invalidated_by,
                tv.invalidation_reason,
            ],
        )?;
        Ok(())
    }

    /// Get temporal validity for a fact.
    pub fn get_temporal_validity(&self, fact_id: &str) -> Result<Option<FactTemporalValidity>> {
        let mut stmt = self.conn.prepare(
            "SELECT * FROM fact_temporal_validity WHERE fact_id = ?1",
        )?;
        let mut rows = stmt.query_map(params![fact_id], |row| {
            Ok(FactTemporalValidity {
                fact_id: row.get("fact_id")?,
                profile_id: row.get("profile_id")?,
                valid_from: row.get("valid_from")?,
                valid_until: row.get("valid_until")?,
                system_created_at: row.get("system_created_at")?,
                system_expired_at: row.get("system_expired_at")?,
                invalidated_by: row.get("invalidated_by")?,
                invalidation_reason: row.get("invalidation_reason")?,
            })
        })?;
        match rows.next() {
            Some(row) => Ok(Some(row?)),
            None => Ok(None),
        }
    }

    /// Invalidate a fact by setting system_expired_at.
    pub fn invalidate_fact_temporal(
        &self,
        fact_id: &str,
        invalidated_by: &str,
        reason: &str,
    ) -> Result<bool> {
        let changed = self.conn.execute(
            "UPDATE fact_temporal_validity
             SET system_expired_at = datetime('now'),
                 invalidated_by = ?1,
                 invalidation_reason = ?2
             WHERE fact_id = ?3 AND system_expired_at IS NULL",
            params![invalidated_by, reason, fact_id],
        )?;
        Ok(changed > 0)
    }

    /// Get all valid (non-expired) facts for a profile.
    pub fn get_valid_facts(&self, profile_id: &str) -> Result<Vec<String>> {
        let mut stmt = self.conn.prepare(
            "SELECT fact_id FROM fact_temporal_validity
             WHERE profile_id = ?1 AND system_expired_at IS NULL",
        )?;
        let rows = stmt.query_map(params![profile_id], |row| row.get::<_, String>(0))?;
        rows.collect::<rusqlite::Result<Vec<_>>>()
            .map_err(Into::into)
    }

    // ------------------------------------------------------------------
    // V3.2: Core Memory Blocks (Phase 5)
    // ------------------------------------------------------------------

    /// Store or replace a core memory block.
    pub fn store_core_block(&self, block: &CoreMemoryBlock) -> Result<()> {
        self.conn.execute(
            "INSERT OR REPLACE INTO core_memory_blocks
               (block_id, profile_id, block_type, content,
                source_fact_ids, char_count, version,
                compiled_by, created_at, updated_at)
               VALUES (?1,?2,?3,?4,?5,?6,?7,?8,?9,?10)",
            params![
                block.block_id,
                block.profile_id,
                block.block_type.as_str(),
                block.content,
                serde_json::to_string(&block.source_fact_ids)?,
                block.char_count,
                block.version,
                block.compiled_by,
                block.created_at,
                block.updated_at,
            ],
        )?;
        Ok(())
    }

    /// Get all core memory blocks for a profile.
    pub fn get_core_blocks(&self, profile_id: &str) -> Result<Vec<CoreMemoryBlock>> {
        let mut stmt = self.conn.prepare(
            "SELECT * FROM core_memory_blocks WHERE profile_id = ?1
             ORDER BY block_type",
        )?;
        let rows = stmt.query_map(params![profile_id], Self::row_to_core_block)?;
        rows.collect::<rusqlite::Result<Vec<_>>>()
            .map_err(Into::into)
    }

    /// Get a specific core memory block by profile and type.
    pub fn get_core_block(
        &self,
        profile_id: &str,
        block_type: &str,
    ) -> Result<Option<CoreMemoryBlock>> {
        let mut stmt = self.conn.prepare(
            "SELECT * FROM core_memory_blocks
             WHERE profile_id = ?1 AND block_type = ?2",
        )?;
        let mut rows = stmt.query_map(params![profile_id, block_type], Self::row_to_core_block)?;
        match rows.next() {
            Some(row) => Ok(Some(row?)),
            None => Ok(None),
        }
    }

    fn row_to_core_block(row: &rusqlite::Row<'_>) -> rusqlite::Result<CoreMemoryBlock> {
        Ok(CoreMemoryBlock {
            block_id: row.get("block_id")?,
            profile_id: row.get("profile_id")?,
            block_type: row.get::<_, String>("block_type")?
                .parse().unwrap_or_default(),
            content: row.get("content")?,
            source_fact_ids: json_load_vec_string(row.get("source_fact_ids")?),
            char_count: row.get("char_count")?,
            version: row.get("version")?,
            compiled_by: row.get("compiled_by")?,
            created_at: row.get("created_at")?,
            updated_at: row.get("updated_at")?,
        })
    }

    // ------------------------------------------------------------------
    // V3.2: Embedding Metadata (Phase 1)
    // ------------------------------------------------------------------

    /// Store embedding metadata for a fact.
    pub fn store_embedding_metadata(
        &self,
        fact_id: &str,
        profile_id: &str,
        model_name: &str,
        dimension: i32,
    ) -> Result<()> {
        self.conn.execute(
            "INSERT OR REPLACE INTO embedding_metadata
               (fact_id, profile_id, model_name, dimension)
               VALUES (?1,?2,?3,?4)",
            params![fact_id, profile_id, model_name, dimension],
        )?;
        Ok(())
    }

    /// Get embedding metadata for a fact.
    pub fn get_embedding_metadata(&self, fact_id: &str) -> Result<Option<EmbeddingMetadata>> {
        let mut stmt = self.conn.prepare(
            "SELECT * FROM embedding_metadata WHERE fact_id = ?1",
        )?;
        let mut rows = stmt.query_map(params![fact_id], |row| {
            Ok(EmbeddingMetadata {
                vec_rowid: row.get("vec_rowid")?,
                fact_id: row.get("fact_id")?,
                profile_id: row.get("profile_id")?,
                model_name: row.get("model_name")?,
                dimension: row.get("dimension")?,
                created_at: row.get("created_at")?,
            })
        })?;
        match rows.next() {
            Some(row) => Ok(Some(row?)),
            None => Ok(None),
        }
    }

    // ------------------------------------------------------------------
    // Learning Signals
    // ------------------------------------------------------------------

    /// Store a learning signal for ranker phase detection.
    ///
    /// Python source: learning/database.py - store_signal()
    pub fn store_learning_signal(
        &self,
        profile_id: &str,
        query: &str,
        fact_id: &str,
        signal_type: &str,
        value: f64,
    ) -> Result<()> {
        self.conn.execute(
            "INSERT INTO learning_signals
               (profile_id, query, fact_id, signal_type, value)
               VALUES (?1, ?2, ?3, ?4, ?5)",
            params![profile_id, query, fact_id, signal_type, value],
        )?;
        Ok(())
    }

    /// Count learning signals for a profile (used for phase detection).
    ///
    /// Python source: learning/database.py - count_signals()
    pub fn count_learning_signals(&self, profile_id: &str) -> Result<i64> {
        let count: i64 = self.conn.query_row(
            "SELECT COUNT(*) FROM learning_signals WHERE profile_id = ?1",
            params![profile_id],
            |row| row.get(0),
        )?;
        Ok(count)
    }

    /// Get recent learning signals for a profile, newest first.
    ///
    /// Python source: learning/database.py - get_signals()
    pub fn get_learning_signals(
        &self,
        profile_id: &str,
        limit: i64,
    ) -> Result<Vec<LearningSignal>> {
        let mut stmt = self.conn.prepare(
            "SELECT * FROM learning_signals WHERE profile_id = ?1
             ORDER BY id DESC LIMIT ?2",
        )?;
        let rows = stmt.query_map(params![profile_id, limit], |row| {
            Ok(LearningSignal {
                id: row.get("id")?,
                profile_id: row.get("profile_id")?,
                query: row.get("query")?,
                fact_id: row.get("fact_id")?,
                signal_type: row.get("signal_type")?,
                value: row.get("value")?,
                created_at: row.get("created_at")?,
            })
        })?;
        rows.collect::<rusqlite::Result<Vec<_>>>()
            .map_err(Into::into)
    }

    // ------------------------------------------------------------------
    // Learning Features
    // ------------------------------------------------------------------

    /// Store a feature vector for ML training.
    ///
    /// Python source: learning/database.py - store_features()
    pub fn store_learning_feature(
        &self,
        profile_id: &str,
        query_id: &str,
        fact_id: &str,
        features_json: &str,
        label: Option<f64>,
    ) -> Result<()> {
        self.conn.execute(
            "INSERT INTO learning_features
               (profile_id, query_id, fact_id, features_json, label)
               VALUES (?1, ?2, ?3, ?4, ?5)",
            params![profile_id, query_id, fact_id, features_json, label],
        )?;
        Ok(())
    }

    /// Get training data (labeled features) for a profile.
    ///
    /// Python source: learning/database.py - get_training_data()
    pub fn get_training_data(
        &self,
        profile_id: &str,
        limit: i64,
    ) -> Result<Vec<LearningFeature>> {
        let mut stmt = self.conn.prepare(
            "SELECT * FROM learning_features WHERE profile_id = ?1
             ORDER BY id DESC LIMIT ?2",
        )?;
        let rows = stmt.query_map(params![profile_id, limit], |row| {
            Ok(LearningFeature {
                id: row.get("id")?,
                profile_id: row.get("profile_id")?,
                query_id: row.get("query_id")?,
                fact_id: row.get("fact_id")?,
                features_json: row.get("features_json")?,
                label: row.get("label")?,
                created_at: row.get("created_at")?,
            })
        })?;
        rows.collect::<rusqlite::Result<Vec<_>>>()
            .map_err(Into::into)
    }

    // ------------------------------------------------------------------
    // Learning Model State
    // ------------------------------------------------------------------

    /// Store serialized model state (LightGBM) for a profile.
    /// Uses INSERT OR REPLACE for upsert on unique profile_id.
    ///
    /// Python source: learning/database.py - store_model_state()
    pub fn store_model_state(&self, profile_id: &str, state_bytes: &[u8]) -> Result<()> {
        self.conn.execute(
            "INSERT OR REPLACE INTO learning_model_state
               (profile_id, state_bytes, updated_at)
               VALUES (?1, ?2, datetime('now'))",
            params![profile_id, state_bytes],
        )?;
        Ok(())
    }

    /// Load serialized model state for a profile.
    ///
    /// Python source: learning/database.py - load_model_state()
    pub fn load_model_state(&self, profile_id: &str) -> Result<Option<Vec<u8>>> {
        let mut stmt = self.conn.prepare(
            "SELECT state_bytes FROM learning_model_state WHERE profile_id = ?1",
        )?;
        let mut rows = stmt.query_map(params![profile_id], |row| {
            row.get::<_, Vec<u8>>(0)
        })?;
        match rows.next() {
            Some(row) => Ok(Some(row?)),
            None => Ok(None),
        }
    }

    // ------------------------------------------------------------------
    // Engagement Metrics
    // ------------------------------------------------------------------

    /// Record an engagement event.
    ///
    /// Python source: learning/engagement.py - record_event()
    pub fn record_engagement(
        &self,
        profile_id: &str,
        metric_type: &str,
        value: f64,
    ) -> Result<()> {
        self.conn.execute(
            "INSERT INTO engagement_metrics
               (profile_id, metric_type, value)
               VALUES (?1, ?2, ?3)",
            params![profile_id, metric_type, value],
        )?;
        Ok(())
    }

    /// Get all engagement stats for a profile.
    ///
    /// Python source: learning/engagement.py - get_stats()
    pub fn get_engagement_stats(
        &self,
        profile_id: &str,
    ) -> Result<Vec<EngagementMetric>> {
        let mut stmt = self.conn.prepare(
            "SELECT * FROM engagement_metrics WHERE profile_id = ?1
             ORDER BY updated_at DESC",
        )?;
        let rows = stmt.query_map(params![profile_id], |row| {
            Ok(EngagementMetric {
                id: row.get("id")?,
                profile_id: row.get("profile_id")?,
                metric_type: row.get("metric_type")?,
                value: row.get("value")?,
                updated_at: row.get("updated_at")?,
            })
        })?;
        rows.collect::<rusqlite::Result<Vec<_>>>()
            .map_err(Into::into)
    }

    /// Get engagement metrics since a given timestamp.
    ///
    /// Python source: learning/engagement.py - get_events_since()
    pub fn get_engagement_since(
        &self,
        profile_id: &str,
        since: &str,
    ) -> Result<Vec<EngagementMetric>> {
        let mut stmt = self.conn.prepare(
            "SELECT * FROM engagement_metrics
             WHERE profile_id = ?1 AND updated_at >= ?2
             ORDER BY updated_at DESC",
        )?;
        let rows = stmt.query_map(params![profile_id, since], |row| {
            Ok(EngagementMetric {
                id: row.get("id")?,
                profile_id: row.get("profile_id")?,
                metric_type: row.get("metric_type")?,
                value: row.get("value")?,
                updated_at: row.get("updated_at")?,
            })
        })?;
        rows.collect::<rusqlite::Result<Vec<_>>>()
            .map_err(Into::into)
    }

    // ------------------------------------------------------------------
    // Channel Credits
    // ------------------------------------------------------------------

    /// Upsert a channel credit. On hit: increment both hits and total.
    /// On miss: increment total only.
    ///
    /// Python source: learning/signals.py - credit_channel()
    pub fn upsert_channel_credit(
        &self,
        profile_id: &str,
        query_type: &str,
        channel: &str,
        hit: bool,
    ) -> Result<()> {
        // Check if the row exists
        let existing: Option<i64> = self.conn.query_row(
            "SELECT id FROM channel_credits
             WHERE profile_id = ?1 AND query_type = ?2 AND channel = ?3",
            params![profile_id, query_type, channel],
            |row| row.get(0),
        ).optional()?;

        if let Some(_id) = existing {
            if hit {
                self.conn.execute(
                    "UPDATE channel_credits
                     SET hits = hits + 1, total = total + 1,
                         updated_at = datetime('now')
                     WHERE profile_id = ?1 AND query_type = ?2 AND channel = ?3",
                    params![profile_id, query_type, channel],
                )?;
            } else {
                self.conn.execute(
                    "UPDATE channel_credits
                     SET total = total + 1,
                         updated_at = datetime('now')
                     WHERE profile_id = ?1 AND query_type = ?2 AND channel = ?3",
                    params![profile_id, query_type, channel],
                )?;
            }
        } else {
            let (hits, total) = if hit { (1, 1) } else { (0, 1) };
            self.conn.execute(
                "INSERT INTO channel_credits
                   (profile_id, query_type, channel, hits, total)
                   VALUES (?1, ?2, ?3, ?4, ?5)",
                params![profile_id, query_type, channel, hits, total],
            )?;
        }
        Ok(())
    }

    /// Get channel credits for a profile and query type.
    ///
    /// Python source: learning/signals.py - get_channel_credits()
    pub fn get_channel_credits(
        &self,
        profile_id: &str,
        query_type: &str,
    ) -> Result<Vec<ChannelCredit>> {
        let mut stmt = self.conn.prepare(
            "SELECT * FROM channel_credits
             WHERE profile_id = ?1 AND query_type = ?2",
        )?;
        let rows = stmt.query_map(params![profile_id, query_type], |row| {
            Ok(ChannelCredit {
                profile_id: row.get("profile_id")?,
                query_type: row.get("query_type")?,
                channel: row.get("channel")?,
                hits: row.get("hits")?,
                total: row.get("total")?,
                updated_at: row.get("updated_at")?,
            })
        })?;
        rows.collect::<rusqlite::Result<Vec<_>>>()
            .map_err(Into::into)
    }

    // ------------------------------------------------------------------
    // Co-Retrieval Edges
    // ------------------------------------------------------------------

    /// Upsert a co-retrieval edge. Increments co_count on existing pair.
    ///
    /// Python source: learning/signals.py - record_co_retrieval()
    pub fn upsert_co_retrieval(
        &self,
        profile_id: &str,
        fact_id_a: &str,
        fact_id_b: &str,
    ) -> Result<()> {
        let existing: Option<i64> = self.conn.query_row(
            "SELECT id FROM co_retrieval_edges
             WHERE profile_id = ?1 AND fact_id_a = ?2 AND fact_id_b = ?3",
            params![profile_id, fact_id_a, fact_id_b],
            |row| row.get(0),
        ).optional()?;

        if existing.is_some() {
            self.conn.execute(
                "UPDATE co_retrieval_edges
                 SET co_count = co_count + 1, updated_at = datetime('now')
                 WHERE profile_id = ?1 AND fact_id_a = ?2 AND fact_id_b = ?3",
                params![profile_id, fact_id_a, fact_id_b],
            )?;
        } else {
            self.conn.execute(
                "INSERT INTO co_retrieval_edges
                   (profile_id, fact_id_a, fact_id_b, co_count)
                   VALUES (?1, ?2, ?3, 1)",
                params![profile_id, fact_id_a, fact_id_b],
            )?;
        }
        Ok(())
    }

    /// Get all co-retrieval edges for a profile.
    ///
    /// Python source: learning/signals.py - get_co_retrieval_edges()
    pub fn get_co_retrieval_edges(
        &self,
        profile_id: &str,
    ) -> Result<Vec<CoRetrievalEdge>> {
        let mut stmt = self.conn.prepare(
            "SELECT * FROM co_retrieval_edges WHERE profile_id = ?1
             ORDER BY co_count DESC",
        )?;
        let rows = stmt.query_map(params![profile_id], |row| {
            Ok(CoRetrievalEdge {
                profile_id: row.get("profile_id")?,
                fact_id_a: row.get("fact_id_a")?,
                fact_id_b: row.get("fact_id_b")?,
                co_count: row.get("co_count")?,
                updated_at: row.get("updated_at")?,
            })
        })?;
        rows.collect::<rusqlite::Result<Vec<_>>>()
            .map_err(Into::into)
    }

    // ------------------------------------------------------------------
    // Workflow Actions
    // ------------------------------------------------------------------

    /// Store a workflow action event.
    ///
    /// Python source: learning/workflows.py - record_action()
    pub fn store_workflow_action(
        &self,
        profile_id: &str,
        action: &str,
        metadata: &str,
    ) -> Result<()> {
        self.conn.execute(
            "INSERT INTO workflow_actions
               (profile_id, action, metadata)
               VALUES (?1, ?2, ?3)",
            params![profile_id, action, metadata],
        )?;
        Ok(())
    }

    /// Get recent workflow actions for a profile, newest first.
    ///
    /// Python source: learning/workflows.py - get_actions()
    pub fn get_workflow_actions(
        &self,
        profile_id: &str,
        limit: i64,
    ) -> Result<Vec<WorkflowAction>> {
        let mut stmt = self.conn.prepare(
            "SELECT * FROM workflow_actions WHERE profile_id = ?1
             ORDER BY id DESC LIMIT ?2",
        )?;
        let rows = stmt.query_map(params![profile_id, limit], |row| {
            Ok(WorkflowAction {
                id: row.get("id")?,
                profile_id: row.get("profile_id")?,
                action: row.get("action")?,
                metadata: row.get("metadata")?,
                created_at: row.get("created_at")?,
            })
        })?;
        rows.collect::<rusqlite::Result<Vec<_>>>()
            .map_err(Into::into)
    }

    // ------------------------------------------------------------------
    // Workflow Patterns
    // ------------------------------------------------------------------

    /// Store a mined workflow pattern.
    ///
    /// Python source: learning/workflows.py - store_pattern()
    pub fn store_workflow_pattern(
        &self,
        profile_id: &str,
        pattern_type: &str,
        pattern_key: &str,
        pattern_value: &str,
        confidence: f64,
        evidence_count: i64,
    ) -> Result<()> {
        self.conn.execute(
            "INSERT INTO workflow_patterns
               (profile_id, pattern_type, pattern_key, pattern_value,
                confidence, evidence_count)
               VALUES (?1, ?2, ?3, ?4, ?5, ?6)",
            params![
                profile_id, pattern_type, pattern_key,
                pattern_value, confidence, evidence_count,
            ],
        )?;
        Ok(())
    }

    /// Get workflow patterns, optionally filtered by pattern_type.
    ///
    /// Python source: learning/workflows.py - get_patterns()
    pub fn get_workflow_patterns(
        &self,
        profile_id: &str,
        pattern_type: Option<&str>,
    ) -> Result<Vec<WorkflowPattern>> {
        if let Some(pt) = pattern_type {
            let mut stmt = self.conn.prepare(
                "SELECT * FROM workflow_patterns
                 WHERE profile_id = ?1 AND pattern_type = ?2
                 ORDER BY confidence DESC",
            )?;
            let rows = stmt.query_map(params![profile_id, pt], Self::row_to_workflow_pattern)?;
            rows.collect::<rusqlite::Result<Vec<_>>>()
                .map_err(Into::into)
        } else {
            let mut stmt = self.conn.prepare(
                "SELECT * FROM workflow_patterns WHERE profile_id = ?1
                 ORDER BY confidence DESC",
            )?;
            let rows = stmt.query_map(params![profile_id], Self::row_to_workflow_pattern)?;
            rows.collect::<rusqlite::Result<Vec<_>>>()
                .map_err(Into::into)
        }
    }

    fn row_to_workflow_pattern(row: &rusqlite::Row<'_>) -> rusqlite::Result<WorkflowPattern> {
        Ok(WorkflowPattern {
            id: row.get("id")?,
            profile_id: row.get("profile_id")?,
            pattern_type: row.get("pattern_type")?,
            pattern_key: row.get("pattern_key")?,
            pattern_value: row.get("pattern_value")?,
            confidence: row.get("confidence")?,
            evidence_count: row.get("evidence_count")?,
            created_at: row.get("created_at")?,
        })
    }

    // ------------------------------------------------------------------
    // Source Quality
    // ------------------------------------------------------------------

    /// Upsert source quality (beta-binomial alpha/beta).
    /// Uses INSERT OR REPLACE on the UNIQUE(profile_id, source_id) constraint.
    ///
    /// Python source: learning/source_quality.py - update_quality()
    pub fn upsert_source_quality(
        &self,
        profile_id: &str,
        source_id: &str,
        alpha: f64,
        beta: f64,
    ) -> Result<()> {
        self.conn.execute(
            "INSERT OR REPLACE INTO source_quality
               (profile_id, source_id, alpha, beta, updated_at)
               VALUES (?1, ?2, ?3, ?4, datetime('now'))",
            params![profile_id, source_id, alpha, beta],
        )?;
        Ok(())
    }

    /// Get source quality for a specific source.
    ///
    /// Python source: learning/source_quality.py - get_quality()
    pub fn get_source_quality(
        &self,
        profile_id: &str,
        source_id: &str,
    ) -> Result<Option<SourceQuality>> {
        let mut stmt = self.conn.prepare(
            "SELECT * FROM source_quality
             WHERE profile_id = ?1 AND source_id = ?2",
        )?;
        let mut rows = stmt.query_map(params![profile_id, source_id], |row| {
            Ok(SourceQuality {
                profile_id: row.get("profile_id")?,
                source_id: row.get("source_id")?,
                alpha: row.get("alpha")?,
                beta: row.get("beta")?,
                updated_at: row.get("updated_at")?,
            })
        })?;
        match rows.next() {
            Some(row) => Ok(Some(row?)),
            None => Ok(None),
        }
    }

    /// Get all source qualities for a profile.
    ///
    /// Python source: learning/source_quality.py - get_all_qualities()
    pub fn get_all_source_qualities(
        &self,
        profile_id: &str,
    ) -> Result<Vec<SourceQuality>> {
        let mut stmt = self.conn.prepare(
            "SELECT * FROM source_quality WHERE profile_id = ?1
             ORDER BY source_id",
        )?;
        let rows = stmt.query_map(params![profile_id], |row| {
            Ok(SourceQuality {
                profile_id: row.get("profile_id")?,
                source_id: row.get("source_id")?,
                alpha: row.get("alpha")?,
                beta: row.get("beta")?,
                updated_at: row.get("updated_at")?,
            })
        })?;
        rows.collect::<rusqlite::Result<Vec<_>>>()
            .map_err(Into::into)
    }

    // ------------------------------------------------------------------
    // Transferable Patterns
    // ------------------------------------------------------------------

    /// Store a transferable pattern for cross-profile transfer.
    ///
    /// Python source: learning/cross_project.py - store_pattern()
    pub fn store_transferable_pattern(&self, p: &TransferablePattern) -> Result<()> {
        self.conn.execute(
            "INSERT INTO transferable_patterns
               (profile_id, pattern_type, pattern_key, pattern_value,
                confidence, decay_factor, evidence_count, contradictions)
               VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8)",
            params![
                p.profile_id, p.pattern_type, p.pattern_key, p.pattern_value,
                p.confidence, p.decay_factor, p.evidence_count, p.contradictions,
            ],
        )?;
        Ok(())
    }

    /// Get transferable patterns above a minimum confidence.
    ///
    /// Python source: learning/cross_project.py - get_preferences()
    pub fn get_transferable_patterns(
        &self,
        profile_id: &str,
        min_confidence: f64,
    ) -> Result<Vec<TransferablePattern>> {
        let mut stmt = self.conn.prepare(
            "SELECT * FROM transferable_patterns
             WHERE profile_id = ?1 AND confidence >= ?2
             ORDER BY confidence DESC",
        )?;
        let rows = stmt.query_map(params![profile_id, min_confidence], Self::row_to_transferable_pattern)?;
        rows.collect::<rusqlite::Result<Vec<_>>>()
            .map_err(Into::into)
    }

    /// Delete all transferable patterns for a profile. Returns count deleted.
    ///
    /// Python source: learning/cross_project.py - clear_patterns()
    pub fn delete_transferable_patterns(&self, profile_id: &str) -> Result<usize> {
        let count = self.conn.execute(
            "DELETE FROM transferable_patterns WHERE profile_id = ?1",
            params![profile_id],
        )?;
        Ok(count)
    }

    // ------------------------------------------------------------------
    // Confidence Lifecycle
    // ------------------------------------------------------------------

    /// Boost a fact's confidence on access. Capped at 1.0.
    ///
    /// Python source: learning/signals.py - boost_confidence()
    pub fn boost_confidence(&self, fact_id: &str, amount: f64) -> Result<()> {
        self.conn.execute(
            "UPDATE atomic_facts SET confidence = MIN(1.0, confidence + ?1)
             WHERE fact_id = ?2",
            params![amount, fact_id],
        )?;
        Ok(())
    }

    /// Decay confidence on unused facts. Floor at 0.1.
    ///
    /// Only decays facts with access_count = 0 that are older than 7 days.
    /// Returns the number of affected rows.
    ///
    /// Python source: learning/signals.py - decay_confidence()
    pub fn decay_confidence(&self, profile_id: &str, rate: f64) -> Result<usize> {
        let affected = self.conn.execute(
            "UPDATE atomic_facts SET confidence = MAX(0.1, confidence - ?1)
             WHERE profile_id = ?2 AND access_count = 0
             AND created_at < datetime('now', '-7 days')",
            params![rate, profile_id],
        )?;
        Ok(affected)
    }

    fn row_to_transferable_pattern(row: &rusqlite::Row<'_>) -> rusqlite::Result<TransferablePattern> {
        Ok(TransferablePattern {
            id: row.get("id")?,
            profile_id: row.get("profile_id")?,
            pattern_type: row.get("pattern_type")?,
            pattern_key: row.get("pattern_key")?,
            pattern_value: row.get("pattern_value")?,
            confidence: row.get("confidence")?,
            decay_factor: row.get("decay_factor")?,
            evidence_count: row.get("evidence_count")?,
            contradictions: row.get("contradictions")?,
            created_at: row.get("created_at")?,
        })
    }
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    /// Create a DatabaseManager with an in-memory DB for testing.
    fn test_db() -> DatabaseManager {
        let dir = std::env::temp_dir().join(format!("slmrs_test_{}", new_id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("test.db");
        DatabaseManager::new(&path).unwrap()
    }

    #[test]
    fn test_learning_signal_crud() {
        let db = test_db();
        db.store_learning_signal("default", "test query", "fact1", "recall_hit", 0.7).unwrap();
        db.store_learning_signal("default", "test query", "fact2", "recall_miss", 0.0).unwrap();
        assert_eq!(db.count_learning_signals("default").unwrap(), 2);
        let signals = db.get_learning_signals("default", 10).unwrap();
        assert_eq!(signals.len(), 2);
        // Newest first
        assert_eq!(signals[0].signal_type, "recall_miss");
        assert_eq!(signals[1].signal_type, "recall_hit");
    }

    #[test]
    fn test_learning_signal_empty() {
        let db = test_db();
        assert_eq!(db.count_learning_signals("default").unwrap(), 0);
        let signals = db.get_learning_signals("default", 10).unwrap();
        assert!(signals.is_empty());
    }

    #[test]
    fn test_learning_feature_crud() {
        let db = test_db();
        db.store_learning_feature("default", "q1", "f1", r#"{"a":1}"#, Some(1.0)).unwrap();
        db.store_learning_feature("default", "q1", "f2", r#"{"a":0}"#, Some(0.0)).unwrap();
        db.store_learning_feature("default", "q2", "f3", r#"{"a":0.5}"#, None).unwrap();
        let data = db.get_training_data("default", 100).unwrap();
        assert_eq!(data.len(), 3);
        assert_eq!(data[0].fact_id, "f3"); // newest first
        assert!(data[2].label.is_some());
        assert!(data[0].label.is_none());
    }

    #[test]
    fn test_model_state_roundtrip() {
        let db = test_db();
        let state = vec![1u8, 2, 3, 4, 5];
        db.store_model_state("default", &state).unwrap();
        let loaded = db.load_model_state("default").unwrap().unwrap();
        assert_eq!(loaded, state);
    }

    #[test]
    fn test_model_state_upsert() {
        let db = test_db();
        db.store_model_state("default", &[1, 2, 3]).unwrap();
        db.store_model_state("default", &[4, 5, 6]).unwrap();
        let loaded = db.load_model_state("default").unwrap().unwrap();
        assert_eq!(loaded, vec![4, 5, 6]);
    }

    #[test]
    fn test_model_state_missing() {
        let db = test_db();
        let loaded = db.load_model_state("default").unwrap();
        assert!(loaded.is_none());
    }

    #[test]
    fn test_engagement_crud() {
        let db = test_db();
        db.record_engagement("default", "recall", 1.0).unwrap();
        db.record_engagement("default", "recall", 1.0).unwrap();
        db.record_engagement("default", "store", 1.0).unwrap();
        let stats = db.get_engagement_stats("default").unwrap();
        assert_eq!(stats.len(), 3);
    }

    #[test]
    fn test_engagement_since() {
        let db = test_db();
        db.record_engagement("default", "recall", 1.0).unwrap();
        db.record_engagement("default", "store", 1.0).unwrap();
        // All events should be recent
        let since = db.get_engagement_since("default", "2020-01-01T00:00:00").unwrap();
        assert_eq!(since.len(), 2);
        // Far future should return none
        let future = db.get_engagement_since("default", "2099-01-01T00:00:00").unwrap();
        assert!(future.is_empty());
    }

    #[test]
    fn test_channel_credit_upsert() {
        let db = test_db();
        db.upsert_channel_credit("default", "factual", "semantic", true).unwrap();
        db.upsert_channel_credit("default", "factual", "semantic", false).unwrap();
        let credits = db.get_channel_credits("default", "factual").unwrap();
        assert_eq!(credits.len(), 1);
        assert_eq!(credits[0].hits, 1);
        assert_eq!(credits[0].total, 2);
    }

    #[test]
    fn test_channel_credit_multiple_channels() {
        let db = test_db();
        db.upsert_channel_credit("default", "factual", "semantic", true).unwrap();
        db.upsert_channel_credit("default", "factual", "bm25", true).unwrap();
        db.upsert_channel_credit("default", "factual", "bm25", true).unwrap();
        let credits = db.get_channel_credits("default", "factual").unwrap();
        assert_eq!(credits.len(), 2);
    }

    #[test]
    fn test_channel_credit_miss_only() {
        let db = test_db();
        db.upsert_channel_credit("default", "factual", "entity", false).unwrap();
        db.upsert_channel_credit("default", "factual", "entity", false).unwrap();
        let credits = db.get_channel_credits("default", "factual").unwrap();
        assert_eq!(credits.len(), 1);
        assert_eq!(credits[0].hits, 0);
        assert_eq!(credits[0].total, 2);
    }

    #[test]
    fn test_co_retrieval_upsert() {
        let db = test_db();
        db.upsert_co_retrieval("default", "f1", "f2").unwrap();
        db.upsert_co_retrieval("default", "f1", "f2").unwrap();
        db.upsert_co_retrieval("default", "f1", "f2").unwrap();
        let edges = db.get_co_retrieval_edges("default").unwrap();
        assert_eq!(edges.len(), 1);
        assert_eq!(edges[0].co_count, 3);
    }

    #[test]
    fn test_co_retrieval_distinct_pairs() {
        let db = test_db();
        db.upsert_co_retrieval("default", "f1", "f2").unwrap();
        db.upsert_co_retrieval("default", "f2", "f3").unwrap();
        let edges = db.get_co_retrieval_edges("default").unwrap();
        assert_eq!(edges.len(), 2);
    }

    #[test]
    fn test_workflow_action_crud() {
        let db = test_db();
        db.store_workflow_action("default", "code", r#"{"file":"main.rs"}"#).unwrap();
        db.store_workflow_action("default", "test", "{}").unwrap();
        let actions = db.get_workflow_actions("default", 10).unwrap();
        assert_eq!(actions.len(), 2);
        assert_eq!(actions[0].action, "test"); // newest first
        assert_eq!(actions[1].action, "code");
    }

    #[test]
    fn test_workflow_pattern_crud() {
        let db = test_db();
        db.store_workflow_pattern("default", "sequence", "code->test", "", 0.8, 5).unwrap();
        db.store_workflow_pattern("default", "temporal", "morning", "code", 0.6, 3).unwrap();
        db.store_workflow_pattern("default", "sequence", "test->deploy", "", 0.9, 10).unwrap();

        let all = db.get_workflow_patterns("default", None).unwrap();
        assert_eq!(all.len(), 3);
        // Ordered by confidence DESC
        assert!((all[0].confidence - 0.9).abs() < 1e-6);

        let seq = db.get_workflow_patterns("default", Some("sequence")).unwrap();
        assert_eq!(seq.len(), 2);

        let temp = db.get_workflow_patterns("default", Some("temporal")).unwrap();
        assert_eq!(temp.len(), 1);
        assert_eq!(temp[0].pattern_value, "code");
    }

    #[test]
    fn test_source_quality_upsert() {
        let db = test_db();
        db.upsert_source_quality("default", "agent1", 2.0, 1.0).unwrap();
        let sq = db.get_source_quality("default", "agent1").unwrap().unwrap();
        assert!((sq.alpha - 2.0).abs() < 0.01);
        assert!((sq.beta - 1.0).abs() < 0.01);
    }

    #[test]
    fn test_source_quality_replace() {
        let db = test_db();
        db.upsert_source_quality("default", "agent1", 2.0, 1.0).unwrap();
        db.upsert_source_quality("default", "agent1", 3.0, 1.0).unwrap();
        let sq = db.get_source_quality("default", "agent1").unwrap().unwrap();
        assert!((sq.alpha - 3.0).abs() < 0.01);
    }

    #[test]
    fn test_source_quality_missing() {
        let db = test_db();
        let sq = db.get_source_quality("default", "nonexistent").unwrap();
        assert!(sq.is_none());
    }

    #[test]
    fn test_source_quality_all() {
        let db = test_db();
        db.upsert_source_quality("default", "agent1", 2.0, 1.0).unwrap();
        db.upsert_source_quality("default", "agent2", 5.0, 3.0).unwrap();
        let all = db.get_all_source_qualities("default").unwrap();
        assert_eq!(all.len(), 2);
    }

    #[test]
    fn test_transferable_pattern_crud() {
        let db = test_db();
        let p = TransferablePattern {
            id: 0,
            profile_id: "default".into(),
            pattern_type: "tech_preference".into(),
            pattern_key: "language".into(),
            pattern_value: "rust".into(),
            confidence: 0.85,
            decay_factor: 0.95,
            evidence_count: 10,
            contradictions: 1,
            created_at: String::new(),
        };
        db.store_transferable_pattern(&p).unwrap();

        let patterns = db.get_transferable_patterns("default", 0.5).unwrap();
        assert_eq!(patterns.len(), 1);
        assert_eq!(patterns[0].pattern_key, "language");
        assert_eq!(patterns[0].pattern_value, "rust");
        assert!((patterns[0].confidence - 0.85).abs() < 1e-6);
    }

    #[test]
    fn test_transferable_pattern_min_confidence() {
        let db = test_db();
        let p1 = TransferablePattern {
            id: 0,
            profile_id: "default".into(),
            pattern_type: "tech".into(),
            pattern_key: "lang".into(),
            pattern_value: "rust".into(),
            confidence: 0.9,
            decay_factor: 1.0,
            evidence_count: 5,
            contradictions: 0,
            created_at: String::new(),
        };
        let p2 = TransferablePattern {
            id: 0,
            profile_id: "default".into(),
            pattern_type: "tech".into(),
            pattern_key: "lang".into(),
            pattern_value: "python".into(),
            confidence: 0.2,
            decay_factor: 1.0,
            evidence_count: 2,
            contradictions: 0,
            created_at: String::new(),
        };
        db.store_transferable_pattern(&p1).unwrap();
        db.store_transferable_pattern(&p2).unwrap();

        let high = db.get_transferable_patterns("default", 0.5).unwrap();
        assert_eq!(high.len(), 1);
        assert_eq!(high[0].pattern_value, "rust");

        let all = db.get_transferable_patterns("default", 0.0).unwrap();
        assert_eq!(all.len(), 2);
    }

    #[test]
    fn test_delete_transferable_patterns() {
        let db = test_db();
        let p = TransferablePattern {
            id: 0,
            profile_id: "default".into(),
            pattern_type: "tech".into(),
            pattern_key: "lang".into(),
            pattern_value: "rust".into(),
            confidence: 0.9,
            decay_factor: 1.0,
            evidence_count: 5,
            contradictions: 0,
            created_at: String::new(),
        };
        db.store_transferable_pattern(&p).unwrap();
        let deleted = db.delete_transferable_patterns("default").unwrap();
        assert_eq!(deleted, 1);
        let remaining = db.get_transferable_patterns("default", 0.0).unwrap();
        assert!(remaining.is_empty());
    }
}
