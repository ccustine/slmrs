# Learning Subsystem Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Port all 12 remaining Python learning modules to Rust, completing the learning subsystem with 3-phase ML ranking (LightGBM), engagement tracking, zero-cost learning signals, workflow mining, cross-project transfer, and background consolidation.

**Architecture:** 12 new Rust files under `src/learning/`, 10 new SQLite tables via `schema_learning.rs`, ~40 new CRUD methods in `database.rs`, LightGBM via optional `lightgbm` crate behind `ml` feature flag. Each module maps 1:1 to a Python file with `//! Python source:` headers and `/// SYNC:` markers.

**Tech Stack:** Rust, SQLite (rusqlite), LightGBM (optional), SHA-256 (sha2 crate - already a dependency), serde_json

**Spec:** `docs/superpowers/specs/2026-03-31-learning-subsystem-design.md`
**Python source:** `~/development/superlocalmemory/learning/`

---

## File Structure

### New files
| File | Responsibility |
|------|---------------|
| `src/storage/schema_learning.rs` | DDL for 10 learning tables |
| `src/learning/features.rs` | Feature extraction for ML ranking (20-dim vectors) |
| `src/learning/feedback.rs` | Multi-signal feedback collection |
| `src/learning/signals.rs` | Zero-cost learning signals (entropy, co-retrieval, channel credit, confidence) |
| `src/learning/ranker.rs` | 3-phase adaptive ranker with LightGBM |
| `src/learning/engagement.rs` | Engagement tracking and health classification |
| `src/learning/source_quality.rs` | Beta-binomial Bayesian source scoring |
| `src/learning/workflows.rs` | Workflow pattern mining via n-grams |
| `src/learning/bootstrap.rs` | Synthetic training data for cold-start ML |
| `src/learning/cross_project.rs` | Cross-profile preference transfer |
| `src/learning/project_context.rs` | Filesystem project detection |
| `src/learning/consolidation_worker.rs` | Background learning maintenance |
| `src/learning/behavioral_listener.rs` | Event bus subscription for pattern mining |

### Modified files
| File | Changes |
|------|---------|
| `src/storage/schema.rs` | Call `schema_learning::create_learning_tables()` |
| `src/storage/database.rs` | ~40 new CRUD methods for 10 tables |
| `src/storage/mod.rs` | Add `pub mod schema_learning;` |
| `src/learning/mod.rs` | Add 12 new module declarations |
| `src/models.rs` | Add model structs for new tables |
| `src/engine.rs` | Wire engagement, feedback, signals into store/recall |
| `src/mcp/server.rs` | Fix `report_feedback()` to persist and count signals |
| `Cargo.toml` | Add optional `lightgbm` dependency |

---

## Phase L1: Schema + Core Pipeline

### Task 1: Learning Schema

**Files:**
- Create: `src/storage/schema_learning.rs`
- Modify: `src/storage/schema.rs`
- Modify: `src/storage/mod.rs`

- [ ] **Step 1: Create schema_learning.rs with 10 table DDLs**

```rust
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
        create_learning_tables(&conn).unwrap();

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
    fn test_drop_learning_tables() {
        let conn = Connection::open_in_memory().unwrap();
        schema::create_all_tables(&conn).unwrap();
        create_learning_tables(&conn).unwrap();
        drop_learning_tables(&conn).unwrap();

        let count: i64 = conn.query_row(
            "SELECT COUNT(*) FROM sqlite_master WHERE type='table' AND name LIKE 'learning_%'",
            [], |row| row.get(0),
        ).unwrap();
        assert_eq!(count, 0);
    }
}
```

- [ ] **Step 2: Wire schema into main schema.rs**

In `src/storage/schema.rs`, add after the `schema_v32::create_v32_tables(conn)?;` call:
```rust
super::schema_learning::create_learning_tables(conn)?;
```

In `src/storage/mod.rs`, add:
```rust
pub mod schema_learning;
```

- [ ] **Step 3: Run tests**

Run: `cargo test storage::schema_learning`
Expected: 2 tests pass

- [ ] **Step 4: Commit**

```
git add src/storage/schema_learning.rs src/storage/schema.rs src/storage/mod.rs
git commit -m "Add 10 learning tables schema"
```

---

### Task 2: Model Structs + Database CRUD

**Files:**
- Modify: `src/models.rs`
- Modify: `src/storage/database.rs`

- [ ] **Step 1: Add model structs to models.rs**

Add after the existing `ActionOutcome` struct:

```rust
/// Learning signal for ranker phase detection.
/// Python source: learning/database.py
#[derive(Debug, Clone, serde::Serialize)]
pub struct LearningSignal {
    pub id: i64,
    pub profile_id: String,
    pub query: String,
    pub fact_id: String,
    pub signal_type: String,
    pub value: f64,
    pub created_at: String,
}

/// Feature vector for ML training.
/// Python source: learning/database.py
#[derive(Debug, Clone, serde::Serialize)]
pub struct LearningFeature {
    pub id: i64,
    pub profile_id: String,
    pub query_id: String,
    pub fact_id: String,
    pub features_json: String,
    pub label: Option<f64>,
    pub created_at: String,
}

/// Engagement event metric.
/// Python source: learning/engagement.py
#[derive(Debug, Clone, serde::Serialize)]
pub struct EngagementMetric {
    pub id: i64,
    pub profile_id: String,
    pub metric_type: String,
    pub value: f64,
    pub updated_at: String,
}

/// Channel credit for hit/miss tracking.
/// Python source: learning/signals.py
#[derive(Debug, Clone, serde::Serialize)]
pub struct ChannelCredit {
    pub profile_id: String,
    pub query_type: String,
    pub channel: String,
    pub hits: i64,
    pub total: i64,
    pub updated_at: String,
}

/// Co-retrieval edge between facts.
/// Python source: learning/signals.py
#[derive(Debug, Clone, serde::Serialize)]
pub struct CoRetrievalEdge {
    pub profile_id: String,
    pub fact_id_a: String,
    pub fact_id_b: String,
    pub co_count: i64,
    pub updated_at: String,
}

/// Workflow action event.
/// Python source: learning/workflows.py
#[derive(Debug, Clone, serde::Serialize)]
pub struct WorkflowAction {
    pub id: i64,
    pub profile_id: String,
    pub action: String,
    pub metadata: String,
    pub created_at: String,
}

/// Mined workflow pattern.
/// Python source: learning/workflows.py
#[derive(Debug, Clone, serde::Serialize)]
pub struct WorkflowPattern {
    pub id: i64,
    pub profile_id: String,
    pub pattern_type: String,
    pub pattern_key: String,
    pub pattern_value: String,
    pub confidence: f64,
    pub evidence_count: i64,
    pub created_at: String,
}

/// Source quality entry (beta-binomial).
/// Python source: learning/source_quality.py
#[derive(Debug, Clone, serde::Serialize)]
pub struct SourceQuality {
    pub profile_id: String,
    pub source_id: String,
    pub alpha: f64,
    pub beta: f64,
    pub updated_at: String,
}

/// Transferable pattern for cross-profile transfer.
/// Python source: learning/cross_project.py
#[derive(Debug, Clone, serde::Serialize)]
pub struct TransferablePattern {
    pub id: i64,
    pub profile_id: String,
    pub pattern_type: String,
    pub pattern_key: String,
    pub pattern_value: String,
    pub confidence: f64,
    pub decay_factor: f64,
    pub evidence_count: i64,
    pub contradictions: i64,
    pub created_at: String,
}
```

- [ ] **Step 2: Add CRUD methods to database.rs**

Add ~40 methods to `DatabaseManager`. Key methods grouped by table:

**learning_signals:**
```rust
pub fn store_learning_signal(&self, profile_id: &str, query: &str, fact_id: &str, signal_type: &str, value: f64) -> Result<()>
pub fn count_learning_signals(&self, profile_id: &str) -> Result<i64>
pub fn get_learning_signals(&self, profile_id: &str, limit: i64) -> Result<Vec<LearningSignal>>
```

**learning_features:**
```rust
pub fn store_learning_feature(&self, profile_id: &str, query_id: &str, fact_id: &str, features_json: &str, label: Option<f64>) -> Result<()>
pub fn get_training_data(&self, profile_id: &str, limit: i64) -> Result<Vec<LearningFeature>>
```

**learning_model_state:**
```rust
pub fn store_model_state(&self, profile_id: &str, state_bytes: &[u8]) -> Result<()>
pub fn load_model_state(&self, profile_id: &str) -> Result<Option<Vec<u8>>>
```

**engagement_metrics:**
```rust
pub fn record_engagement(&self, profile_id: &str, metric_type: &str, value: f64) -> Result<()>
pub fn get_engagement_stats(&self, profile_id: &str) -> Result<Vec<EngagementMetric>>
pub fn get_engagement_since(&self, profile_id: &str, since: &str) -> Result<Vec<EngagementMetric>>
```

**channel_credits:**
```rust
pub fn upsert_channel_credit(&self, profile_id: &str, query_type: &str, channel: &str, hit: bool) -> Result<()>
pub fn get_channel_credits(&self, profile_id: &str, query_type: &str) -> Result<Vec<ChannelCredit>>
```

**co_retrieval_edges:**
```rust
pub fn upsert_co_retrieval(&self, profile_id: &str, fact_id_a: &str, fact_id_b: &str) -> Result<()>
pub fn get_co_retrieval_edges(&self, profile_id: &str) -> Result<Vec<CoRetrievalEdge>>
```

**workflow_actions:**
```rust
pub fn store_workflow_action(&self, profile_id: &str, action: &str, metadata: &str) -> Result<()>
pub fn get_workflow_actions(&self, profile_id: &str, limit: i64) -> Result<Vec<WorkflowAction>>
```

**workflow_patterns:**
```rust
pub fn store_workflow_pattern(&self, profile_id: &str, pattern_type: &str, pattern_key: &str, pattern_value: &str, confidence: f64, evidence_count: i64) -> Result<()>
pub fn get_workflow_patterns(&self, profile_id: &str, pattern_type: Option<&str>) -> Result<Vec<WorkflowPattern>>
```

**source_quality:**
```rust
pub fn upsert_source_quality(&self, profile_id: &str, source_id: &str, alpha: f64, beta: f64) -> Result<()>
pub fn get_source_quality(&self, profile_id: &str, source_id: &str) -> Result<Option<SourceQuality>>
pub fn get_all_source_qualities(&self, profile_id: &str) -> Result<Vec<SourceQuality>>
```

**transferable_patterns:**
```rust
pub fn store_transferable_pattern(&self, p: &TransferablePattern) -> Result<()>
pub fn get_transferable_patterns(&self, profile_id: &str, min_confidence: f64) -> Result<Vec<TransferablePattern>>
pub fn delete_transferable_patterns(&self, profile_id: &str) -> Result<usize>
```

Each method follows the existing CRUD patterns in database.rs (params![], query_map, execute).

Reference the Python source `learning/database.py`, `learning/signals.py`, `learning/engagement.py`, etc. for exact SQL. Use `INSERT OR REPLACE` for upserts where Python uses `INSERT ... ON CONFLICT DO UPDATE`.

- [ ] **Step 3: Write CRUD tests**

Add tests in `database.rs` `#[cfg(test)]` block. Each test creates a temp DB, inserts data, reads it back:

```rust
#[test]
fn test_learning_signal_crud() {
    let db = test_db();
    db.store_learning_signal("default", "test query", "fact1", "recall_hit", 0.7).unwrap();
    db.store_learning_signal("default", "test query", "fact2", "recall_miss", 0.0).unwrap();
    assert_eq!(db.count_learning_signals("default").unwrap(), 2);
    let signals = db.get_learning_signals("default", 10).unwrap();
    assert_eq!(signals.len(), 2);
    assert_eq!(signals[0].signal_type, "recall_hit");
}

#[test]
fn test_engagement_crud() {
    let db = test_db();
    db.record_engagement("default", "recall", 1.0).unwrap();
    db.record_engagement("default", "recall", 1.0).unwrap();
    db.record_engagement("default", "store", 1.0).unwrap();
    let stats = db.get_engagement_stats("default").unwrap();
    assert!(stats.len() >= 2);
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
fn test_source_quality_upsert() {
    let db = test_db();
    db.upsert_source_quality("default", "agent1", 2.0, 1.0).unwrap();
    let sq = db.get_source_quality("default", "agent1").unwrap().unwrap();
    assert!((sq.alpha - 2.0).abs() < 0.01);
}

#[test]
fn test_model_state_roundtrip() {
    let db = test_db();
    let state = vec![1u8, 2, 3, 4, 5];
    db.store_model_state("default", &state).unwrap();
    let loaded = db.load_model_state("default").unwrap().unwrap();
    assert_eq!(loaded, state);
}
```

- [ ] **Step 4: Run tests**

Run: `cargo test storage::database::tests`
Expected: All new + existing tests pass

- [ ] **Step 5: Commit**

```
git add src/models.rs src/storage/database.rs
git commit -m "Add learning model structs and CRUD methods"
```

---

### Task 3: features.rs

**Files:**
- Create: `src/learning/features.rs`
- Modify: `src/learning/mod.rs`

- [ ] **Step 1: Create features.rs**

Port from Python `learning/features.py` (138 LOC). Pure computation, no DB.

```rust
//! Feature extraction for ML ranking model.
//!
//! Python source: learning/features.py
//!
//! FeatureVector   -> @dataclass FeatureVector
//! FeatureExtractor -> class FeatureExtractor
//! extract()       -> FeatureExtractor.extract()
//! extract_batch() -> FeatureExtractor.extract_batch()
//!
//! SYNC constants:
//!   FEATURE_DIM = 20
//!   FEATURE_NAMES array (order matters for model compatibility)

use std::collections::HashMap;

/// SYNC: must match Python features.py FEATURE_DIM
pub const FEATURE_DIM: usize = 20;

/// SYNC: must match Python features.py FEATURE_NAMES (order matters for LightGBM)
pub const FEATURE_NAMES: [&str; FEATURE_DIM] = [
    "semantic_score", "bm25_score", "entity_score", "temporal_score",
    "rrf_rank", "rrf_score", "cross_encoder_score",
    "fisher_distance", "fisher_confidence", "sheaf_consistent",
    "query_type_sh", "query_type_mh", "query_type_temp", "query_type_od",
    "fact_age_days", "access_count", "fact_trust_score", "fact_confidence",
    "profile_recall_count", "topic_affinity",
];

/// Immutable feature vector for a single (query, fact) pair.
#[derive(Debug, Clone, serde::Serialize)]
pub struct FeatureVector {
    pub fact_id: String,
    pub query_id: String,
    pub features: HashMap<String, f64>,
    pub label: Option<f64>,
}

impl FeatureVector {
    /// Convert to ordered list matching FEATURE_NAMES for LightGBM.
    pub fn to_list(&self) -> Vec<f64> {
        FEATURE_NAMES.iter()
            .map(|name| self.features.get(*name).copied().unwrap_or(0.0))
            .collect()
    }
}

/// Context about the query for feature extraction.
#[derive(Debug, Clone, Default)]
pub struct QueryContext {
    pub query_type: String,
    pub profile_recall_count: i64,
}

/// Context about a retrieval result for feature extraction.
#[derive(Debug, Clone, Default)]
pub struct ResultContext {
    pub fact_id: String,
    pub semantic_score: f64,
    pub bm25_score: f64,
    pub entity_score: f64,
    pub temporal_score: f64,
    pub rrf_rank: f64,
    pub rrf_score: f64,
    pub cross_encoder_score: f64,
    pub fisher_distance: f64,
    pub fisher_confidence: f64,
    pub sheaf_consistent: f64,
    pub fact_age_days: f64,
    pub access_count: f64,
    pub fact_trust_score: f64,
    pub fact_confidence: f64,
    pub topic_affinity: f64,
}

/// Extracts feature vectors from retrieval results.
pub struct FeatureExtractor;

impl FeatureExtractor {
    /// Extract a feature vector for a single result.
    ///
    /// Python source: FeatureExtractor.extract()
    pub fn extract(result: &ResultContext, query_ctx: &QueryContext) -> FeatureVector {
        let mut features = HashMap::with_capacity(FEATURE_DIM);

        // Channel scores (4)
        features.insert("semantic_score".into(), result.semantic_score);
        features.insert("bm25_score".into(), result.bm25_score);
        features.insert("entity_score".into(), result.entity_score);
        features.insert("temporal_score".into(), result.temporal_score);

        // Fusion (2)
        features.insert("rrf_rank".into(), result.rrf_rank);
        features.insert("rrf_score".into(), result.rrf_score);

        // Reranker (1)
        features.insert("cross_encoder_score".into(), result.cross_encoder_score);

        // Math layers (3)
        features.insert("fisher_distance".into(), result.fisher_distance);
        features.insert("fisher_confidence".into(), result.fisher_confidence);
        features.insert("sheaf_consistent".into(), result.sheaf_consistent);

        // Query type one-hot (4)
        let qt = &query_ctx.query_type;
        features.insert("query_type_sh".into(), if qt == "single_hop" { 1.0 } else { 0.0 });
        features.insert("query_type_mh".into(), if qt == "multi_hop" { 1.0 } else { 0.0 });
        features.insert("query_type_temp".into(), if qt == "temporal" { 1.0 } else { 0.0 });
        features.insert("query_type_od".into(), if qt == "opinion_debate" { 1.0 } else { 0.0 });

        // Memory metadata (4)
        features.insert("fact_age_days".into(), result.fact_age_days);
        features.insert("access_count".into(), result.access_count);
        features.insert("fact_trust_score".into(), result.fact_trust_score);
        features.insert("fact_confidence".into(), result.fact_confidence);

        // Profile (2)
        features.insert("profile_recall_count".into(), query_ctx.profile_recall_count as f64);
        features.insert("topic_affinity".into(), result.topic_affinity);

        FeatureVector {
            fact_id: result.fact_id.clone(),
            query_id: String::new(),
            features,
            label: None,
        }
    }

    /// Extract feature vectors for a batch of results.
    ///
    /// Python source: FeatureExtractor.extract_batch()
    pub fn extract_batch(results: &[ResultContext], query_ctx: &QueryContext) -> Vec<FeatureVector> {
        results.iter().map(|r| Self::extract(r, query_ctx)).collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_feature_dim() {
        assert_eq!(FEATURE_NAMES.len(), FEATURE_DIM);
    }

    #[test]
    fn test_extract_produces_all_features() {
        let result = ResultContext {
            fact_id: "f1".into(),
            semantic_score: 0.9,
            bm25_score: 0.5,
            ..Default::default()
        };
        let ctx = QueryContext {
            query_type: "single_hop".into(),
            profile_recall_count: 42,
        };
        let fv = FeatureExtractor::extract(&result, &ctx);
        assert_eq!(fv.features.len(), FEATURE_DIM);
        assert!((fv.features["semantic_score"] - 0.9).abs() < 1e-6);
        assert!((fv.features["query_type_sh"] - 1.0).abs() < 1e-6);
        assert!((fv.features["query_type_mh"]).abs() < 1e-6);
    }

    #[test]
    fn test_to_list_order() {
        let result = ResultContext {
            fact_id: "f1".into(),
            semantic_score: 0.9,
            bm25_score: 0.5,
            ..Default::default()
        };
        let ctx = QueryContext::default();
        let fv = FeatureExtractor::extract(&result, &ctx);
        let list = fv.to_list();
        assert_eq!(list.len(), FEATURE_DIM);
        assert!((list[0] - 0.9).abs() < 1e-6); // semantic_score is first
        assert!((list[1] - 0.5).abs() < 1e-6); // bm25_score is second
    }

    #[test]
    fn test_extract_batch() {
        let results = vec![
            ResultContext { fact_id: "f1".into(), ..Default::default() },
            ResultContext { fact_id: "f2".into(), ..Default::default() },
        ];
        let ctx = QueryContext::default();
        let batch = FeatureExtractor::extract_batch(&results, &ctx);
        assert_eq!(batch.len(), 2);
        assert_eq!(batch[0].fact_id, "f1");
        assert_eq!(batch[1].fact_id, "f2");
    }
}
```

- [ ] **Step 2: Add to mod.rs**

Add to `src/learning/mod.rs`:
```rust
pub mod features;
```

- [ ] **Step 3: Run tests**

Run: `cargo test learning::features`
Expected: 4 tests pass

- [ ] **Step 4: Commit**

```
git add src/learning/features.rs src/learning/mod.rs
git commit -m "Add feature extraction for ML ranking"
```

---

### Task 4: feedback.rs

**Files:**
- Create: `src/learning/feedback.rs`
- Modify: `src/learning/mod.rs`

- [ ] **Step 1: Create feedback.rs**

Port from Python `learning/feedback.py` (319 LOC). Query text hashed via SHA-256 for privacy.

Key implementation points:
- `FeedbackCollector` holds `&DatabaseManager` reference
- `record_implicit()` stores recall_hit for returned facts, recall_miss for available-but-not-returned
- `record_explicit()` stores user-provided feedback with signal value lookup
- Query text is hashed to SHA-256[:16] before storage (privacy)
- `get_summary()` returns counts grouped by signal_type

```rust
//! Multi-signal feedback collection.
//!
//! Python source: learning/feedback.py
//!
//! FeedbackCollector -> class FeedbackCollector
//! record_implicit() -> FeedbackCollector.record_implicit()
//! record_explicit() -> FeedbackCollector.record_explicit()
//! get_feedback()    -> FeedbackCollector.get_feedback()
//! get_summary()     -> FeedbackCollector.get_summary()
//!
//! SYNC constants:
//!   SIGNAL_VALUES map (recall_hit=0.7, user_positive=1.0, etc.)
//!
//! Privacy: full query text never stored; hashed to SHA-256[:16].
```

SYNC constants to include:
```rust
/// SYNC: must match Python feedback.py SIGNAL_VALUES dict
pub const SIGNAL_VALUES: &[(&str, f64)] = &[
    ("recall_hit", 0.7),
    ("recall_miss", 0.0),
    ("user_positive", 1.0),
    ("user_negative", 0.0),
    ("user_correction", 0.2),
    ("access_pattern", 0.6),
];
```

Use `sha2::Sha256` (already a dependency) for query hashing.

Tests: verify signal storage, count, summary grouping, query hashing.

- [ ] **Step 2: Add to mod.rs, run tests, commit**

```
git add src/learning/feedback.rs src/learning/mod.rs
git commit -m "Add multi-signal feedback collection"
```

---

### Task 5: signals.rs

**Files:**
- Create: `src/learning/signals.rs`
- Modify: `src/learning/mod.rs`

- [ ] **Step 1: Create signals.rs**

Port from Python `learning/signals.py` (326 LOC). Four zero-cost signal types.

Key implementation points:
- `LearningSignals` holds `&DatabaseManager` reference
- Signal 1 (entropy gap): cosine similarity between new embedding and cluster centroid
- Signal 2 (co-retrieval): upsert `co_retrieval_edges` for all pairs from top-K results
- Signal 3 (channel credit): upsert `channel_credits` table, increment hits+total or just total
- Signal 4 (confidence lifecycle): direct UPDATE on `atomic_facts.confidence`
- `get_channel_weights()`: compute weight = 0.7 + (hits/total * 0.8), range [0.7, 1.5]

```rust
//! Zero-cost learning signals.
//!
//! Python source: learning/signals.py
//!
//! SYNC constants:
//!   Channel weight formula: weight = 0.7 + (rate * 0.8)  range [0.7, 1.5]
//!   Confidence boost: 0.02 per access
//!   Confidence decay: 0.001 per cycle
```

Tests: verify co-retrieval edge creation, channel credit upsert, weight computation formula, confidence boost/decay.

- [ ] **Step 2: Add to mod.rs, run tests, commit**

```
git add src/learning/signals.rs src/learning/mod.rs
git commit -m "Add zero-cost learning signals"
```

---

## Phase L2: Ranking, Engagement, Quality

### Task 6: LightGBM Dependency

**Files:**
- Modify: `Cargo.toml`

- [ ] **Step 1: Check LightGBM availability**

Run: `brew list lightgbm 2>/dev/null || echo "not installed"`

If not installed: `brew install lightgbm`

- [ ] **Step 2: Add lightgbm to Cargo.toml**

```toml
# Under [dependencies]:
lightgbm = { version = "0.3", optional = true }

# Under [features] (create section if not exists):
[features]
default = ["ml"]
ml = ["lightgbm"]
```

- [ ] **Step 3: Verify build**

Run: `cargo build`
Expected: clean compile

- [ ] **Step 4: Commit**

```
git add Cargo.toml
git commit -m "Add optional LightGBM dependency"
```

---

### Task 7: ranker.rs

**Files:**
- Create: `src/learning/ranker.rs`
- Modify: `src/learning/mod.rs`

- [ ] **Step 1: Create ranker.rs**

Port from Python `learning/ranker.py` (155 LOC). 3-phase adaptive ranker.

Key implementation points:
- `AdaptiveRanker` stores signal_count and optional LightGBM Booster
- Phase dispatch in `rerank()`: Phase 1 passthrough, Phase 2 heuristic boosts, Phase 3 LightGBM
- LightGBM code gated behind `#[cfg(feature = "ml")]`
- `train()`: builds LightGBM Dataset from FeatureVectors, trains binary classifier
- `get_model_state()` / `from_model_state()`: serialize/deserialize model as string bytes
- Graceful fallback: if LightGBM fails, log warning and use Phase 2

```rust
//! 3-phase adaptive ranker.
//!
//! Python source: learning/ranker.py
//!
//! AdaptiveRanker -> class AdaptiveRanker
//! rerank()       -> AdaptiveRanker.rerank()
//! train()        -> AdaptiveRanker.train()
//!
//! SYNC constants:
//!   PHASE_2_THRESHOLD = 50
//!   PHASE_3_THRESHOLD = 200
//!   LightGBM params: objective=binary, metric=binary_logloss,
//!                    num_leaves=15, learning_rate=0.1
```

Reuse `LearningPhase` enum from existing `adaptive.rs` (it already defines Baseline/Heuristic/Learned with the same thresholds).

Phase 2 heuristic boosts (from Python):
```rust
// Recency boost: 20% boost decaying over 7 days
let recency_boost = 0.2 * (-fact_age_days / 7.0).exp();
// Access frequency: 10% boost scaled by log(access_count+1)
let access_boost = 0.1 * (access_count + 1.0).ln() / 5.0_f64.ln();
// Trust: scale 0.8-1.2 based on trust score
let trust_factor = 0.8 + 0.4 * trust_score;
score = base_score * (1.0 + recency_boost + access_boost) * trust_factor;
```

Tests: verify phase dispatch, heuristic boost calculation, model state serialization. LightGBM integration test only under `#[cfg(feature = "ml")]`.

- [ ] **Step 2: Add to mod.rs, run tests, commit**

```
git add src/learning/ranker.rs src/learning/mod.rs
git commit -m "Add 3-phase adaptive ranker with LightGBM"
```

---

### Task 8: engagement.rs

**Files:**
- Create: `src/learning/engagement.rs`
- Modify: `src/learning/mod.rs`

- [ ] **Step 1: Create engagement.rs**

Port from Python `learning/engagement.py` (323 LOC).

Key implementation points:
- `EngagementTracker` holds `&DatabaseManager`
- `record_event()`: validates event_type in {recall, store, delete, session_start}, calls `db.record_engagement()`
- `get_stats()`: aggregates by metric_type, computes engagement_score
- `get_health()`: counts events in last 7 days, classifies as active/warm/cold/inactive
- `get_weekly_summary()`: groups by day-of-week

```rust
//! Engagement tracking and health classification.
//!
//! Python source: learning/engagement.py
//!
//! SYNC constants:
//!   VALID_EVENT_TYPES = {"recall", "store", "delete", "session_start"}
//!   ACTIVE_THRESHOLD = 10 events/7d
//!   WARM_THRESHOLD = 3 events/7d
//!   Engagement score formula: raw / (raw + 20)
//!     where raw = 0.4*recall + 0.3*store + 0.2*session + 0.1*active_days
```

Tests: verify event recording, health classification thresholds, engagement score formula.

- [ ] **Step 2: Add to mod.rs, run tests, commit**

```
git add src/learning/engagement.rs src/learning/mod.rs
git commit -m "Add engagement tracking and health classification"
```

---

### Task 9: source_quality.rs

**Files:**
- Create: `src/learning/source_quality.rs`
- Modify: `src/learning/mod.rs`

- [ ] **Step 1: Create source_quality.rs**

Port from Python `learning/source_quality.py` (303 LOC).

Key implementation points:
- `SourceQualityScorer` holds `&DatabaseManager`
- `record_outcome()`: reads current alpha/beta, increments alpha (positive) or beta (negative), upserts
- `get_quality()`: returns alpha / (alpha + beta)
- Default prior: alpha=1.0, beta=1.0 (Laplace/uniform), so unknown source = 0.5

```rust
//! Beta-binomial Bayesian source quality scoring.
//!
//! Python source: learning/source_quality.py
//!
//! SYNC constants:
//!   DEFAULT_ALPHA = 1.0 (Laplace prior)
//!   DEFAULT_BETA = 1.0
//!   DEFAULT_QUALITY = 0.5
//!   quality = alpha / (alpha + beta)
```

Tests: verify Bayesian updates, default quality 0.5, convergence after many positive/negative outcomes.

- [ ] **Step 2: Add to mod.rs, run tests, commit**

```
git add src/learning/source_quality.rs src/learning/mod.rs
git commit -m "Add beta-binomial source quality scoring"
```

---

## Phase L3: Pattern Mining & Context

### Task 10: workflows.rs

**Files:**
- Create: `src/learning/workflows.rs`
- Modify: `src/learning/mod.rs`

- [ ] **Step 1: Create workflows.rs**

Port from Python `learning/workflows.py` (309 LOC).

Key implementation points:
- `WorkflowMiner` holds `&DatabaseManager`
- `record_action()`: stores action + JSON metadata to `workflow_actions`
- `mine()`: loads recent actions, generates n-grams (2-5), filters by min_support, returns top 20
- `mine_temporal()`: buckets actions by time-of-day (morning/afternoon/evening/night)
- Activity taxonomy: docs, architecture, code, test, debug, deploy, config
- N-gram filtering: skip consecutive identical activities, filter by min_support threshold

```rust
//! Workflow pattern mining via n-grams.
//!
//! Python source: learning/workflows.py
//!
//! SYNC constants:
//!   ACTIVITY_TYPES = ["docs", "architecture", "code", "test", "debug", "deploy", "config"]
//!   TEMPORAL_BUCKETS: morning(6-11), afternoon(12-17), evening(18-23), night(0-5)
//!   Default min_support = 0.3
//!   Max patterns returned = 20
```

Tests: verify n-gram extraction, temporal bucketing, min_support filtering.

- [ ] **Step 2: Add to mod.rs, run tests, commit**

```
git add src/learning/workflows.rs src/learning/mod.rs
git commit -m "Add workflow pattern mining"
```

---

### Task 11: bootstrap.rs

**Files:**
- Create: `src/learning/bootstrap.rs`
- Modify: `src/learning/mod.rs`

- [ ] **Step 1: Create bootstrap.rs**

Port from Python `learning/bootstrap.py` (298 LOC).

Key implementation points:
- `SyntheticBootstrap` holds `&DatabaseManager`
- `generate()`: creates synthetic FeatureVector training data from 4 strategies
- Strategy 1 (access-based): facts with access_count >= 5 -> positive (1.0) for keyword queries
- Strategy 2 (importance-based): facts with importance >= 8 -> positive (1.0) for tag queries
- Strategy 3 (recency-based): facts < 30 days old -> positive (0.8) for shared-topic queries
- Strategy 4 (pattern-based): uses behavioral patterns to infer likely matches
- STOPWORDS filtering on keyword extraction
- Returns up to `count` FeatureVectors (default 200)

```rust
//! Synthetic training data generation for cold-start ML.
//!
//! Python source: learning/bootstrap.py
```

Tests: verify each strategy produces valid FeatureVectors, stopword filtering works, count limit respected.

- [ ] **Step 2: Add to mod.rs, run tests, commit**

```
git add src/learning/bootstrap.rs src/learning/mod.rs
git commit -m "Add synthetic bootstrap for cold-start ML"
```

---

### Task 12: cross_project.rs

**Files:**
- Create: `src/learning/cross_project.rs`
- Modify: `src/learning/mod.rs`

- [ ] **Step 1: Create cross_project.rs**

Port from Python `learning/cross_project.py` (399 LOC).

Key implementation points:
- `CrossProjectAggregator` holds `&DatabaseManager`
- `aggregate()`: analyzes source profiles for tech preferences, merges with exponential decay
- `get_preferences()`: returns patterns above min_confidence threshold
- `_analyse_profile()`: scans fact content for TECH_CATEGORIES keywords
- `_merge_with_decay()`: weight = exp(-age_days / DECAY_HALF_LIFE_DAYS)
- `_detect_contradictions()`: within CONTRADICTION_WINDOW_DAYS (90 days)

```rust
//! Cross-profile preference transfer via decay merging.
//!
//! Python source: learning/cross_project.py
//!
//! SYNC constants:
//!   DECAY_HALF_LIFE_DAYS = 365.0
//!   CONTRADICTION_WINDOW_DAYS = 90
//!   MIN_EVIDENCE_FOR_MERGE = 2
//!   MIN_MERGE_CONFIDENCE = 0.3
//!   TECH_CATEGORIES map (6 categories with keyword lists)
```

TECH_CATEGORIES (from Python):
```rust
const TECH_CATEGORIES: &[(&str, &[&str])] = &[
    ("frontend_framework", &["react", "vue", "angular", "svelte", "next.js", "nuxt"]),
    ("backend_framework", &["express", "fastapi", "django", "flask", "spring", "rails"]),
    ("language", &["python", "javascript", "typescript", "rust", "go", "java", "ruby"]),
    ("database", &["postgresql", "mysql", "sqlite", "mongodb", "redis", "dynamodb"]),
    ("cloud", &["aws", "gcp", "azure", "vercel", "netlify", "heroku"]),
    ("testing", &["pytest", "jest", "mocha", "cypress", "playwright", "selenium"]),
];
```

Tests: verify decay formula, contradiction detection, tech category extraction.

- [ ] **Step 2: Add to mod.rs, run tests, commit**

```
git add src/learning/cross_project.rs src/learning/mod.rs
git commit -m "Add cross-project preference transfer"
```

---

### Task 13: project_context.rs

**Files:**
- Create: `src/learning/project_context.rs`
- Modify: `src/learning/mod.rs`

- [ ] **Step 1: Create project_context.rs**

Port from Python `learning/project_context.py` (366 LOC). Pure filesystem, no DB.

Key implementation points:
- `ProjectContextManager` with `detect(path: &Path) -> ProjectContext`
- Scans for 9 manifest files: package.json, pyproject.toml, Cargo.toml, go.mod, pom.xml, build.gradle, Gemfile, composer.json, pubspec.yaml
- Each manifest has a parser that extracts {project_name, languages, frameworks, build_tool}
- Fallback: `_infer_from_extensions()` - counts file extensions to guess project type
- Framework detection via dependency analysis (15+ frameworks)

```rust
//! Filesystem-based project context detection.
//!
//! Python source: learning/project_context.py
//!
//! Manifest support (9 types):
//!   package.json, pyproject.toml, Cargo.toml, go.mod, pom.xml,
//!   build.gradle, Gemfile, composer.json, pubspec.yaml
```

Use `serde_json` for package.json/composer.json parsing, basic string parsing for others (toml, go.mod, etc.). Keep it simple - no full TOML parser needed, just regex the relevant fields.

Tests: create temp dirs with mock manifests, verify detection. Test extension fallback.

- [ ] **Step 2: Add to mod.rs, run tests, commit**

```
git add src/learning/project_context.rs src/learning/mod.rs
git commit -m "Add project context detection"
```

---

## Phase L4: Orchestration & Engine Wiring

### Task 14: consolidation_worker.rs

**Files:**
- Create: `src/learning/consolidation_worker.rs`
- Modify: `src/learning/mod.rs`

- [ ] **Step 1: Create consolidation_worker.rs**

Port from Python `learning/consolidation_worker.py` (289 LOC).

Key implementation points:
- `ConsolidationWorker` holds `&DatabaseManager`
- `run()` executes 4-step learning maintenance cycle:
  1. **Confidence decay**: facts not accessed in 30+ days get confidence *= 0.99
  2. **Deduplication**: facts sharing first 50 chars of content get 0.5x confidence on the duplicate
  3. **Pattern generation**: scan facts for tech keywords (20+), topics, temporal patterns; store as behavioral_patterns
  4. **Ranker retraining**: if signal_count >= 200, load training data, train AdaptiveRanker, persist model state
- Returns `ConsolidationReport` with counts for each step

```rust
//! Background learning maintenance.
//!
//! Python source: learning/consolidation_worker.py
//!
//! 4-step cycle:
//!   1. Confidence decay (unused facts)
//!   2. Deduplication (prefix matching)
//!   3. Pattern generation (tech, interest, temporal)
//!   4. Ranker retraining (if >= 200 signals)
```

Tech keywords for pattern generation (from Python):
```rust
const TECH_KEYWORDS: &[&str] = &[
    "python", "javascript", "typescript", "rust", "go", "java", "ruby",
    "react", "vue", "angular", "django", "flask", "fastapi", "express",
    "postgresql", "mysql", "sqlite", "mongodb", "redis",
    "docker", "kubernetes", "aws", "claude",
];
```

Tests: verify confidence decay, dedup detection, pattern generation, report accuracy.

- [ ] **Step 2: Add to mod.rs, run tests, commit**

```
git add src/learning/consolidation_worker.rs src/learning/mod.rs
git commit -m "Add learning consolidation worker"
```

---

### Task 15: behavioral_listener.rs

**Files:**
- Create: `src/learning/behavioral_listener.rs`
- Modify: `src/learning/mod.rs`

- [ ] **Step 1: Create behavioral_listener.rs**

Port from Python `learning/behavioral_listener.py` (94 LOC).

Key implementation points:
- `BehavioralListener` holds a VecDeque of recent events (max 500)
- `on_event()`: pushes event, trims buffer to MAX_EVENT_BUFFER
- `mine_patterns()`: scans buffer for 3 pattern types:
  - Refinement: store -> recall -> store sequence
  - Interest: same topic recalled 3+ times
  - Archival: stored but never recalled
- Returns Vec of `PatternUpsert` (reuse from behavioral.rs)

```rust
//! Event bus subscription for behavioral pattern mining.
//!
//! Python source: learning/behavioral_listener.py
//!
//! SYNC constants:
//!   MAX_EVENT_BUFFER = 500
//!   Pattern types: refinement, interest, archival
```

Tests: verify buffer size limit, refinement detection (store->recall->store), interest detection (3+ recalls).

- [ ] **Step 2: Add to mod.rs, run tests, commit**

```
git add src/learning/behavioral_listener.rs src/learning/mod.rs
git commit -m "Add behavioral event listener"
```

---

### Task 16: Engine Integration

**Files:**
- Modify: `src/engine.rs`
- Modify: `src/mcp/server.rs`

- [ ] **Step 1: Wire learning into engine.rs store path**

After fact persistence in `store()`, add:
```rust
// Record engagement event
if let Ok(()) = self.db.record_engagement(&self.profile_id, "store", 1.0) {
    tracing::debug!("Recorded store engagement event");
}
```

- [ ] **Step 2: Wire learning into engine.rs recall path**

In `record_implicit_feedback()` (or equivalent recall post-processing), add:
```rust
// Record co-retrieval edges for top-5 results
use crate::learning::signals::LearningSignals;
let ls = LearningSignals::new(&self.db);
let top_ids: Vec<&str> = results.iter().take(5).map(|r| r.fact_id.as_str()).collect();
ls.record_co_retrieval(&self.profile_id, &top_ids);

// Credit winning channel
if let Some(top) = results.first() {
    if let Some(channel) = &top.winning_channel {
        ls.credit_channel(&self.profile_id, &query_type, channel, true);
    }
}

// Record engagement
let _ = self.db.record_engagement(&self.profile_id, "recall", 1.0);
```

- [ ] **Step 3: Fix report_feedback in mcp/server.rs**

Update the `report_feedback` tool to actually persist feedback:
```rust
// In report_feedback():
use crate::learning::feedback::FeedbackCollector;

let collector = FeedbackCollector::new(&engine.db);
let signal_value = FeedbackCollector::signal_value(&p.feedback);
collector.record_explicit(&engine.profile_id, &p.fact_id, &p.feedback, signal_value);

let signal_count = engine.db.count_learning_signals(&engine.profile_id).unwrap_or(0);
let phase = crate::learning::adaptive::LearningPhase::from_signal_count(signal_count as usize);
```

- [ ] **Step 4: Run full test suite**

Run: `cargo test`
Expected: All tests pass (target ~300+)

- [ ] **Step 5: Commit**

```
git add src/engine.rs src/mcp/server.rs
git commit -m "Wire learning subsystem into engine and MCP server"
```

---

### Task 17: Final Verification

- [ ] **Step 1: Build release**

Run: `cargo build --release`
Expected: clean compile, no warnings

- [ ] **Step 2: Install**

Run: `cargo install --path .`

- [ ] **Step 3: Run full test suite**

Run: `cargo test`
Expected: All 300+ tests pass

- [ ] **Step 4: Verify learning tables created**

Run: `sqlite3 ~/.slmrs/memory.db ".tables" | tr ' ' '\n' | grep -E "learning|engagement|channel|co_retrieval|workflow|source_quality|transferable"`
Expected: all 10 tables listed

- [ ] **Step 5: Update mod.rs documentation**

Ensure `src/learning/mod.rs` documents all 15 modules (3 existing + 12 new):
```rust
//! Learning subsystem - adaptive ranking, behavioral patterns, engagement.
//!
//! Python source: learning/*.py (15 modules)
//!
//! Existing (pre-v3.2):
//!   adaptive    -> learning/adaptive.py (3-phase weight optimization)
//!   behavioral  -> learning/behavioral.py (pattern detection)
//!   outcome     -> learning/outcomes.py (outcome tracking)
//!
//! New (v3.2):
//!   features    -> learning/features.py (20-dim feature extraction)
//!   feedback    -> learning/feedback.py (multi-signal collection)
//!   signals     -> learning/signals.py (entropy, co-retrieval, channel credit, confidence)
//!   ranker      -> learning/ranker.py (3-phase ML ranker with LightGBM)
//!   engagement  -> learning/engagement.py (event tracking, health)
//!   source_quality -> learning/source_quality.py (beta-binomial scoring)
//!   workflows   -> learning/workflows.py (n-gram pattern mining)
//!   bootstrap   -> learning/bootstrap.py (synthetic training data)
//!   cross_project -> learning/cross_project.py (preference transfer)
//!   project_context -> learning/project_context.py (filesystem detection)
//!   consolidation_worker -> learning/consolidation_worker.py (maintenance)
//!   behavioral_listener -> learning/behavioral_listener.py (event bus)

pub mod adaptive;
pub mod behavioral;
pub mod outcome;
pub mod features;
pub mod feedback;
pub mod signals;
pub mod ranker;
pub mod engagement;
pub mod source_quality;
pub mod workflows;
pub mod bootstrap;
pub mod cross_project;
pub mod project_context;
pub mod consolidation_worker;
pub mod behavioral_listener;
```

- [ ] **Step 6: Update CLAUDE.md**

Update the "Not Yet Ported" section to remove Learning items. Update test count and module map.

- [ ] **Step 7: Commit**

```
git add src/learning/mod.rs CLAUDE.md
git commit -m "Complete learning subsystem port, update docs"
```
