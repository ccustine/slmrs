# Learning Subsystem Port - Design Spec

## Context

The slmrs Rust port has 3 of 15 Python learning modules implemented (adaptive.rs, behavioral.rs, outcome.rs - ~900 LOC). The remaining 12 modules (~3,700 Python LOC) cover the ML ranking pipeline, engagement tracking, zero-cost learning signals, workflow mining, cross-project transfer, and cold-start bootstrapping. Without these, slmrs is stuck in heuristic-only ranking (Phase 1-2) and lacks engagement analytics, source quality scoring, and background learning maintenance.

## Decisions

- **LightGBM**: Include via `lightgbm` Rust crate for full Phase 3 ML ranking parity with Python. Graceful fallback to Phase 2 heuristic if LightGBM unavailable.
- **Database**: All learning tables added to the main `memory.db` via DatabaseManager (no separate learning DB). Consistent with existing feedback_records, behavioral_patterns, action_outcomes tables.
- **Scope**: All 12 modules ported. 1:1 file mapping to Python for upstream sync compatibility.
- **Porting style**: Faithful port matching Python behavior. SYNC markers on all shared constants.

## Schema Additions

10 new tables added to `schema.rs` (or a new `schema_learning.rs`):

```sql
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
CREATE INDEX IF NOT EXISTS idx_lsignals_profile ON learning_signals(profile_id, created_at DESC);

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
CREATE INDEX IF NOT EXISTS idx_lfeatures_profile ON learning_features(profile_id);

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
CREATE INDEX IF NOT EXISTS idx_engagement_profile ON engagement_metrics(profile_id, metric_type);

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
CREATE INDEX IF NOT EXISTS idx_ccredits_profile ON channel_credits(profile_id, query_type);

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
CREATE INDEX IF NOT EXISTS idx_coret_profile ON co_retrieval_edges(profile_id);

-- From workflows.py: action event log
CREATE TABLE IF NOT EXISTS workflow_actions (
    id              INTEGER PRIMARY KEY AUTOINCREMENT,
    profile_id      TEXT NOT NULL,
    action          TEXT NOT NULL,
    metadata        TEXT NOT NULL DEFAULT '{}',
    created_at      TEXT NOT NULL DEFAULT (datetime('now')),
    FOREIGN KEY (profile_id) REFERENCES profiles(profile_id) ON DELETE CASCADE
);
CREATE INDEX IF NOT EXISTS idx_wfactions_profile ON workflow_actions(profile_id, created_at DESC);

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
CREATE INDEX IF NOT EXISTS idx_wfpatterns_profile ON workflow_patterns(profile_id, pattern_type);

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
CREATE INDEX IF NOT EXISTS idx_tpatterns_profile ON transferable_patterns(profile_id, pattern_type);
```

## Relationship to Existing Modules

Three Rust learning modules already exist. The new modules extend (not replace) them:

| Existing | New | Relationship |
|----------|-----|-------------|
| `adaptive.rs` (AdaptiveLearner) | `ranker.rs` (AdaptiveRanker) | Ranker replaces `adjust_score()` and `train()` with 3-phase ML pipeline. AdaptiveLearner keeps `create_feedback_record()` and `get_weights()` as the lightweight engine-facing API. LearningPhase enum stays in adaptive.rs. |
| `adaptive.rs` (FeedbackInput) | `feedback.rs` (FeedbackCollector) | FeedbackCollector adds richer multi-signal collection (implicit + explicit) via `learning_signals` table. AdaptiveLearner's `create_feedback_record()` should also call `FeedbackCollector::record_explicit()` to populate the new table. |
| `behavioral.rs` (BehavioralTracker) | `behavioral_listener.rs` | Listener subscribes to event bus and calls BehavioralTracker for pattern mining. Existing BehavioralTracker stays unchanged. |
| `outcome.rs` (OutcomeTracker) | `source_quality.rs` | Source quality uses outcome data to compute Bayesian credibility scores. OutcomeTracker stays unchanged. |

The existing `feedback_records` table continues to be used by AdaptiveLearner. The new `learning_signals` table provides richer signal storage for the ranker pipeline. Both coexist.

## Module Design

All modules live under `src/learning/`. Each has `//! Python source:` headers and `/// SYNC:` markers on shared constants.

### L1: Core Learning Pipeline

#### `features.rs` (from features.py, ~138 Python LOC)

Pure computation, no DB dependency.

```
FeatureVector { fact_id, query_id, features: HashMap<String, f64>, label: Option<f64> }
  - to_list() -> Vec<f64>  (ordered by FEATURE_NAMES)

FeatureExtractor
  - extract(result, query_context) -> FeatureVector
  - extract_batch(results, query_context) -> Vec<FeatureVector>

SYNC constants:
  FEATURE_DIM = 20
  FEATURE_NAMES = [semantic_score, bm25_score, entity_score, temporal_score,
                   rrf_rank, rrf_score, cross_encoder_score,
                   fisher_distance, fisher_confidence, sheaf_consistent,
                   query_type_sh, query_type_mh, query_type_temp, query_type_od,
                   fact_age_days, access_count, fact_trust_score, fact_confidence,
                   profile_recall_count, topic_affinity]
```

#### `feedback.rs` (from feedback.py, ~319 Python LOC)

Multi-signal feedback collection with query privacy (SHA-256 hash).

```
FeedbackCollector<'a> { db: &'a DatabaseManager }
  - record_implicit(profile_id, query, fact_ids_returned, fact_ids_available)
  - record_explicit(profile_id, fact_id, signal_type, value)
  - get_feedback(profile_id, limit) -> Vec<LearningSignal>
  - get_feedback_count(profile_id) -> i64
  - get_summary(profile_id) -> FeedbackSummary { total, by_type, latest }

SYNC constants:
  SIGNAL_VALUES = {
    recall_hit: 0.7, recall_miss: 0.0,
    user_positive: 1.0, user_negative: 0.0,
    user_correction: 0.2, access_pattern: 0.6
  }
```

Uses `learning_signals` table.

#### `signals.rs` (from signals.py, ~326 Python LOC)

Four zero-cost learning signal types.

```
LearningSignals<'a> { db: &'a DatabaseManager }
  Signal 1 - Entropy Gap:
    - compute_entropy_gap(new_embedding, cluster_embeddings) -> f64
  Signal 2 - Co-Retrieval:
    - record_co_retrieval(profile_id, fact_ids)
  Signal 3 - Channel Credit:
    - credit_channel(profile_id, query_type, channel, hit: bool)
    - get_channel_weights(profile_id, query_type) -> HashMap<String, f64>
  Signal 4 - Confidence Lifecycle:
    - boost_confidence(fact_id, amount=0.02)
    - decay_confidence(profile_id, rate=0.001)

SYNC: Channel weight formula: weight = 0.7 + (rate * 0.8)  // range [0.7, 1.5]
```

Uses `channel_credits` and `co_retrieval_edges` tables.

### L2: Ranking, Engagement, Quality

#### `ranker.rs` (from ranker.py, ~155 Python LOC)

3-phase adaptive ranker. Depends on `features.rs`.

```
AdaptiveRanker
  - new(signal_count, model_state: Option<Vec<u8>>)
  - rerank(results, query_context) -> Vec<RankedResult>
  - train(training_data: Vec<FeatureVector>) -> Result<()>
  - get_model_state() -> Option<Vec<u8>>
  - phase() -> LearningPhase

Phase dispatch:
  Phase 1 (<50 signals): cross-encoder score passthrough
  Phase 2 (50-199): heuristic boosts (recency, access, trust)
  Phase 3 (>=200): LightGBM prediction

SYNC constants:
  PHASE_2_THRESHOLD = 50
  PHASE_3_THRESHOLD = 200

LightGBM training params:
  objective: binary, metric: binary_logloss, num_leaves: 15, learning_rate: 0.1
```

Uses `learning_model_state` table for model persistence.

#### `engagement.rs` (from engagement.py, ~323 Python LOC)

```
EngagementTracker<'a> { db: &'a DatabaseManager }
  - record_event(profile_id, event_type: &str)
      Valid types: recall, store, delete, session_start
  - get_stats(profile_id) -> EngagementStats
      { recall_count, store_count, delete_count, session_count, active_days, engagement_score }
  - get_health(profile_id) -> &str
      "active" | "warm" | "cold" | "inactive"
  - get_weekly_summary(profile_id) -> WeeklySummary

SYNC constants:
  ACTIVE_THRESHOLD = 10  (events/7 days)
  WARM_THRESHOLD = 3
  Engagement score: raw / (raw + 20)
    where raw = 0.4*recall + 0.3*store + 0.2*session + 0.1*active_days
```

Uses `engagement_metrics` table.

#### `source_quality.rs` (from source_quality.py, ~303 Python LOC)

Beta-binomial Bayesian source credibility.

```
SourceQualityScorer<'a> { db: &'a DatabaseManager }
  - record_outcome(profile_id, source_id, outcome: "positive"|"negative")
  - get_quality(profile_id, source_id) -> f64
  - get_all_qualities(profile_id) -> HashMap<String, f64>
  - get_detailed(profile_id, source_id) -> SourceDetail { alpha, beta, quality }

SYNC: quality = (alpha + positives) / (alpha + beta + total)
  Default prior: alpha=1.0, beta=1.0 (Laplace/uniform)
```

Uses `source_quality` table.

### L3: Pattern Mining & Context

#### `workflows.rs` (from workflows.py, ~309 Python LOC)

```
WorkflowMiner<'a> { db: &'a DatabaseManager }
  - record_action(profile_id, action, metadata)
  - mine(profile_id, min_support=0.3) -> Vec<WorkflowPattern>
      N-gram mining (2-5 length), top 20 by support
  - mine_temporal(memories) -> Vec<TemporalPattern>
      Buckets: morning(6-11), afternoon(12-17), evening(18-23), night(0-5)

Activity taxonomy: docs, architecture, code, test, debug, deploy, config
```

Uses `workflow_actions` and `workflow_patterns` tables.

#### `bootstrap.rs` (from bootstrap.py, ~298 Python LOC)

```
SyntheticBootstrap<'a> { db: &'a DatabaseManager }
  - generate(profile_id, count=200) -> Vec<FeatureVector>
  4 strategies:
    1. Access-based: facts with >=5 accesses -> positive for keywords
    2. Importance-based: high importance (>=8) -> positive for tags
    3. Recency-based: recent facts -> positive (0.8 label)
    4. Pattern-based: inferred from behavioral patterns
```

No new tables (reads from atomic_facts, behavioral_patterns).

#### `cross_project.rs` (from cross_project.py, ~399 Python LOC)

```
CrossProjectAggregator<'a> { db: &'a DatabaseManager }
  - aggregate(source_profiles, target_profile)
  - get_preferences(min_confidence) -> Vec<TransferablePattern>

SYNC constants:
  DECAY_HALF_LIFE_DAYS = 365.0
  CONTRADICTION_WINDOW_DAYS = 90
  MIN_EVIDENCE_FOR_MERGE = 2
  MIN_MERGE_CONFIDENCE = 0.3
  TECH_CATEGORIES = { frontend_framework, backend_framework, language,
                      database, cloud, testing }

Merge formula: weight = exp(-age_days / DECAY_HALF_LIFE_DAYS)
```

Uses `transferable_patterns` table.

#### `project_context.rs` (from project_context.py, ~366 Python LOC)

```
ProjectContextManager
  - detect(path: &Path) -> ProjectContext
      { project_name, languages, frameworks, build_tool }
  - _infer_from_extensions(path) -> ProjectContext  (fallback)

Manifest parsers (9 types):
  package.json, pyproject.toml, Cargo.toml, go.mod, pom.xml,
  build.gradle, Gemfile, composer.json, pubspec.yaml

Framework hints (15+ frameworks): React, Vue, Next.js, Express,
  FastAPI, Django, Spring Boot, etc.
```

Pure filesystem, no DB.

### L4: Orchestration & Event Integration

#### `consolidation_worker.rs` (from consolidation_worker.py, ~289 Python LOC)

Orchestrates learning maintenance. Depends on signals, feedback, ranker, behavioral.

```
ConsolidationWorker<'a> { db: &'a DatabaseManager }
  - run(profile_id, dry_run) -> ConsolidationReport
  4 steps:
    1. Confidence decay on unused facts
    2. Deduplication (exact prefix matching, 0.5x confidence)
    3. Pattern generation (tech, interest, temporal)
    4. Ranker retraining at signal threshold (>=200)
```

No new tables (orchestrates existing modules).

#### `behavioral_listener.rs` (from behavioral_listener.py, ~94 Python LOC)

```
BehavioralListener
  - new(max_buffer=500)
  - on_event(event: Event)
  - get_recent_events(limit) -> Vec<Event>
  - mine_patterns() -> Vec<PatternUpsert>
      Detects: refinement (store->recall->store), interest (3+ recalls),
               archival (store without recall)
```

Integrates with daemon event bus via `server/event_bus.rs`.

## Engine Integration

### Store path (engine.rs)
After fact persistence:
- `EngagementTracker::record_event("store")`
- `LearningSignals::boost_confidence()` on accessed facts

### Recall path (engine.rs)
After retrieval:
- `FeedbackCollector::record_implicit()` for top results
- `LearningSignals::record_co_retrieval()` for top-5 pairs
- `LearningSignals::credit_channel()` for winning channel
- `EngagementTracker::record_event("recall")`

### Retrieval path (retrieval/engine.rs)
After RRF fusion, before returning:
- If Phase 2+: `AdaptiveRanker::rerank()` adjusts scores
- `LearningSignals::get_channel_weights()` to modulate channel multipliers

### MCP server (mcp/server.rs)
Fix `report_feedback()`:
- Actually persist feedback via `FeedbackCollector::record_explicit()`
- Return real signal count and learning phase

## Dependencies

### Cargo.toml addition
```toml
lightgbm = { version = "0.3", optional = true }
```

Feature flag: `ml` (default enabled). Build without LightGBM via `--no-default-features`.

### External crate: `lightgbm`
- Requires system LightGBM library (`brew install lightgbm` on macOS)
- ~5MB binary size increase
- Used only in `ranker.rs` Phase 3

## Implementation Phases

| Phase | Modules | New Tables | Est. LOC | Dependencies |
|-------|---------|-----------|----------|-------------|
| L1 | schema_learning + features + feedback + signals | 6 tables | ~800 | None |
| L2 | ranker + engagement + source_quality | 3 tables | ~700 | L1, lightgbm |
| L3 | workflows + bootstrap + cross_project + project_context | 1 table | ~900 | L1 |
| L4 | consolidation_worker + behavioral_listener + engine wiring | 0 | ~600 | L1-L3 |
| **Total** | **12 modules** | **10 tables** | **~3,000** | |

Each phase: `cargo test` passes, `cargo build --release` clean.

## Verification

After all phases:
1. `cargo test` - all tests pass (expect ~300+ total)
2. Store 10+ facts via MCP, verify engagement events recorded
3. Call `report_feedback` 50+ times, verify phase transitions to Phase 2
4. Check `get_learned_patterns` shows channel credits and workflow patterns
5. Run consolidation worker, verify dedup and pattern generation
6. Verify LightGBM model trains at 200+ signals (or graceful fallback)
7. Cross-test: Python learning DB and Rust learning tables produce consistent results
