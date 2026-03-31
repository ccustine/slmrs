//! Zero-cost learning signals - mathematical learning without LLM tokens.
//!
//! Python source: learning/signals.py
//!
//! LearningSignals      -> class LearningSignals
//! compute_entropy_gap() -> LearningSignals.compute_entropy_gap()
//! record_co_retrieval() -> LearningSignals.record_co_retrieval()
//! credit_channel()      -> LearningSignals.credit_channel()
//! get_channel_weights() -> LearningSignals.get_channel_weights()
//! boost_confidence()    -> LearningSignals.boost_confidence()
//! decay_confidence()    -> LearningSignals.decay_confidence()
//!
//! Four signal types that improve retrieval quality over time:
//!   1. Entropy Gap      - surprising content gets deeper indexing
//!   2. Co-Retrieval     - memories retrieved together strengthen graph edges
//!   3. Channel Credit   - track which retrieval channel works for which query type
//!   4. Confidence Lifecycle - boost on access, decay over time
//!
//! SYNC constants:
//!   Channel weight formula: weight = 0.7 + (rate * 0.8), range [0.7, 1.5]
//!   Confidence boost default: 0.02 per access
//!   Confidence decay default: 0.001 per cycle
//!   Entropy gap neutral default: 0.5

use std::collections::HashMap;

use crate::storage::database::DatabaseManager;

/// SYNC: must match Python signals.py - default boost per access
const DEFAULT_CONFIDENCE_BOOST: f64 = 0.02;

/// SYNC: must match Python signals.py - default decay per cycle
const DEFAULT_CONFIDENCE_DECAY: f64 = 0.001;

/// SYNC: must match Python signals.py - neutral entropy gap when no comparison
const NEUTRAL_ENTROPY_GAP: f64 = 0.5;

/// SYNC: must match Python signals.py - minimum total before channel weights apply
const MIN_TOTAL_FOR_WEIGHT: i64 = 5;

/// SYNC: must match Python signals.py - channel weight formula constants
/// weight = WEIGHT_BASE + (rate * WEIGHT_SCALE), clamped to [WEIGHT_BASE, WEIGHT_MAX]
const WEIGHT_BASE: f64 = 0.7;
const WEIGHT_SCALE: f64 = 0.8;
const WEIGHT_MAX: f64 = 1.5;

/// Compute and apply zero-cost learning signals.
///
/// Holds a reference to `DatabaseManager` for persistence. All signals
/// are computed locally with zero LLM cost.
///
/// Python source: class LearningSignals
pub struct LearningSignals<'a> {
    db: &'a DatabaseManager,
}

impl<'a> LearningSignals<'a> {
    /// Create a new LearningSignals instance.
    pub fn new(db: &'a DatabaseManager) -> Self {
        Self { db }
    }

    // ------------------------------------------------------------------
    // Signal 1: Entropy Gap (store-time)
    // ------------------------------------------------------------------

    /// Compute how surprising new content is relative to existing cluster.
    ///
    /// High gap = surprising content = should get deeper indexing.
    /// Low gap = redundant content = standard indexing.
    ///
    /// Returns a value in [0.0, 1.0]. >0.7 is "surprising".
    ///
    /// Python source: LearningSignals.compute_entropy_gap()
    ///
    /// SYNC: formula = 1.0 - avg_cosine_similarity, clamped to [0.0, 1.0]
    pub fn compute_entropy_gap(
        new_embedding: &[f32],
        cluster_embeddings: &[Vec<f32>],
    ) -> f64 {
        if cluster_embeddings.is_empty() || new_embedding.is_empty() {
            return NEUTRAL_ENTROPY_GAP;
        }

        let total_sim: f64 = cluster_embeddings
            .iter()
            .map(|existing| cosine_sim(new_embedding, existing))
            .sum();

        let avg_sim = total_sim / cluster_embeddings.len() as f64;
        (1.0 - avg_sim).clamp(0.0, 1.0)
    }

    // ------------------------------------------------------------------
    // Signal 2: Co-Retrieval (recall-time)
    // ------------------------------------------------------------------

    /// Record that these facts were co-retrieved.
    ///
    /// All pairs of facts in the result set get their co-retrieval
    /// count incremented. Only records pairs where fact_id_a < fact_id_b
    /// to avoid duplicates.
    ///
    /// Returns the number of pairs recorded.
    ///
    /// Python source: LearningSignals.record_co_retrieval()
    pub fn record_co_retrieval(
        &self,
        profile_id: &str,
        fact_ids: &[&str],
    ) -> usize {
        if fact_ids.len() < 2 {
            return 0;
        }

        let mut count = 0;
        for i in 0..fact_ids.len() {
            // Python limits inner loop to i+5 to avoid O(n^2) on large result sets
            let end = (fact_ids.len()).min(i + 5);
            for j in (i + 1)..end {
                let (a, b) = if fact_ids[i] < fact_ids[j] {
                    (fact_ids[i], fact_ids[j])
                } else {
                    (fact_ids[j], fact_ids[i])
                };
                if self.db.upsert_co_retrieval(profile_id, a, b).is_ok() {
                    count += 1;
                }
            }
        }
        count
    }

    // ------------------------------------------------------------------
    // Signal 3: Channel Credit (recall-time)
    // ------------------------------------------------------------------

    /// Credit a retrieval channel for a hit or miss.
    ///
    /// Python source: LearningSignals.credit_channel()
    pub fn credit_channel(
        &self,
        profile_id: &str,
        query_type: &str,
        channel: &str,
        hit: bool,
    ) {
        let _ = self.db.upsert_channel_credit(profile_id, query_type, channel, hit);
    }

    /// Get learned channel weights for a query type.
    ///
    /// Returns weight multipliers based on historical hit rates.
    /// Only includes channels with at least MIN_TOTAL_FOR_WEIGHT observations.
    ///
    /// Python source: LearningSignals.get_channel_weights()
    ///
    /// SYNC: weight = 0.7 + (rate * 0.8), range [0.7, 1.5]
    pub fn get_channel_weights(
        &self,
        profile_id: &str,
        query_type: &str,
    ) -> HashMap<String, f64> {
        let credits = match self.db.get_channel_credits(profile_id, query_type) {
            Ok(c) => c,
            Err(_) => return HashMap::new(),
        };

        let mut weights = HashMap::new();
        for credit in credits {
            if credit.total < MIN_TOTAL_FOR_WEIGHT {
                continue;
            }
            let rate = credit.hits as f64 / credit.total.max(1) as f64;
            let weight = (WEIGHT_BASE + rate * WEIGHT_SCALE).min(WEIGHT_MAX);
            weights.insert(credit.channel.clone(), weight);
        }
        weights
    }

    // ------------------------------------------------------------------
    // Signal 4: Confidence Lifecycle (store + recall time)
    // ------------------------------------------------------------------

    /// Boost a fact's confidence on access. Capped at 1.0.
    ///
    /// Python source: LearningSignals.boost_confidence()
    ///
    /// SYNC: default amount = 0.02 per access
    pub fn boost_confidence(&self, fact_id: &str, amount: Option<f64>) {
        let amt = amount.unwrap_or(DEFAULT_CONFIDENCE_BOOST);
        let _ = self.db.boost_confidence(fact_id, amt);
    }

    /// Decay confidence on unused facts. Floor at 0.1.
    ///
    /// Only decays facts with access_count = 0 that are older than 7 days.
    /// Returns the number of affected rows.
    ///
    /// Python source: LearningSignals.decay_confidence()
    ///
    /// SYNC: default rate = 0.001 per cycle
    pub fn decay_confidence(&self, profile_id: &str, rate: Option<f64>) -> usize {
        let r = rate.unwrap_or(DEFAULT_CONFIDENCE_DECAY);
        self.db.decay_confidence(profile_id, r).unwrap_or(0)
    }
}

/// Cosine similarity between two vectors.
///
/// Python source: _cosine_sim() (module-level helper)
fn cosine_sim(a: &[f32], b: &[f32]) -> f64 {
    if a.len() != b.len() || a.is_empty() {
        return 0.0;
    }

    let mut dot: f64 = 0.0;
    let mut norm_a: f64 = 0.0;
    let mut norm_b: f64 = 0.0;

    for (x, y) in a.iter().zip(b.iter()) {
        let xf = *x as f64;
        let yf = *y as f64;
        dot += xf * yf;
        norm_a += xf * xf;
        norm_b += yf * yf;
    }

    let na = norm_a.sqrt();
    let nb = norm_b.sqrt();
    if na < 1e-10 || nb < 1e-10 {
        return 0.0;
    }
    dot / (na * nb)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::models::new_id;

    /// Create a DatabaseManager with an in-memory DB for testing.
    fn test_db() -> DatabaseManager {
        let dir = std::env::temp_dir().join(format!("slmrs_signals_test_{}", new_id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("test.db");
        DatabaseManager::new(&path).unwrap()
    }

    // ------------------------------------------------------------------
    // Signal 1: Entropy Gap
    // ------------------------------------------------------------------

    #[test]
    fn test_entropy_gap_empty_cluster() {
        let embedding = vec![1.0, 0.0, 0.0];
        let gap = LearningSignals::compute_entropy_gap(&embedding, &[]);
        assert!((gap - NEUTRAL_ENTROPY_GAP).abs() < 1e-6);
    }

    #[test]
    fn test_entropy_gap_empty_embedding() {
        let cluster = vec![vec![1.0, 0.0, 0.0]];
        let gap = LearningSignals::compute_entropy_gap(&[], &cluster);
        assert!((gap - NEUTRAL_ENTROPY_GAP).abs() < 1e-6);
    }

    #[test]
    fn test_entropy_gap_identical() {
        let embedding = vec![1.0, 0.0, 0.0];
        let cluster = vec![vec![1.0, 0.0, 0.0]];
        let gap = LearningSignals::compute_entropy_gap(&embedding, &cluster);
        // Identical vectors -> similarity 1.0 -> gap 0.0
        assert!(gap < 0.01, "gap should be near 0 for identical vectors, got {gap}");
    }

    #[test]
    fn test_entropy_gap_orthogonal() {
        let embedding = vec![1.0, 0.0, 0.0];
        let cluster = vec![vec![0.0, 1.0, 0.0]];
        let gap = LearningSignals::compute_entropy_gap(&embedding, &cluster);
        // Orthogonal vectors -> similarity 0.0 -> gap 1.0
        assert!(
            (gap - 1.0).abs() < 0.01,
            "gap should be near 1.0 for orthogonal vectors, got {gap}"
        );
    }

    #[test]
    fn test_entropy_gap_partial_similarity() {
        let embedding = vec![1.0, 1.0, 0.0];
        let cluster = vec![vec![1.0, 0.0, 0.0], vec![0.0, 1.0, 0.0]];
        let gap = LearningSignals::compute_entropy_gap(&embedding, &cluster);
        // Embedding is equidistant to both cluster members at cos(45 deg) ~ 0.707
        // gap = 1 - 0.707 ~ 0.293
        assert!(gap > 0.2 && gap < 0.4, "gap should be moderate, got {gap}");
    }

    #[test]
    fn test_entropy_gap_clamped() {
        // Gap is always in [0.0, 1.0]
        let embedding = vec![1.0, 0.0];
        let cluster = vec![vec![-1.0, 0.0]];
        let gap = LearningSignals::compute_entropy_gap(&embedding, &cluster);
        assert!(gap >= 0.0 && gap <= 1.0, "gap should be in [0, 1], got {gap}");
    }

    // ------------------------------------------------------------------
    // Signal 2: Co-Retrieval
    // ------------------------------------------------------------------

    #[test]
    fn test_co_retrieval_single_fact() {
        let db = test_db();
        let ls = LearningSignals::new(&db);
        let count = ls.record_co_retrieval("default", &["f1"]);
        assert_eq!(count, 0, "no pairs from a single fact");
    }

    #[test]
    fn test_co_retrieval_two_facts() {
        let db = test_db();
        let ls = LearningSignals::new(&db);
        let count = ls.record_co_retrieval("default", &["f1", "f2"]);
        assert_eq!(count, 1);
        let edges = db.get_co_retrieval_edges("default").unwrap();
        assert_eq!(edges.len(), 1);
        assert_eq!(edges[0].co_count, 1);
    }

    #[test]
    fn test_co_retrieval_ordering() {
        let db = test_db();
        let ls = LearningSignals::new(&db);
        // Pass in reverse order - should still produce (f1, f2) with f1 < f2
        ls.record_co_retrieval("default", &["f2", "f1"]);
        let edges = db.get_co_retrieval_edges("default").unwrap();
        assert_eq!(edges.len(), 1);
        assert_eq!(edges[0].fact_id_a, "f1");
        assert_eq!(edges[0].fact_id_b, "f2");
    }

    #[test]
    fn test_co_retrieval_increments() {
        let db = test_db();
        let ls = LearningSignals::new(&db);
        ls.record_co_retrieval("default", &["f1", "f2"]);
        ls.record_co_retrieval("default", &["f1", "f2"]);
        ls.record_co_retrieval("default", &["f2", "f1"]);
        let edges = db.get_co_retrieval_edges("default").unwrap();
        assert_eq!(edges.len(), 1);
        assert_eq!(edges[0].co_count, 3);
    }

    #[test]
    fn test_co_retrieval_multiple_facts() {
        let db = test_db();
        let ls = LearningSignals::new(&db);
        // 3 facts -> 3 pairs: (f1,f2), (f1,f3), (f2,f3)
        let count = ls.record_co_retrieval("default", &["f1", "f2", "f3"]);
        assert_eq!(count, 3);
        let edges = db.get_co_retrieval_edges("default").unwrap();
        assert_eq!(edges.len(), 3);
    }

    // ------------------------------------------------------------------
    // Signal 3: Channel Credit
    // ------------------------------------------------------------------

    #[test]
    fn test_channel_credit_hit() {
        let db = test_db();
        let ls = LearningSignals::new(&db);
        ls.credit_channel("default", "factual", "semantic", true);
        let credits = db.get_channel_credits("default", "factual").unwrap();
        assert_eq!(credits.len(), 1);
        assert_eq!(credits[0].hits, 1);
        assert_eq!(credits[0].total, 1);
    }

    #[test]
    fn test_channel_credit_miss() {
        let db = test_db();
        let ls = LearningSignals::new(&db);
        ls.credit_channel("default", "factual", "bm25", false);
        let credits = db.get_channel_credits("default", "factual").unwrap();
        assert_eq!(credits.len(), 1);
        assert_eq!(credits[0].hits, 0);
        assert_eq!(credits[0].total, 1);
    }

    #[test]
    fn test_channel_weights_below_threshold() {
        let db = test_db();
        let ls = LearningSignals::new(&db);
        // Only 3 observations - below MIN_TOTAL_FOR_WEIGHT (5)
        for _ in 0..3 {
            ls.credit_channel("default", "factual", "semantic", true);
        }
        let weights = ls.get_channel_weights("default", "factual");
        assert!(weights.is_empty(), "should not produce weights below threshold");
    }

    #[test]
    fn test_channel_weights_formula() {
        let db = test_db();
        let ls = LearningSignals::new(&db);
        // 8 hits out of 10 total -> rate = 0.8
        for _ in 0..8 {
            ls.credit_channel("default", "factual", "semantic", true);
        }
        for _ in 0..2 {
            ls.credit_channel("default", "factual", "semantic", false);
        }
        let weights = ls.get_channel_weights("default", "factual");
        assert!(weights.contains_key("semantic"));
        // weight = 0.7 + (0.8 * 0.8) = 0.7 + 0.64 = 1.34
        let w = weights["semantic"];
        assert!(
            (w - 1.34).abs() < 0.01,
            "expected weight ~1.34, got {w}"
        );
    }

    #[test]
    fn test_channel_weights_all_hits() {
        let db = test_db();
        let ls = LearningSignals::new(&db);
        // 5 hits, 0 misses -> rate = 1.0
        for _ in 0..5 {
            ls.credit_channel("default", "factual", "entity", true);
        }
        let weights = ls.get_channel_weights("default", "factual");
        // weight = 0.7 + (1.0 * 0.8) = 1.5 = WEIGHT_MAX
        let w = weights["entity"];
        assert!(
            (w - WEIGHT_MAX).abs() < 0.01,
            "expected max weight {WEIGHT_MAX}, got {w}"
        );
    }

    #[test]
    fn test_channel_weights_all_misses() {
        let db = test_db();
        let ls = LearningSignals::new(&db);
        // 0 hits, 5 misses -> rate = 0.0
        for _ in 0..5 {
            ls.credit_channel("default", "factual", "temporal", false);
        }
        let weights = ls.get_channel_weights("default", "factual");
        // weight = 0.7 + (0.0 * 0.8) = 0.7 = WEIGHT_BASE
        let w = weights["temporal"];
        assert!(
            (w - WEIGHT_BASE).abs() < 0.01,
            "expected base weight {WEIGHT_BASE}, got {w}"
        );
    }

    // ------------------------------------------------------------------
    // Signal 4: Confidence Lifecycle
    // ------------------------------------------------------------------

    #[test]
    fn test_boost_confidence() {
        let db = test_db();
        let ls = LearningSignals::new(&db);

        // Store a fact with known confidence
        store_test_fact(&db, "f1", "default", 0.5);

        ls.boost_confidence("f1", None);
        let fact = db.get_fact_by_id("f1").unwrap().unwrap();
        // 0.5 + 0.02 = 0.52
        assert!(
            (fact.confidence - 0.52).abs() < 0.01,
            "expected ~0.52, got {}",
            fact.confidence
        );
    }

    #[test]
    fn test_boost_confidence_custom_amount() {
        let db = test_db();
        let ls = LearningSignals::new(&db);

        store_test_fact(&db, "f2", "default", 0.5);

        ls.boost_confidence("f2", Some(0.1));
        let fact = db.get_fact_by_id("f2").unwrap().unwrap();
        // 0.5 + 0.1 = 0.6
        assert!(
            (fact.confidence - 0.6).abs() < 0.01,
            "expected ~0.6, got {}",
            fact.confidence
        );
    }

    #[test]
    fn test_boost_confidence_caps_at_one() {
        let db = test_db();
        let ls = LearningSignals::new(&db);

        store_test_fact(&db, "f3", "default", 0.99);

        ls.boost_confidence("f3", Some(0.5));
        let fact = db.get_fact_by_id("f3").unwrap().unwrap();
        assert!(
            (fact.confidence - 1.0).abs() < 0.01,
            "confidence should cap at 1.0, got {}",
            fact.confidence
        );
    }

    #[test]
    fn test_decay_confidence() {
        let db = test_db();
        let ls = LearningSignals::new(&db);

        // Store an old, unaccessed fact
        store_old_unaccessed_fact(&db, "f4", "default", 0.8);

        let affected = ls.decay_confidence("default", None);
        assert!(affected > 0, "should have decayed at least one fact");

        let fact = db.get_fact_by_id("f4").unwrap().unwrap();
        // 0.8 - 0.001 = 0.799
        assert!(
            fact.confidence < 0.8,
            "confidence should have decreased from 0.8, got {}",
            fact.confidence
        );
    }

    #[test]
    fn test_decay_confidence_skips_accessed_facts() {
        let db = test_db();
        let ls = LearningSignals::new(&db);

        // Store an old fact with access_count > 0
        store_old_unaccessed_fact(&db, "f5", "default", 0.8);
        db.increment_access_count("f5").unwrap();

        let affected = ls.decay_confidence("default", Some(0.1));
        assert_eq!(affected, 0, "should not decay accessed facts");
    }

    // ------------------------------------------------------------------
    // Cosine similarity helper
    // ------------------------------------------------------------------

    #[test]
    fn test_cosine_sim_identical() {
        let a = vec![1.0f32, 0.0, 0.0];
        let sim = cosine_sim(&a, &a);
        assert!((sim - 1.0).abs() < 1e-6);
    }

    #[test]
    fn test_cosine_sim_orthogonal() {
        let a = vec![1.0f32, 0.0, 0.0];
        let b = vec![0.0f32, 1.0, 0.0];
        let sim = cosine_sim(&a, &b);
        assert!(sim.abs() < 1e-6);
    }

    #[test]
    fn test_cosine_sim_opposite() {
        let a = vec![1.0f32, 0.0];
        let b = vec![-1.0f32, 0.0];
        let sim = cosine_sim(&a, &b);
        assert!((sim - (-1.0)).abs() < 1e-6);
    }

    #[test]
    fn test_cosine_sim_empty() {
        let sim = cosine_sim(&[], &[]);
        assert!(sim.abs() < 1e-6);
    }

    #[test]
    fn test_cosine_sim_different_lengths() {
        let a = vec![1.0f32, 0.0];
        let b = vec![1.0f32, 0.0, 0.0];
        let sim = cosine_sim(&a, &b);
        assert!(sim.abs() < 1e-6);
    }

    // ------------------------------------------------------------------
    // Test helpers
    // ------------------------------------------------------------------

    /// Ensure a parent memory record exists for the FK constraint.
    fn ensure_memory(db: &DatabaseManager, memory_id: &str, profile_id: &str) {
        use crate::models::MemoryRecord;
        let mem = MemoryRecord {
            memory_id: memory_id.to_string(),
            profile_id: profile_id.to_string(),
            content: "parent memory".to_string(),
            ..Default::default()
        };
        db.store_memory(&mem).unwrap();
    }

    /// Store a test fact with known confidence.
    fn store_test_fact(db: &DatabaseManager, fact_id: &str, profile_id: &str, confidence: f64) {
        use crate::models::AtomicFact;
        let mem_id = format!("mem_{fact_id}");
        ensure_memory(db, &mem_id, profile_id);
        let fact = AtomicFact {
            fact_id: fact_id.to_string(),
            profile_id: profile_id.to_string(),
            memory_id: mem_id,
            content: "test fact content".to_string(),
            confidence,
            ..Default::default()
        };
        db.store_fact(&fact).unwrap();
    }

    /// Store a test fact with old created_at and access_count = 0.
    fn store_old_unaccessed_fact(
        db: &DatabaseManager,
        fact_id: &str,
        profile_id: &str,
        confidence: f64,
    ) {
        use crate::models::AtomicFact;
        let mem_id = format!("mem_{fact_id}");
        ensure_memory(db, &mem_id, profile_id);
        let fact = AtomicFact {
            fact_id: fact_id.to_string(),
            profile_id: profile_id.to_string(),
            memory_id: mem_id,
            content: "old fact content".to_string(),
            confidence,
            access_count: 0,
            // Set created_at to 30 days ago so it qualifies for decay
            created_at: "2025-01-01T00:00:00Z".to_string(),
            ..Default::default()
        };
        db.store_fact(&fact).unwrap();
    }
}
