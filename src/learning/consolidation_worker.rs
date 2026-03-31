//! Background learning maintenance.
//!
//! Python source: learning/consolidation_worker.py
//!
//! ConsolidationWorker -> class ConsolidationWorker
//! run()               -> ConsolidationWorker.run()
//!
//! 4-step cycle:
//!   1. Confidence decay (unused facts)
//!   2. Deduplication (prefix matching)
//!   3. Pattern generation (tech, interest, temporal)
//!   4. Ranker retraining (if >= 200 signals)

use std::collections::HashMap;

use crate::models::{new_id, BehavioralPattern, now_iso};
use crate::storage::database::DatabaseManager;

/// SYNC: must match Python consolidation_worker.py TECH_KEYWORDS
const TECH_KEYWORDS: &[&str] = &[
    "python",
    "javascript",
    "typescript",
    "rust",
    "go",
    "java",
    "ruby",
    "react",
    "vue",
    "angular",
    "django",
    "flask",
    "fastapi",
    "express",
    "postgresql",
    "mysql",
    "sqlite",
    "mongodb",
    "redis",
    "docker",
    "kubernetes",
    "aws",
    "claude",
];

/// SYNC: must match Python consolidation_worker.py DEDUP_PREFIX_LEN
const DEDUP_PREFIX_LEN: usize = 50;

/// SYNC: must match Python consolidation_worker.py PHASE_3_THRESHOLD
const PHASE_3_THRESHOLD: usize = 200;

/// Report from a consolidation run.
#[derive(Debug, Clone, Default, serde::Serialize)]
pub struct ConsolidationReport {
    pub confidence_decayed: usize,
    pub duplicates_found: usize,
    pub patterns_generated: usize,
    pub ranker_retrained: bool,
    pub dry_run: bool,
}

/// Background learning maintenance worker.
///
/// Runs a 4-step consolidation cycle:
///   1. Decay confidence on unused facts
///   2. Deduplicate facts by prefix matching
///   3. Generate behavioral patterns from content
///   4. Retrain the ML ranker (if enough signals)
///
/// Python source: class ConsolidationWorker (learning/consolidation_worker.py)
pub struct ConsolidationWorker<'a> {
    db: &'a DatabaseManager,
}

impl<'a> ConsolidationWorker<'a> {
    pub fn new(db: &'a DatabaseManager) -> Self {
        Self { db }
    }

    /// Run the 4-step learning consolidation cycle.
    pub fn run(&self, profile_id: &str, dry_run: bool) -> anyhow::Result<ConsolidationReport> {
        let mut report = ConsolidationReport {
            dry_run,
            ..Default::default()
        };

        // Step 1: Confidence decay
        report.confidence_decayed = self.decay_confidence(profile_id, dry_run)?;

        // Step 2: Deduplication
        report.duplicates_found = self.find_duplicates(profile_id, dry_run)?;

        // Step 3: Pattern generation
        report.patterns_generated = self.generate_patterns(profile_id, dry_run)?;

        // Step 4: Ranker retraining (if enough signals)
        report.ranker_retrained = self.retrain_ranker(profile_id, dry_run)?;

        Ok(report)
    }

    /// Step 1: Decay confidence on facts not accessed in 7+ days.
    ///
    /// Uses signals::LearningSignals::decay_confidence() which updates
    /// facts with access_count = 0 older than 7 days.
    ///
    /// In dry_run mode, counts how many facts would be affected without
    /// modifying data.
    fn decay_confidence(&self, profile_id: &str, dry_run: bool) -> anyhow::Result<usize> {
        if dry_run {
            // Count facts that would be decayed: unaccessed, older than 7 days
            let facts = self.db.get_facts_by_profile(profile_id, i64::MAX)?;
            let now = chrono::Utc::now();
            let count = facts
                .iter()
                .filter(|f| {
                    if f.access_count > 0 {
                        return false;
                    }
                    // Try RFC 3339 format (e.g. "2025-01-01T00:00:00Z")
                    if let Ok(dt) = chrono::DateTime::parse_from_rfc3339(&f.created_at) {
                        return (now - dt.with_timezone(&chrono::Utc)).num_days() > 7;
                    }
                    // Try basic ISO format without timezone
                    if let Ok(dt) = chrono::NaiveDateTime::parse_from_str(
                        &f.created_at,
                        "%Y-%m-%dT%H:%M:%S",
                    ) {
                        return (now.naive_utc() - dt).num_days() > 7;
                    }
                    false
                })
                .count();
            return Ok(count);
        }

        let signals = crate::learning::signals::LearningSignals::new(self.db);
        Ok(signals.decay_confidence(profile_id, None))
    }

    /// Step 2: Find duplicates by content prefix matching.
    ///
    /// Facts sharing the first DEDUP_PREFIX_LEN characters (case-insensitive)
    /// are considered duplicates. The duplicate gets its confidence halved
    /// (floored at 0.1).
    fn find_duplicates(&self, profile_id: &str, dry_run: bool) -> anyhow::Result<usize> {
        let facts = self.db.get_facts_by_profile(profile_id, i64::MAX)?;
        let mut seen_prefixes: HashMap<String, String> = HashMap::new();
        let mut duplicates = 0;

        for fact in &facts {
            let prefix = if fact.content.len() >= DEDUP_PREFIX_LEN {
                fact.content[..DEDUP_PREFIX_LEN].to_lowercase()
            } else {
                fact.content.to_lowercase()
            };

            if seen_prefixes.contains_key(&prefix) {
                duplicates += 1;
                if !dry_run {
                    let new_conf = (fact.confidence * 0.5).max(0.1);
                    let _ = self.db.update_fact_confidence(&fact.fact_id, new_conf);
                }
            } else {
                seen_prefixes.insert(prefix, fact.fact_id.clone());
            }
        }

        Ok(duplicates)
    }

    /// Step 3: Generate behavioral patterns from fact content.
    ///
    /// Scans all facts for TECH_KEYWORDS. Keywords mentioned in 2+ facts
    /// produce a "tech_preference" behavioral pattern with confidence
    /// proportional to the fraction of facts mentioning the keyword.
    fn generate_patterns(&self, profile_id: &str, dry_run: bool) -> anyhow::Result<usize> {
        let facts = self.db.get_facts_by_profile(profile_id, i64::MAX)?;
        let mut tech_counts: HashMap<String, usize> = HashMap::new();

        for fact in &facts {
            let content_lower = fact.content.to_lowercase();
            for &keyword in TECH_KEYWORDS {
                if content_lower.contains(keyword) {
                    *tech_counts.entry(keyword.to_string()).or_insert(0) += 1;
                }
            }
        }

        let mut generated = 0;
        if !dry_run {
            for (keyword, count) in &tech_counts {
                if *count >= 2 {
                    let confidence = (*count as f64 / facts.len().max(1) as f64).min(1.0);
                    let pattern = BehavioralPattern {
                        pattern_id: new_id(),
                        profile_id: profile_id.to_string(),
                        pattern_type: "tech_preference".to_string(),
                        pattern_key: keyword.clone(),
                        pattern_value: format!("mentioned in {} facts", count),
                        confidence,
                        observation_count: *count as i32,
                        last_updated: now_iso(),
                    };
                    self.db.store_behavioral_pattern(&pattern)?;
                    generated += 1;
                }
            }
        } else {
            generated = tech_counts.values().filter(|&&c| c >= 2).count();
        }

        Ok(generated)
    }

    /// Step 4: Retrain the ML ranker if we have enough signals (>= 200).
    ///
    /// Loads training data, builds an AdaptiveRanker, and attempts training.
    /// Only functional with the `ml` feature flag enabled.
    fn retrain_ranker(&self, profile_id: &str, dry_run: bool) -> anyhow::Result<bool> {
        let signal_count = self.db.count_learning_signals(profile_id)? as usize;
        if signal_count < PHASE_3_THRESHOLD {
            return Ok(false);
        }

        if dry_run {
            return Ok(true); // Would retrain
        }

        // Load training data and model state
        let training_data = self.db.get_training_data(profile_id, 10000)?;
        if training_data.is_empty() {
            return Ok(false);
        }

        let model_state = self.db.load_model_state(profile_id)?;
        let _ranker = crate::learning::ranker::AdaptiveRanker::new(
            signal_count,
            model_state.as_deref(),
        );

        // Convert LearningFeature to FeatureVector for training
        let _feature_vectors: Vec<crate::learning::features::FeatureVector> = training_data
            .iter()
            .filter_map(|lf| {
                let features: HashMap<String, f64> =
                    serde_json::from_str(&lf.features_json).ok()?;
                Some(crate::learning::features::FeatureVector {
                    fact_id: lf.fact_id.clone(),
                    query_id: lf.query_id.clone(),
                    features,
                    label: lf.label,
                })
            })
            .collect();

        // Attempt training (only works with ml feature)
        #[cfg(feature = "ml")]
        {
            if let Err(e) = _ranker.train(&_feature_vectors) {
                tracing::warn!("Ranker training failed: {}", e);
                return Ok(false);
            }
            if let Some(state) = _ranker.get_model_state() {
                self.db.store_model_state(profile_id, &state)?;
            }
            return Ok(true);
        }

        #[cfg(not(feature = "ml"))]
        {
            tracing::debug!("ML feature not enabled, skipping ranker retraining");
            Ok(false)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::models::{AtomicFact, MemoryRecord};

    /// Create a DatabaseManager with an in-memory DB for testing.
    fn test_db() -> DatabaseManager {
        let dir = std::env::temp_dir().join(format!("slmrs_consol_test_{}", new_id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("test.db");
        DatabaseManager::new(&path).unwrap()
    }

    /// Ensure a parent memory record exists for FK constraints.
    fn ensure_memory(db: &DatabaseManager, memory_id: &str, profile_id: &str) {
        let mem = MemoryRecord {
            memory_id: memory_id.to_string(),
            profile_id: profile_id.to_string(),
            content: "parent memory".to_string(),
            ..Default::default()
        };
        db.store_memory(&mem).unwrap();
    }

    /// Store a test fact with given content and confidence.
    fn store_fact(
        db: &DatabaseManager,
        fact_id: &str,
        profile_id: &str,
        content: &str,
        confidence: f64,
    ) {
        let mem_id = format!("mem_{fact_id}");
        ensure_memory(db, &mem_id, profile_id);
        let fact = AtomicFact {
            fact_id: fact_id.to_string(),
            profile_id: profile_id.to_string(),
            memory_id: mem_id,
            content: content.to_string(),
            confidence,
            ..Default::default()
        };
        db.store_fact(&fact).unwrap();
    }

    /// Store a fact with an old created_at and access_count = 0 (eligible for decay).
    fn store_old_fact(
        db: &DatabaseManager,
        fact_id: &str,
        profile_id: &str,
        content: &str,
        confidence: f64,
    ) {
        let mem_id = format!("mem_{fact_id}");
        ensure_memory(db, &mem_id, profile_id);
        let fact = AtomicFact {
            fact_id: fact_id.to_string(),
            profile_id: profile_id.to_string(),
            memory_id: mem_id,
            content: content.to_string(),
            confidence,
            access_count: 0,
            created_at: "2025-01-01T00:00:00Z".to_string(),
            ..Default::default()
        };
        db.store_fact(&fact).unwrap();
    }

    #[test]
    fn test_consolidation_dry_run() {
        let db = test_db();
        // Insert some old facts to trigger decay
        store_old_fact(&db, "f1", "default", "old fact about rust programming", 0.8);
        store_old_fact(&db, "f2", "default", "old fact about rust and python", 0.7);

        let worker = ConsolidationWorker::new(&db);
        let report = worker.run("default", true).unwrap();

        assert!(report.dry_run);
        // Dry run should report counts but not modify data
        assert!(report.confidence_decayed > 0);

        // Verify data was NOT modified
        let f1 = db.get_fact_by_id("f1").unwrap().unwrap();
        assert!(
            (f1.confidence - 0.8).abs() < 1e-6,
            "dry_run should not modify confidence, got {}",
            f1.confidence
        );
    }

    #[test]
    fn test_confidence_decay() {
        let db = test_db();
        // Old unaccessed facts should be decayed
        store_old_fact(&db, "f1", "default", "old fact", 0.8);
        store_old_fact(&db, "f2", "default", "another old fact", 0.9);

        let worker = ConsolidationWorker::new(&db);
        let report = worker.run("default", false).unwrap();

        assert!(
            report.confidence_decayed > 0,
            "should have decayed old facts"
        );

        // Verify confidence actually decreased
        let f1 = db.get_fact_by_id("f1").unwrap().unwrap();
        assert!(
            f1.confidence < 0.8,
            "confidence should decrease from 0.8, got {}",
            f1.confidence
        );
    }

    #[test]
    fn test_deduplication() {
        let db = test_db();
        // Two facts with same 50-char prefix are duplicates
        let long_prefix = "a]".repeat(30); // 60 chars, shares first 50
        store_fact(
            &db,
            "f1",
            "default",
            &format!("{} unique ending one", long_prefix),
            0.9,
        );
        store_fact(
            &db,
            "f2",
            "default",
            &format!("{} unique ending two", long_prefix),
            0.8,
        );
        // A different fact
        store_fact(&db, "f3", "default", "completely different content here", 0.7);

        let worker = ConsolidationWorker::new(&db);
        let report = worker.run("default", false).unwrap();

        assert_eq!(report.duplicates_found, 1, "should find one duplicate pair");

        // The duplicate (second one seen) should have halved confidence
        // Since get_facts_by_profile returns ordered by created_at DESC,
        // the order depends on insertion timing. Verify at least one was halved.
        let f1 = db.get_fact_by_id("f1").unwrap().unwrap();
        let f2 = db.get_fact_by_id("f2").unwrap().unwrap();
        let either_halved = (f1.confidence - 0.45).abs() < 0.01
            || (f2.confidence - 0.4).abs() < 0.01;
        assert!(
            either_halved,
            "one fact should have halved confidence, got f1={} f2={}",
            f1.confidence, f2.confidence
        );
    }

    #[test]
    fn test_pattern_generation() {
        let db = test_db();
        // Insert facts mentioning "rust" in 3 facts (>= 2 threshold)
        store_fact(&db, "f1", "default", "I love programming in rust", 0.9);
        store_fact(
            &db,
            "f2",
            "default",
            "rust is great for performance",
            0.8,
        );
        store_fact(
            &db,
            "f3",
            "default",
            "building a rust project with docker",
            0.7,
        );
        // "docker" only in 1 fact - below threshold
        // "rust" in 3 facts - above threshold

        let worker = ConsolidationWorker::new(&db);
        let report = worker.run("default", false).unwrap();

        assert!(
            report.patterns_generated > 0,
            "should generate at least one pattern"
        );

        // Verify behavioral pattern was stored
        let patterns = db.get_behavioral_patterns("default", 100).unwrap();
        let rust_pattern = patterns
            .iter()
            .find(|p| p.pattern_key == "rust" && p.pattern_type == "tech_preference");
        assert!(
            rust_pattern.is_some(),
            "should have a tech_preference pattern for rust"
        );
        let rp = rust_pattern.unwrap();
        assert!(
            rp.confidence > 0.0,
            "pattern confidence should be positive"
        );
    }

    #[test]
    fn test_retrain_below_threshold() {
        let db = test_db();
        store_fact(&db, "f1", "default", "some content", 0.9);

        // No learning signals stored, so count < 200
        let worker = ConsolidationWorker::new(&db);
        let report = worker.run("default", false).unwrap();

        assert!(
            !report.ranker_retrained,
            "should not retrain with < 200 signals"
        );
    }

    #[test]
    fn test_empty_profile() {
        let db = test_db();

        let worker = ConsolidationWorker::new(&db);
        let report = worker.run("empty_profile", false).unwrap();

        assert_eq!(report.confidence_decayed, 0);
        assert_eq!(report.duplicates_found, 0);
        assert_eq!(report.patterns_generated, 0);
        assert!(!report.ranker_retrained);
        assert!(!report.dry_run);
    }
}
