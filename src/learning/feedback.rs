//! Multi-signal feedback collection.
//!
//! Python source: learning/feedback.py
//!
//! FeedbackCollector -> class FeedbackCollector
//! record_implicit() -> FeedbackCollector.record_implicit()
//! record_explicit() -> FeedbackCollector.record_explicit()
//! get_feedback()    -> FeedbackCollector.get_feedback()
//! get_feedback_count() -> FeedbackCollector.get_feedback_count()
//! get_summary()     -> FeedbackCollector.get_summary()
//! signal_value()    -> SIGNAL_VALUES dict lookup
//! hash_query()      -> _hash_query() (SHA-256[:16])
//!
//! Collects implicit and explicit relevance signals:
//!   - Implicit: recall_hit (fact returned), recall_miss (fact not in results)
//!   - Explicit: user_positive, user_negative, user_correction
//!   - Derived: access_pattern (frequent recall = positive signal)
//!
//! Privacy: full query text is NEVER stored; hashed to SHA-256[:16].
//!
//! Storage: uses learning_signals table via DatabaseManager CRUD methods.
//! Python uses a standalone learning_feedback table; Rust reuses the shared
//! learning_signals table from schema_learning.rs for consistency.
//!
//! SYNC constants:
//!   SIGNAL_VALUES map (recall_hit=0.7, user_positive=1.0, etc.)

use std::collections::{HashMap, HashSet};

use sha2::{Digest, Sha256};

use crate::storage::database::DatabaseManager;

// ---------------------------------------------------------------------------
// Constants
// ---------------------------------------------------------------------------

/// SYNC: must match Python feedback.py SIGNAL_VALUES dict
pub const SIGNAL_VALUES: &[(&str, f64)] = &[
    ("recall_hit", 0.7),
    ("recall_miss", 0.0),
    ("user_positive", 1.0),
    ("user_negative", 0.0),
    ("user_correction", 0.2),
    ("access_pattern", 0.6),
];

// ---------------------------------------------------------------------------
// FeedbackSummary
// ---------------------------------------------------------------------------

/// Summary statistics for a profile's feedback signals.
#[derive(Debug, Clone, serde::Serialize)]
pub struct FeedbackSummary {
    /// Total number of feedback records.
    pub total: i64,
    /// Counts grouped by signal_type.
    pub by_type: HashMap<String, i64>,
    /// Most recent created_at timestamp, if any.
    pub latest: Option<String>,
}

// ---------------------------------------------------------------------------
// Hash helper
// ---------------------------------------------------------------------------

/// Privacy-preserving SHA-256[:16] query hash.
///
/// Python source: feedback.py _hash_query()
pub fn hash_query(query: &str) -> String {
    let mut hasher = Sha256::new();
    hasher.update(query.as_bytes());
    let digest = hasher.finalize();
    // hex-encode full digest, then truncate to first 16 chars
    let hex = format!("{:x}", digest);
    hex[..16].to_string()
}

// ---------------------------------------------------------------------------
// FeedbackCollector
// ---------------------------------------------------------------------------

/// Multi-signal feedback collector backed by DatabaseManager.
///
/// Python source: feedback.py class FeedbackCollector
///
/// Unlike Python (which owns a standalone sqlite3 connection to a
/// `learning_feedback` table), the Rust version delegates to
/// `DatabaseManager::store_learning_signal()` and the shared
/// `learning_signals` table.
pub struct FeedbackCollector<'a> {
    db: &'a DatabaseManager,
}

impl<'a> FeedbackCollector<'a> {
    /// Create a new collector backed by the given database.
    pub fn new(db: &'a DatabaseManager) -> Self {
        Self { db }
    }

    // ------------------------------------------------------------------
    // Signal value lookup
    // ------------------------------------------------------------------

    /// Look up the canonical numeric value for a signal type.
    ///
    /// Returns the value from SIGNAL_VALUES if the type is known,
    /// or 0.5 as a neutral default for unknown types.
    ///
    /// Python source: SIGNAL_VALUES dict lookup
    pub fn signal_value(signal_type: &str) -> f64 {
        SIGNAL_VALUES
            .iter()
            .find(|(k, _)| *k == signal_type)
            .map(|(_, v)| *v)
            .unwrap_or(0.5)
    }

    // ------------------------------------------------------------------
    // Record implicit feedback
    // ------------------------------------------------------------------

    /// Record implicit feedback from a recall operation.
    ///
    /// Facts in `fact_ids_returned` get a `recall_hit` signal.
    /// Facts in `fact_ids_available` but NOT in `fact_ids_returned` get
    /// a `recall_miss` signal.
    ///
    /// Query text is hashed to SHA-256[:16] before storage (privacy).
    ///
    /// Returns the number of signals recorded.
    ///
    /// Python source: FeedbackCollector.record_implicit()
    pub fn record_implicit(
        &self,
        profile_id: &str,
        query: &str,
        fact_ids_returned: &[String],
        fact_ids_available: &[String],
    ) -> i64 {
        if profile_id.is_empty() || query.is_empty() {
            return 0;
        }

        let qhash = hash_query(query);
        let returned_set: HashSet<&str> =
            fact_ids_returned.iter().map(|s| s.as_str()).collect();

        let mut count: i64 = 0;

        // recall_hit for returned facts
        for fid in &returned_set {
            if self
                .db
                .store_learning_signal(
                    profile_id,
                    &qhash,
                    fid,
                    "recall_hit",
                    Self::signal_value("recall_hit"),
                )
                .is_ok()
            {
                count += 1;
            }
        }

        // recall_miss for available-but-not-returned facts
        for fid in fact_ids_available {
            if !returned_set.contains(fid.as_str()) {
                if self
                    .db
                    .store_learning_signal(
                        profile_id,
                        &qhash,
                        fid,
                        "recall_miss",
                        Self::signal_value("recall_miss"),
                    )
                    .is_ok()
                {
                    count += 1;
                }
            }
        }

        count
    }

    // ------------------------------------------------------------------
    // Record explicit feedback
    // ------------------------------------------------------------------

    /// Record explicit user feedback on a specific fact.
    ///
    /// The value is clamped to [0.0, 1.0].
    ///
    /// Returns true if the signal was persisted successfully.
    ///
    /// Python source: FeedbackCollector.record_explicit()
    pub fn record_explicit(
        &self,
        profile_id: &str,
        fact_id: &str,
        signal_type: &str,
        value: f64,
    ) -> bool {
        if profile_id.is_empty() || fact_id.is_empty() {
            return false;
        }

        let clamped = value.clamp(0.0, 1.0);

        self.db
            .store_learning_signal(profile_id, "", fact_id, signal_type, clamped)
            .is_ok()
    }

    // ------------------------------------------------------------------
    // Read feedback
    // ------------------------------------------------------------------

    /// Retrieve recent feedback signals for a profile, newest first.
    ///
    /// Python source: FeedbackCollector.get_feedback()
    pub fn get_feedback(
        &self,
        profile_id: &str,
        limit: i64,
    ) -> Vec<crate::models::LearningSignal> {
        self.db
            .get_learning_signals(profile_id, limit)
            .unwrap_or_default()
    }

    /// Return the total number of feedback signals for a profile.
    ///
    /// Python source: FeedbackCollector.get_feedback_count()
    pub fn get_feedback_count(&self, profile_id: &str) -> i64 {
        self.db
            .count_learning_signals(profile_id)
            .unwrap_or(0)
    }

    // ------------------------------------------------------------------
    // Summary
    // ------------------------------------------------------------------

    /// Return summary statistics for a profile's feedback.
    ///
    /// Returns a FeedbackSummary with total count, counts grouped by
    /// signal_type, and the latest timestamp.
    ///
    /// Python source: FeedbackCollector.get_summary()
    pub fn get_summary(&self, profile_id: &str) -> FeedbackSummary {
        let signals = self
            .db
            .get_learning_signals(profile_id, i64::MAX)
            .unwrap_or_default();

        let total = signals.len() as i64;

        let mut by_type: HashMap<String, i64> = HashMap::new();
        let mut latest: Option<String> = None;

        for sig in &signals {
            *by_type.entry(sig.signal_type.clone()).or_insert(0) += 1;

            match &latest {
                None => latest = Some(sig.created_at.clone()),
                Some(prev) if sig.created_at > *prev => {
                    latest = Some(sig.created_at.clone());
                }
                _ => {}
            }
        }

        FeedbackSummary {
            total,
            by_type,
            latest,
        }
    }
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use crate::models::new_id;

    /// Create a DatabaseManager with an in-memory DB for testing.
    fn test_db() -> DatabaseManager {
        let dir = std::env::temp_dir().join(format!("slmrs_test_{}", new_id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("test.db");
        DatabaseManager::new(&path).unwrap()
    }

    #[test]
    fn test_signal_value_known_types() {
        assert!((FeedbackCollector::signal_value("recall_hit") - 0.7).abs() < 1e-6);
        assert!((FeedbackCollector::signal_value("recall_miss") - 0.0).abs() < 1e-6);
        assert!((FeedbackCollector::signal_value("user_positive") - 1.0).abs() < 1e-6);
        assert!((FeedbackCollector::signal_value("user_negative") - 0.0).abs() < 1e-6);
        assert!((FeedbackCollector::signal_value("user_correction") - 0.2).abs() < 1e-6);
        assert!((FeedbackCollector::signal_value("access_pattern") - 0.6).abs() < 1e-6);
    }

    #[test]
    fn test_signal_value_unknown_type() {
        // Unknown types get the neutral default of 0.5
        assert!((FeedbackCollector::signal_value("unknown_type") - 0.5).abs() < 1e-6);
    }

    #[test]
    fn test_query_hashing() {
        let h1 = hash_query("what is Rust?");
        let h2 = hash_query("what is Rust?");
        let h3 = hash_query("what is Python?");

        // Same input => same hash
        assert_eq!(h1, h2);
        // Different input => different hash
        assert_ne!(h1, h3);
        // Always 16 hex chars
        assert_eq!(h1.len(), 16);
        assert_eq!(h3.len(), 16);
        // All hex characters
        assert!(h1.chars().all(|c| c.is_ascii_hexdigit()));
    }

    #[test]
    fn test_record_implicit_basic() {
        let db = test_db();
        let collector = FeedbackCollector::new(&db);

        let returned = vec!["f1".to_string(), "f2".to_string()];
        let available = vec![
            "f1".to_string(),
            "f2".to_string(),
            "f3".to_string(),
            "f4".to_string(),
        ];

        let count = collector.record_implicit("default", "test query", &returned, &available);
        // 2 recall_hit + 2 recall_miss = 4
        assert_eq!(count, 4);
        assert_eq!(collector.get_feedback_count("default"), 4);
    }

    #[test]
    fn test_record_implicit_empty_inputs() {
        let db = test_db();
        let collector = FeedbackCollector::new(&db);

        // Empty profile_id
        assert_eq!(
            collector.record_implicit("", "query", &["f1".into()], &["f1".into()]),
            0
        );
        // Empty query
        assert_eq!(
            collector.record_implicit("default", "", &["f1".into()], &["f1".into()]),
            0
        );
    }

    #[test]
    fn test_record_implicit_query_hashed() {
        let db = test_db();
        let collector = FeedbackCollector::new(&db);

        collector.record_implicit(
            "default",
            "secret query text",
            &["f1".to_string()],
            &["f1".to_string()],
        );

        let signals = collector.get_feedback("default", 10);
        assert_eq!(signals.len(), 1);
        // Query field should contain the hash, not the raw text
        assert_ne!(signals[0].query, "secret query text");
        assert_eq!(signals[0].query, hash_query("secret query text"));
    }

    #[test]
    fn test_record_explicit_basic() {
        let db = test_db();
        let collector = FeedbackCollector::new(&db);

        assert!(collector.record_explicit("default", "f1", "user_positive", 1.0));
        assert_eq!(collector.get_feedback_count("default"), 1);

        let signals = collector.get_feedback("default", 10);
        assert_eq!(signals[0].signal_type, "user_positive");
        assert!((signals[0].value - 1.0).abs() < 1e-6);
    }

    #[test]
    fn test_record_explicit_clamps_value() {
        let db = test_db();
        let collector = FeedbackCollector::new(&db);

        // Value above 1.0 should be clamped
        collector.record_explicit("default", "f1", "user_positive", 5.0);
        // Value below 0.0 should be clamped
        collector.record_explicit("default", "f2", "user_negative", -2.0);

        let signals = collector.get_feedback("default", 10);
        assert_eq!(signals.len(), 2);

        // Find the user_positive signal
        let pos = signals.iter().find(|s| s.fact_id == "f1").unwrap();
        assert!((pos.value - 1.0).abs() < 1e-6);

        // Find the user_negative signal
        let neg = signals.iter().find(|s| s.fact_id == "f2").unwrap();
        assert!(neg.value.abs() < 1e-6);
    }

    #[test]
    fn test_record_explicit_empty_inputs() {
        let db = test_db();
        let collector = FeedbackCollector::new(&db);

        assert!(!collector.record_explicit("", "f1", "user_positive", 1.0));
        assert!(!collector.record_explicit("default", "", "user_positive", 1.0));
        assert_eq!(collector.get_feedback_count("default"), 0);
    }

    #[test]
    fn test_get_feedback_limit() {
        let db = test_db();
        let collector = FeedbackCollector::new(&db);

        for i in 0..10 {
            collector.record_explicit(
                "default",
                &format!("f{i}"),
                "user_positive",
                1.0,
            );
        }

        // Should only return 5 even though 10 exist
        let signals = collector.get_feedback("default", 5);
        assert_eq!(signals.len(), 5);
    }

    #[test]
    fn test_get_summary_basic() {
        let db = test_db();
        let collector = FeedbackCollector::new(&db);

        collector.record_explicit("default", "f1", "user_positive", 1.0);
        collector.record_explicit("default", "f2", "user_positive", 1.0);
        collector.record_explicit("default", "f3", "user_negative", 0.0);

        let summary = collector.get_summary("default");
        assert_eq!(summary.total, 3);
        assert_eq!(summary.by_type.get("user_positive"), Some(&2));
        assert_eq!(summary.by_type.get("user_negative"), Some(&1));
        assert!(summary.latest.is_some());
    }

    #[test]
    fn test_get_summary_empty() {
        let db = test_db();
        let collector = FeedbackCollector::new(&db);

        let summary = collector.get_summary("default");
        assert_eq!(summary.total, 0);
        assert!(summary.by_type.is_empty());
        assert!(summary.latest.is_none());
    }

    #[test]
    fn test_get_summary_with_implicit() {
        let db = test_db();
        let collector = FeedbackCollector::new(&db);

        let returned = vec!["f1".to_string()];
        let available = vec!["f1".to_string(), "f2".to_string(), "f3".to_string()];
        collector.record_implicit("default", "query", &returned, &available);

        let summary = collector.get_summary("default");
        assert_eq!(summary.total, 3); // 1 hit + 2 miss
        assert_eq!(summary.by_type.get("recall_hit"), Some(&1));
        assert_eq!(summary.by_type.get("recall_miss"), Some(&2));
    }

    #[test]
    fn test_profile_isolation() {
        let db = test_db();
        let collector = FeedbackCollector::new(&db);

        // Create profiles (FK constraint requires them to exist)
        use crate::models::Profile;
        db.store_profile(&Profile {
            profile_id: "profile_a".into(),
            name: "Profile A".into(),
            ..Default::default()
        })
        .unwrap();
        db.store_profile(&Profile {
            profile_id: "profile_b".into(),
            name: "Profile B".into(),
            ..Default::default()
        })
        .unwrap();

        collector.record_explicit("profile_a", "f1", "user_positive", 1.0);
        collector.record_explicit("profile_b", "f2", "user_negative", 0.0);

        assert_eq!(collector.get_feedback_count("profile_a"), 1);
        assert_eq!(collector.get_feedback_count("profile_b"), 1);

        let summary_a = collector.get_summary("profile_a");
        assert_eq!(summary_a.total, 1);
        assert_eq!(summary_a.by_type.get("user_positive"), Some(&1));
        assert!(summary_a.by_type.get("user_negative").is_none());
    }
}
