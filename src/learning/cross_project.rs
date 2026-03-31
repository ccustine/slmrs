//! Cross-profile preference transfer via decay merging.
//!
//! Python source: learning/cross_project.py
//!
//! CrossProjectAggregator -> class CrossProjectAggregator
//! aggregate()            -> CrossProjectAggregator.aggregate()
//! get_preferences()      -> CrossProjectAggregator.get_preferences()
//!
//! Scans atomic facts across source profiles for technology keyword mentions,
//! weights them with exponential time decay, and merges into transferable
//! patterns on a target profile. Only patterns with sufficient evidence and
//! confidence survive the merge.

use std::collections::HashMap;

use crate::models::TransferablePattern;
use crate::storage::database::DatabaseManager;

/// SYNC: must match Python cross_project.py DECAY_HALF_LIFE_DAYS
const DECAY_HALF_LIFE_DAYS: f64 = 365.0;

/// SYNC: must match Python cross_project.py CONTRADICTION_WINDOW_DAYS
#[allow(dead_code)]
const CONTRADICTION_WINDOW_DAYS: i64 = 90;

/// SYNC: must match Python cross_project.py MIN_EVIDENCE_FOR_MERGE
const MIN_EVIDENCE_FOR_MERGE: i64 = 2;

/// SYNC: must match Python cross_project.py MIN_MERGE_CONFIDENCE
const MIN_MERGE_CONFIDENCE: f64 = 0.3;

/// SYNC: must match Python cross_project.py TECH_CATEGORIES
const TECH_CATEGORIES: &[(&str, &[&str])] = &[
    (
        "frontend_framework",
        &["react", "vue", "angular", "svelte", "next.js", "nuxt"],
    ),
    (
        "backend_framework",
        &["express", "fastapi", "django", "flask", "spring", "rails"],
    ),
    (
        "language",
        &[
            "python",
            "javascript",
            "typescript",
            "rust",
            "go",
            "java",
            "ruby",
        ],
    ),
    (
        "database",
        &[
            "postgresql",
            "mysql",
            "sqlite",
            "mongodb",
            "redis",
            "dynamodb",
        ],
    ),
    (
        "cloud",
        &["aws", "gcp", "azure", "vercel", "netlify", "heroku"],
    ),
    (
        "testing",
        &["pytest", "jest", "mocha", "cypress", "playwright", "selenium"],
    ),
];

/// Cross-profile preference aggregator.
///
/// Scans facts from source profiles for technology keyword mentions, applies
/// exponential time decay, and merges evidence into transferable patterns on
/// a target profile.
pub struct CrossProjectAggregator<'a> {
    db: &'a DatabaseManager,
}

impl<'a> CrossProjectAggregator<'a> {
    pub fn new(db: &'a DatabaseManager) -> Self {
        Self { db }
    }

    /// Aggregate tech preferences from source profiles into target profile.
    ///
    /// Clears existing patterns for the target, then scans facts from each
    /// source profile for tech keyword mentions. Evidence is weighted by
    /// exponential decay based on fact age. Only patterns meeting both
    /// `MIN_EVIDENCE_FOR_MERGE` and `MIN_MERGE_CONFIDENCE` thresholds are
    /// stored.
    ///
    /// Returns the number of patterns created.
    pub fn aggregate(
        &self,
        source_profiles: &[&str],
        target_profile: &str,
    ) -> anyhow::Result<usize> {
        // Clear existing patterns for target
        self.db.delete_transferable_patterns(target_profile)?;

        // Collect tech mentions from each source profile.
        // category -> keyword -> Vec<(weight, source_profile)>
        let mut category_evidence: HashMap<String, HashMap<String, Vec<(f64, String)>>> =
            HashMap::new();

        for &profile in source_profiles {
            // Fetch up to 10k facts per profile - large enough to capture all
            // meaningful history without unbounded memory use.
            let facts = self.db.get_facts_by_profile(profile, 10_000)?;
            for fact in &facts {
                let age_days = days_since(&fact.created_at);
                let weight =
                    (-age_days / DECAY_HALF_LIFE_DAYS * std::f64::consts::LN_2).exp();

                let content_lower = fact.content.to_lowercase();
                for &(category, keywords) in TECH_CATEGORIES {
                    for &keyword in keywords {
                        if content_lower.contains(keyword) {
                            category_evidence
                                .entry(category.to_string())
                                .or_default()
                                .entry(keyword.to_string())
                                .or_default()
                                .push((weight, profile.to_string()));
                        }
                    }
                }
            }
        }

        // Merge evidence into transferable patterns
        let mut count = 0;
        for (category, keywords) in &category_evidence {
            for (keyword, evidence) in keywords {
                let evidence_count = evidence.len() as i64;
                if evidence_count < MIN_EVIDENCE_FOR_MERGE {
                    continue;
                }

                let total_weight: f64 = evidence.iter().map(|(w, _)| w).sum();
                let confidence = (total_weight / evidence_count as f64).min(1.0);
                if confidence < MIN_MERGE_CONFIDENCE {
                    continue;
                }

                let pattern = TransferablePattern {
                    id: 0, // auto-assigned by DB
                    profile_id: target_profile.to_string(),
                    pattern_type: category.clone(),
                    pattern_key: keyword.clone(),
                    pattern_value: String::new(),
                    confidence,
                    decay_factor: total_weight / evidence_count as f64,
                    evidence_count,
                    contradictions: 0,
                    created_at: chrono::Utc::now()
                        .format("%Y-%m-%dT%H:%M:%S")
                        .to_string(),
                };
                self.db.store_transferable_pattern(&pattern)?;
                count += 1;
            }
        }
        Ok(count)
    }

    /// Get transferable preferences above a minimum confidence threshold.
    ///
    /// Defaults to `MIN_MERGE_CONFIDENCE` when `min_confidence` is `None`.
    pub fn get_preferences(
        &self,
        profile_id: &str,
        min_confidence: Option<f64>,
    ) -> anyhow::Result<Vec<TransferablePattern>> {
        let min_conf = min_confidence.unwrap_or(MIN_MERGE_CONFIDENCE);
        self.db.get_transferable_patterns(profile_id, min_conf)
    }
}

/// Calculate days elapsed since a datetime string.
///
/// Accepts both `%Y-%m-%dT%H:%M:%S` and `%Y-%m-%d %H:%M:%S` formats.
/// Returns `0.0` on parse failure so unknown dates are treated as "just now".
fn days_since(date_str: &str) -> f64 {
    let now = chrono::Utc::now().naive_utc();
    if let Ok(dt) = chrono::NaiveDateTime::parse_from_str(date_str, "%Y-%m-%dT%H:%M:%S") {
        (now - dt).num_seconds() as f64 / 86400.0
    } else if let Ok(dt) =
        chrono::NaiveDateTime::parse_from_str(date_str, "%Y-%m-%d %H:%M:%S")
    {
        (now - dt).num_seconds() as f64 / 86400.0
    } else {
        0.0
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::models::{new_id, now_iso, AtomicFact, MemoryRecord, Profile};

    /// Create a DatabaseManager with a temp-file DB for testing.
    fn test_db() -> DatabaseManager {
        let dir = std::env::temp_dir().join(format!("slmrs_cp_test_{}", new_id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("test.db");
        DatabaseManager::new(&path).unwrap()
    }

    /// Ensure a profile exists in the DB.
    ///
    /// IMPORTANT: call this only ONCE per profile_id per test, BEFORE
    /// inserting any facts. `store_profile` uses INSERT OR REPLACE which
    /// triggers FK cascade deletes on child rows (memories, facts).
    fn ensure_profile(db: &DatabaseManager, profile_id: &str) {
        let profile = Profile {
            profile_id: profile_id.to_string(),
            name: profile_id.to_string(),
            ..Default::default()
        };
        db.store_profile(&profile).unwrap();
    }

    /// Set up all profiles needed for a test in one call.
    fn setup_profiles(db: &DatabaseManager, profile_ids: &[&str]) {
        for &pid in profile_ids {
            ensure_profile(db, pid);
        }
    }

    /// Insert a test fact with the given profile and content.
    /// The profile MUST already exist (call setup_profiles first).
    fn insert_fact(db: &DatabaseManager, profile: &str, content: &str) {
        let mem = MemoryRecord {
            profile_id: profile.to_string(),
            content: content.to_string(),
            ..Default::default()
        };
        let mem_id = mem.memory_id.clone();
        db.store_memory(&mem).unwrap();

        let fact = AtomicFact {
            memory_id: mem_id,
            profile_id: profile.to_string(),
            content: content.to_string(),
            created_at: now_iso(),
            ..Default::default()
        };
        db.store_fact(&fact).unwrap();
    }

    /// Insert a test fact with a specific created_at timestamp.
    /// The profile MUST already exist (call setup_profiles first).
    fn insert_fact_at(db: &DatabaseManager, profile: &str, content: &str, created_at: &str) {
        let mem = MemoryRecord {
            profile_id: profile.to_string(),
            content: content.to_string(),
            ..Default::default()
        };
        let mem_id = mem.memory_id.clone();
        db.store_memory(&mem).unwrap();

        let fact = AtomicFact {
            memory_id: mem_id,
            profile_id: profile.to_string(),
            content: content.to_string(),
            created_at: created_at.to_string(),
            ..Default::default()
        };
        db.store_fact(&fact).unwrap();
    }

    #[test]
    fn test_decay_formula() {
        // At t=0, weight should be 1.0
        let w0 = (-0.0_f64 / DECAY_HALF_LIFE_DAYS * std::f64::consts::LN_2).exp();
        assert!((w0 - 1.0).abs() < 1e-9);

        // At t = DECAY_HALF_LIFE_DAYS, weight should be ~0.5
        let w_half =
            (-DECAY_HALF_LIFE_DAYS / DECAY_HALF_LIFE_DAYS * std::f64::consts::LN_2).exp();
        assert!(
            (w_half - 0.5).abs() < 1e-9,
            "at half-life weight should be 0.5, got {}",
            w_half
        );

        // At t = 2 * half-life, weight should be ~0.25
        let w_double =
            (-2.0 * DECAY_HALF_LIFE_DAYS / DECAY_HALF_LIFE_DAYS * std::f64::consts::LN_2).exp();
        assert!(
            (w_double - 0.25).abs() < 1e-9,
            "at 2x half-life weight should be 0.25, got {}",
            w_double
        );
    }

    #[test]
    fn test_empty_profiles() {
        let db = test_db();
        setup_profiles(&db, &["merged"]);
        let agg = CrossProjectAggregator::new(&db);
        let count = agg.aggregate(&["proj_a", "proj_b"], "merged").unwrap();
        assert_eq!(count, 0, "no facts should yield 0 patterns");
    }

    #[test]
    fn test_tech_category_detection() {
        let db = test_db();
        setup_profiles(&db, &["proj_a", "proj_b", "merged"]);

        // Insert two facts mentioning react (need >= MIN_EVIDENCE_FOR_MERGE)
        insert_fact(&db, "proj_a", "We use React for the frontend");
        insert_fact(&db, "proj_b", "React components are well structured");

        let agg = CrossProjectAggregator::new(&db);
        let count = agg.aggregate(&["proj_a", "proj_b"], "merged").unwrap();
        assert!(count >= 1, "should create at least one pattern, got {count}");

        let prefs = agg.get_preferences("merged", None).unwrap();
        let react_pref = prefs
            .iter()
            .find(|p| p.pattern_key == "react")
            .expect("should have a react pattern");
        assert_eq!(react_pref.pattern_type, "frontend_framework");
        assert!(react_pref.confidence > 0.0);
    }

    #[test]
    fn test_min_evidence_filter() {
        let db = test_db();
        setup_profiles(&db, &["proj_a", "merged"]);

        // Insert only one fact mentioning "django" - should NOT create a pattern
        insert_fact(&db, "proj_a", "We tried django for this project");

        let agg = CrossProjectAggregator::new(&db);
        let count = agg.aggregate(&["proj_a"], "merged").unwrap();

        let prefs = agg.get_preferences("merged", None).unwrap();
        let django_pref = prefs.iter().find(|p| p.pattern_key == "django");
        assert!(
            django_pref.is_none(),
            "single mention should not create a pattern (need >= {MIN_EVIDENCE_FOR_MERGE})"
        );
        // count might be > 0 if "python" was also matched, but django should not appear
        let _ = count;
    }

    #[test]
    fn test_get_preferences() {
        let db = test_db();
        setup_profiles(&db, &["test"]);

        // Manually store patterns at different confidence levels
        let high = TransferablePattern {
            id: 0,
            profile_id: "test".to_string(),
            pattern_type: "language".to_string(),
            pattern_key: "rust".to_string(),
            pattern_value: String::new(),
            confidence: 0.9,
            decay_factor: 0.9,
            evidence_count: 5,
            contradictions: 0,
            created_at: now_iso(),
        };
        let low = TransferablePattern {
            id: 0,
            profile_id: "test".to_string(),
            pattern_type: "language".to_string(),
            pattern_key: "go".to_string(),
            pattern_value: String::new(),
            confidence: 0.1,
            decay_factor: 0.1,
            evidence_count: 1,
            contradictions: 0,
            created_at: now_iso(),
        };
        db.store_transferable_pattern(&high).unwrap();
        db.store_transferable_pattern(&low).unwrap();

        let agg = CrossProjectAggregator::new(&db);

        // Default threshold filters out low-confidence
        let prefs = agg.get_preferences("test", None).unwrap();
        assert_eq!(prefs.len(), 1);
        assert_eq!(prefs[0].pattern_key, "rust");

        // Explicit low threshold returns both
        let all = agg.get_preferences("test", Some(0.05)).unwrap();
        assert_eq!(all.len(), 2);

        // High threshold returns none
        let none = agg.get_preferences("test", Some(0.95)).unwrap();
        assert!(none.is_empty());
    }

    #[test]
    fn test_days_since() {
        // ISO format with T separator
        let ts1 = "2020-01-01T00:00:00";
        let d1 = days_since(ts1);
        assert!(d1 > 365.0, "2020-01-01 should be > 1 year ago, got {d1}");

        // Space-separated format
        let ts2 = "2020-01-01 00:00:00";
        let d2 = days_since(ts2);
        assert!(d2 > 365.0, "space-format should also parse, got {d2}");

        // Both should give similar results
        assert!(
            (d1 - d2).abs() < 0.01,
            "both formats should produce same result"
        );

        // Unparseable returns 0
        let d3 = days_since("not-a-date");
        assert!((d3 - 0.0).abs() < 1e-9, "bad format should return 0.0");

        // Recent timestamp should be very small
        let recent = now_iso();
        // now_iso uses RFC3339 which has timezone offset - strip it for our parser
        let trimmed = &recent[..19]; // "2026-03-31T12:34:56"
        let d4 = days_since(trimmed);
        assert!(d4 < 1.0, "just-created timestamp should be < 1 day, got {d4}");
    }

    #[test]
    fn test_old_facts_decay() {
        let db = test_db();
        setup_profiles(&db, &["proj_a", "proj_b", "merged"]);

        // Insert two older facts about "vue" (~1 year ago, weight ~0.5)
        let old_ts = "2025-03-31T00:00:00";
        insert_fact_at(&db, "proj_a", "We use Vue for our app", old_ts);
        insert_fact_at(&db, "proj_b", "Vue components work well", old_ts);

        // Insert two recent facts about "react"
        insert_fact(&db, "proj_a", "We switched to React");
        insert_fact(&db, "proj_b", "React is great");

        let agg = CrossProjectAggregator::new(&db);
        agg.aggregate(&["proj_a", "proj_b"], "merged").unwrap();

        let prefs = agg.get_preferences("merged", Some(0.01)).unwrap();
        let react = prefs.iter().find(|p| p.pattern_key == "react");
        let vue = prefs.iter().find(|p| p.pattern_key == "vue");

        // Both should exist (2 mentions each)
        assert!(react.is_some(), "react pattern should exist");
        assert!(vue.is_some(), "vue pattern should exist");

        // React (recent) should have higher confidence than Vue (old)
        let react_conf = react.unwrap().confidence;
        let vue_conf = vue.unwrap().confidence;
        assert!(
            react_conf > vue_conf,
            "recent react ({react_conf}) should have higher confidence than old vue ({vue_conf})"
        );
    }
}
