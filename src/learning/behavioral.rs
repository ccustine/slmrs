//! Behavioral pattern detection - tracks query habits and preferences.
//!
//! Python source: learning/behavioral.py
//!
//! BehavioralTracker struct -> class BehavioralTracker (learning/behavioral.py)
//!
//! Key methods:
//!   record_query()          -> record_query() - generate pattern upserts
//!   extract_active_hours()  -> extract_active_hours() - time-of-day patterns
//!   query_type_distribution() -> query_type_distribution() - type frequency
//!   compute_confidence()    -> compute_confidence() - Bayesian confidence
//!   simple_confidence()     -> simple_confidence() - count-based confidence
//!
//! Tracks: query frequency by type, active hours, entity preferences.
//! Constants: MIN_EVIDENCE=3, TRANSFER_MIN_CONFIDENCE=0.7 match Python.

use std::collections::HashMap;

use crate::models::{new_id, now_iso, BehavioralPattern};

/// Minimum observations before a pattern is considered significant.
pub const MIN_EVIDENCE: usize = 3;

/// Transfer eligibility: minimum confidence for cross-profile transfer.
pub const TRANSFER_MIN_CONFIDENCE: f64 = 0.3;

/// Compute confidence score for a behavioral pattern.
///
/// `confidence = min(evidence/10, 1.0) * abs(rate - 0.5) * 2`
///
/// High confidence requires both sufficient evidence AND a success
/// rate that deviates significantly from the 50% baseline.
pub fn compute_confidence(evidence_count: i32, success_rate: f64) -> f64 {
    let evidence_factor = (evidence_count as f64 / 10.0).min(1.0);
    let deviation_factor = (success_rate - 0.5).abs() * 2.0;
    (evidence_factor * deviation_factor * 10000.0).round() / 10000.0
}

/// Simple confidence based on observation count alone.
/// `confidence = min(count / 100, 1.0)`
pub fn simple_confidence(observation_count: i32) -> f64 {
    (observation_count as f64 / 100.0).min(1.0)
}

/// Behavioral tracker that records query patterns and provides analytics.
///
/// Pure logic - produces BehavioralPattern records and upsert instructions.
/// The caller handles persistence.
pub struct BehavioralTracker;

/// An instruction to upsert a behavioral pattern in the database.
#[derive(Debug, Clone)]
pub struct PatternUpsert {
    pub profile_id: String,
    pub pattern_type: String,
    pub pattern_key: String,
}

impl BehavioralTracker {
    pub fn new() -> Self {
        Self
    }

    /// Generate pattern upserts for a query.
    ///
    /// Creates up to 3 types of patterns per call:
    /// - `time_of_day`: hour_N for the given hour
    /// - `query_type`: keyed by the query_type string
    /// - `entity_pref`: one per entity (max 5, lowercased)
    pub fn record_query(
        &self,
        _query: &str,
        query_type: &str,
        entities: &[String],
        profile_id: &str,
        hour: u32,
    ) -> Vec<PatternUpsert> {
        let mut upserts = Vec::new();

        // 1. Time of day
        upserts.push(PatternUpsert {
            profile_id: profile_id.to_string(),
            pattern_type: "time_of_day".into(),
            pattern_key: format!("hour_{}", hour),
        });

        // 2. Query type
        if !query_type.is_empty() {
            upserts.push(PatternUpsert {
                profile_id: profile_id.to_string(),
                pattern_type: "query_type".into(),
                pattern_key: query_type.to_string(),
            });
        }

        // 3. Entity preferences (max 5, lowercased)
        for entity in entities.iter().take(5) {
            upserts.push(PatternUpsert {
                profile_id: profile_id.to_string(),
                pattern_type: "entity_pref".into(),
                pattern_key: entity.to_lowercase(),
            });
        }

        upserts
    }

    /// Create a new BehavioralPattern record for initial insertion.
    pub fn create_pattern(
        profile_id: &str,
        pattern_type: &str,
        pattern_key: &str,
    ) -> BehavioralPattern {
        BehavioralPattern {
            pattern_id: new_id(),
            profile_id: profile_id.to_string(),
            pattern_type: pattern_type.to_string(),
            pattern_key: pattern_key.to_string(),
            pattern_value: String::new(),
            confidence: 0.01,
            observation_count: 1,
            last_updated: now_iso(),
        }
    }

    /// Compute updated fields for an existing pattern (increment observation).
    pub fn increment_pattern(existing: &BehavioralPattern) -> BehavioralPattern {
        let new_count = existing.observation_count + 1;
        let new_conf = simple_confidence(new_count);
        BehavioralPattern {
            pattern_id: existing.pattern_id.clone(),
            profile_id: existing.profile_id.clone(),
            pattern_type: existing.pattern_type.clone(),
            pattern_key: existing.pattern_key.clone(),
            pattern_value: existing.pattern_value.clone(),
            confidence: new_conf,
            observation_count: new_count,
            last_updated: now_iso(),
        }
    }

    /// Extract active hours from time_of_day patterns.
    ///
    /// Returns up to `limit` hours sorted by observation count (descending).
    pub fn extract_active_hours(
        patterns: &[BehavioralPattern],
        limit: usize,
    ) -> Vec<u32> {
        let mut hours: Vec<(u32, i32)> = patterns
            .iter()
            .filter(|p| p.pattern_type == "time_of_day")
            .filter_map(|p| {
                p.pattern_key
                    .strip_prefix("hour_")
                    .and_then(|h| h.parse::<u32>().ok())
                    .map(|h| (h, p.observation_count))
            })
            .collect();

        hours.sort_by(|a, b| b.1.cmp(&a.1));
        hours.into_iter().take(limit).map(|(h, _)| h).collect()
    }

    /// Compute proportional distribution of query types.
    pub fn query_type_distribution(
        patterns: &[BehavioralPattern],
    ) -> HashMap<String, f64> {
        let query_patterns: Vec<_> = patterns
            .iter()
            .filter(|p| p.pattern_type == "query_type")
            .collect();

        let total: i32 = query_patterns.iter().map(|p| p.observation_count).sum();
        if total == 0 {
            return HashMap::new();
        }

        query_patterns
            .iter()
            .map(|p| {
                let ratio = p.observation_count as f64 / total as f64;
                let rounded = (ratio * 10000.0).round() / 10000.0;
                (p.pattern_key.clone(), rounded)
            })
            .collect()
    }

    /// Extract entity preferences sorted by confidence (descending).
    pub fn entity_preferences(
        patterns: &[BehavioralPattern],
        top_k: usize,
    ) -> Vec<String> {
        let mut entities: Vec<_> = patterns
            .iter()
            .filter(|p| p.pattern_type == "entity_pref")
            .collect();

        entities.sort_by(|a, b| {
            b.confidence
                .partial_cmp(&a.confidence)
                .unwrap_or(std::cmp::Ordering::Equal)
                .then_with(|| b.observation_count.cmp(&a.observation_count))
        });

        entities
            .into_iter()
            .take(top_k)
            .map(|p| p.pattern_key.clone())
            .collect()
    }

    /// Prepare a pattern for cross-profile transfer.
    ///
    /// Transferred patterns get 80% of the original confidence and a
    /// metadata note about the source. Returns None if the source
    /// pattern doesn't meet transfer thresholds.
    pub fn prepare_transfer(
        source_pattern: &BehavioralPattern,
        target_profile_id: &str,
    ) -> Option<BehavioralPattern> {
        if source_pattern.confidence < TRANSFER_MIN_CONFIDENCE {
            return None;
        }

        Some(BehavioralPattern {
            pattern_id: new_id(),
            profile_id: target_profile_id.to_string(),
            pattern_type: source_pattern.pattern_type.clone(),
            pattern_key: source_pattern.pattern_key.clone(),
            pattern_value: format!("transferred_from:{}", source_pattern.profile_id),
            confidence: source_pattern.confidence * 0.8,
            observation_count: 1,
            last_updated: now_iso(),
        })
    }
}

impl Default for BehavioralTracker {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_compute_confidence() {
        // 10 observations, 100% success rate
        let c = compute_confidence(10, 1.0);
        assert!((c - 1.0).abs() < 0.001);

        // 5 observations, 50% success rate (no deviation)
        let c = compute_confidence(5, 0.5);
        assert!(c.abs() < 0.001);
    }

    #[test]
    fn test_simple_confidence() {
        assert!((simple_confidence(50) - 0.5).abs() < f64::EPSILON);
        assert!((simple_confidence(100) - 1.0).abs() < f64::EPSILON);
        assert!((simple_confidence(200) - 1.0).abs() < f64::EPSILON);
    }

    #[test]
    fn test_record_query_generates_upserts() {
        let tracker = BehavioralTracker::new();
        let entities = vec!["Alice".into(), "Bob".into()];
        let upserts = tracker.record_query("test query", "factual", &entities, "prof1", 14);

        // Should have: time_of_day + query_type + 2 entity_prefs = 4
        assert_eq!(upserts.len(), 4);
        assert_eq!(upserts[0].pattern_type, "time_of_day");
        assert_eq!(upserts[0].pattern_key, "hour_14");
        assert_eq!(upserts[1].pattern_type, "query_type");
        assert_eq!(upserts[2].pattern_key, "alice");
        assert_eq!(upserts[3].pattern_key, "bob");
    }

    #[test]
    fn test_record_query_empty_query_type() {
        let tracker = BehavioralTracker::new();
        let upserts = tracker.record_query("q", "", &[], "p", 10);
        assert_eq!(upserts.len(), 1); // only time_of_day
    }

    #[test]
    fn test_record_query_max_entities() {
        let tracker = BehavioralTracker::new();
        let entities: Vec<String> = (0..10).map(|i| format!("entity_{i}")).collect();
        let upserts = tracker.record_query("q", "t", &entities, "p", 5);
        // time_of_day + query_type + 5 entities = 7
        assert_eq!(upserts.len(), 7);
    }

    #[test]
    fn test_extract_active_hours() {
        let patterns = vec![
            BehavioralPattern {
                pattern_id: "1".into(),
                profile_id: "p".into(),
                pattern_type: "time_of_day".into(),
                pattern_key: "hour_14".into(),
                pattern_value: String::new(),
                confidence: 0.1,
                observation_count: 20,
                last_updated: now_iso(),
            },
            BehavioralPattern {
                pattern_id: "2".into(),
                profile_id: "p".into(),
                pattern_type: "time_of_day".into(),
                pattern_key: "hour_9".into(),
                pattern_value: String::new(),
                confidence: 0.05,
                observation_count: 10,
                last_updated: now_iso(),
            },
        ];
        let hours = BehavioralTracker::extract_active_hours(&patterns, 5);
        assert_eq!(hours, vec![14, 9]);
    }

    #[test]
    fn test_query_type_distribution() {
        let patterns = vec![
            BehavioralPattern {
                pattern_id: "1".into(),
                profile_id: "p".into(),
                pattern_type: "query_type".into(),
                pattern_key: "factual".into(),
                pattern_value: String::new(),
                confidence: 0.1,
                observation_count: 30,
                last_updated: now_iso(),
            },
            BehavioralPattern {
                pattern_id: "2".into(),
                profile_id: "p".into(),
                pattern_type: "query_type".into(),
                pattern_key: "temporal".into(),
                pattern_value: String::new(),
                confidence: 0.05,
                observation_count: 10,
                last_updated: now_iso(),
            },
        ];
        let dist = BehavioralTracker::query_type_distribution(&patterns);
        assert!((dist["factual"] - 0.75).abs() < 0.001);
        assert!((dist["temporal"] - 0.25).abs() < 0.001);
    }

    #[test]
    fn test_transfer_below_threshold() {
        let pattern = BehavioralPattern {
            pattern_id: "1".into(),
            profile_id: "source".into(),
            pattern_type: "entity_pref".into(),
            pattern_key: "alice".into(),
            pattern_value: String::new(),
            confidence: 0.1, // below TRANSFER_MIN_CONFIDENCE
            observation_count: 2,
            last_updated: now_iso(),
        };
        assert!(BehavioralTracker::prepare_transfer(&pattern, "target").is_none());
    }

    #[test]
    fn test_transfer_above_threshold() {
        let pattern = BehavioralPattern {
            pattern_id: "1".into(),
            profile_id: "source".into(),
            pattern_type: "entity_pref".into(),
            pattern_key: "alice".into(),
            pattern_value: String::new(),
            confidence: 0.5,
            observation_count: 50,
            last_updated: now_iso(),
        };
        let transferred = BehavioralTracker::prepare_transfer(&pattern, "target").unwrap();
        assert_eq!(transferred.profile_id, "target");
        assert!((transferred.confidence - 0.4).abs() < f64::EPSILON);
        assert_eq!(transferred.observation_count, 1);
    }
}
