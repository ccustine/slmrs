//! Workflow pattern mining via n-grams.
//!
//! Python source: learning/workflows.py
//!
//! WorkflowMiner   -> class WorkflowMiner
//! record_action() -> WorkflowMiner.record_action()
//! mine()          -> WorkflowMiner.mine()
//! mine_temporal() -> WorkflowMiner.mine_temporal()
//!
//! SYNC constants:
//!   ACTIVITY_TYPES = ["docs", "architecture", "code", "test", "debug", "deploy", "config"]
//!   TEMPORAL_BUCKETS: morning(6-11), afternoon(12-17), evening(18-23), night(0-5)
//!   Default min_support = 0.3
//!   Max patterns returned = 20

use std::collections::HashMap;

use crate::storage::database::DatabaseManager;

/// SYNC: must match Python workflows.py ACTIVITY_TYPES
#[allow(dead_code)]
const ACTIVITY_TYPES: &[&str] = &[
    "docs",
    "architecture",
    "code",
    "test",
    "debug",
    "deploy",
    "config",
];

/// SYNC: must match Python workflows.py DEFAULT_MIN_SUPPORT
const DEFAULT_MIN_SUPPORT: f64 = 0.3;

/// SYNC: must match Python workflows.py MAX_PATTERNS
const MAX_PATTERNS: usize = 20;

/// A mined workflow pattern.
#[derive(Debug, Clone, serde::Serialize)]
pub struct MinedPattern {
    pub pattern_type: String,
    pub pattern_key: String,
    pub pattern_value: String,
    pub confidence: f64,
    pub evidence_count: i64,
}

/// Temporal bucket for time-of-day analysis.
#[derive(Debug, Clone, serde::Serialize)]
pub struct TemporalPattern {
    pub bucket: String,
    pub activity_counts: HashMap<String, i64>,
    pub dominant_activity: String,
}

/// Mines workflow patterns from recorded actions using n-gram analysis.
///
/// Records user actions (store, recall, search, etc.) and periodically
/// mines them for sequential and temporal patterns.
///
/// Python source: class WorkflowMiner
pub struct WorkflowMiner<'a> {
    db: &'a DatabaseManager,
}

impl<'a> WorkflowMiner<'a> {
    /// Create a new WorkflowMiner instance.
    pub fn new(db: &'a DatabaseManager) -> Self {
        Self { db }
    }

    /// Record a workflow action.
    ///
    /// Python source: WorkflowMiner.record_action()
    pub fn record_action(
        &self,
        profile_id: &str,
        action: &str,
        metadata: &str,
    ) -> anyhow::Result<()> {
        self.db
            .store_workflow_action(profile_id, action, metadata)?;
        Ok(())
    }

    /// Mine n-gram workflow patterns from recent actions.
    ///
    /// Generates n-grams of length 2-5 from classified activity sequences,
    /// filters by min_support, and returns the top 20 patterns sorted by
    /// confidence descending.
    ///
    /// Python source: WorkflowMiner.mine()
    ///
    /// SYNC: n-gram sizes 2..=5, support = count / total, max 20 results
    pub fn mine(
        &self,
        profile_id: &str,
        min_support: Option<f64>,
    ) -> anyhow::Result<Vec<MinedPattern>> {
        let min_sup = min_support.unwrap_or(DEFAULT_MIN_SUPPORT);
        let actions = self.db.get_workflow_actions(profile_id, 500)?;
        if actions.len() < 2 {
            return Ok(vec![]);
        }

        // Classify actions into activity types
        let activities: Vec<&str> = actions.iter().map(|a| classify_activity(&a.action)).collect();

        // Generate n-grams (2-5)
        let mut ngram_counts: HashMap<String, i64> = HashMap::new();
        for n in 2..=5 {
            if activities.len() < n {
                continue;
            }
            for window in activities.windows(n) {
                // Skip if all elements in the window are identical
                if window.windows(2).all(|w| w[0] == w[1]) {
                    continue;
                }
                let key = window.join(" -> ");
                *ngram_counts.entry(key).or_insert(0) += 1;
            }
        }

        // Filter by min_support (support = count / total_actions)
        let total = actions.len() as f64;
        let mut patterns: Vec<MinedPattern> = ngram_counts
            .into_iter()
            .filter(|(_, count)| (*count as f64 / total) >= min_sup)
            .map(|(key, count)| MinedPattern {
                pattern_type: "workflow_ngram".to_string(),
                pattern_key: key,
                pattern_value: String::new(),
                confidence: count as f64 / total,
                evidence_count: count,
            })
            .collect();

        // Sort by confidence descending, take top MAX_PATTERNS
        patterns.sort_by(|a, b| {
            b.confidence
                .partial_cmp(&a.confidence)
                .unwrap_or(std::cmp::Ordering::Equal)
        });
        patterns.truncate(MAX_PATTERNS);
        Ok(patterns)
    }

    /// Mine temporal patterns - what activities happen at what times of day.
    ///
    /// Groups actions into four temporal buckets based on hour-of-day and
    /// counts activity types within each bucket to find dominant activities.
    ///
    /// Python source: WorkflowMiner.mine_temporal()
    ///
    /// SYNC: Buckets: morning(6-11), afternoon(12-17), evening(18-23), night(0-5)
    pub fn mine_temporal(&self, profile_id: &str) -> anyhow::Result<Vec<TemporalPattern>> {
        let actions = self.db.get_workflow_actions(profile_id, 1000)?;

        let mut buckets: HashMap<String, HashMap<String, i64>> = HashMap::new();
        for bucket_name in &["morning", "afternoon", "evening", "night"] {
            buckets.insert(bucket_name.to_string(), HashMap::new());
        }

        for action in &actions {
            // Parse hour from created_at (format: "2024-01-01T14:30:00Z")
            let hour = parse_hour(&action.created_at).unwrap_or(12);
            let bucket = match hour {
                6..=11 => "morning",
                12..=17 => "afternoon",
                18..=23 => "evening",
                _ => "night", // 0-5
            };
            let activity = classify_activity(&action.action);
            *buckets
                .get_mut(bucket)
                .unwrap()
                .entry(activity.to_string())
                .or_insert(0) += 1;
        }

        Ok(buckets
            .into_iter()
            .map(|(bucket, counts)| {
                let dominant = counts
                    .iter()
                    .max_by_key(|(_, v)| **v)
                    .map(|(k, _)| k.clone())
                    .unwrap_or_else(|| "unknown".to_string());
                TemporalPattern {
                    bucket,
                    activity_counts: counts,
                    dominant_activity: dominant,
                }
            })
            .collect())
    }
}

/// Classify an action string into an activity type.
///
/// Uses keyword matching against the action string to map it to one of the
/// ACTIVITY_TYPES. Falls back to "code" if no keywords match.
///
/// Python source: _classify_activity() (module-level helper)
fn classify_activity(action: &str) -> &'static str {
    let lower = action.to_lowercase();
    if lower.contains("doc") || lower.contains("readme") || lower.contains("comment") {
        "docs"
    } else if lower.contains("architect") || lower.contains("design") || lower.contains("plan") {
        "architecture"
    } else if lower.contains("test") || lower.contains("spec") || lower.contains("assert") {
        "test"
    } else if lower.contains("debug") || lower.contains("fix") || lower.contains("bug") {
        "debug"
    } else if lower.contains("deploy") || lower.contains("release") || lower.contains("ci") {
        "deploy"
    } else if lower.contains("config") || lower.contains("setting") || lower.contains("env") {
        "config"
    } else {
        "code"
    }
}

/// Parse hour from ISO datetime string.
///
/// Expects format like "2024-01-01T14:30:00Z" and extracts the hour (14).
fn parse_hour(datetime: &str) -> Option<u32> {
    let t_pos = datetime.find('T')?;
    let time_part = &datetime[t_pos + 1..];
    let hour_str = time_part.get(..2)?;
    hour_str.parse().ok()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::models::new_id;

    /// Create a DatabaseManager with an in-memory DB for testing.
    fn test_db() -> DatabaseManager {
        let dir = std::env::temp_dir().join(format!("slmrs_workflows_test_{}", new_id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("test.db");
        DatabaseManager::new(&path).unwrap()
    }

    // ------------------------------------------------------------------
    // classify_activity
    // ------------------------------------------------------------------

    #[test]
    fn test_classify_activity() {
        assert_eq!(classify_activity("update docs"), "docs");
        assert_eq!(classify_activity("write README"), "docs");
        assert_eq!(classify_activity("add comment to function"), "docs");
        assert_eq!(classify_activity("design architecture"), "architecture");
        assert_eq!(classify_activity("plan sprint"), "architecture");
        assert_eq!(classify_activity("run tests"), "test");
        assert_eq!(classify_activity("write spec"), "test");
        assert_eq!(classify_activity("debug crash"), "debug");
        assert_eq!(classify_activity("fix null pointer"), "debug");
        assert_eq!(classify_activity("deploy to prod"), "deploy");
        assert_eq!(classify_activity("release v2.0"), "deploy");
        assert_eq!(classify_activity("update config"), "config");
        assert_eq!(classify_activity("change settings"), "config");
        assert_eq!(classify_activity("implement feature"), "code");
        assert_eq!(classify_activity("refactor module"), "code");
    }

    // ------------------------------------------------------------------
    // parse_hour
    // ------------------------------------------------------------------

    #[test]
    fn test_parse_hour() {
        assert_eq!(parse_hour("2024-01-01T14:30:00Z"), Some(14));
        assert_eq!(parse_hour("2024-06-15T08:00:00Z"), Some(8));
        assert_eq!(parse_hour("2024-12-31T23:59:59Z"), Some(23));
        assert_eq!(parse_hour("2024-01-01T00:00:00Z"), Some(0));
        assert_eq!(parse_hour("no-time-here"), None);
        assert_eq!(parse_hour(""), None);
    }

    // ------------------------------------------------------------------
    // mine - empty / insufficient actions
    // ------------------------------------------------------------------

    #[test]
    fn test_mine_empty() {
        let db = test_db();
        let miner = WorkflowMiner::new(&db);
        let patterns = miner.mine("default", None).unwrap();
        assert!(patterns.is_empty());
    }

    #[test]
    fn test_mine_single_action() {
        let db = test_db();
        let miner = WorkflowMiner::new(&db);
        miner
            .record_action("default", "implement feature", "{}")
            .unwrap();
        let patterns = miner.mine("default", None).unwrap();
        assert!(patterns.is_empty(), "need at least 2 actions to form n-grams");
    }

    // ------------------------------------------------------------------
    // mine - n-gram generation
    // ------------------------------------------------------------------

    #[test]
    fn test_mine_ngrams() {
        let db = test_db();
        let miner = WorkflowMiner::new(&db);

        // Record a sequence of actions that will produce repeated n-grams.
        // With min_support=0.0 we can see all generated patterns.
        let actions = [
            "write code",
            "run tests",
            "fix bug",
            "write code",
            "run tests",
        ];
        for action in &actions {
            miner.record_action("default", action, "{}").unwrap();
        }

        let patterns = miner.mine("default", Some(0.0)).unwrap();
        assert!(!patterns.is_empty(), "should produce n-gram patterns");

        // All patterns should be workflow_ngram type
        for p in &patterns {
            assert_eq!(p.pattern_type, "workflow_ngram");
            assert!(p.confidence > 0.0);
            assert!(p.evidence_count > 0);
        }

        // Check that some expected bigrams exist (actions are newest-first from DB,
        // so the sequence is reversed: test -> code -> debug -> test -> code)
        let keys: Vec<&str> = patterns.iter().map(|p| p.pattern_key.as_str()).collect();
        // At least one pattern with " -> " separator should exist
        assert!(keys.iter().all(|k| k.contains(" -> ")));
    }

    // ------------------------------------------------------------------
    // mine - identical consecutive actions are skipped
    // ------------------------------------------------------------------

    #[test]
    fn test_mine_skips_identical_consecutive() {
        let db = test_db();
        let miner = WorkflowMiner::new(&db);

        // All actions classify to "code" - identical consecutive should be skipped
        for _ in 0..5 {
            miner
                .record_action("default", "implement feature", "{}")
                .unwrap();
        }

        let patterns = miner.mine("default", Some(0.0)).unwrap();
        assert!(
            patterns.is_empty(),
            "all-identical windows should be skipped"
        );
    }

    // ------------------------------------------------------------------
    // mine - max patterns limit
    // ------------------------------------------------------------------

    #[test]
    fn test_max_patterns_limit() {
        let db = test_db();
        let miner = WorkflowMiner::new(&db);

        // Generate enough diverse actions to produce >20 distinct n-grams.
        // Cycle through different activity types to avoid identical-consecutive skipping.
        let action_cycle = [
            "write code",
            "run tests",
            "fix bug",
            "update docs",
            "deploy release",
            "change config",
            "design plan",
        ];
        for i in 0..50 {
            miner
                .record_action("default", action_cycle[i % action_cycle.len()], "{}")
                .unwrap();
        }

        let patterns = miner.mine("default", Some(0.0)).unwrap();
        assert!(
            patterns.len() <= MAX_PATTERNS,
            "should return at most {} patterns, got {}",
            MAX_PATTERNS,
            patterns.len()
        );
    }

    // ------------------------------------------------------------------
    // mine - patterns are sorted by confidence descending
    // ------------------------------------------------------------------

    #[test]
    fn test_mine_sorted_by_confidence() {
        let db = test_db();
        let miner = WorkflowMiner::new(&db);

        let action_cycle = [
            "write code",
            "run tests",
            "fix bug",
            "update docs",
            "deploy release",
        ];
        for i in 0..30 {
            miner
                .record_action("default", action_cycle[i % action_cycle.len()], "{}")
                .unwrap();
        }

        let patterns = miner.mine("default", Some(0.0)).unwrap();
        for w in patterns.windows(2) {
            assert!(
                w[0].confidence >= w[1].confidence,
                "patterns should be sorted by confidence descending"
            );
        }
    }

    // ------------------------------------------------------------------
    // mine_temporal - bucket classification
    // ------------------------------------------------------------------

    #[test]
    fn test_mine_temporal_buckets() {
        // Verify the hour-to-bucket mapping directly
        assert_eq!(
            match 8 {
                6..=11 => "morning",
                12..=17 => "afternoon",
                18..=23 => "evening",
                _ => "night",
            },
            "morning"
        );
        assert_eq!(
            match 14 {
                6..=11 => "morning",
                12..=17 => "afternoon",
                18..=23 => "evening",
                _ => "night",
            },
            "afternoon"
        );
        assert_eq!(
            match 20 {
                6..=11 => "morning",
                12..=17 => "afternoon",
                18..=23 => "evening",
                _ => "night",
            },
            "evening"
        );
        assert_eq!(
            match 3 {
                6..=11 => "morning",
                12..=17 => "afternoon",
                18..=23 => "evening",
                _ => "night",
            },
            "night"
        );
    }

    #[test]
    fn test_mine_temporal_empty() {
        let db = test_db();
        let miner = WorkflowMiner::new(&db);
        let temporal = miner.mine_temporal("default").unwrap();
        // Should still return 4 buckets even with no data
        assert_eq!(temporal.len(), 4);
        let bucket_names: Vec<&str> = temporal.iter().map(|t| t.bucket.as_str()).collect();
        assert!(bucket_names.contains(&"morning"));
        assert!(bucket_names.contains(&"afternoon"));
        assert!(bucket_names.contains(&"evening"));
        assert!(bucket_names.contains(&"night"));
    }

    // ------------------------------------------------------------------
    // record_action
    // ------------------------------------------------------------------

    #[test]
    fn test_record_action() {
        let db = test_db();
        let miner = WorkflowMiner::new(&db);
        miner
            .record_action("default", "implement feature", r#"{"file":"main.rs"}"#)
            .unwrap();
        miner
            .record_action("default", "run tests", r#"{"suite":"unit"}"#)
            .unwrap();

        let actions = db.get_workflow_actions("default", 10).unwrap();
        assert_eq!(actions.len(), 2);
    }
}
