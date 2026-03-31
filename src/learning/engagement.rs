//! Engagement tracking and health classification.
//!
//! Python source: learning/engagement.py
//!
//! EngagementTracker -> class EngagementTracker
//! record_event()    -> EngagementTracker.record_event()
//! get_stats()       -> EngagementTracker.get_stats()
//! get_health()      -> EngagementTracker.get_health()
//!
//! SYNC constants:
//!   VALID_EVENT_TYPES = {"recall", "store", "delete", "session_start"}
//!   ACTIVE_THRESHOLD = 10 events/7d
//!   WARM_THRESHOLD = 3 events/7d
//!   Engagement score formula: raw / (raw + 20)
//!     where raw = 0.4*recall + 0.3*store + 0.2*session + 0.1*active_days

use std::collections::{HashMap, HashSet};

use crate::models::EngagementMetric;
use crate::storage::database::DatabaseManager;

// ---------------------------------------------------------------------------
// Constants
// ---------------------------------------------------------------------------

/// SYNC: must match Python engagement.py VALID_EVENT_TYPES
const VALID_EVENT_TYPES: &[&str] = &["recall", "store", "delete", "session_start"];

/// SYNC: must match Python engagement.py ACTIVE_THRESHOLD
const ACTIVE_THRESHOLD: i64 = 10;

/// SYNC: must match Python engagement.py WARM_THRESHOLD
const WARM_THRESHOLD: i64 = 3;

// ---------------------------------------------------------------------------
// EngagementStats
// ---------------------------------------------------------------------------

/// Aggregated engagement statistics.
#[derive(Debug, Clone, serde::Serialize)]
pub struct EngagementStats {
    pub recall_count: i64,
    pub store_count: i64,
    pub delete_count: i64,
    pub session_count: i64,
    pub active_days: i64,
    pub engagement_score: f64,
}

// ---------------------------------------------------------------------------
// WeeklySummary
// ---------------------------------------------------------------------------

/// Weekly engagement summary.
#[derive(Debug, Clone, serde::Serialize)]
pub struct WeeklySummary {
    pub total_events: i64,
    pub by_type: HashMap<String, i64>,
    pub health: String,
}

// ---------------------------------------------------------------------------
// EngagementTracker
// ---------------------------------------------------------------------------

/// Tracks engagement events and classifies user health.
///
/// Python source: learning/engagement.py class EngagementTracker
pub struct EngagementTracker<'a> {
    db: &'a DatabaseManager,
}

impl<'a> EngagementTracker<'a> {
    pub fn new(db: &'a DatabaseManager) -> Self {
        Self { db }
    }

    /// Record an engagement event. Validates event type.
    ///
    /// Python source: EngagementTracker.record_event()
    pub fn record_event(&self, profile_id: &str, event_type: &str) -> anyhow::Result<()> {
        if !VALID_EVENT_TYPES.contains(&event_type) {
            anyhow::bail!("Invalid event type: {}", event_type);
        }
        self.db.record_engagement(profile_id, event_type, 1.0)?;
        Ok(())
    }

    /// Get aggregated engagement stats.
    ///
    /// Python source: EngagementTracker.get_stats()
    ///
    /// SYNC: engagement score formula from Python engagement.py
    ///   raw = 0.4*recall + 0.3*store + 0.2*session + 0.1*active_days
    ///   score = raw / (raw + 20)
    pub fn get_stats(&self, profile_id: &str) -> anyhow::Result<EngagementStats> {
        let metrics = self.db.get_engagement_stats(profile_id)?;

        let mut recall = 0i64;
        let mut store = 0i64;
        let mut delete = 0i64;
        let mut session = 0i64;

        for m in &metrics {
            let count = m.value as i64;
            match m.metric_type.as_str() {
                "recall" => recall += count,
                "store" => store += count,
                "delete" => delete += count,
                "session_start" => session += count,
                _ => {}
            }
        }

        // Count unique days from timestamps
        let active_days = Self::count_active_days(&metrics);

        // SYNC: engagement score formula from Python
        let raw = 0.4 * recall as f64
            + 0.3 * store as f64
            + 0.2 * session as f64
            + 0.1 * active_days as f64;
        let engagement_score = raw / (raw + 20.0);

        Ok(EngagementStats {
            recall_count: recall,
            store_count: store,
            delete_count: delete,
            session_count: session,
            active_days,
            engagement_score,
        })
    }

    /// Classify engagement health based on events in last 7 days.
    ///
    /// SYNC: thresholds match Python engagement.py
    ///   >= ACTIVE_THRESHOLD (10) -> "active"
    ///   >= WARM_THRESHOLD (3)    -> "warm"
    ///   > 0                      -> "cold"
    ///   0                        -> "inactive"
    ///
    /// Python source: EngagementTracker.get_health()
    pub fn get_health(&self, profile_id: &str) -> anyhow::Result<&'static str> {
        let since = (chrono::Utc::now() - chrono::Duration::days(7))
            .format("%Y-%m-%dT%H:%M:%S")
            .to_string();
        let recent = self.db.get_engagement_since(profile_id, &since)?;
        let event_count = recent.len() as i64;

        Ok(Self::classify_health(event_count))
    }

    /// Get weekly summary of engagement.
    ///
    /// Python source: EngagementTracker.get_weekly_summary()
    pub fn get_weekly_summary(&self, profile_id: &str) -> anyhow::Result<WeeklySummary> {
        let since = (chrono::Utc::now() - chrono::Duration::days(7))
            .format("%Y-%m-%dT%H:%M:%S")
            .to_string();
        let recent = self.db.get_engagement_since(profile_id, &since)?;

        let mut by_type: HashMap<String, i64> = HashMap::new();
        for m in &recent {
            *by_type.entry(m.metric_type.clone()).or_insert(0) += 1;
        }

        let total = recent.len() as i64;
        let health = Self::classify_health(total).to_string();

        Ok(WeeklySummary {
            total_events: total,
            by_type,
            health,
        })
    }

    /// Count unique active days from engagement metrics.
    fn count_active_days(metrics: &[EngagementMetric]) -> i64 {
        let days: HashSet<String> = metrics
            .iter()
            .filter_map(|m| m.updated_at.get(..10).map(String::from))
            .collect();
        days.len() as i64
    }

    /// Classify health level from event count.
    fn classify_health(event_count: i64) -> &'static str {
        if event_count >= ACTIVE_THRESHOLD {
            "active"
        } else if event_count >= WARM_THRESHOLD {
            "warm"
        } else if event_count > 0 {
            "cold"
        } else {
            "inactive"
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

    /// Create a DatabaseManager with a temp DB for testing.
    fn test_db() -> DatabaseManager {
        let dir = std::env::temp_dir().join(format!("slmrs_test_{}", new_id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("test.db");
        DatabaseManager::new(&path).unwrap()
    }

    #[test]
    fn test_record_valid_event() {
        let db = test_db();
        let tracker = EngagementTracker::new(&db);

        // Record valid event types
        tracker.record_event("default", "recall").unwrap();
        tracker.record_event("default", "store").unwrap();
        tracker.record_event("default", "recall").unwrap();

        // Verify they were stored
        let stats = tracker.get_stats("default").unwrap();
        assert_eq!(stats.recall_count, 2);
        assert_eq!(stats.store_count, 1);
    }

    #[test]
    fn test_record_invalid_event() {
        let db = test_db();
        let tracker = EngagementTracker::new(&db);

        let result = tracker.record_event("default", "bogus_event");
        assert!(result.is_err());
        let err_msg = result.unwrap_err().to_string();
        assert!(err_msg.contains("Invalid event type"));
        assert!(err_msg.contains("bogus_event"));
    }

    #[test]
    fn test_engagement_score() {
        let db = test_db();
        let tracker = EngagementTracker::new(&db);

        // Record: 10 recalls, 5 stores, 2 session_starts
        for _ in 0..10 {
            tracker.record_event("default", "recall").unwrap();
        }
        for _ in 0..5 {
            tracker.record_event("default", "store").unwrap();
        }
        for _ in 0..2 {
            tracker.record_event("default", "session_start").unwrap();
        }

        let stats = tracker.get_stats("default").unwrap();
        assert_eq!(stats.recall_count, 10);
        assert_eq!(stats.store_count, 5);
        assert_eq!(stats.session_count, 2);

        // raw = 0.4*10 + 0.3*5 + 0.2*2 + 0.1*active_days
        // All events happen on the same day, so active_days = 1
        // raw = 4.0 + 1.5 + 0.4 + 0.1 = 6.0
        // score = 6.0 / (6.0 + 20.0) = 6.0 / 26.0
        let expected_raw = 0.4 * 10.0 + 0.3 * 5.0 + 0.2 * 2.0 + 0.1 * 1.0;
        let expected_score = expected_raw / (expected_raw + 20.0);
        assert!(
            (stats.engagement_score - expected_score).abs() < 1e-6,
            "expected {}, got {}",
            expected_score,
            stats.engagement_score,
        );
    }

    #[test]
    fn test_health_classification() {
        // Test the classify_health helper directly
        assert_eq!(EngagementTracker::classify_health(0), "inactive");
        assert_eq!(EngagementTracker::classify_health(1), "cold");
        assert_eq!(EngagementTracker::classify_health(2), "cold");
        assert_eq!(EngagementTracker::classify_health(3), "warm");
        assert_eq!(EngagementTracker::classify_health(9), "warm");
        assert_eq!(EngagementTracker::classify_health(10), "active");
        assert_eq!(EngagementTracker::classify_health(100), "active");
    }

    #[test]
    fn test_weekly_summary() {
        let db = test_db();
        let tracker = EngagementTracker::new(&db);

        // Record a mix of events (all within current week)
        tracker.record_event("default", "recall").unwrap();
        tracker.record_event("default", "recall").unwrap();
        tracker.record_event("default", "recall").unwrap();
        tracker.record_event("default", "store").unwrap();
        tracker.record_event("default", "session_start").unwrap();

        let summary = tracker.get_weekly_summary("default").unwrap();
        assert_eq!(summary.total_events, 5);
        assert_eq!(summary.by_type.get("recall"), Some(&3));
        assert_eq!(summary.by_type.get("store"), Some(&1));
        assert_eq!(summary.by_type.get("session_start"), Some(&1));
        // 5 events >= WARM_THRESHOLD(3) but < ACTIVE_THRESHOLD(10)
        assert_eq!(summary.health, "warm");
    }

    #[test]
    fn test_stats_empty_profile() {
        let db = test_db();
        let tracker = EngagementTracker::new(&db);

        let stats = tracker.get_stats("nonexistent").unwrap();
        assert_eq!(stats.recall_count, 0);
        assert_eq!(stats.store_count, 0);
        assert_eq!(stats.delete_count, 0);
        assert_eq!(stats.session_count, 0);
        assert_eq!(stats.active_days, 0);
        assert!((stats.engagement_score - 0.0).abs() < 1e-6);
    }

    #[test]
    fn test_all_valid_event_types() {
        let db = test_db();
        let tracker = EngagementTracker::new(&db);

        for event_type in VALID_EVENT_TYPES {
            tracker.record_event("default", event_type).unwrap();
        }

        let stats = tracker.get_stats("default").unwrap();
        assert_eq!(stats.recall_count, 1);
        assert_eq!(stats.store_count, 1);
        assert_eq!(stats.delete_count, 1);
        assert_eq!(stats.session_count, 1);
    }
}
