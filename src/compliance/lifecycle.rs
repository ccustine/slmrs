//! Memory lifecycle management - state machine for memory aging.
//!
//! Python source: compliance/lifecycle.py
//!
//! LifecycleManager struct -> lifecycle management in compliance/lifecycle.py
//!
//! State machine: ACTIVE -> WARM -> COLD -> ARCHIVED
//!
//! Key methods:
//!   time_based_state()     -> time_based_state() - classify by age + access
//!   compute_transitions()  -> compute_transitions() - batch state updates
//!   find_archived()        -> find facts in ARCHIVED state
//!
//! Thresholds match Python:
//!   ACTIVE: < 30 days or access_count >= 3
//!   WARM:   30-90 days
//!   COLD:   90-180 days
//!   ARCHIVED: > 180 days
//!
//! Integrates with Langevin dynamics (math/langevin.rs) for position-based
//! lifecycle classification.

use crate::models::{AtomicFact, MemoryLifecycle};

/// Lifecycle transition thresholds (days since creation/last access).
/// SYNC: lifecycle thresholds must match Python compliance/lifecycle.py
pub const ACTIVE_MAX_DAYS: f64 = 7.0;
pub const WARM_MAX_DAYS: f64 = 30.0;
pub const COLD_MAX_DAYS: f64 = 90.0;

/// Access count threshold: facts accessed more than this stay active.
pub const ACTIVE_ACCESS_THRESHOLD: i32 = 10;

/// Langevin weight thresholds (if Langevin dynamics are available).
pub const ACTIVE_WEIGHT_MIN: f64 = 0.7;
pub const WARM_WEIGHT_MIN: f64 = 0.4;
pub const COLD_WEIGHT_MIN: f64 = 0.1;

/// Result of a lifecycle maintenance run.
#[derive(Debug, Clone)]
pub struct MaintenanceResult {
    pub active_count: usize,
    pub warm_count: usize,
    pub cold_count: usize,
    pub archived_count: usize,
    pub transitions: usize,
}

/// A proposed lifecycle transition for a single fact.
#[derive(Debug, Clone)]
pub struct LifecycleTransition {
    pub fact_id: String,
    pub old_state: MemoryLifecycle,
    pub new_state: MemoryLifecycle,
}

/// Memory lifecycle manager.
///
/// Pure logic - computes lifecycle states from fact metadata.
/// The caller handles persistence.
pub struct LifecycleManager;

impl LifecycleManager {
    pub fn new() -> Self {
        Self
    }

    /// Determine lifecycle state from time since creation + access count.
    pub fn time_based_state(days_since_creation: f64, access_count: i32) -> MemoryLifecycle {
        if access_count > ACTIVE_ACCESS_THRESHOLD || days_since_creation < ACTIVE_MAX_DAYS {
            MemoryLifecycle::Active
        } else if days_since_creation < WARM_MAX_DAYS {
            MemoryLifecycle::Warm
        } else if days_since_creation < COLD_MAX_DAYS {
            MemoryLifecycle::Cold
        } else {
            MemoryLifecycle::Archived
        }
    }

    /// Determine lifecycle state from Langevin weight.
    pub fn langevin_based_state(weight: f64) -> MemoryLifecycle {
        if weight >= ACTIVE_WEIGHT_MIN {
            MemoryLifecycle::Active
        } else if weight >= WARM_WEIGHT_MIN {
            MemoryLifecycle::Warm
        } else if weight >= COLD_WEIGHT_MIN {
            MemoryLifecycle::Cold
        } else {
            MemoryLifecycle::Archived
        }
    }

    /// Compute lifecycle state for a fact using time-based strategy.
    ///
    /// `days_since_creation` should be calculated by the caller from
    /// `fact.created_at`.
    pub fn compute_state(
        &self,
        fact: &AtomicFact,
        days_since_creation: f64,
    ) -> MemoryLifecycle {
        Self::time_based_state(days_since_creation, fact.access_count)
    }

    /// Run lifecycle maintenance on a set of facts.
    ///
    /// Returns proposed transitions for facts whose state has changed.
    /// The caller decides what to persist.
    pub fn compute_transitions(
        &self,
        facts_with_age: &[(AtomicFact, f64)],
    ) -> (Vec<LifecycleTransition>, MaintenanceResult) {
        let mut transitions = Vec::new();
        let mut result = MaintenanceResult {
            active_count: 0,
            warm_count: 0,
            cold_count: 0,
            archived_count: 0,
            transitions: 0,
        };

        for (fact, days_since_creation) in facts_with_age {
            let new_state = self.compute_state(fact, *days_since_creation);

            match new_state {
                MemoryLifecycle::Active => result.active_count += 1,
                MemoryLifecycle::Warm => result.warm_count += 1,
                MemoryLifecycle::Cold => result.cold_count += 1,
                MemoryLifecycle::Archived => result.archived_count += 1,
            }

            if new_state != fact.lifecycle {
                transitions.push(LifecycleTransition {
                    fact_id: fact.fact_id.clone(),
                    old_state: fact.lifecycle,
                    new_state,
                });
                result.transitions += 1;
            }
        }

        (transitions, result)
    }

    /// Identify archived facts (candidates for deletion/export).
    pub fn find_archived(facts_with_age: &[(AtomicFact, f64)]) -> Vec<String> {
        facts_with_age
            .iter()
            .filter(|(fact, days)| {
                let state = Self::time_based_state(*days, fact.access_count);
                state == MemoryLifecycle::Archived
            })
            .map(|(fact, _)| fact.fact_id.clone())
            .collect()
    }

    /// Parse an ISO date string and return days elapsed since that date.
    pub fn days_since(iso_date: &str) -> f64 {
        if iso_date.is_empty() {
            return 0.0;
        }
        match chrono::DateTime::parse_from_rfc3339(iso_date) {
            Ok(dt) => {
                let now = chrono::Utc::now();
                let duration = now.signed_duration_since(dt);
                duration.num_seconds() as f64 / 86400.0
            }
            Err(_) => {
                // Try ISO format without timezone
                match chrono::NaiveDateTime::parse_from_str(iso_date, "%Y-%m-%dT%H:%M:%S") {
                    Ok(dt) => {
                        let now = chrono::Utc::now().naive_utc();
                        let duration = now.signed_duration_since(dt);
                        duration.num_seconds() as f64 / 86400.0
                    }
                    Err(_) => 0.0,
                }
            }
        }
    }
}

impl Default for LifecycleManager {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn make_fact(lifecycle: MemoryLifecycle, access_count: i32) -> AtomicFact {
        AtomicFact {
            fact_id: "test".into(),
            memory_id: String::new(),
            profile_id: "default".into(),
            content: "test fact".into(),
            fact_type: crate::models::FactType::Semantic,
            entities: vec![],
            canonical_entities: vec![],
            observation_date: None,
            referenced_date: None,
            interval_start: None,
            interval_end: None,
            confidence: 1.0,
            importance: 0.5,
            evidence_count: 1,
            access_count,
            source_turn_ids: vec![],
            session_id: String::new(),
            embedding: None,
            fisher_mean: None,
            fisher_variance: None,
            lifecycle,
            langevin_position: None,
            emotional_valence: 0.0,
            emotional_arousal: 0.0,
            signal_type: crate::models::SignalType::Factual,
            created_at: crate::models::now_iso(),
        }
    }

    #[test]
    fn test_time_based_active_by_recency() {
        let state = LifecycleManager::time_based_state(3.0, 0);
        assert_eq!(state, MemoryLifecycle::Active);
    }

    #[test]
    fn test_time_based_active_by_access() {
        let state = LifecycleManager::time_based_state(50.0, 15);
        assert_eq!(state, MemoryLifecycle::Active);
    }

    #[test]
    fn test_time_based_warm() {
        let state = LifecycleManager::time_based_state(15.0, 2);
        assert_eq!(state, MemoryLifecycle::Warm);
    }

    #[test]
    fn test_time_based_cold() {
        let state = LifecycleManager::time_based_state(60.0, 2);
        assert_eq!(state, MemoryLifecycle::Cold);
    }

    #[test]
    fn test_time_based_archived() {
        let state = LifecycleManager::time_based_state(100.0, 2);
        assert_eq!(state, MemoryLifecycle::Archived);
    }

    #[test]
    fn test_langevin_states() {
        assert_eq!(LifecycleManager::langevin_based_state(0.8), MemoryLifecycle::Active);
        assert_eq!(LifecycleManager::langevin_based_state(0.5), MemoryLifecycle::Warm);
        assert_eq!(LifecycleManager::langevin_based_state(0.2), MemoryLifecycle::Cold);
        assert_eq!(LifecycleManager::langevin_based_state(0.05), MemoryLifecycle::Archived);
    }

    #[test]
    fn test_compute_transitions() {
        let manager = LifecycleManager::new();
        let facts_with_age = vec![
            (make_fact(MemoryLifecycle::Active, 0), 3.0),   // stays active
            (make_fact(MemoryLifecycle::Active, 0), 15.0),  // active -> warm
            (make_fact(MemoryLifecycle::Warm, 0), 60.0),    // warm -> cold
            (make_fact(MemoryLifecycle::Cold, 0), 100.0),   // cold -> archived
        ];

        let (transitions, result) = manager.compute_transitions(&facts_with_age);
        assert_eq!(result.transitions, 3);
        assert_eq!(result.active_count, 1);
        assert_eq!(result.warm_count, 1);
        assert_eq!(result.cold_count, 1);
        assert_eq!(result.archived_count, 1);
        assert_eq!(transitions.len(), 3);
    }

    #[test]
    fn test_find_archived() {
        let facts_with_age = vec![
            (make_fact(MemoryLifecycle::Active, 0), 3.0),
            (make_fact(MemoryLifecycle::Active, 0), 100.0),
        ];
        let archived = LifecycleManager::find_archived(&facts_with_age);
        assert_eq!(archived.len(), 1);
    }

    #[test]
    fn test_days_since_empty() {
        assert!((LifecycleManager::days_since("") - 0.0).abs() < f64::EPSILON);
    }

    #[test]
    fn test_days_since_invalid() {
        assert!((LifecycleManager::days_since("not-a-date") - 0.0).abs() < f64::EPSILON);
    }
}
