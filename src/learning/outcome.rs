//! Outcome tracking - records success/failure/partial outcomes for retrieval.
//!
//! Python source: learning/outcomes.py
//!
//! OutcomeTracker struct -> outcome tracking logic in learning/outcomes.py
//!
//! Key methods:
//!   record_outcome()  -> record_outcome() - create ActionOutcome record
//!   success_rate()    -> success_rate() - ratio of successful outcomes
//!   count_by_type()   -> count_by_type() - frequency per OutcomeType
//!
//! OutcomeType enum: Success, Failure, Partial (matches Python).

use std::collections::HashMap;

use crate::models::{new_id, now_iso, ActionOutcome};

/// Outcome classification for a retrieval action.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum OutcomeType {
    Success,
    Failure,
    Partial,
}

impl OutcomeType {
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::Success => "success",
            Self::Failure => "failure",
            Self::Partial => "partial",
        }
    }

    pub fn from_str(s: &str) -> Option<Self> {
        match s.to_lowercase().as_str() {
            "success" => Some(Self::Success),
            "failure" => Some(Self::Failure),
            "partial" => Some(Self::Partial),
            _ => None,
        }
    }
}

/// Outcome tracker for retrieval actions.
///
/// Pure logic - creates ActionOutcome records for the caller to persist.
pub struct OutcomeTracker;

impl OutcomeTracker {
    pub fn new() -> Self {
        Self
    }

    /// Record an outcome for a retrieval action.
    pub fn record_outcome(
        profile_id: &str,
        query: &str,
        fact_ids: Vec<String>,
        outcome_type: OutcomeType,
        context: HashMap<String, serde_json::Value>,
    ) -> ActionOutcome {
        ActionOutcome {
            outcome_id: new_id(),
            profile_id: profile_id.to_string(),
            query: query.to_string(),
            fact_ids,
            outcome: outcome_type.as_str().to_string(),
            context,
            timestamp: now_iso(),
        }
    }

    /// Compute a success rate from a collection of outcomes.
    ///
    /// Returns (success_rate, total_count).
    /// Partial outcomes count as 0.5 success.
    pub fn success_rate(outcomes: &[ActionOutcome]) -> (f64, usize) {
        if outcomes.is_empty() {
            return (0.0, 0);
        }

        let mut score = 0.0;
        for outcome in outcomes {
            match OutcomeType::from_str(&outcome.outcome) {
                Some(OutcomeType::Success) => score += 1.0,
                Some(OutcomeType::Partial) => score += 0.5,
                _ => {}
            }
        }

        let rate = score / outcomes.len() as f64;
        (rate, outcomes.len())
    }

    /// Count outcomes by type from a collection.
    pub fn count_by_type(outcomes: &[ActionOutcome]) -> HashMap<String, usize> {
        let mut counts = HashMap::new();
        for outcome in outcomes {
            *counts.entry(outcome.outcome.clone()).or_insert(0) += 1;
        }
        counts
    }

    /// Determine the signal count (total outcomes) for adaptive learning phase detection.
    pub fn signal_count(outcomes: &[ActionOutcome]) -> usize {
        outcomes.len()
    }
}

impl Default for OutcomeTracker {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_record_outcome() {
        let outcome = OutcomeTracker::record_outcome(
            "prof1",
            "What is X?",
            vec!["f1".into(), "f2".into()],
            OutcomeType::Success,
            HashMap::new(),
        );
        assert_eq!(outcome.profile_id, "prof1");
        assert_eq!(outcome.outcome, "success");
        assert_eq!(outcome.fact_ids.len(), 2);
    }

    #[test]
    fn test_success_rate_empty() {
        let (rate, count) = OutcomeTracker::success_rate(&[]);
        assert!((rate - 0.0).abs() < f64::EPSILON);
        assert_eq!(count, 0);
    }

    #[test]
    fn test_success_rate_mixed() {
        let outcomes = vec![
            OutcomeTracker::record_outcome("p", "q1", vec![], OutcomeType::Success, HashMap::new()),
            OutcomeTracker::record_outcome("p", "q2", vec![], OutcomeType::Failure, HashMap::new()),
            OutcomeTracker::record_outcome("p", "q3", vec![], OutcomeType::Partial, HashMap::new()),
            OutcomeTracker::record_outcome("p", "q4", vec![], OutcomeType::Success, HashMap::new()),
        ];
        let (rate, count) = OutcomeTracker::success_rate(&outcomes);
        assert_eq!(count, 4);
        // 1.0 + 0.0 + 0.5 + 1.0 = 2.5 / 4 = 0.625
        assert!((rate - 0.625).abs() < f64::EPSILON);
    }

    #[test]
    fn test_count_by_type() {
        let outcomes = vec![
            OutcomeTracker::record_outcome("p", "q1", vec![], OutcomeType::Success, HashMap::new()),
            OutcomeTracker::record_outcome("p", "q2", vec![], OutcomeType::Success, HashMap::new()),
            OutcomeTracker::record_outcome("p", "q3", vec![], OutcomeType::Failure, HashMap::new()),
        ];
        let counts = OutcomeTracker::count_by_type(&outcomes);
        assert_eq!(counts["success"], 2);
        assert_eq!(counts["failure"], 1);
    }

    #[test]
    fn test_outcome_type_roundtrip() {
        for ot in [OutcomeType::Success, OutcomeType::Failure, OutcomeType::Partial] {
            assert_eq!(OutcomeType::from_str(ot.as_str()), Some(ot));
        }
    }
}
