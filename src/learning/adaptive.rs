//! Adaptive learning - 3-phase retrieval weight optimization.
//!
//! Python source: learning/adaptive.py
//!
//! AdaptiveLearner (partial) -> class AdaptiveLearner (learning/adaptive.py)
//!
//! 3 phases (matching Python):
//!   Phase 1 (<50 signals):  Baseline - collect feedback, use default weights
//!   Phase 2 (50-199):       Heuristic - boost by recency, access count, trust
//!   Phase 3 (200+):         Learned - LightGBM ML-based reranking (Python only)
//!
//! Functions:
//!   default_weights()         -> default_weights() - initial channel weights
//!   LearningPhase::from_signal_count() -> phase classification logic
//!
//! Phase 3 ML training (LightGBM) is Python-only and not ported.
//! Constants: PHASE2_THRESHOLD=50, PHASE3_THRESHOLD=200 match Python.

use std::collections::HashMap;

use crate::models::{new_id, now_iso, FeedbackRecord};

/// Minimum feedback records before Phase 2 activates.
const PHASE2_THRESHOLD: usize = 50;

/// Minimum feedback records before Phase 3 activates.
const PHASE3_THRESHOLD: usize = 200;

/// Minimum feedback records before training weights.
const MIN_FEEDBACK_FOR_TRAINING: usize = 20;

/// Default channel weights (before learning).
pub fn default_weights() -> HashMap<String, f64> {
    let mut w = HashMap::new();
    w.insert("semantic".into(), 1.2);
    w.insert("bm25".into(), 1.0);
    w.insert("entity_graph".into(), 1.0);
    w.insert("temporal".into(), 0.8);
    w
}

/// Which learning phase is active for a given signal count.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LearningPhase {
    /// 0-49 signals: baseline, no reranking.
    Baseline,
    /// 50-199 signals: heuristic boosts.
    Heuristic,
    /// 200+ signals: ML-based (stub).
    Learned,
}

impl LearningPhase {
    pub fn from_signal_count(count: usize) -> Self {
        if count >= PHASE3_THRESHOLD {
            Self::Learned
        } else if count >= PHASE2_THRESHOLD {
            Self::Heuristic
        } else {
            Self::Baseline
        }
    }
}

/// A feedback entry ready for insertion (query, fact_id, type).
pub struct FeedbackInput {
    pub query: String,
    pub fact_id: String,
    pub feedback_type: String,
    pub dwell_time_ms: i32,
}

/// Adaptive learner for retrieval weight optimization.
///
/// Pure logic - takes feedback records and produces weight adjustments.
/// Storage is handled by the caller.
pub struct AdaptiveLearner {
    /// Learned weights per query_type -> channel -> weight.
    learned_weights: HashMap<String, HashMap<String, f64>>,
}

impl AdaptiveLearner {
    pub fn new() -> Self {
        Self {
            learned_weights: HashMap::new(),
        }
    }

    /// Create a FeedbackRecord from input.
    pub fn create_feedback_record(
        input: &FeedbackInput,
        profile_id: &str,
    ) -> FeedbackRecord {
        FeedbackRecord {
            feedback_id: new_id(),
            profile_id: profile_id.to_string(),
            query: input.query.clone(),
            fact_id: input.fact_id.clone(),
            feedback_type: input.feedback_type.clone(),
            dwell_time_ms: input.dwell_time_ms,
            timestamp: now_iso(),
        }
    }

    /// Determine the current learning phase from the feedback count.
    pub fn current_phase(feedback_count: usize) -> LearningPhase {
        LearningPhase::from_signal_count(feedback_count)
    }

    /// Train weights from a collection of feedback records.
    ///
    /// Simple heuristic approach (LightGBM port deferred):
    /// - Analyze which channels produced "relevant" results
    /// - Boost channels that correlate with positive feedback
    /// - Reduce channels that correlate with negative feedback
    pub fn train(&mut self, records: &[FeedbackRecord]) -> HashMap<String, HashMap<String, f64>> {
        if records.len() < MIN_FEEDBACK_FOR_TRAINING {
            return HashMap::new();
        }

        let mut positive_count: usize = 0;
        let mut negative_count: usize = 0;

        for record in records {
            match record.feedback_type.as_str() {
                "relevant" => positive_count += 1,
                "irrelevant" => negative_count += 1,
                _ => {}
            }
        }

        let total = positive_count + negative_count;
        if total == 0 {
            return HashMap::new();
        }

        let relevance_ratio = positive_count as f64 / total as f64;

        let general_weights = if relevance_ratio < 0.5 {
            // Poor retrieval - boost precision channels
            let mut w = HashMap::new();
            w.insert("semantic".into(), 1.0);
            w.insert("bm25".into(), 1.5);
            w.insert("entity_graph".into(), 1.3);
            w.insert("temporal".into(), 0.8);
            w
        } else {
            default_weights()
        };

        let mut learned = HashMap::new();
        learned.insert("general".into(), general_weights);

        self.learned_weights = learned.clone();
        learned
    }

    /// Get learned weights for a query type.
    ///
    /// Falls back to defaults if no learned weights available.
    pub fn get_weights(&self, query_type: &str) -> HashMap<String, f64> {
        if let Some(w) = self.learned_weights.get(query_type) {
            return w.clone();
        }
        if let Some(w) = self.learned_weights.get("general") {
            return w.clone();
        }
        default_weights()
    }

    /// Check if the learner has trained weights.
    pub fn is_trained(&self) -> bool {
        !self.learned_weights.is_empty()
    }

    /// Apply phase-appropriate score adjustments to retrieval results.
    ///
    /// Phase 1: No adjustment (returns base_score unchanged).
    /// Phase 2: Heuristic boosts based on recency, access count, trust.
    /// Phase 3: Stub - same as Phase 2 for now (ML integration deferred).
    pub fn adjust_score(
        phase: LearningPhase,
        base_score: f64,
        days_since_access: f64,
        access_count: i32,
        trust_score: f64,
    ) -> f64 {
        match phase {
            LearningPhase::Baseline => base_score,
            LearningPhase::Heuristic | LearningPhase::Learned => {
                let mut score = base_score;

                // Recency boost: recent facts get up to 20% boost
                let recency_boost = if days_since_access < 7.0 {
                    0.2 * (1.0 - days_since_access / 7.0)
                } else {
                    0.0
                };
                score += recency_boost;

                // Access frequency boost: popular facts get up to 10% boost
                let access_boost = (access_count as f64 / 100.0).min(0.1);
                score += access_boost;

                // Trust weighting: scale by trust (0.5 = neutral, >0.5 = boost)
                let trust_factor = 0.8 + 0.4 * trust_score; // range [0.8, 1.2]
                score *= trust_factor;

                score
            }
        }
    }
}

impl Default for AdaptiveLearner {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_phase_thresholds() {
        assert_eq!(LearningPhase::from_signal_count(0), LearningPhase::Baseline);
        assert_eq!(LearningPhase::from_signal_count(49), LearningPhase::Baseline);
        assert_eq!(LearningPhase::from_signal_count(50), LearningPhase::Heuristic);
        assert_eq!(LearningPhase::from_signal_count(199), LearningPhase::Heuristic);
        assert_eq!(LearningPhase::from_signal_count(200), LearningPhase::Learned);
    }

    #[test]
    fn test_default_weights() {
        let w = default_weights();
        assert_eq!(w.len(), 4);
        assert!((w["semantic"] - 1.2).abs() < f64::EPSILON);
        assert!((w["bm25"] - 1.0).abs() < f64::EPSILON);
    }

    #[test]
    fn test_train_insufficient_data() {
        let mut learner = AdaptiveLearner::new();
        let records: Vec<FeedbackRecord> = Vec::new();
        let result = learner.train(&records);
        assert!(result.is_empty());
        assert!(!learner.is_trained());
    }

    #[test]
    fn test_train_good_relevance() {
        let mut learner = AdaptiveLearner::new();
        let mut records = Vec::new();
        for _ in 0..18 {
            records.push(FeedbackRecord {
                feedback_id: new_id(),
                profile_id: "test".into(),
                query: "test".into(),
                fact_id: "f1".into(),
                feedback_type: "relevant".into(),
                dwell_time_ms: 100,
                timestamp: now_iso(),
            });
        }
        for _ in 0..5 {
            records.push(FeedbackRecord {
                feedback_id: new_id(),
                profile_id: "test".into(),
                query: "test".into(),
                fact_id: "f2".into(),
                feedback_type: "irrelevant".into(),
                dwell_time_ms: 50,
                timestamp: now_iso(),
            });
        }
        let result = learner.train(&records);
        assert!(!result.is_empty());
        // Good relevance (>50%) should keep default weights
        let w = &result["general"];
        assert!((w["semantic"] - 1.2).abs() < f64::EPSILON);
    }

    #[test]
    fn test_train_poor_relevance() {
        let mut learner = AdaptiveLearner::new();
        let mut records = Vec::new();
        for _ in 0..5 {
            records.push(FeedbackRecord {
                feedback_id: new_id(),
                profile_id: "test".into(),
                query: "test".into(),
                fact_id: "f1".into(),
                feedback_type: "relevant".into(),
                dwell_time_ms: 100,
                timestamp: now_iso(),
            });
        }
        for _ in 0..18 {
            records.push(FeedbackRecord {
                feedback_id: new_id(),
                profile_id: "test".into(),
                query: "test".into(),
                fact_id: "f2".into(),
                feedback_type: "irrelevant".into(),
                dwell_time_ms: 50,
                timestamp: now_iso(),
            });
        }
        let result = learner.train(&records);
        let w = &result["general"];
        // Poor relevance should boost BM25
        assert!((w["bm25"] - 1.5).abs() < f64::EPSILON);
    }

    #[test]
    fn test_baseline_no_adjustment() {
        let score = AdaptiveLearner::adjust_score(LearningPhase::Baseline, 0.8, 1.0, 5, 0.7);
        assert!((score - 0.8).abs() < f64::EPSILON);
    }

    #[test]
    fn test_heuristic_boosts() {
        let score = AdaptiveLearner::adjust_score(LearningPhase::Heuristic, 0.8, 1.0, 50, 0.7);
        assert!(score > 0.8);
    }

    #[test]
    fn test_get_weights_fallback() {
        let learner = AdaptiveLearner::new();
        let w = learner.get_weights("anything");
        assert_eq!(w, default_weights());
    }
}
