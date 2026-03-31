//! 3-phase adaptive ranker.
//!
//! Python source: learning/ranker.py
//!
//! AdaptiveRanker -> class AdaptiveRanker
//! rerank()       -> AdaptiveRanker.rerank()
//! train()        -> AdaptiveRanker.train()
//!
//! SYNC constants:
//!   PHASE_2_THRESHOLD = 50
//!   PHASE_3_THRESHOLD = 200
//!   LightGBM params: objective=binary, metric=binary_logloss,
//!                    num_leaves=15, learning_rate=0.1

use super::adaptive::LearningPhase;
use super::features::{QueryContext, ResultContext};
#[cfg(feature = "ml")]
use super::features::{FeatureExtractor, FeatureVector};

/// Result after reranking.
///
/// Python source: RankedResult in ranker.py
#[derive(Debug, Clone)]
pub struct RankedResult {
    pub fact_id: String,
    pub original_score: f64,
    pub reranked_score: f64,
}

/// The adaptive ranker with 3-phase dispatch.
///
/// Phase 1 (Baseline): passthrough - uses cross_encoder_score or rrf_score.
/// Phase 2 (Heuristic): applies recency, access frequency, and trust boosts.
/// Phase 3 (Learned): ML prediction via LightGBM, falls back to Phase 2.
///
/// Python source: class AdaptiveRanker (learning/ranker.py)
pub struct AdaptiveRanker {
    signal_count: usize,
    #[cfg(feature = "ml")]
    model: Option<lightgbm::Booster>,
}

impl AdaptiveRanker {
    /// Create a new ranker with signal count and optional serialized model state.
    ///
    /// Without the `ml` feature, the model is always None.
    /// With the `ml` feature, attempts to deserialize `model_state` via `Booster::from_string()`.
    pub fn new(signal_count: usize, _model_state: Option<&[u8]>) -> Self {
        Self {
            signal_count,
            #[cfg(feature = "ml")]
            model: _model_state.and_then(|bytes| {
                std::str::from_utf8(bytes)
                    .ok()
                    .and_then(|s| lightgbm::Booster::from_string(s).ok())
            }),
        }
    }

    /// Rerank results based on current phase.
    ///
    /// Python source: AdaptiveRanker.rerank()
    pub fn rerank(
        &self,
        results: &[ResultContext],
        query_ctx: &QueryContext,
    ) -> Vec<RankedResult> {
        let phase = LearningPhase::from_signal_count(self.signal_count);
        match phase {
            LearningPhase::Baseline => self.phase1_passthrough(results),
            LearningPhase::Heuristic => self.phase2_heuristic(results, query_ctx),
            LearningPhase::Learned => self.phase3_ml(results, query_ctx),
        }
    }

    /// Phase 1: pass through cross_encoder_score (or rrf_score as fallback).
    fn phase1_passthrough(&self, results: &[ResultContext]) -> Vec<RankedResult> {
        let mut ranked: Vec<RankedResult> = results
            .iter()
            .map(|r| {
                let score = if r.cross_encoder_score > 0.0 {
                    r.cross_encoder_score
                } else {
                    r.rrf_score
                };
                RankedResult {
                    fact_id: r.fact_id.clone(),
                    original_score: r.rrf_score,
                    reranked_score: score,
                }
            })
            .collect();
        ranked.sort_by(|a, b| {
            b.reranked_score
                .partial_cmp(&a.reranked_score)
                .unwrap_or(std::cmp::Ordering::Equal)
        });
        ranked
    }

    /// Phase 2: heuristic boosts (recency, access frequency, trust).
    fn phase2_heuristic(
        &self,
        results: &[ResultContext],
        _query_ctx: &QueryContext,
    ) -> Vec<RankedResult> {
        let mut ranked: Vec<RankedResult> = results
            .iter()
            .map(|r| {
                let base = if r.cross_encoder_score > 0.0 {
                    r.cross_encoder_score
                } else {
                    r.rrf_score
                };
                // Recency boost: 20% boost decaying over 7 days
                let recency_boost = 0.2 * (-r.fact_age_days / 7.0).exp();
                // Access frequency: 10% boost scaled by log(access_count+1)
                let access_boost = 0.1 * (r.access_count + 1.0).ln() / 5.0_f64.ln();
                // Trust: scale 0.8-1.2 based on trust score
                let trust_factor = 0.8 + 0.4 * r.fact_trust_score;
                let score = base * (1.0 + recency_boost + access_boost) * trust_factor;
                RankedResult {
                    fact_id: r.fact_id.clone(),
                    original_score: r.rrf_score,
                    reranked_score: score,
                }
            })
            .collect();
        ranked.sort_by(|a, b| {
            b.reranked_score
                .partial_cmp(&a.reranked_score)
                .unwrap_or(std::cmp::Ordering::Equal)
        });
        ranked
    }

    /// Phase 3: ML prediction (LightGBM) or fallback to Phase 2.
    fn phase3_ml(
        &self,
        results: &[ResultContext],
        query_ctx: &QueryContext,
    ) -> Vec<RankedResult> {
        #[cfg(feature = "ml")]
        {
            if let Some(ref model) = self.model {
                let features: Vec<FeatureVector> =
                    FeatureExtractor::extract_batch(results, query_ctx);
                let flat: Vec<f64> = features.iter().flat_map(|fv| fv.to_list()).collect();
                let n_rows = features.len();
                let n_cols = super::features::FEATURE_DIM;
                if let Ok(predictions) = model.predict(&flat, n_rows as i32, n_cols as i32) {
                    let mut ranked: Vec<RankedResult> = results
                        .iter()
                        .zip(predictions.iter())
                        .map(|(r, &pred)| RankedResult {
                            fact_id: r.fact_id.clone(),
                            original_score: r.rrf_score,
                            reranked_score: pred,
                        })
                        .collect();
                    ranked.sort_by(|a, b| {
                        b.reranked_score
                            .partial_cmp(&a.reranked_score)
                            .unwrap_or(std::cmp::Ordering::Equal)
                    });
                    return ranked;
                }
                // Prediction failed, fall through to phase 2
            }
        }
        // Fallback to phase 2 if no model or ml feature not enabled
        self.phase2_heuristic(results, query_ctx)
    }

    /// Train a new model from feature vectors. Only available with ml feature.
    ///
    /// LightGBM params: objective=binary, metric=binary_logloss,
    ///                  num_leaves=15, learning_rate=0.1
    #[cfg(feature = "ml")]
    pub fn train(&mut self, _training_data: &[FeatureVector]) -> anyhow::Result<()> {
        // Build Dataset from feature vectors, train with binary objective
        // LightGBM params: objective=binary, metric=binary_logloss, num_leaves=15, learning_rate=0.1
        todo!("LightGBM training")
    }

    /// Get serialized model state for persistence.
    pub fn get_model_state(&self) -> Option<Vec<u8>> {
        #[cfg(feature = "ml")]
        {
            return self
                .model
                .as_ref()
                .map(|m| m.save_string().unwrap_or_default().into_bytes());
        }
        #[cfg(not(feature = "ml"))]
        {
            None
        }
    }

    /// Get current learning phase.
    pub fn phase(&self) -> LearningPhase {
        LearningPhase::from_signal_count(self.signal_count)
    }

    /// Get signal count.
    pub fn signal_count(&self) -> usize {
        self.signal_count
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn make_result(fact_id: &str, rrf: f64, cross: f64) -> ResultContext {
        ResultContext {
            fact_id: fact_id.into(),
            rrf_score: rrf,
            cross_encoder_score: cross,
            ..Default::default()
        }
    }

    #[test]
    fn test_phase1_passthrough() {
        let ranker = AdaptiveRanker::new(0, None);
        assert_eq!(ranker.phase(), LearningPhase::Baseline);

        let results = vec![
            make_result("a", 0.3, 0.0),
            make_result("b", 0.8, 0.0),
            make_result("c", 0.5, 0.0),
        ];
        let query_ctx = QueryContext::default();
        let ranked = ranker.rerank(&results, &query_ctx);

        assert_eq!(ranked.len(), 3);
        // Should be sorted descending by score (rrf used since cross=0)
        assert_eq!(ranked[0].fact_id, "b");
        assert_eq!(ranked[1].fact_id, "c");
        assert_eq!(ranked[2].fact_id, "a");
        // Scores should pass through unchanged
        assert!((ranked[0].reranked_score - 0.8).abs() < 1e-6);
        assert!((ranked[0].original_score - 0.8).abs() < 1e-6);
    }

    #[test]
    fn test_phase1_prefers_cross_encoder() {
        let ranker = AdaptiveRanker::new(10, None);
        let results = vec![make_result("a", 0.3, 0.9)];
        let query_ctx = QueryContext::default();
        let ranked = ranker.rerank(&results, &query_ctx);

        // cross_encoder_score > 0, so it should be used
        assert!((ranked[0].reranked_score - 0.9).abs() < 1e-6);
        // original_score is always rrf
        assert!((ranked[0].original_score - 0.3).abs() < 1e-6);
    }

    #[test]
    fn test_phase2_heuristic_boosts() {
        let ranker = AdaptiveRanker::new(100, None);
        assert_eq!(ranker.phase(), LearningPhase::Heuristic);

        // A result with good recency, high access count, and high trust
        let results = vec![ResultContext {
            fact_id: "boosted".into(),
            rrf_score: 0.5,
            cross_encoder_score: 0.0,
            fact_age_days: 1.0,
            access_count: 10.0,
            fact_trust_score: 1.0,
            ..Default::default()
        }];
        let query_ctx = QueryContext::default();
        let ranked = ranker.rerank(&results, &query_ctx);

        // Recency boost: 0.2 * exp(-1/7) ~ 0.173
        // Access boost: 0.1 * ln(11) / ln(5) ~ 0.149
        // Trust factor: 0.8 + 0.4 * 1.0 = 1.2
        // Score should be > base * 1.0 (boosted)
        assert!(
            ranked[0].reranked_score > 0.5,
            "Expected boosted score > 0.5, got {}",
            ranked[0].reranked_score
        );
        // Verify trust factor is applied (score should be > base * 1.2 due to other boosts)
        assert!(
            ranked[0].reranked_score > 0.5 * 1.2,
            "Expected trust-boosted score > 0.6, got {}",
            ranked[0].reranked_score
        );
    }

    #[test]
    fn test_phase_dispatch() {
        // Phase 1: Baseline (0-49)
        let r0 = AdaptiveRanker::new(0, None);
        assert_eq!(r0.phase(), LearningPhase::Baseline);

        let r49 = AdaptiveRanker::new(49, None);
        assert_eq!(r49.phase(), LearningPhase::Baseline);

        // Phase 2: Heuristic (50-199)
        let r50 = AdaptiveRanker::new(50, None);
        assert_eq!(r50.phase(), LearningPhase::Heuristic);

        let r199 = AdaptiveRanker::new(199, None);
        assert_eq!(r199.phase(), LearningPhase::Heuristic);

        // Phase 3: Learned (200+)
        let r200 = AdaptiveRanker::new(200, None);
        assert_eq!(r200.phase(), LearningPhase::Learned);

        let r1000 = AdaptiveRanker::new(1000, None);
        assert_eq!(r1000.phase(), LearningPhase::Learned);
    }

    #[test]
    fn test_model_state_none_without_ml() {
        let ranker = AdaptiveRanker::new(300, None);
        // Without ml feature or without a loaded model, state is None
        assert!(ranker.get_model_state().is_none());
    }

    #[test]
    fn test_rerank_sorts_descending() {
        let ranker = AdaptiveRanker::new(0, None);
        let results = vec![
            make_result("low", 0.1, 0.0),
            make_result("high", 0.9, 0.0),
            make_result("mid", 0.5, 0.0),
            make_result("mid2", 0.5, 0.0),
        ];
        let query_ctx = QueryContext::default();
        let ranked = ranker.rerank(&results, &query_ctx);

        for i in 0..ranked.len() - 1 {
            assert!(
                ranked[i].reranked_score >= ranked[i + 1].reranked_score,
                "Results not sorted descending at index {}: {} < {}",
                i,
                ranked[i].reranked_score,
                ranked[i + 1].reranked_score,
            );
        }
        assert_eq!(ranked[0].fact_id, "high");
        assert_eq!(ranked[ranked.len() - 1].fact_id, "low");
    }

    #[test]
    fn test_phase3_falls_back_to_phase2() {
        // Phase 3 without ml feature or model should fall back to phase 2 heuristic
        let ranker = AdaptiveRanker::new(500, None);
        assert_eq!(ranker.phase(), LearningPhase::Learned);

        let results = vec![ResultContext {
            fact_id: "f1".into(),
            rrf_score: 0.5,
            fact_age_days: 1.0,
            access_count: 5.0,
            fact_trust_score: 0.8,
            ..Default::default()
        }];
        let query_ctx = QueryContext::default();
        let ranked = ranker.rerank(&results, &query_ctx);

        // Should still produce results (fell back to phase 2)
        assert_eq!(ranked.len(), 1);
        assert_eq!(ranked[0].fact_id, "f1");
        // Phase 2 applies boosts, so score should differ from raw rrf
        assert!(
            (ranked[0].reranked_score - 0.5).abs() > 1e-6,
            "Expected boosted score, got raw passthrough"
        );
    }

    #[test]
    fn test_signal_count() {
        let ranker = AdaptiveRanker::new(42, None);
        assert_eq!(ranker.signal_count(), 42);
    }

    #[test]
    fn test_empty_results() {
        let ranker = AdaptiveRanker::new(0, None);
        let ranked = ranker.rerank(&[], &QueryContext::default());
        assert!(ranked.is_empty());
    }
}
