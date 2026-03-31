//! Beta-binomial Bayesian source quality scoring.
//!
//! Python source: learning/source_quality.py
//!
//! SourceQualityScorer -> class SourceQualityScorer
//! record_outcome()    -> SourceQualityScorer.record_outcome()
//! get_quality()       -> SourceQualityScorer.get_quality()
//! get_all_qualities() -> SourceQualityScorer.get_all_qualities()
//! get_detailed()      -> SourceQualityScorer.get_detailed()
//!
//! SYNC constants:
//!   DEFAULT_ALPHA = 1.0 (Laplace prior)
//!   DEFAULT_BETA = 1.0
//!   DEFAULT_QUALITY = 0.5
//!   quality = alpha / (alpha + beta)

use std::collections::HashMap;

use crate::storage::database::DatabaseManager;

/// SYNC: must match Python source_quality.py DEFAULT_ALPHA
const DEFAULT_ALPHA: f64 = 1.0;
/// SYNC: must match Python source_quality.py DEFAULT_BETA
const DEFAULT_BETA: f64 = 1.0;
/// SYNC: must match Python source_quality.py DEFAULT_QUALITY
const DEFAULT_QUALITY: f64 = 0.5;

/// Detailed quality information for a source.
#[derive(Debug, Clone, serde::Serialize)]
pub struct SourceDetail {
    pub source_id: String,
    pub alpha: f64,
    pub beta: f64,
    pub quality: f64,
    pub total_observations: i64,
}

/// Beta-binomial Bayesian source quality scorer.
///
/// Tracks per-source reliability using a beta-binomial model:
/// each source has alpha (positive) and beta (negative) parameters
/// initialized to the Laplace prior (1, 1). Quality = alpha / (alpha + beta).
///
/// Python source: learning/source_quality.py class SourceQualityScorer
pub struct SourceQualityScorer<'a> {
    db: &'a DatabaseManager,
}

impl<'a> SourceQualityScorer<'a> {
    pub fn new(db: &'a DatabaseManager) -> Self {
        Self { db }
    }

    /// Record a positive or negative outcome for a source.
    /// outcome must be "positive" or "negative".
    ///
    /// Python source: SourceQualityScorer.record_outcome()
    pub fn record_outcome(
        &self,
        profile_id: &str,
        source_id: &str,
        outcome: &str,
    ) -> anyhow::Result<()> {
        // Load current alpha/beta (or use defaults)
        let (mut alpha, mut beta) = match self.db.get_source_quality(profile_id, source_id)? {
            Some(sq) => (sq.alpha, sq.beta),
            None => (DEFAULT_ALPHA, DEFAULT_BETA),
        };
        match outcome {
            "positive" => alpha += 1.0,
            "negative" => beta += 1.0,
            _ => anyhow::bail!(
                "Invalid outcome: {}. Must be 'positive' or 'negative'",
                outcome
            ),
        }
        self.db
            .upsert_source_quality(profile_id, source_id, alpha, beta)?;
        Ok(())
    }

    /// Get quality score for a source. Returns DEFAULT_QUALITY (0.5) for unknown sources.
    ///
    /// SYNC: quality = alpha / (alpha + beta)
    ///
    /// Python source: SourceQualityScorer.get_quality()
    pub fn get_quality(&self, profile_id: &str, source_id: &str) -> anyhow::Result<f64> {
        match self.db.get_source_quality(profile_id, source_id)? {
            Some(sq) => Ok(sq.alpha / (sq.alpha + sq.beta)),
            None => Ok(DEFAULT_QUALITY),
        }
    }

    /// Get quality scores for all known sources.
    ///
    /// Python source: SourceQualityScorer.get_all_qualities()
    pub fn get_all_qualities(&self, profile_id: &str) -> anyhow::Result<HashMap<String, f64>> {
        let sources = self.db.get_all_source_qualities(profile_id)?;
        Ok(sources
            .into_iter()
            .map(|sq| {
                let quality = sq.alpha / (sq.alpha + sq.beta);
                (sq.source_id, quality)
            })
            .collect())
    }

    /// Get detailed quality information for a source.
    ///
    /// Python source: SourceQualityScorer.get_detailed()
    pub fn get_detailed(
        &self,
        profile_id: &str,
        source_id: &str,
    ) -> anyhow::Result<SourceDetail> {
        match self.db.get_source_quality(profile_id, source_id)? {
            Some(sq) => {
                let quality = sq.alpha / (sq.alpha + sq.beta);
                let total = (sq.alpha - DEFAULT_ALPHA + sq.beta - DEFAULT_BETA) as i64;
                Ok(SourceDetail {
                    source_id: source_id.to_string(),
                    alpha: sq.alpha,
                    beta: sq.beta,
                    quality,
                    total_observations: total,
                })
            }
            None => Ok(SourceDetail {
                source_id: source_id.to_string(),
                alpha: DEFAULT_ALPHA,
                beta: DEFAULT_BETA,
                quality: DEFAULT_QUALITY,
                total_observations: 0,
            }),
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
    fn test_unknown_source_default() {
        let db = test_db();
        let scorer = SourceQualityScorer::new(&db);
        let quality = scorer.get_quality("default", "unknown_source").unwrap();
        assert!((quality - 0.5).abs() < f64::EPSILON);
    }

    #[test]
    fn test_positive_outcome() {
        let db = test_db();
        let scorer = SourceQualityScorer::new(&db);
        scorer
            .record_outcome("default", "agent1", "positive")
            .unwrap();
        let quality = scorer.get_quality("default", "agent1").unwrap();
        // alpha=2.0, beta=1.0 -> 2/3 = 0.6667
        assert!(quality > 0.5);
        assert!((quality - 2.0 / 3.0).abs() < 1e-6);
    }

    #[test]
    fn test_negative_outcome() {
        let db = test_db();
        let scorer = SourceQualityScorer::new(&db);
        scorer
            .record_outcome("default", "agent1", "negative")
            .unwrap();
        let quality = scorer.get_quality("default", "agent1").unwrap();
        // alpha=1.0, beta=2.0 -> 1/3 = 0.3333
        assert!(quality < 0.5);
        assert!((quality - 1.0 / 3.0).abs() < 1e-6);
    }

    #[test]
    fn test_bayesian_convergence() {
        let db = test_db();
        let scorer = SourceQualityScorer::new(&db);
        // Record 100 positive outcomes
        for _ in 0..100 {
            scorer
                .record_outcome("default", "reliable_source", "positive")
                .unwrap();
        }
        let quality = scorer.get_quality("default", "reliable_source").unwrap();
        // alpha=101, beta=1 -> 101/102 ~ 0.99
        assert!(quality > 0.99);
    }

    #[test]
    fn test_detailed_info() {
        let db = test_db();
        let scorer = SourceQualityScorer::new(&db);
        scorer
            .record_outcome("default", "agent1", "positive")
            .unwrap();
        scorer
            .record_outcome("default", "agent1", "positive")
            .unwrap();
        scorer
            .record_outcome("default", "agent1", "negative")
            .unwrap();

        let detail = scorer.get_detailed("default", "agent1").unwrap();
        assert_eq!(detail.source_id, "agent1");
        assert!((detail.alpha - 3.0).abs() < f64::EPSILON);
        assert!((detail.beta - 2.0).abs() < f64::EPSILON);
        assert!((detail.quality - 3.0 / 5.0).abs() < 1e-6);
        assert_eq!(detail.total_observations, 3);
    }

    #[test]
    fn test_all_qualities() {
        let db = test_db();
        let scorer = SourceQualityScorer::new(&db);
        scorer
            .record_outcome("default", "agent1", "positive")
            .unwrap();
        scorer
            .record_outcome("default", "agent2", "negative")
            .unwrap();

        let all = scorer.get_all_qualities("default").unwrap();
        assert_eq!(all.len(), 2);
        // agent1: alpha=2, beta=1 -> 2/3
        assert!((all["agent1"] - 2.0 / 3.0).abs() < 1e-6);
        // agent2: alpha=1, beta=2 -> 1/3
        assert!((all["agent2"] - 1.0 / 3.0).abs() < 1e-6);
    }

    #[test]
    fn test_invalid_outcome() {
        let db = test_db();
        let scorer = SourceQualityScorer::new(&db);
        let result = scorer.record_outcome("default", "agent1", "neutral");
        assert!(result.is_err());
        let err_msg = result.unwrap_err().to_string();
        assert!(err_msg.contains("Invalid outcome"));
        assert!(err_msg.contains("neutral"));
    }
}
