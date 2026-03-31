//! Feature extraction for ML ranking model.
//!
//! Python source: learning/features.py
//!
//! FeatureVector    -> @dataclass FeatureVector
//! FeatureExtractor -> class FeatureExtractor
//! extract()        -> FeatureExtractor.extract()
//! extract_batch()  -> FeatureExtractor.extract_batch()
//!
//! SYNC constants:
//!   FEATURE_DIM = 20
//!   FEATURE_NAMES array (order matters for model compatibility)

use std::collections::HashMap;

/// SYNC: must match Python features.py FEATURE_DIM
pub const FEATURE_DIM: usize = 20;

/// SYNC: must match Python features.py FEATURE_NAMES (order matters for LightGBM)
pub const FEATURE_NAMES: [&str; FEATURE_DIM] = [
    // Channel scores (4)
    "semantic_score",
    "bm25_score",
    "entity_score",
    "temporal_score",
    // Fusion (2)
    "rrf_rank",
    "rrf_score",
    // Reranker (1)
    "cross_encoder_score",
    // Math layers (3)
    "fisher_distance",
    "fisher_confidence",
    "sheaf_consistent",
    // Query features (4)
    "query_type_sh",   // one-hot: single-hop
    "query_type_mh",   // one-hot: multi-hop
    "query_type_temp", // one-hot: temporal
    "query_type_od",   // one-hot: open-domain
    // Memory metadata (4)
    "fact_age_days",
    "access_count",
    "fact_trust_score",
    "fact_confidence",
    // User/profile (2)
    "profile_recall_count",
    "topic_affinity",
];

/// Immutable feature vector for a single (query, fact) pair.
///
/// Python source: @dataclass FeatureVector (frozen=True)
#[derive(Debug, Clone, serde::Serialize)]
pub struct FeatureVector {
    pub fact_id: String,
    pub query_id: String,
    pub features: HashMap<String, f64>,
    /// None = unlabeled (inference), Some(f64) = labeled (training)
    pub label: Option<f64>,
}

impl FeatureVector {
    /// Convert to ordered list matching FEATURE_NAMES for LightGBM input.
    ///
    /// Python source: FeatureVector.to_list()
    pub fn to_list(&self) -> Vec<f64> {
        FEATURE_NAMES
            .iter()
            .map(|name| self.features.get(*name).copied().unwrap_or(0.0))
            .collect()
    }
}

/// Context about the query for feature extraction.
///
/// Python source: query_context dict parameter
#[derive(Debug, Clone, Default)]
pub struct QueryContext {
    pub query_type: String,
    pub profile_recall_count: i64,
    pub topic_affinity: f64,
}

/// Context about a retrieval result for feature extraction.
///
/// Python source: result dict parameter (channel_scores + fact metadata)
#[derive(Debug, Clone, Default)]
pub struct ResultContext {
    pub fact_id: String,
    // Channel scores (4)
    pub semantic_score: f64,
    pub bm25_score: f64,
    pub entity_score: f64,
    pub temporal_score: f64,
    // Fusion (2)
    pub rrf_rank: f64,
    pub rrf_score: f64,
    // Reranker (1)
    pub cross_encoder_score: f64,
    // Math layers (3)
    pub fisher_distance: f64,
    pub fisher_confidence: f64,
    pub sheaf_consistent: f64,
    // Memory metadata (4)
    pub fact_age_days: f64,
    pub access_count: f64,
    pub fact_trust_score: f64,
    pub fact_confidence: f64,
    // User/profile (1 - topic_affinity lives on ResultContext like Python's result dict)
    pub topic_affinity: f64,
}

/// Extracts feature vectors from retrieval results for LightGBM ranking.
///
/// Python source: class FeatureExtractor
pub struct FeatureExtractor;

impl FeatureExtractor {
    /// Extract a feature vector for a single result.
    ///
    /// Python source: FeatureExtractor.extract()
    pub fn extract(result: &ResultContext, query_ctx: &QueryContext) -> FeatureVector {
        let mut features = HashMap::with_capacity(FEATURE_DIM);

        // Channel scores (4)
        features.insert("semantic_score".into(), result.semantic_score);
        features.insert("bm25_score".into(), result.bm25_score);
        features.insert("entity_score".into(), result.entity_score);
        features.insert("temporal_score".into(), result.temporal_score);

        // Fusion (2)
        features.insert("rrf_rank".into(), result.rrf_rank);
        features.insert("rrf_score".into(), result.rrf_score);

        // Reranker (1)
        features.insert("cross_encoder_score".into(), result.cross_encoder_score);

        // Math layers (3)
        features.insert("fisher_distance".into(), result.fisher_distance);
        features.insert("fisher_confidence".into(), result.fisher_confidence);
        features.insert("sheaf_consistent".into(), result.sheaf_consistent);

        // Query type one-hot (4)
        // Python: "open_domain" maps to query_type_od
        let qt = &query_ctx.query_type;
        features.insert(
            "query_type_sh".into(),
            if qt == "single_hop" { 1.0 } else { 0.0 },
        );
        features.insert(
            "query_type_mh".into(),
            if qt == "multi_hop" { 1.0 } else { 0.0 },
        );
        features.insert(
            "query_type_temp".into(),
            if qt == "temporal" { 1.0 } else { 0.0 },
        );
        features.insert(
            "query_type_od".into(),
            if qt == "open_domain" { 1.0 } else { 0.0 },
        );

        // Memory metadata (4)
        features.insert("fact_age_days".into(), result.fact_age_days);
        features.insert("access_count".into(), result.access_count);
        features.insert("fact_trust_score".into(), result.fact_trust_score);
        features.insert("fact_confidence".into(), result.fact_confidence);

        // User/profile (2)
        features.insert(
            "profile_recall_count".into(),
            query_ctx.profile_recall_count as f64,
        );
        features.insert("topic_affinity".into(), result.topic_affinity);

        FeatureVector {
            fact_id: result.fact_id.clone(),
            query_id: String::new(),
            features,
            label: None,
        }
    }

    /// Extract feature vectors for a batch of results.
    ///
    /// Python source: FeatureExtractor.extract_batch()
    pub fn extract_batch(
        results: &[ResultContext],
        query_ctx: &QueryContext,
    ) -> Vec<FeatureVector> {
        results.iter().map(|r| Self::extract(r, query_ctx)).collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_feature_dim() {
        assert_eq!(FEATURE_NAMES.len(), FEATURE_DIM);
    }

    #[test]
    fn test_extract_produces_all_features() {
        let result = ResultContext {
            fact_id: "f1".into(),
            semantic_score: 0.9,
            bm25_score: 0.5,
            ..Default::default()
        };
        let ctx = QueryContext {
            query_type: "single_hop".into(),
            profile_recall_count: 42,
            ..Default::default()
        };
        let fv = FeatureExtractor::extract(&result, &ctx);
        assert_eq!(fv.features.len(), FEATURE_DIM);
        assert!((fv.features["semantic_score"] - 0.9).abs() < 1e-6);
        assert!((fv.features["query_type_sh"] - 1.0).abs() < 1e-6);
        assert!(fv.features["query_type_mh"].abs() < 1e-6);
        assert!((fv.features["profile_recall_count"] - 42.0).abs() < 1e-6);
    }

    #[test]
    fn test_to_list_order() {
        let result = ResultContext {
            fact_id: "f1".into(),
            semantic_score: 0.9,
            bm25_score: 0.5,
            ..Default::default()
        };
        let ctx = QueryContext::default();
        let fv = FeatureExtractor::extract(&result, &ctx);
        let list = fv.to_list();
        assert_eq!(list.len(), FEATURE_DIM);
        // semantic_score is first in FEATURE_NAMES
        assert!((list[0] - 0.9).abs() < 1e-6);
        // bm25_score is second
        assert!((list[1] - 0.5).abs() < 1e-6);
    }

    #[test]
    fn test_extract_batch() {
        let results = vec![
            ResultContext {
                fact_id: "f1".into(),
                ..Default::default()
            },
            ResultContext {
                fact_id: "f2".into(),
                ..Default::default()
            },
        ];
        let ctx = QueryContext::default();
        let batch = FeatureExtractor::extract_batch(&results, &ctx);
        assert_eq!(batch.len(), 2);
        assert_eq!(batch[0].fact_id, "f1");
        assert_eq!(batch[1].fact_id, "f2");
    }

    #[test]
    fn test_open_domain_query_type() {
        let result = ResultContext {
            fact_id: "f1".into(),
            ..Default::default()
        };
        let ctx = QueryContext {
            query_type: "open_domain".into(),
            ..Default::default()
        };
        let fv = FeatureExtractor::extract(&result, &ctx);
        assert!((fv.features["query_type_od"] - 1.0).abs() < 1e-6);
        assert!(fv.features["query_type_sh"].abs() < 1e-6);
        assert!(fv.features["query_type_mh"].abs() < 1e-6);
        assert!(fv.features["query_type_temp"].abs() < 1e-6);
    }

    #[test]
    fn test_default_label_is_none() {
        let result = ResultContext::default();
        let ctx = QueryContext::default();
        let fv = FeatureExtractor::extract(&result, &ctx);
        assert!(fv.label.is_none());
    }
}
