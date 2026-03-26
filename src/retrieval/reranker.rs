//! Cross-Encoder Reranker (Stub)
//!
//! Defines the trait for reranking and a stub implementation that
//! returns candidates in their original order.
//! TODO: ONNX integration for real cross-encoder reranking in Wave 3.

use crate::models::AtomicFact;

// ---------------------------------------------------------------------------
// Reranker trait
// ---------------------------------------------------------------------------

/// Trait for cross-encoder reranking of (query, fact) pairs.
pub trait Reranker {
    /// Rerank candidates by relevance to the query.
    ///
    /// Returns (AtomicFact, cross_encoder_score) sorted descending.
    fn rerank(
        &self,
        query: &str,
        candidates: &[(AtomicFact, f64)],
        top_k: usize,
    ) -> Vec<(AtomicFact, f64)>;

    /// Whether the reranker is loaded and ready.
    fn is_available(&self) -> bool;
}

// ---------------------------------------------------------------------------
// StubReranker
// ---------------------------------------------------------------------------

/// Stub reranker that returns candidates in their original score order.
/// Placeholder until ONNX cross-encoder integration (Wave 3).
pub struct StubReranker;

impl StubReranker {
    pub fn new() -> Self {
        Self
    }
}

impl Reranker for StubReranker {
    fn rerank(
        &self,
        _query: &str,
        candidates: &[(AtomicFact, f64)],
        top_k: usize,
    ) -> Vec<(AtomicFact, f64)> {
        let mut sorted: Vec<(AtomicFact, f64)> = candidates.to_vec();
        sorted.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
        sorted.truncate(top_k);
        sorted
    }

    fn is_available(&self) -> bool {
        false
    }
}

// TODO: Wave 3 - OnnxReranker
// pub struct OnnxReranker { ... }
// Uses ort crate to load a cross-encoder ONNX model (e.g., BAAI/bge-reranker-v2-m3)
// and score (query, document) pairs in a single forward pass.

#[cfg(test)]
mod tests {
    use super::*;
    use crate::models::AtomicFact;

    fn make_fact(id: &str, content: &str) -> AtomicFact {
        AtomicFact {
            fact_id: id.into(),
            content: content.into(),
            ..default_fact()
        }
    }

    fn default_fact() -> AtomicFact {
        AtomicFact {
            fact_id: String::new(),
            memory_id: String::new(),
            profile_id: "default".into(),
            content: String::new(),
            fact_type: crate::models::FactType::Semantic,
            entities: Vec::new(),
            canonical_entities: Vec::new(),
            observation_date: None,
            referenced_date: None,
            interval_start: None,
            interval_end: None,
            confidence: 1.0,
            importance: 0.5,
            evidence_count: 1,
            access_count: 0,
            source_turn_ids: Vec::new(),
            session_id: String::new(),
            embedding: None,
            fisher_mean: None,
            fisher_variance: None,
            lifecycle: crate::models::MemoryLifecycle::Active,
            langevin_position: None,
            emotional_valence: 0.0,
            emotional_arousal: 0.0,
            signal_type: crate::models::SignalType::Factual,
            created_at: String::new(),
        }
    }

    #[test]
    fn test_stub_preserves_order() {
        let reranker = StubReranker::new();
        let candidates = vec![
            (make_fact("f1", "Alice likes chocolate"), 0.9),
            (make_fact("f2", "Bob likes vanilla"), 0.5),
        ];
        let results = reranker.rerank("chocolate", &candidates, 10);
        assert_eq!(results.len(), 2);
        assert_eq!(results[0].0.fact_id, "f1");
        assert!(results[0].1 > results[1].1);
    }

    #[test]
    fn test_stub_not_available() {
        let reranker = StubReranker::new();
        assert!(!reranker.is_available());
    }
}
