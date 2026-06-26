//! Hopfield Associative Memory (6th retrieval channel).
//!
//! Python source: retrieval/hopfield_channel.py (commit 402e6f0, v3.3.0)
//!
//! Modern Continuous Hopfield Network retrieval channel based on
//! Ramsauer et al. (2020): "Hopfield Networks is All You Need".
//!
//! The Hopfield channel excels at pattern completion for vague/noisy queries.
//! It operates on the same embedding space as the semantic channel but uses
//! an energy-based attention mechanism instead of cosine similarity.
//!
//! Function mapping:
//!   HopfieldChannel::search()              -> search()
//!   HopfieldChannel::search_full_matrix()  -> _search_full_matrix()
//!   HopfieldChannel::build_memory_matrix() -> _get_memory_matrix() (no caching)
//!
//! Routing (per Python LLD Section 2.2):
//!   n > skip_threshold (100K): return [] immediately
//!   n > prefilter_threshold (10K): skip (no ANN index in Rust yet)
//!   n <= prefilter_threshold: full matrix Hopfield

use crate::math::hopfield::{HopfieldConfig, ModernHopfieldNetwork};
use crate::models::AtomicFact;

/// Hopfield retrieval channel. Stateless - matrix is built per search call.
pub struct HopfieldChannel {
    network: ModernHopfieldNetwork,
    config: HopfieldConfig,
}

impl HopfieldChannel {
    pub fn new(config: HopfieldConfig) -> Self {
        let network = ModernHopfieldNetwork::new(config.clone());
        Self { network, config }
    }

    /// Search facts using Hopfield associative retrieval.
    ///
    /// Returns (fact_id, score) pairs sorted by score descending.
    /// Returns empty on any error (HR-06).
    pub fn search(
        &self,
        query_embedding: &[f32],
        facts: &[AtomicFact],
        top_k: usize,
    ) -> Vec<(String, f64)> {
        if !self.config.enabled {
            return vec![];
        }

        if query_embedding.len() != self.config.dimension {
            return vec![];
        }

        // Build memory matrix from facts with valid embeddings
        let (matrix, fact_ids) = self.build_memory_matrix(facts);
        if matrix.is_empty() {
            return vec![];
        }

        // Routing by size
        if fact_ids.len() > self.config.skip_threshold {
            return vec![];
        }

        if fact_ids.len() > self.config.prefilter_threshold {
            // No ANN index in Rust yet - skip for large stores
            return vec![];
        }

        self.search_full_matrix(query_embedding, &matrix, &fact_ids, top_k)
    }

    /// Full matrix Hopfield retrieval for stores <= prefilter_threshold.
    ///
    /// Algorithm (Python LLD Section 2.2):
    /// 1. Compute Hopfield attention weights
    /// 2. Compute retrieved (completed) pattern via weighted sum
    /// 3. Normalize retrieved pattern
    /// 4. Score all stored patterns against the completed pattern
    /// 5. Return top-K by similarity
    fn search_full_matrix(
        &self,
        query: &[f32],
        memory_matrix: &[Vec<f32>],
        fact_ids: &[String],
        top_k: usize,
    ) -> Vec<(String, f64)> {
        // Step 1: Hopfield attention
        let attention = self.network.attention_scores(query, memory_matrix);

        // Step 2: Pattern completion - X^T @ attention
        let d = self.config.dimension;
        let mut retrieved = vec![0.0f64; d];
        for (row, &a) in memory_matrix.iter().zip(&attention) {
            for (j, &val) in row.iter().enumerate() {
                retrieved[j] += val as f64 * a as f64;
            }
        }

        // Step 3: Normalize
        let norm: f64 = retrieved.iter().map(|&x| x * x).sum::<f64>().sqrt();
        if norm > 1e-8 {
            for x in retrieved.iter_mut() {
                *x /= norm;
            }
        }

        // Step 4: Similarity to all patterns
        let similarities: Vec<f64> = memory_matrix
            .iter()
            .map(|row| {
                row.iter()
                    .zip(&retrieved)
                    .map(|(&a, &b)| a as f64 * b)
                    .sum()
            })
            .collect();

        // Step 5: Top-K selection
        let mut indexed: Vec<(usize, f64)> = similarities
            .iter()
            .enumerate()
            .filter(|(_, s)| **s > 0.0)
            .map(|(i, &s)| (i, s))
            .collect();
        indexed.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
        indexed.truncate(top_k);

        indexed
            .into_iter()
            .map(|(i, score)| (fact_ids[i].clone(), score))
            .collect()
    }

    /// Build L2-normalized memory matrix from facts with valid embeddings.
    fn build_memory_matrix(&self, facts: &[AtomicFact]) -> (Vec<Vec<f32>>, Vec<String>) {
        let d = self.config.dimension;
        let mut matrix = Vec::new();
        let mut ids = Vec::new();

        for fact in facts {
            if let Some(ref emb) = fact.embedding {
                if emb.len() == d {
                    // HR-03: L2 normalize each row
                    let norm: f32 = emb.iter().map(|&x| x * x).sum::<f32>().sqrt();
                    if norm > 1e-8 {
                        let normalized: Vec<f32> = emb.iter().map(|&x| x / norm).collect();
                        matrix.push(normalized);
                        ids.push(fact.fact_id.clone());
                    }
                }
            }
        }

        (matrix, ids)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::models::{FactType, MemoryLifecycle, SignalType};

    fn make_fact_with_embedding(id: &str, embedding: Vec<f32>) -> AtomicFact {
        AtomicFact {
            fact_id: id.into(),
            content: format!("fact {id}"),
            profile_id: "default".into(),
            memory_id: String::new(),
            fact_type: FactType::Semantic,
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
            embedding: Some(embedding),
            fisher_mean: None,
            fisher_variance: None,
            lifecycle: MemoryLifecycle::Active,
            langevin_position: None,
            emotional_valence: 0.0,
            emotional_arousal: 0.0,
            signal_type: SignalType::Factual,
            created_at: crate::models::now_iso(),
        }
    }

    fn l2_normalize(v: &mut Vec<f32>) {
        let norm: f32 = v.iter().map(|&x| x * x).sum::<f32>().sqrt();
        if norm > 1e-8 {
            for x in v.iter_mut() {
                *x /= norm;
            }
        }
    }

    #[test]
    fn test_search_empty_facts() {
        let channel = HopfieldChannel::new(HopfieldConfig {
            dimension: 4,
            ..Default::default()
        });
        let results = channel.search(&[1.0, 0.0, 0.0, 0.0], &[], 5);
        assert!(results.is_empty());
    }

    #[test]
    fn test_search_disabled() {
        let channel = HopfieldChannel::new(HopfieldConfig {
            dimension: 4,
            enabled: false,
            ..Default::default()
        });
        let mut emb = vec![1.0, 0.0, 0.0, 0.0];
        l2_normalize(&mut emb);
        let facts = vec![make_fact_with_embedding("f1", emb)];
        let results = channel.search(&[1.0, 0.0, 0.0, 0.0], &facts, 5);
        assert!(results.is_empty());
    }

    #[test]
    fn test_search_dimension_mismatch() {
        let channel = HopfieldChannel::new(HopfieldConfig {
            dimension: 4,
            ..Default::default()
        });
        let mut emb = vec![1.0, 0.0, 0.0, 0.0];
        l2_normalize(&mut emb);
        let facts = vec![make_fact_with_embedding("f1", emb)];
        let results = channel.search(&[1.0, 0.0], &facts, 5);
        assert!(results.is_empty());
    }

    #[test]
    fn test_search_returns_matching() {
        let channel = HopfieldChannel::new(HopfieldConfig {
            dimension: 4,
            ..Default::default()
        });

        let mut e1 = vec![1.0, 0.0, 0.0, 0.0];
        let mut e2 = vec![0.0, 1.0, 0.0, 0.0];
        let mut e3 = vec![0.0, 0.0, 1.0, 0.0];
        l2_normalize(&mut e1);
        l2_normalize(&mut e2);
        l2_normalize(&mut e3);

        let facts = vec![
            make_fact_with_embedding("f1", e1),
            make_fact_with_embedding("f2", e2),
            make_fact_with_embedding("f3", e3),
        ];

        let query = vec![0.9, 0.1, 0.0, 0.0];
        let results = channel.search(&query, &facts, 5);
        assert!(!results.is_empty());
        assert_eq!(results[0].0, "f1", "closest fact should rank first");
    }

    #[test]
    fn test_search_respects_top_k() {
        let channel = HopfieldChannel::new(HopfieldConfig {
            dimension: 4,
            ..Default::default()
        });

        let facts: Vec<AtomicFact> = (0..10)
            .map(|i| {
                let mut emb = vec![0.0; 4];
                emb[i % 4] = 1.0;
                emb[(i + 1) % 4] = 0.1 * i as f32;
                l2_normalize(&mut emb);
                make_fact_with_embedding(&format!("f{i}"), emb)
            })
            .collect();

        let results = channel.search(&[1.0, 0.0, 0.0, 0.0], &facts, 3);
        assert!(results.len() <= 3);
    }

    #[test]
    fn test_search_skips_facts_without_embeddings() {
        let channel = HopfieldChannel::new(HopfieldConfig {
            dimension: 4,
            ..Default::default()
        });

        let with_emb = make_fact_with_embedding("f1", vec![1.0, 0.0, 0.0, 0.0]);
        let mut without_emb = make_fact_with_embedding("f2", vec![0.0, 1.0, 0.0, 0.0]);
        without_emb.embedding = None;

        let facts = vec![with_emb, without_emb];
        let results = channel.search(&[1.0, 0.0, 0.0, 0.0], &facts, 5);
        assert_eq!(results.len(), 1);
        assert_eq!(results[0].0, "f1");
    }

    #[test]
    fn test_search_scores_sorted_descending() {
        let channel = HopfieldChannel::new(HopfieldConfig {
            dimension: 4,
            ..Default::default()
        });

        let mut e1 = vec![1.0, 0.0, 0.0, 0.0];
        let mut e2 = vec![0.5, 0.5, 0.0, 0.0];
        let mut e3 = vec![0.0, 0.0, 1.0, 0.0];
        l2_normalize(&mut e1);
        l2_normalize(&mut e2);
        l2_normalize(&mut e3);

        let facts = vec![
            make_fact_with_embedding("f1", e1),
            make_fact_with_embedding("f2", e2),
            make_fact_with_embedding("f3", e3),
        ];

        let results = channel.search(&[1.0, 0.0, 0.0, 0.0], &facts, 5);
        for w in results.windows(2) {
            assert!(
                w[0].1 >= w[1].1,
                "results should be sorted descending by score"
            );
        }
    }
}
