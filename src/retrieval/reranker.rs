//! Cross-encoder reranking for retrieval result refinement.
//!
//! Python source: retrieval/reranker.py
//!
//! Reranker trait -> class CrossEncoderReranker (retrieval/reranker.py)
//!
//! Python uses sentence-transformers CrossEncoder with BAAI/bge-reranker-v2-m3.
//! Rust uses ONNX runtime (ort crate) for inference, validated in spikes/onnx_inference.rs.
//!
//! Key methods:
//!   rerank()       -> rerank() - batch score (query, document) pairs
//!   is_available() -> is_available property - whether model is loaded
//!
//! Graceful fallback: if model unavailable, returns candidates in original score order.
//!
//! Integration:
//!   Called from retrieval/engine.rs after RRF fusion.
//!   Blending formula: alpha * sigmoid(CE_score) + (1-alpha) * rrf_score (alpha=0.75)

use std::path::{Path, PathBuf};
use std::sync::OnceLock;
use tracing::{debug, info, warn};

use crate::models::AtomicFact;

/// SYNC: must match model used in Python retrieval/reranker.py
const DEFAULT_MODEL_NAME: &str = "BAAI/bge-reranker-v2-m3";

/// SYNC: must match alpha in Python retrieval/engine.py _apply_reranker()
pub const RERANK_BLEND_ALPHA: f64 = 0.75;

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

// ---------------------------------------------------------------------------
// OnnxReranker
// ---------------------------------------------------------------------------

/// Cross-encoder reranker using ONNX runtime.
///
/// Python source: CrossEncoderReranker in retrieval/reranker.py
///
/// Loads BAAI/bge-reranker-v2-m3 ONNX model on first use (thread-safe via OnceLock).
/// Falls back to StubReranker behavior if model files are not found.
pub struct OnnxReranker {
    model_dir: PathBuf,
    session: OnceLock<Option<std::sync::Mutex<OnnxSession>>>,
}

struct OnnxSession {
    session: ort::session::Session,
    tokenizer: tokenizers::Tokenizer,
}

impl OnnxReranker {
    /// Create a new OnnxReranker pointing to a model directory.
    ///
    /// The directory should contain `model.onnx` and `tokenizer.json`.
    /// Model is loaded lazily on first `rerank()` or `is_available()` call.
    pub fn new(model_dir: impl AsRef<Path>) -> Self {
        Self {
            model_dir: model_dir.as_ref().to_path_buf(),
            session: OnceLock::new(),
        }
    }

    /// Create from default model location (~/.slmrs/models/bge-reranker-v2-m3/).
    pub fn from_default() -> Self {
        let model_dir = crate::config::default_base_dir()
            .join("models")
            .join("bge-reranker-v2-m3");
        Self::new(model_dir)
    }

    /// Create from a config model name, resolving to ~/.slmrs/models/<name>/.
    pub fn from_config(model_name: &str) -> Self {
        // Strip org prefix if present (e.g., "BAAI/bge-reranker-v2-m3" -> "bge-reranker-v2-m3")
        let dir_name = model_name.split('/').last().unwrap_or(model_name);
        let model_dir = crate::config::default_base_dir()
            .join("models")
            .join(dir_name);
        Self::new(model_dir)
    }

    fn ensure_loaded(&self) -> &Option<std::sync::Mutex<OnnxSession>> {
        self.session.get_or_init(|| {
            let model_path = self.model_dir.join("model.onnx");
            let tokenizer_path = self.model_dir.join("tokenizer.json");

            if !model_path.exists() {
                debug!(
                    "Cross-encoder model not found at {}. Reranking disabled.",
                    model_path.display()
                );
                return None;
            }

            if !tokenizer_path.exists() {
                debug!(
                    "Cross-encoder tokenizer not found at {}. Reranking disabled.",
                    tokenizer_path.display()
                );
                return None;
            }

            // Load ONNX session
            let session = match (|| -> Result<ort::session::Session, Box<dyn std::error::Error>> {
                let s = ort::session::Session::builder()?
                    .with_optimization_level(ort::session::builder::GraphOptimizationLevel::Level3)?
                    .with_intra_threads(1)?
                    .commit_from_file(&model_path)?;
                Ok(s)
            })() {
                Ok(s) => s,
                Err(e) => {
                    warn!("Failed to load cross-encoder ONNX model: {e}");
                    return None;
                }
            };

            // Load tokenizer
            let mut tokenizer = match tokenizers::Tokenizer::from_file(&tokenizer_path) {
                Ok(t) => t,
                Err(e) => {
                    warn!("Failed to load cross-encoder tokenizer: {e}");
                    return None;
                }
            };
            tokenizer.with_padding(None);
            tokenizer.with_truncation(None).ok();

            info!(
                "Cross-encoder loaded: {} ({})",
                DEFAULT_MODEL_NAME,
                model_path.display()
            );

            Some(std::sync::Mutex::new(OnnxSession { session, tokenizer }))
        })
    }

    /// Score a batch of (query, document) pairs.
    ///
    /// Returns one logit per pair - higher means more relevant.
    fn score_pairs(&self, query: &str, documents: &[&str]) -> Option<Vec<f64>> {
        let mutex = self.ensure_loaded().as_ref()?;
        let mut onnx = mutex.lock().ok()?;

        let mut scores = Vec::with_capacity(documents.len());

        for doc in documents {
            // Cross-encoder tokenizes query + document as a pair
            let encoding = match onnx.tokenizer.encode((query, *doc), true) {
                Ok(e) => e,
                Err(e) => {
                    warn!("Tokenization failed for reranker: {e}");
                    scores.push(0.0);
                    continue;
                }
            };

            let input_ids: Vec<i64> = encoding.get_ids().iter().map(|&id| id as i64).collect();
            let attention_mask: Vec<i64> = encoding.get_attention_mask().iter().map(|&m| m as i64).collect();
            let seq_len = input_ids.len();

            let input_ids_array = ndarray::Array2::from_shape_vec((1, seq_len), input_ids).ok()?;
            let attn_mask_array = ndarray::Array2::from_shape_vec((1, seq_len), attention_mask).ok()?;

            let input_ids_tensor = match ort::value::TensorRef::from_array_view(input_ids_array.view()) {
                Ok(t) => t,
                Err(e) => { warn!("Failed to create input tensor: {e}"); scores.push(0.0); continue; }
            };
            let attn_mask_tensor = match ort::value::TensorRef::from_array_view(attn_mask_array.view()) {
                Ok(t) => t,
                Err(e) => { warn!("Failed to create attention mask tensor: {e}"); scores.push(0.0); continue; }
            };

            let outputs = match onnx.session.run(ort::inputs![
                "input_ids" => input_ids_tensor,
                "attention_mask" => attn_mask_tensor,
            ]) {
                Ok(o) => o,
                Err(e) => {
                    warn!("ONNX inference failed for reranker: {e}");
                    scores.push(0.0);
                    continue;
                }
            };

            // Cross-encoder output: single logit per pair
            let score = if let Some(val) = outputs.values().next() {
                match val.try_extract_array::<f32>() {
                    Ok(arr) => arr.iter().next().copied().unwrap_or(0.0) as f64,
                    Err(_) => 0.0,
                }
            } else {
                0.0
            };
            scores.push(score);
        }

        Some(scores)
    }
}

impl Reranker for OnnxReranker {
    fn rerank(
        &self,
        query: &str,
        candidates: &[(AtomicFact, f64)],
        top_k: usize,
    ) -> Vec<(AtomicFact, f64)> {
        if candidates.is_empty() {
            return vec![];
        }

        if !self.is_available() {
            // Graceful fallback: return by original score
            let mut sorted: Vec<(AtomicFact, f64)> = candidates.to_vec();
            sorted.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
            sorted.truncate(top_k);
            return sorted;
        }

        let documents: Vec<&str> = candidates.iter().map(|(f, _)| f.content.as_str()).collect();

        let ce_scores = match self.score_pairs(query, &documents) {
            Some(s) => s,
            None => {
                // Fallback on scoring failure
                let mut sorted: Vec<(AtomicFact, f64)> = candidates.to_vec();
                sorted.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
                sorted.truncate(top_k);
                return sorted;
            }
        };

        // Blend: alpha * sigmoid(CE) + (1-alpha) * RRF
        let mut scored: Vec<(AtomicFact, f64)> = candidates
            .iter()
            .zip(ce_scores.iter())
            .map(|((fact, rrf_score), &ce_score)| {
                let blended = RERANK_BLEND_ALPHA * sigmoid(ce_score)
                    + (1.0 - RERANK_BLEND_ALPHA) * rrf_score;
                (fact.clone(), blended)
            })
            .collect();

        scored.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
        scored.truncate(top_k);
        scored
    }

    fn is_available(&self) -> bool {
        self.ensure_loaded().is_some()
    }
}

/// Sigmoid activation function.
fn sigmoid(x: f64) -> f64 {
    1.0 / (1.0 + (-x).exp())
}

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

    #[test]
    fn test_onnx_reranker_graceful_fallback() {
        // Point to a directory that doesn't exist - should fall back gracefully
        let reranker = OnnxReranker::new("/nonexistent/model/path");
        assert!(!reranker.is_available());

        let candidates = vec![
            (make_fact("f1", "First fact"), 0.9),
            (make_fact("f2", "Second fact"), 0.3),
        ];
        let results = reranker.rerank("test", &candidates, 10);
        assert_eq!(results.len(), 2);
        assert_eq!(results[0].0.fact_id, "f1"); // Original order preserved
    }

    #[test]
    fn test_sigmoid() {
        assert!((sigmoid(0.0) - 0.5).abs() < 1e-10);
        assert!(sigmoid(10.0) > 0.999);
        assert!(sigmoid(-10.0) < 0.001);
    }

    #[test]
    fn test_blend_formula() {
        let ce_score = 2.0; // sigmoid(2.0) ~ 0.88
        let rrf_score = 0.5;
        let blended = RERANK_BLEND_ALPHA * sigmoid(ce_score) + (1.0 - RERANK_BLEND_ALPHA) * rrf_score;

        // 0.75 * 0.88 + 0.25 * 0.5 = 0.66 + 0.125 = 0.785
        assert!(blended > 0.7 && blended < 0.9);
    }

    #[test]
    fn test_from_config() {
        let reranker = OnnxReranker::from_config("BAAI/bge-reranker-v2-m3");
        // Should strip org prefix and look in ~/.slmrs/models/bge-reranker-v2-m3/
        assert!(!reranker.is_available()); // Model not downloaded
    }
}
