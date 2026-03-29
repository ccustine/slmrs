//! Fisher-aware semantic search channel.
//!
//! Python source: retrieval/semantic_channel.py
//!
//! SemanticChannel struct -> class SemanticChannel (retrieval/semantic_channel.py)
//!
//! search() -> search() - rank facts by embedding similarity
//!
//! Scoring modes (fisher_mode config):
//!   "cosine_only": pure cosine similarity (fallback)
//!   "fisher_only": Fisher-Rao geodesic distance on diagonal Gaussians
//!   "blend" (default): weighted mix of cosine and Fisher-Rao
//!
//! Python's SemanticChannel uses ANN index for fast top-k; this Rust version
//! does brute-force scan (suitable for <100k facts, ANN integration deferred).
//!
//! Uses Fisher-Rao distance + cosine similarity blending.
//! Falls back to cosine when no Fisher variance data is available.

use crate::math::fisher::FisherRaoMetric;
use crate::models::AtomicFact;

const VARIANCE_FLOOR: f32 = 1e-6;

// ---------------------------------------------------------------------------
// Cosine similarity
// ---------------------------------------------------------------------------

fn cosine_similarity(a: &[f32], b: &[f32]) -> f32 {
    debug_assert_eq!(a.len(), b.len());
    let mut dot = 0.0_f32;
    let mut norm_a = 0.0_f32;
    let mut norm_b = 0.0_f32;
    for i in 0..a.len() {
        dot += a[i] * b[i];
        norm_a += a[i] * a[i];
        norm_b += b[i] * b[i];
    }
    let na = norm_a.sqrt();
    let nb = norm_b.sqrt();
    if na < VARIANCE_FLOOR || nb < VARIANCE_FLOOR {
        return 0.0;
    }
    dot / (na * nb)
}

// ---------------------------------------------------------------------------
// Simplified Fisher-Rao similarity (f32 version for embeddings)
// ---------------------------------------------------------------------------

fn fisher_rao_similarity_f32(
    mu_q: &[f32],
    mu_f: &[f32],
    var_f: &[f32],
    temperature: f32,
) -> f32 {
    let mut d_sq = 0.0_f32;
    for i in 0..mu_q.len() {
        let diff = mu_q[i] - mu_f[i];
        let var = var_f[i].max(VARIANCE_FLOOR);
        d_sq += (diff * diff) / var;
    }
    (-d_sq / temperature).exp()
}

// ---------------------------------------------------------------------------
// SemanticChannel
// ---------------------------------------------------------------------------

pub struct SemanticChannel {
    temperature: f32,
    fisher_mode: FisherMode,
}

#[derive(Debug, Clone, Copy, PartialEq)]
enum FisherMode {
    Simplified,
    Full,
}

impl SemanticChannel {
    pub fn new(temperature: f64, fisher_mode: &str) -> Self {
        let mode = match fisher_mode {
            "full" => FisherMode::Full,
            _ => FisherMode::Simplified,
        };
        Self {
            temperature: temperature as f32,
            fisher_mode: mode,
        }
    }

    /// Search for semantically similar facts.
    ///
    /// Uses graduated Fisher-Rao ramp: access_count < 1 = pure cosine,
    /// access_count >= 10 = full Fisher-Rao (1.2x weight).
    ///
    /// Returns list of (fact_id, score) sorted by score descending.
    pub fn search(
        &self,
        query_embedding: &[f32],
        facts: &[AtomicFact],
        top_k: usize,
    ) -> Vec<(String, f64)> {
        if query_embedding.is_empty() {
            return Vec::new();
        }

        let mut scored: Vec<(String, f64)> = Vec::new();

        for fact in facts {
            let f_vec = match &fact.embedding {
                Some(v) => v,
                None => continue,
            };
            if f_vec.len() != query_embedding.len() {
                continue;
            }

            // Cosine baseline (always computed), mapped to [0, 1]
            let cos_sim = (cosine_similarity(query_embedding, f_vec) + 1.0) / 2.0;

            // Graduated Fisher-Rao ramp
            let fisher_weight = (fact.access_count as f32 / 10.0 * 1.2).min(1.2);

            let sim = if fisher_weight > 0.01 {
                if let Some(var_vec) = &fact.fisher_variance {
                    if var_vec.len() == query_embedding.len() {
                        let f_sim = self.compute_fisher_sim(
                            query_embedding, f_vec, var_vec, fact,
                        );
                        let capped_w = fisher_weight.min(1.0);
                        capped_w * f_sim + (1.0 - capped_w) * cos_sim
                    } else {
                        cos_sim
                    }
                } else {
                    cos_sim
                }
            } else {
                cos_sim
            };

            if sim > 0.3 {
                scored.push((fact.fact_id.clone(), sim as f64));
            }
        }

        scored.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
        scored.truncate(top_k);
        scored
    }

    fn compute_fisher_sim(
        &self,
        q_vec: &[f32],
        f_vec: &[f32],
        var_vec: &[f32],
        fact: &AtomicFact,
    ) -> f32 {
        if self.fisher_mode == FisherMode::Full {
            self.compute_full_fisher_sim(q_vec, f_vec, var_vec, fact)
        } else {
            fisher_rao_similarity_f32(q_vec, f_vec, var_vec, self.temperature)
        }
    }

    fn compute_full_fisher_sim(
        &self,
        q_vec: &[f32],
        f_vec: &[f32],
        var_vec: &[f32],
        fact: &AtomicFact,
    ) -> f32 {
        // Need fact fisher_mean for the full metric
        let fact_mean = match &fact.fisher_mean {
            Some(m) if m.len() == f_vec.len() => m,
            _ => return fisher_rao_similarity_f32(q_vec, f_vec, var_vec, self.temperature),
        };

        // For the full metric we use FisherRaoMetric with f64 vectors.
        // Convert f32 slices to f64 vecs.
        let mu1: Vec<f64> = q_vec.iter().map(|&x| x as f64).collect();
        // Use uniform variance for query since we don't have query variance
        let var1: Vec<f64> = vec![1.0; q_vec.len()];
        let mu2: Vec<f64> = fact_mean.iter().map(|&x| x as f64).collect();
        let var2: Vec<f64> = var_vec.iter().map(|&x| x as f64).collect();

        let metric = FisherRaoMetric::new(self.temperature as f64);
        metric.similarity(&mu1, &var1, &mu2, &var2) as f32
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_cosine_identical() {
        let v = vec![1.0, 0.0, 0.5];
        let sim = cosine_similarity(&v, &v);
        assert!((sim - 1.0).abs() < 1e-5);
    }

    #[test]
    fn test_cosine_orthogonal() {
        let a = vec![1.0, 0.0];
        let b = vec![0.0, 1.0];
        let sim = cosine_similarity(&a, &b);
        assert!(sim.abs() < 1e-5);
    }

    #[test]
    fn test_empty_query() {
        let ch = SemanticChannel::new(15.0, "simplified");
        let results = ch.search(&[], &[], 10);
        assert!(results.is_empty());
    }
}
