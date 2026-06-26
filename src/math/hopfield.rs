//! Modern Continuous Hopfield Network (Ramsauer et al., 2020).
//!
//! Python source: math/hopfield.py (commit 402e6f0, v3.3.0)
//!
//! Implementation of the continuous Hopfield energy and update rules
//! from "Hopfield Networks is All You Need" (arXiv 2008.02217).
//!
//! The Hopfield update is equivalent to single-head self-attention:
//!   xi_new = X^T @ softmax(beta * X @ xi)
//!
//! Key properties:
//!   - Energy: E(xi) = -logsumexp(beta * X @ xi) + beta/2 * ||xi||^2
//!   - Update: xi_new = X^T @ softmax(beta * X @ xi)
//!   - Beta: 1/sqrt(d) (inverse temperature)
//!   - Storage capacity: O(exp(d/2)) - exponential in dimension
//!
//! Function mapping:
//!   ModernHopfieldNetwork::energy()           -> energy()
//!   ModernHopfieldNetwork::update()           -> update()
//!   ModernHopfieldNetwork::retrieve()         -> retrieve()
//!   ModernHopfieldNetwork::attention_scores() -> attention_scores()

/// SYNC: HopfieldConfig defaults must match Python math/hopfield.py HopfieldConfig
#[derive(Debug, Clone)]
pub struct HopfieldConfig {
    pub enabled: bool,
    pub dimension: usize,
    pub max_iterations: usize,
    pub convergence_epsilon: f64,
    pub prefilter_threshold: usize,
    pub prefilter_candidates: usize,
    pub skip_threshold: usize,
    pub cache_ttl_seconds: f64,
}

impl Default for HopfieldConfig {
    fn default() -> Self {
        Self {
            enabled: true,
            dimension: 768,
            max_iterations: 1,
            convergence_epsilon: 1e-6,
            prefilter_threshold: 10_000,
            prefilter_candidates: 1000,
            skip_threshold: 100_000,
            cache_ttl_seconds: 60.0,
        }
    }
}

/// Result of a single Hopfield retrieval step.
#[derive(Debug, Clone)]
pub struct HopfieldState {
    pub retrieved_pattern: Vec<f32>,
    pub attention_weights: Vec<f32>,
    pub energy_before: f64,
    pub energy_after: f64,
    pub converged: bool,
    pub iterations: usize,
}

/// Modern Continuous Hopfield Network (Ramsauer et al., 2020).
///
/// Provides energy computation, single-step update, full retrieval
/// with convergence detection, and attention scoring.
pub struct ModernHopfieldNetwork {
    config: HopfieldConfig,
    /// HR-01: Beta MUST be 1/sqrt(d), no other values.
    beta: f64,
}

impl ModernHopfieldNetwork {
    pub fn new(config: HopfieldConfig) -> Self {
        let beta = 1.0 / (config.dimension as f64).sqrt();
        Self { config, beta }
    }

    /// Compute Modern Hopfield energy function.
    ///
    /// E(xi) = -logsumexp(beta * X @ xi) + beta/2 * ||xi||^2
    ///
    /// HR-04: Uses numerically stable logsumexp (shift by max).
    pub fn energy(&self, xi: &[f32], memory_matrix: &[Vec<f32>]) -> f64 {
        if memory_matrix.is_empty() {
            return 0.0;
        }

        // HR-11: float64 for energy computation
        let xi_64: Vec<f64> = xi.iter().map(|&x| x as f64).collect();

        // Compute logits: beta * X @ xi
        let logits: Vec<f64> = memory_matrix
            .iter()
            .map(|row| {
                let dot: f64 = row.iter().zip(&xi_64).map(|(&a, &b)| a as f64 * b).sum();
                self.beta * dot
            })
            .collect();

        // HR-04: Numerically stable logsumexp
        let max_logit = logits.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
        let lse = max_logit
            + logits
                .iter()
                .map(|&l| (l - max_logit).exp())
                .sum::<f64>()
                .ln();

        // Energy: -lse + beta/2 * ||xi||^2
        let norm_sq: f64 = xi_64.iter().map(|&x| x * x).sum();
        let energy = -lse + (self.beta / 2.0) * norm_sq;

        if energy.is_nan() {
            0.0
        } else {
            energy
        }
    }

    /// Single Hopfield update step.
    ///
    /// xi_new = X^T @ softmax(beta * X @ xi)
    ///
    /// HR-02: Uses numerically stable softmax (shift by max).
    pub fn update(&self, xi: &[f32], memory_matrix: &[Vec<f32>]) -> Vec<f32> {
        let d = self.config.dimension;
        if memory_matrix.is_empty() {
            return vec![0.0; d];
        }

        // Compute logits: beta * X @ xi
        let logits: Vec<f64> = memory_matrix
            .iter()
            .map(|row| {
                let dot: f64 = row.iter().zip(xi).map(|(&a, &b)| a as f64 * b as f64).sum();
                self.beta * dot
            })
            .collect();

        // HR-02: Numerically stable softmax
        let attention = softmax(&logits);

        // Pattern completion: X^T @ attention
        let mut xi_new = vec![0.0f64; d];
        for (row, &a) in memory_matrix.iter().zip(&attention) {
            for (j, &val) in row.iter().enumerate() {
                xi_new[j] += val as f64 * a;
            }
        }

        xi_new.iter().map(|&x| x as f32).collect()
    }

    /// Full retrieval with convergence detection and energy tracking.
    pub fn retrieve(
        &self,
        query: &[f32],
        memory_matrix: &[Vec<f32>],
        max_iterations: Option<usize>,
    ) -> HopfieldState {
        let d = self.config.dimension;
        if memory_matrix.is_empty() {
            return HopfieldState {
                retrieved_pattern: vec![0.0; d],
                attention_weights: vec![],
                energy_before: 0.0,
                energy_after: 0.0,
                converged: false,
                iterations: 0,
            };
        }

        let iters = max_iterations.unwrap_or(self.config.max_iterations);

        let mut xi: Vec<f32> = query.to_vec();
        let energy_initial = self.energy(&xi, memory_matrix);
        let mut e_before = energy_initial;

        let mut iteration = 0;
        for i in 0..iters {
            let xi_new = self.update(&xi, memory_matrix);
            let e_after = self.energy(&xi_new, memory_matrix);

            iteration = i + 1;
            if (e_after - e_before).abs() < self.config.convergence_epsilon {
                xi = xi_new;
                break;
            }

            xi = xi_new;
            e_before = e_after;
        }

        let e_final = self.energy(&xi, memory_matrix);

        // Final attention weights
        let logits: Vec<f64> = memory_matrix
            .iter()
            .map(|row| {
                let dot: f64 = row.iter().zip(&xi).map(|(&a, &b)| a as f64 * b as f64).sum();
                self.beta * dot
            })
            .collect();
        let attention = softmax(&logits);

        HopfieldState {
            retrieved_pattern: xi,
            attention_weights: attention.iter().map(|&x| x as f32).collect(),
            energy_before: energy_initial,
            energy_after: e_final,
            converged: e_final <= energy_initial + 1e-9,
            iterations: iteration,
        }
    }

    /// Compute Hopfield attention weights WITHOUT full update.
    ///
    /// Used for scoring/ranking without pattern completion.
    pub fn attention_scores(&self, query: &[f32], memory_matrix: &[Vec<f32>]) -> Vec<f32> {
        if memory_matrix.is_empty() {
            return vec![];
        }

        let logits: Vec<f64> = memory_matrix
            .iter()
            .map(|row| {
                let dot: f64 = row.iter().zip(query).map(|(&a, &b)| a as f64 * b as f64).sum();
                self.beta * dot
            })
            .collect();

        softmax(&logits).iter().map(|&x| x as f32).collect()
    }
}

/// HR-02: Numerically stable softmax. Shift by max to prevent overflow.
fn softmax(logits: &[f64]) -> Vec<f64> {
    let max_val = logits.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
    let exp_vals: Vec<f64> = logits.iter().map(|&l| (l - max_val).exp()).collect();
    let sum: f64 = exp_vals.iter().sum();
    exp_vals.iter().map(|&e| e / sum).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn make_config(dim: usize) -> HopfieldConfig {
        HopfieldConfig {
            dimension: dim,
            ..Default::default()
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
    fn test_energy_empty_matrix() {
        let net = ModernHopfieldNetwork::new(make_config(4));
        let xi = vec![1.0, 0.0, 0.0, 0.0];
        assert_eq!(net.energy(&xi, &[]), 0.0);
    }

    #[test]
    fn test_energy_single_pattern() {
        let net = ModernHopfieldNetwork::new(make_config(4));
        let xi = vec![1.0, 0.0, 0.0, 0.0];
        let mem = vec![vec![1.0, 0.0, 0.0, 0.0]];
        let e = net.energy(&xi, &mem);
        assert!(e.is_finite());
    }

    #[test]
    fn test_energy_matching_lower() {
        let net = ModernHopfieldNetwork::new(make_config(4));
        let mut matching = vec![1.0, 0.0, 0.0, 0.0];
        let mut orthogonal = vec![0.0, 1.0, 0.0, 0.0];
        l2_normalize(&mut matching);
        l2_normalize(&mut orthogonal);

        let pattern = vec![vec![1.0, 0.0, 0.0, 0.0]];
        let e_match = net.energy(&matching, &pattern);
        let e_orth = net.energy(&orthogonal, &pattern);
        assert!(e_match < e_orth, "matching pattern should have lower energy");
    }

    #[test]
    fn test_update_empty() {
        let net = ModernHopfieldNetwork::new(make_config(4));
        let xi = vec![1.0, 0.0, 0.0, 0.0];
        let result = net.update(&xi, &[]);
        assert_eq!(result.len(), 4);
        assert!(result.iter().all(|&x| x == 0.0));
    }

    #[test]
    fn test_update_converges_to_pattern() {
        let net = ModernHopfieldNetwork::new(make_config(4));
        let query = vec![0.9, 0.1, 0.0, 0.0];
        let mut p1 = vec![1.0, 0.0, 0.0, 0.0];
        let mut p2 = vec![0.0, 0.0, 1.0, 0.0];
        l2_normalize(&mut p1);
        l2_normalize(&mut p2);
        let mem = vec![p1.clone(), p2];

        let result = net.update(&query, &mem);
        // Should be closer to p1 than p2
        let dot_p1: f32 = result.iter().zip(&p1).map(|(a, b)| a * b).sum();
        assert!(dot_p1 > 0.5, "should converge toward matching pattern");
    }

    #[test]
    fn test_retrieve_empty() {
        let net = ModernHopfieldNetwork::new(make_config(4));
        let state = net.retrieve(&[1.0, 0.0, 0.0, 0.0], &[], None);
        assert!(!state.converged);
        assert_eq!(state.iterations, 0);
    }

    #[test]
    fn test_retrieve_single() {
        let net = ModernHopfieldNetwork::new(make_config(4));
        let mut p = vec![1.0, 0.0, 0.0, 0.0];
        l2_normalize(&mut p);
        let mem = vec![p];
        let state = net.retrieve(&[0.9, 0.1, 0.0, 0.0], &mem, None);
        assert_eq!(state.attention_weights.len(), 1);
        assert!((state.attention_weights[0] - 1.0).abs() < 1e-5);
    }

    #[test]
    fn test_attention_scores_sum_to_one() {
        let net = ModernHopfieldNetwork::new(make_config(4));
        let mut p1 = vec![1.0, 0.0, 0.0, 0.0];
        let mut p2 = vec![0.0, 1.0, 0.0, 0.0];
        let mut p3 = vec![0.0, 0.0, 1.0, 0.0];
        l2_normalize(&mut p1);
        l2_normalize(&mut p2);
        l2_normalize(&mut p3);

        let query = vec![0.8, 0.2, 0.0, 0.0];
        let scores = net.attention_scores(&query, &[p1, p2, p3]);
        let sum: f32 = scores.iter().sum();
        assert!(
            (sum - 1.0).abs() < 1e-5,
            "attention scores should sum to 1.0, got {}",
            sum
        );
    }

    #[test]
    fn test_attention_favors_matching() {
        let net = ModernHopfieldNetwork::new(make_config(4));
        let mut p1 = vec![1.0, 0.0, 0.0, 0.0];
        let mut p2 = vec![0.0, 1.0, 0.0, 0.0];
        l2_normalize(&mut p1);
        l2_normalize(&mut p2);

        let query = vec![1.0, 0.0, 0.0, 0.0];
        let scores = net.attention_scores(&query, &[p1, p2]);
        assert!(
            scores[0] > scores[1],
            "matching pattern should get higher attention"
        );
    }

    #[test]
    fn test_softmax_stability() {
        let logits = vec![1000.0, 1001.0, 1002.0];
        let result = softmax(&logits);
        let sum: f64 = result.iter().sum();
        assert!((sum - 1.0).abs() < 1e-10, "softmax should sum to 1.0");
        assert!(result.iter().all(|&x| x.is_finite()), "no NaN/Inf");
    }

    #[test]
    fn test_768d_realistic() {
        let config = make_config(768);
        let net = ModernHopfieldNetwork::new(config);

        // Create 100 random-ish patterns
        let patterns: Vec<Vec<f32>> = (0..100)
            .map(|i| {
                let mut v: Vec<f32> = (0..768)
                    .map(|j| ((i * 37 + j * 13) % 100) as f32 / 100.0 - 0.5)
                    .collect();
                l2_normalize(&mut v);
                v
            })
            .collect();

        // Query similar to pattern 0
        let mut query: Vec<f32> = patterns[0].iter().map(|&x| x + 0.01).collect();
        l2_normalize(&mut query);

        let scores = net.attention_scores(&query, &patterns);
        assert_eq!(scores.len(), 100);
        let sum: f32 = scores.iter().sum();
        assert!((sum - 1.0).abs() < 1e-4);

        // Pattern 0 should have highest or near-highest attention
        let max_idx = scores
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.partial_cmp(b.1).unwrap())
            .unwrap()
            .0;
        assert_eq!(max_idx, 0, "closest pattern should get highest attention");
    }
}
