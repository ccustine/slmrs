//! Fisher-Rao geodesic metric on the statistical manifold of diagonal Gaussians.
//!
//! Python source: math/fisher.py
//!
//! FisherRaoMetric struct -> class FisherRaoMetric (math/fisher.py)
//!
//! Key methods:
//!   distance()    -> distance() - geodesic distance between two diagonal Gaussians
//!   similarity()  -> similarity() - exp(-distance/temperature) kernel in [0, 1]
//!   bayesian_update() -> bayesian_update() - update mean/variance with new observation
//!
//! Constants:
//!   VARIANCE_FLOOR/CEIL      -> _FISHER_VAR_MIN/MAX in core/embeddings.py (0.05, 2.0)
//!   DEFAULT_TEMPERATURE      -> math config default in core/config.py
//!   SMALL_DELTA_THRESHOLD    -> numerical stability guard (Rust-specific)
//!
//! Used by SemanticChannel for Fisher-aware similarity scoring at retrieval time.

// ---------------------------------------------------------------------------
// Constants
// ---------------------------------------------------------------------------

/// SYNC: must match _FISHER_VAR_MIN in Python core/embeddings.py
const VARIANCE_FLOOR: f64 = 0.05;
/// SYNC: must match _FISHER_VAR_MAX in Python core/embeddings.py
const VARIANCE_CEIL: f64 = 2.0;
const DEFAULT_TEMPERATURE: f64 = 15.0;
const SMALL_DELTA_THRESHOLD: f64 = 1e-7;

// ---------------------------------------------------------------------------
// FisherRaoMetric
// ---------------------------------------------------------------------------

/// Fisher-Rao geodesic metric with Bayesian variance tracking.
///
/// Each fact is modelled as a diagonal Gaussian N(mu, diag(sigma^2)).
/// Distance is the Fisher-Rao geodesic on this statistical manifold.
pub struct FisherRaoMetric {
    pub temperature: f64,
}

impl FisherRaoMetric {
    /// Create a new metric with the given temperature for the similarity kernel.
    pub fn new(temperature: f64) -> Self {
        assert!(temperature > 0.0, "temperature must be positive");
        Self { temperature }
    }

    /// Create a metric with the default temperature (15.0).
    pub fn default_temperature() -> Self {
        Self::new(DEFAULT_TEMPERATURE)
    }

    /// Exact Fisher-Rao geodesic distance between diagonal Gaussians.
    ///
    /// Uses Atkinson & Mitchell (1981) per-component closed form with
    /// Pinele et al. (2020) product-manifold decomposition.
    pub fn distance(
        &self,
        mu1: &[f64],
        var1: &[f64],
        mu2: &[f64],
        var2: &[f64],
    ) -> f64 {
        debug_assert_eq!(mu1.len(), mu2.len(), "mean length mismatch");
        debug_assert_eq!(var1.len(), var2.len(), "variance length mismatch");
        debug_assert_eq!(mu1.len(), var1.len(), "mean/variance length mismatch");

        let mut total_dist_sq = 0.0;

        for i in 0..mu1.len() {
            let mu_diff_sq = (mu1[i] - mu2[i]) * (mu1[i] - mu2[i]);
            let sig_diff_sq = (var1[i] - var2[i]) * (var1[i] - var2[i]);
            let product = var1[i] * var2[i];
            debug_assert!(product > 0.0, "variance must be strictly positive");

            let delta = (mu_diff_sq + 2.0 * sig_diff_sq) / (4.0 * product);

            // Per-component squared distance: 2 * arccosh(1 + delta)^2
            let acosh_val = stable_arccosh_1p(delta);
            total_dist_sq += 2.0 * acosh_val * acosh_val;
        }

        if total_dist_sq < 0.0 {
            0.0
        } else {
            total_dist_sq.sqrt()
        }
    }

    /// Convert Fisher-Rao distance to similarity in [0, 1].
    ///
    /// sim = exp(-distance / temperature)
    pub fn similarity(
        &self,
        mu1: &[f64],
        var1: &[f64],
        mu2: &[f64],
        var2: &[f64],
    ) -> f64 {
        let d = self.distance(mu1, var1, mu2, var2);
        (-d / self.temperature).exp()
    }

    /// Bayesian precision-additive variance update (in-place).
    ///
    /// Each observation tightens the posterior variance:
    ///   1/new_var_i = 1/old_var_i + 1/obs_var_i
    ///
    /// After k observations with identical variance sigma^2:
    ///   var_k = sigma^2 / k
    pub fn bayesian_update(
        mean: &mut [f64],
        variance: &mut [f64],
        obs_mean: &[f64],
        obs_variance: &[f64],
    ) {
        debug_assert_eq!(variance.len(), obs_variance.len(), "variance length mismatch");
        // mean is not modified in the Python version's bayesian_update,
        // but we accept it here for the API contract.
        let _ = mean;
        let _ = obs_mean;

        for i in 0..variance.len() {
            // Clamp inputs to valid range before update
            let old = variance[i].clamp(VARIANCE_FLOOR, VARIANCE_CEIL);
            let obs = obs_variance[i].clamp(VARIANCE_FLOOR, VARIANCE_CEIL);

            // Precision-additive update: 1/new = 1/old + 1/obs
            let new_precision = (1.0 / old) + (1.0 / obs);
            let new_var = 1.0 / new_precision;

            variance[i] = new_var.clamp(VARIANCE_FLOOR, VARIANCE_CEIL);
        }
    }

    /// Compute data-driven temperature from corpus distance statistics.
    ///
    /// Uses the mean of the provided distances to scale the base temperature.
    /// Formula: T = base_T * (1 + avg_distance) / 2
    pub fn adaptive_temperature(corpus_distances: &[f64]) -> f64 {
        if corpus_distances.is_empty() {
            return DEFAULT_TEMPERATURE;
        }

        let sum: f64 = corpus_distances.iter().sum();
        let avg = sum / corpus_distances.len() as f64;

        let adapted = DEFAULT_TEMPERATURE * (1.0 + avg) / 2.0;
        adapted.max(0.1) // floor to prevent division issues
    }
}

// ---------------------------------------------------------------------------
// Numerically stable arccosh
// ---------------------------------------------------------------------------

/// Numerically stable arccosh(1 + x).
///
/// For small x, uses Taylor expansion to avoid catastrophic cancellation:
///   arccosh(1+x) ~ sqrt(2x) * (1 - x/12)
///
/// For larger x, uses the identity:
///   arccosh(1+x) = ln(1 + x + sqrt(x*(x+2)))
#[inline]
fn stable_arccosh_1p(x: f64) -> f64 {
    let x = x.max(0.0);

    if x < SMALL_DELTA_THRESHOLD {
        // Taylor expansion for small x
        (2.0 * x).sqrt() * (1.0 - x / 12.0)
    } else {
        // log1p form: ln(1 + x + sqrt(x*(x+2)))
        (x + (x * (x + 2.0)).sqrt()).ln_1p()
    }
}

// ---------------------------------------------------------------------------
// FRQAD: Fisher-Rao Quantization-Aware Distance (v3.3.26)
// ---------------------------------------------------------------------------

/// Multiplicative variance inflation for mixed-precision embeddings.
///
/// sigma_eff = sigma_obs * (32 / bit_width) ^ kappa
///
/// When bw=32: scale=1.0 (no change). When bw=4: scale=2.83x (kappa=0.5).
/// v3.3.26 changed this from additive (sigma^2 + Delta^2/12) to multiplicative
/// because it better captures precision loss on the statistical manifold.
pub fn frqad_variance_inflation(
    base_variance: &[f64],
    bit_width: u32,
    kappa: f64,
) -> Vec<f64> {
    if bit_width >= 32 {
        return base_variance.to_vec();
    }
    let scale = (32.0 / bit_width as f64).powf(kappa);
    base_variance.iter()
        .map(|&v| (v * scale).clamp(VARIANCE_FLOOR, VARIANCE_CEIL))
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_zero_distance_identical() {
        let m = FisherRaoMetric::new(15.0);
        let mu = vec![0.5, -0.3, 0.1];
        let var = vec![1.0, 1.0, 1.0];
        let d = m.distance(&mu, &var, &mu, &var);
        assert!(d.abs() < 1e-12, "identical distributions should have zero distance");
    }

    #[test]
    fn test_similarity_range() {
        let m = FisherRaoMetric::new(15.0);
        let mu1 = vec![1.0, 0.0, 0.0];
        let var1 = vec![1.0, 1.0, 1.0];
        let mu2 = vec![0.0, 1.0, 0.0];
        let var2 = vec![1.0, 1.0, 1.0];
        let s = m.similarity(&mu1, &var1, &mu2, &var2);
        assert!(s >= 0.0 && s <= 1.0, "similarity should be in [0,1]");
    }

    #[test]
    fn test_bayesian_update_shrinks_variance() {
        let mut mean = vec![0.5, 0.5];
        let mut var = vec![1.0, 1.0];
        let obs_mean = vec![0.5, 0.5];
        let obs_var = vec![1.0, 1.0];
        FisherRaoMetric::bayesian_update(&mut mean, &mut var, &obs_mean, &obs_var);
        // After one observation with same variance: new_var = 1/(1/1 + 1/1) = 0.5
        assert!((var[0] - 0.5).abs() < 1e-10);
        assert!((var[1] - 0.5).abs() < 1e-10);
    }

    #[test]
    fn test_stable_arccosh_small() {
        // arccosh(1 + 1e-10) should be close to sqrt(2e-10)
        let val = stable_arccosh_1p(1e-10);
        let expected = (2e-10_f64).sqrt();
        assert!((val - expected).abs() / expected < 1e-4);
    }

    #[test]
    fn test_stable_arccosh_large() {
        // arccosh(1 + 1.0) = arccosh(2.0) = ln(2 + sqrt(3))
        let val = stable_arccosh_1p(1.0);
        let expected = 2.0_f64.acosh();
        assert!((val - expected).abs() < 1e-12);
    }

    #[test]
    fn test_frqad_no_inflation_at_32bit() {
        let var = vec![1.0, 0.5, 0.3];
        let result = frqad_variance_inflation(&var, 32, 0.5);
        assert_eq!(result, var);
    }

    #[test]
    fn test_frqad_inflates_at_low_bitwidth() {
        let var = vec![0.5, 0.5];
        let result = frqad_variance_inflation(&var, 4, 0.5);
        // scale = (32/4)^0.5 = 8^0.5 = 2.828
        let expected = 0.5 * (32.0_f64 / 4.0).powf(0.5);
        assert!((result[0] - expected).abs() < 1e-6);
    }

    #[test]
    fn test_frqad_clamps_to_range() {
        let var = vec![1.8]; // high variance
        let result = frqad_variance_inflation(&var, 4, 1.0);
        // scale = 8.0, 1.8*8 = 14.4 -> should clamp to VARIANCE_CEIL (2.0)
        assert!((result[0] - 2.0).abs() < 1e-10);
    }
}
