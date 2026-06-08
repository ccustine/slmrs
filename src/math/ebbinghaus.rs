//! Ebbinghaus forgetting curves with trust-weighted decay.
//!
//! Python source: math/ebbinghaus.py
//!
//! EbbinghausCurve -> class EbbinghausCurve
//!
//! Key methods:
//!   retention()                 -> retention() - standard exponential decay
//!   trust_modulated_retention() -> trust_modulated_retention() - v3.3.26
//!   memory_strength()           -> memory_strength() - access/importance/emotional
//!   lifecycle_zone()            -> lifecycle_zone() - active/warm/cold/archive/forgotten

const MIN_STRENGTH: f64 = 0.1;
const TRUST_KAPPA: f64 = 1.0;

/// Ebbinghaus forgetting curve with trust-weighted decay (v3.3.26).
pub struct EbbinghausCurve {
    min_strength: f64,
    trust_kappa: f64,
}

impl Default for EbbinghausCurve {
    fn default() -> Self {
        Self {
            min_strength: MIN_STRENGTH,
            trust_kappa: TRUST_KAPPA,
        }
    }
}

impl EbbinghausCurve {
    /// Standard Ebbinghaus retention: R = exp(-lambda * t), lambda = 1/S.
    pub fn retention(&self, hours_since_access: f64, strength: f64) -> f64 {
        if hours_since_access < 0.0 {
            return 1.0;
        }
        let s = strength.max(self.min_strength);
        let lambda = 1.0 / s;
        let r = (-lambda * hours_since_access).exp();
        if r.is_nan() || r.is_infinite() {
            return 0.0;
        }
        r.clamp(0.0, 1.0)
    }

    /// Trust-weighted Ebbinghaus retention (v3.3.26, Paper 3 Section 5.5).
    ///
    /// lambda_eff = lambda * (1 + kappa * (1 - trust))
    ///
    /// Low-trust memories decay faster. When trust=1.0, identical to standard.
    /// When trust=0.0, decay rate is (1+kappa)x faster.
    pub fn trust_modulated_retention(
        &self,
        hours_since_access: f64,
        strength: f64,
        trust_score: f64,
    ) -> f64 {
        if hours_since_access < 0.0 {
            return 1.0;
        }
        let s = strength.max(self.min_strength);
        let tau = trust_score.clamp(0.0, 1.0);
        let lambda_base = 1.0 / s;
        let lambda_eff = lambda_base * (1.0 + self.trust_kappa * (1.0 - tau));
        let r = (-lambda_eff * hours_since_access).exp();
        if r.is_nan() || r.is_infinite() {
            return 0.0;
        }
        r.clamp(0.0, 1.0)
    }

    /// Compute memory strength from access patterns and importance.
    ///
    /// S = base_importance + log2(1 + access_count) + 0.5 * confirmation_count
    ///     + 0.3 * emotional_salience
    pub fn memory_strength(
        &self,
        access_count: i32,
        importance: f64,
        confirmation_count: i32,
        emotional_salience: f64,
    ) -> f64 {
        let base = importance.max(0.1);
        let access_boost = ((1 + access_count.max(0)) as f64).log2();
        let confirm_boost = 0.5 * confirmation_count.max(0) as f64;
        let emotional_boost = 0.3 * emotional_salience.abs();
        (base + access_boost + confirm_boost + emotional_boost).max(self.min_strength)
    }

    /// Classify retention score into lifecycle zone.
    pub fn lifecycle_zone(&self, retention: f64) -> &'static str {
        if retention >= 0.7 {
            "active"
        } else if retention >= 0.4 {
            "warm"
        } else if retention >= 0.15 {
            "cold"
        } else if retention >= 0.01 {
            "archive"
        } else {
            "forgotten"
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_retention_zero_time() {
        let eb = EbbinghausCurve::default();
        let r = eb.retention(0.0, 1.0);
        assert!((r - 1.0).abs() < 1e-6);
    }

    #[test]
    fn test_retention_decays() {
        let eb = EbbinghausCurve::default();
        let r1 = eb.retention(1.0, 1.0);
        let r10 = eb.retention(10.0, 1.0);
        assert!(r1 > r10, "retention should decrease over time");
        assert!(r10 > 0.0, "retention should stay positive");
    }

    #[test]
    fn test_trust_modulated_identical_at_full_trust() {
        let eb = EbbinghausCurve::default();
        let standard = eb.retention(5.0, 1.0);
        let modulated = eb.trust_modulated_retention(5.0, 1.0, 1.0);
        assert!((standard - modulated).abs() < 1e-10);
    }

    #[test]
    fn test_trust_modulated_decays_faster_at_low_trust() {
        let eb = EbbinghausCurve::default();
        let high_trust = eb.trust_modulated_retention(5.0, 1.0, 1.0);
        let low_trust = eb.trust_modulated_retention(5.0, 1.0, 0.0);
        assert!(high_trust > low_trust, "low trust should decay faster");
    }

    #[test]
    fn test_memory_strength() {
        let eb = EbbinghausCurve::default();
        let s = eb.memory_strength(5, 0.8, 2, 0.5);
        assert!(s > 0.8, "strength should exceed base importance");
        assert!(s > eb.memory_strength(0, 0.8, 0, 0.0));
    }

    #[test]
    fn test_lifecycle_zones() {
        let eb = EbbinghausCurve::default();
        assert_eq!(eb.lifecycle_zone(0.9), "active");
        assert_eq!(eb.lifecycle_zone(0.5), "warm");
        assert_eq!(eb.lifecycle_zone(0.2), "cold");
        assert_eq!(eb.lifecycle_zone(0.05), "archive");
        assert_eq!(eb.lifecycle_zone(0.005), "forgotten");
    }

    #[test]
    fn test_negative_time_returns_one() {
        let eb = EbbinghausCurve::default();
        assert!((eb.retention(-1.0, 1.0) - 1.0).abs() < 1e-10);
        assert!((eb.trust_modulated_retention(-1.0, 1.0, 0.5) - 1.0).abs() < 1e-10);
    }
}
