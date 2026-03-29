//! Bayesian trust scoring via Beta distribution conjugate priors.
//!
//! Python source: trust/scorer.py
//!
//! TrustScorer struct -> class TrustScorer (trust/scorer.py)
//!
//! Trust formula: trust = alpha / (alpha + beta)
//! Alpha/beta encode positive/negative evidence as a Beta distribution.
//!
//! Key methods:
//!   compute_trust()  -> get_agent_trust() / get_fact_trust() - Beta mean
//!   decode_beta()    -> internal decode from (trust_score, evidence_count)
//!   encode_beta()    -> internal encode to (trust_score, evidence_count)
//!   update_on_event() -> record_signal() - adjust alpha/beta per signal type
//!   idle_decay()     -> update_on_access() - decay toward prior after 30 days idle
//!
//! Signal weights match Python: store_success(+1,0), recall_hit(+0.5,0),
//! contradiction(0,+3), deletion(0,+1.5).
//! Constants: DEFAULT_ALPHA/BETA=1.0, DECAY_IDLE_DAYS=30, DECAY_RATE=0.05.

use crate::models::{new_id, now_iso, TrustScore};

// Default Beta(1,1) = uniform prior => trust 0.5
/// SYNC: must match _DEFAULT_ALPHA/_DEFAULT_BETA in Python trust/scorer.py
const DEFAULT_ALPHA: f64 = 1.0;
const DEFAULT_BETA: f64 = 1.0;
const DEFAULT_TRUST: f64 = 0.5;

// Signal weights (how much each event shifts alpha/beta)
const STORE_SUCCESS_WEIGHT: f64 = 1.0;
const RECALL_HIT_WEIGHT: f64 = 0.5;
const CONTRADICTION_WEIGHT: f64 = 3.0;
const DELETION_WEIGHT: f64 = 1.5;

// Prior decay: days of inactivity before decay starts, and rate per day
/// SYNC: must match _DECAY_IDLE_DAYS in Python trust/scorer.py
const DECAY_IDLE_DAYS: f64 = 30.0;
const DECAY_RATE: f64 = 0.05; // 5% per day toward prior

/// Bayesian trust scoring with Beta distribution.
///
/// Trust(agent) = alpha / (alpha + beta).
/// - Positive evidence increments alpha.
/// - Negative evidence increments beta.
/// - Idle decay shrinks both toward 1.0 (uniform prior).
pub struct TrustScorer;

impl TrustScorer {
    pub fn new() -> Self {
        Self
    }

    /// Compute trust from Beta parameters: alpha / (alpha + beta), clamped to [0, 1].
    pub fn compute_trust(alpha: f64, beta: f64) -> f64 {
        let total = alpha + beta;
        if total <= 0.0 {
            return DEFAULT_TRUST;
        }
        (alpha / total).clamp(0.0, 1.0)
    }

    /// Decode Beta params from the encoded trust_score + evidence_count.
    ///
    /// Encoding: trust_score = a/(a+b), evidence_count = round(a+b-2).
    pub fn decode_beta(trust_score: f64, evidence_count: i32) -> (f64, f64) {
        let total = evidence_count as f64 + 2.0;
        let alpha = (trust_score * total).max(0.01);
        let beta = ((1.0 - trust_score) * total).max(0.01);
        (alpha, beta)
    }

    /// Encode Beta params into (trust_score, evidence_count) for DB storage.
    pub fn encode_beta(alpha: f64, beta: f64) -> (f64, i32) {
        let score = Self::compute_trust(alpha, beta);
        let ev = (alpha + beta - 2.0).round().max(0.0) as i32;
        (score, ev)
    }

    /// Record a store-success signal: +1.0 alpha.
    pub fn update_on_store_success(score: &mut TrustScore) {
        let (alpha, beta) = Self::decode_beta(score.trust_score, score.evidence_count);
        let new_alpha = alpha + STORE_SUCCESS_WEIGHT;
        let (ts, ev) = Self::encode_beta(new_alpha, beta);
        score.trust_score = ts;
        score.evidence_count = ev;
        score.last_updated = now_iso();
    }

    /// Record a recall-hit signal: +0.5 alpha.
    pub fn update_on_recall_hit(score: &mut TrustScore) {
        let (alpha, beta) = Self::decode_beta(score.trust_score, score.evidence_count);
        let new_alpha = alpha + RECALL_HIT_WEIGHT;
        let (ts, ev) = Self::encode_beta(new_alpha, beta);
        score.trust_score = ts;
        score.evidence_count = ev;
        score.last_updated = now_iso();
    }

    /// Record a contradiction signal: +3.0 beta (strong penalty).
    pub fn update_on_contradiction(score: &mut TrustScore) {
        let (alpha, beta) = Self::decode_beta(score.trust_score, score.evidence_count);
        let new_beta = beta + CONTRADICTION_WEIGHT;
        let (ts, ev) = Self::encode_beta(alpha, new_beta);
        score.trust_score = ts;
        score.evidence_count = ev;
        score.last_updated = now_iso();
    }

    /// Record a deletion signal: +1.5 beta.
    pub fn update_on_deletion(score: &mut TrustScore) {
        let (alpha, beta) = Self::decode_beta(score.trust_score, score.evidence_count);
        let new_beta = beta + DELETION_WEIGHT;
        let (ts, ev) = Self::encode_beta(alpha, new_beta);
        score.trust_score = ts;
        score.evidence_count = ev;
        score.last_updated = now_iso();
    }

    /// Apply idle decay toward uniform prior Beta(1,1).
    ///
    /// After `DECAY_IDLE_DAYS` (30) days of inactivity, decay at 5% per day
    /// toward the default prior. Both alpha and beta shrink toward 1.0.
    pub fn apply_idle_decay(score: &mut TrustScore, idle_days: f64) {
        if idle_days < DECAY_IDLE_DAYS {
            return;
        }

        let (alpha, beta) = Self::decode_beta(score.trust_score, score.evidence_count);
        let excess_days = idle_days - DECAY_IDLE_DAYS;
        let decay_factor = (1.0 - DECAY_RATE * excess_days).max(0.0);

        let new_alpha = (DEFAULT_ALPHA + (alpha - DEFAULT_ALPHA) * decay_factor).max(0.01);
        let new_beta = (DEFAULT_BETA + (beta - DEFAULT_BETA) * decay_factor).max(0.01);

        let (ts, ev) = Self::encode_beta(new_alpha, new_beta);
        score.trust_score = ts;
        score.evidence_count = ev;
        score.last_updated = now_iso();
    }

    /// Create a fresh TrustScore with uniform prior Beta(1,1) = trust 0.5.
    pub fn create_initial_score(target_type: &str, target_id: &str, profile_id: &str) -> TrustScore {
        TrustScore {
            trust_id: new_id(),
            profile_id: profile_id.to_string(),
            target_type: target_type.to_string(),
            target_id: target_id.to_string(),
            trust_score: DEFAULT_TRUST,
            evidence_count: 0,
            last_updated: now_iso(),
        }
    }
}

impl Default for TrustScorer {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_compute_trust_default() {
        let t = TrustScorer::compute_trust(1.0, 1.0);
        assert!((t - 0.5).abs() < f64::EPSILON);
    }

    #[test]
    fn test_compute_trust_zero_total() {
        let t = TrustScorer::compute_trust(0.0, 0.0);
        assert!((t - DEFAULT_TRUST).abs() < f64::EPSILON);
    }

    #[test]
    fn test_initial_score() {
        let s = TrustScorer::create_initial_score("agent", "a1", "default");
        assert!((s.trust_score - 0.5).abs() < f64::EPSILON);
        assert_eq!(s.evidence_count, 0);
        assert_eq!(s.target_type, "agent");
        assert_eq!(s.target_id, "a1");
    }

    #[test]
    fn test_store_success_increases_trust() {
        let mut s = TrustScorer::create_initial_score("agent", "a1", "default");
        TrustScorer::update_on_store_success(&mut s);
        assert!(s.trust_score > 0.5);
    }

    #[test]
    fn test_contradiction_decreases_trust() {
        let mut s = TrustScorer::create_initial_score("agent", "a1", "default");
        TrustScorer::update_on_contradiction(&mut s);
        assert!(s.trust_score < 0.5);
    }

    #[test]
    fn test_recall_hit_increases_trust() {
        let mut s = TrustScorer::create_initial_score("agent", "a1", "default");
        TrustScorer::update_on_recall_hit(&mut s);
        assert!(s.trust_score > 0.5);
    }

    #[test]
    fn test_deletion_decreases_trust() {
        let mut s = TrustScorer::create_initial_score("agent", "a1", "default");
        TrustScorer::update_on_deletion(&mut s);
        assert!(s.trust_score < 0.5);
    }

    #[test]
    fn test_decode_encode_roundtrip() {
        let (alpha, beta) = (3.0, 2.0);
        let (ts, ev) = TrustScorer::encode_beta(alpha, beta);
        let (a2, b2) = TrustScorer::decode_beta(ts, ev);
        assert!((a2 - alpha).abs() < 0.1);
        assert!((b2 - beta).abs() < 0.1);
    }

    #[test]
    fn test_idle_decay_no_effect_before_threshold() {
        let mut s = TrustScorer::create_initial_score("agent", "a1", "default");
        TrustScorer::update_on_store_success(&mut s);
        let trust_before = s.trust_score;
        TrustScorer::apply_idle_decay(&mut s, 29.0);
        assert!((s.trust_score - trust_before).abs() < f64::EPSILON);
    }

    #[test]
    fn test_idle_decay_moves_toward_prior() {
        let mut s = TrustScorer::create_initial_score("agent", "a1", "default");
        for _ in 0..5 {
            TrustScorer::update_on_store_success(&mut s);
        }
        let trust_before = s.trust_score;
        assert!(trust_before > 0.5);
        TrustScorer::apply_idle_decay(&mut s, 40.0);
        assert!(s.trust_score < trust_before);
        assert!(s.trust_score > 0.5);
    }
}
