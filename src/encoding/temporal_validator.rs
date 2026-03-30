//! Temporal Intelligence -- contradiction detection and fact invalidation.
//!
//! Python source: encoding/temporal_validator.py
//!
//! TemporalValidator            -> class TemporalValidator (encoding/temporal_validator.py)
//! validate_and_invalidate()    -> TemporalValidator.validate_and_invalidate()
//! detect_contradictions()      -> TemporalValidator.detect_contradiction()
//! invalidate_fact()            -> TemporalValidator.invalidate_fact()
//! is_temporally_valid()        -> TemporalValidator.is_temporally_valid()
//! entity_based_candidates()    -> TemporalValidator._entity_based_candidates()
//! detect_negation_contradiction() -> (inline heuristic, Python uses sheaf + LLM)
//!
//! SYNC constants:
//!   EXPIRATION_TRUST_PENALTY = -0.2  -> TemporalValidator.EXPIRATION_TRUST_PENALTY
//!   Config defaults                  -> TemporalValidatorConfig in core/config.py
//!   NEGATION_MARKERS                 -> (Rust heuristic, Python uses sheaf coboundary)
//!
//! Implements full bi-temporal validity tracking with 4 timestamps:
//!   valid_from, valid_until (event time), system_created_at, system_expired_at (transaction time)
//! Contradiction detection via entity overlap + negation markers (Mode A).
//! Mode B/C LLM verification not yet ported (uses sheaf pre-filter + LLM in Python).
//!
//! NEVER imports engine.rs (Rule 06).
//! Receives components via constructor.

use tracing::{debug, info};

use crate::config::TemporalValidatorConfig;
use crate::models::*;
use crate::storage::database::DatabaseManager;

/// Result of a contradiction invalidation action.
#[derive(Debug, Clone)]
pub struct InvalidationAction {
    pub old_fact_id: String,
    pub new_fact_id: String,
    pub reason: String,
    pub severity: f64,
}

/// Detected contradiction between two facts.
#[derive(Debug, Clone)]
pub struct Contradiction {
    pub fact_id_a: String,
    pub fact_id_b: String,
    pub severity: f64,
    pub description: String,
}

/// Validates temporal consistency and manages fact invalidation.
///
/// Components received via constructor (NOT the engine - Rule 06).
pub struct TemporalValidator<'a> {
    db: &'a DatabaseManager,
    config: TemporalValidatorConfig,
}

impl<'a> TemporalValidator<'a> {
    pub fn new(db: &'a DatabaseManager, config: TemporalValidatorConfig) -> Self {
        Self { db, config }
    }

    /// Check new fact for contradictions and invalidate old facts.
    ///
    /// Python source: TemporalValidator.validate_and_invalidate()
    ///
    /// Algorithm:
    /// 1. Detect contradictions (entity overlap + negation markers for Mode A).
    /// 2. For each contradiction: invalidate old fact (set system_expired_at).
    /// 3. Return list of invalidation actions.
    pub fn validate_and_invalidate(
        &self,
        new_fact: &AtomicFact,
        profile_id: &str,
    ) -> Vec<InvalidationAction> {
        if !self.config.enabled {
            return vec![];
        }

        let contradictions = self.detect_contradictions(new_fact, profile_id);
        if contradictions.is_empty() {
            return vec![];
        }

        let mut actions = Vec::new();
        for contradiction in &contradictions {
            // Invalidate the old fact (bi-temporal)
            self.invalidate_fact(
                &contradiction.fact_id_b,
                &new_fact.fact_id,
                &contradiction.description,
                profile_id,
            );

            actions.push(InvalidationAction {
                old_fact_id: contradiction.fact_id_b.clone(),
                new_fact_id: new_fact.fact_id.clone(),
                reason: contradiction.description.clone(),
                severity: contradiction.severity,
            });
        }

        if !actions.is_empty() {
            info!(
                "Temporal: invalidated {} facts due to new fact {}",
                actions.len(),
                new_fact.fact_id
            );
        }

        actions
    }

    /// Detect contradictions between new fact and existing facts.
    ///
    /// Python source: TemporalValidator.detect_contradiction()
    ///
    /// Mode A: entity overlap + negation marker detection (no LLM).
    /// Mode B/C would add LLM verification as a second stage (not yet ported).
    pub fn detect_contradictions(
        &self,
        new_fact: &AtomicFact,
        profile_id: &str,
    ) -> Vec<Contradiction> {
        // Find candidate facts with entity overlap
        let candidates = self.entity_based_candidates(new_fact, profile_id);

        let mut contradictions = Vec::new();
        for candidate_id in candidates.iter().take(self.config.max_llm_checks) {
            let other = match self.db.get_fact_by_id(candidate_id) {
                Ok(Some(f)) => f,
                _ => continue,
            };

            // Mode A: rule-based negation detection
            if let Some(severity) = detect_negation_contradiction(
                &new_fact.content,
                &other.content,
            ) {
                if severity > self.config.contradiction_threshold {
                    contradictions.push(Contradiction {
                        fact_id_a: new_fact.fact_id.clone(),
                        fact_id_b: candidate_id.clone(),
                        severity,
                        description: format!(
                            "Negation contradiction detected (severity: {severity:.3})"
                        ),
                    });
                }
            }
        }

        contradictions
    }

    /// Invalidate a fact by setting system_expired_at.
    ///
    /// Python source: TemporalValidator.invalidate_fact()
    ///
    /// BI-TEMPORAL INTEGRITY: sets system_expired_at timestamp.
    /// NEVER deletes the fact (Rule 17: immutability).
    /// Double invalidation is idempotent.
    pub fn invalidate_fact(
        &self,
        fact_id: &str,
        invalidated_by: &str,
        reason: &str,
        profile_id: &str,
    ) {
        // Check if temporal record exists
        match self.db.get_temporal_validity(fact_id) {
            Ok(Some(tv)) if tv.system_expired_at.is_some() => {
                // Already invalidated - idempotent
                debug!("Fact {fact_id} already invalidated, skipping");
                return;
            }
            Ok(Some(_)) => {
                // Existing record, update it
                let _ = self.db.invalidate_fact_temporal(fact_id, invalidated_by, reason);
            }
            Ok(None) => {
                // No record exists, create one then invalidate
                let tv = FactTemporalValidity {
                    fact_id: fact_id.into(),
                    profile_id: profile_id.into(),
                    valid_from: None,
                    valid_until: None,
                    system_created_at: now_iso(),
                    system_expired_at: None,
                    invalidated_by: None,
                    invalidation_reason: None,
                };
                let _ = self.db.store_temporal_validity(&tv);
                let _ = self.db.invalidate_fact_temporal(fact_id, invalidated_by, reason);
            }
            Err(e) => {
                debug!("Temporal validity lookup failed for {fact_id}: {e}");
                return;
            }
        }

        debug!("Invalidated fact {fact_id} by {invalidated_by}: {reason}");
    }

    /// Check if a fact is currently temporally valid.
    ///
    /// Python source: TemporalValidator.is_temporally_valid()
    pub fn is_temporally_valid(&self, fact_id: &str) -> bool {
        match self.db.get_temporal_validity(fact_id) {
            Ok(Some(tv)) => {
                tv.valid_until.is_none() && tv.system_expired_at.is_none()
            }
            Ok(None) => true, // No record = assumed valid
            Err(_) => true,   // Fail open
        }
    }

    /// Find contradiction candidates by entity overlap.
    ///
    /// Python source: TemporalValidator._entity_based_candidates()
    fn entity_based_candidates(
        &self,
        new_fact: &AtomicFact,
        profile_id: &str,
    ) -> Vec<String> {
        if new_fact.canonical_entities.is_empty() {
            return vec![];
        }

        // Get all facts for the profile, filter by entity overlap
        let all_facts = match self.db.get_facts_by_profile(profile_id, 1000) {
            Ok(facts) => facts,
            Err(_) => return vec![],
        };

        let new_entities: std::collections::HashSet<&str> = new_fact
            .canonical_entities
            .iter()
            .map(|e| e.as_str())
            .collect();

        let mut candidates: Vec<String> = all_facts
            .iter()
            .filter(|f| f.fact_id != new_fact.fact_id)
            .filter(|f| {
                f.canonical_entities
                    .iter()
                    .any(|e| new_entities.contains(e.as_str()))
            })
            .map(|f| f.fact_id.clone())
            .collect();

        candidates.truncate(10);
        candidates
    }
}

/// Detect negation-based contradiction between two fact contents.
///
/// Simple heuristic: checks for negation markers ("not", "no longer",
/// "isn't", "doesn't", etc.) in facts that share key terms.
///
/// Returns Some(severity) if contradiction detected, None otherwise.
fn detect_negation_contradiction(content_a: &str, content_b: &str) -> Option<f64> {
    let a_lower = content_a.to_lowercase();
    let b_lower = content_b.to_lowercase();

    // Check if they share significant words (entity-like)
    let a_words: std::collections::HashSet<&str> = a_lower
        .split_whitespace()
        .filter(|w| w.len() > 4)
        .collect();
    let b_words: std::collections::HashSet<&str> = b_lower
        .split_whitespace()
        .filter(|w| w.len() > 4)
        .collect();

    let overlap: usize = a_words.intersection(&b_words).count();
    if overlap < 2 {
        return None; // Not enough shared context
    }

    // SYNC: negation markers - Rust heuristic for Mode A contradiction detection.
    // Python uses sheaf coboundary norm (_sheaf_contradiction) or LLM (_llm_contradiction).
    const NEGATION_MARKERS: &[&str] = &[
        " not ", " no longer ", " isn't ", " doesn't ", " don't ",
        " won't ", " can't ", " never ", " stopped ", " quit ",
        " left ", " former ", " previously ", " was ",
    ];

    let a_has_negation = NEGATION_MARKERS.iter().any(|m| a_lower.contains(m));
    let b_has_negation = NEGATION_MARKERS.iter().any(|m| b_lower.contains(m));

    // Contradiction = one has negation, the other doesn't
    if a_has_negation != b_has_negation {
        let severity = 0.5 + (overlap as f64 * 0.1).min(0.4);
        Some(severity)
    } else {
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_negation_contradiction_detected() {
        let severity = detect_negation_contradiction(
            "Chris prefers using Python for scripting tasks",
            "Chris does not prefer using Python for scripting",
        );
        assert!(severity.is_some());
        assert!(severity.unwrap() > 0.45);
    }

    #[test]
    fn test_negation_no_contradiction_same_polarity() {
        let severity = detect_negation_contradiction(
            "Chris likes using Rust for systems programming",
            "Chris enjoys using Rust for systems development",
        );
        assert!(severity.is_none());
    }

    #[test]
    fn test_negation_no_overlap() {
        let severity = detect_negation_contradiction(
            "The weather is nice today",
            "Chris doesn't like Python",
        );
        assert!(severity.is_none());
    }

    #[test]
    fn test_is_temporally_valid_no_record() {
        let db = crate::storage::database::DatabaseManager::new(
            &std::env::temp_dir().join(format!("slmrs_tv_{}", new_id())).join("test.db"),
        ).unwrap();
        let config = TemporalValidatorConfig::default();
        let validator = TemporalValidator::new(&db, config);

        assert!(validator.is_temporally_valid("nonexistent"));
    }

    #[test]
    fn test_invalidation_creates_record() {
        let dir = std::env::temp_dir().join(format!("slmrs_tv_{}", new_id()));
        let db = crate::storage::database::DatabaseManager::new(
            &dir.join("test.db"),
        ).unwrap();
        let config = TemporalValidatorConfig::default();
        let validator = TemporalValidator::new(&db, config);

        // Create a prerequisite fact
        let mem = MemoryRecord {
            memory_id: "mem1".into(),
            profile_id: "default".into(),
            content: "test".into(),
            ..Default::default()
        };
        db.store_memory(&mem).unwrap();
        let fact = AtomicFact {
            fact_id: "fact1".into(),
            memory_id: "mem1".into(),
            profile_id: "default".into(),
            content: "Chris likes Python".into(),
            ..Default::default()
        };
        db.store_fact(&fact).unwrap();

        // Should be valid initially (no record)
        assert!(validator.is_temporally_valid("fact1"));

        // Invalidate
        validator.invalidate_fact("fact1", "fact2", "contradicted", "default");

        // Should be invalid now
        assert!(!validator.is_temporally_valid("fact1"));
    }

    #[test]
    fn test_invalidation_idempotent() {
        let dir = std::env::temp_dir().join(format!("slmrs_tv_{}", new_id()));
        let db = crate::storage::database::DatabaseManager::new(
            &dir.join("test.db"),
        ).unwrap();
        let config = TemporalValidatorConfig::default();
        let validator = TemporalValidator::new(&db, config);

        // Create prerequisite
        let mem = MemoryRecord {
            memory_id: "mem1".into(),
            profile_id: "default".into(),
            content: "test".into(),
            ..Default::default()
        };
        db.store_memory(&mem).unwrap();
        db.store_fact(&AtomicFact {
            fact_id: "fact1".into(),
            memory_id: "mem1".into(),
            profile_id: "default".into(),
            content: "test".into(),
            ..Default::default()
        }).unwrap();

        // Double invalidation should not error
        validator.invalidate_fact("fact1", "fact2", "reason1", "default");
        validator.invalidate_fact("fact1", "fact3", "reason2", "default");

        assert!(!validator.is_temporally_valid("fact1"));
    }
}
