//! Memory consolidator - ADD/UPDATE/SUPERSEDE/NOOP logic for incoming facts.
//!
//! Python source: encoding/consolidator.py
//!
//! consolidate() fn -> class MemoryConsolidator.consolidate() (encoding/consolidator.py)
//!
//! Decision logic (Mem0-style, same thresholds as Python):
//!   > 0.95: NOOP (near-duplicate) or SUPERSEDE (if contradicting)
//!   > 0.85: UPDATE (refines existing) or SUPERSEDE (if contradicting)
//!   < 0.85: ADD (new information)
//!
//! Score = 0.4 * entity_overlap(Jaccard) + 0.6 * content_similarity(word Jaccard)
//!
//! is_contradicting() -> keyword-based contradiction detection via NEGATION_MARKERS
//! + emotional valence difference (>1.2 with shared entities).
//!
//! Python version also uses embedding cosine similarity when available;
//! this Mode A implementation uses word-overlap only.
//!
//! Compares new facts against existing facts by content similarity and entity overlap.

use std::collections::HashSet;

use crate::models::{AtomicFact, ConsolidationActionType};

/// Negation markers for Mode A keyword contradiction detection.
/// SYNC: must match _NEGATION_MARKERS in Python encoding/consolidator.py
const NEGATION_MARKERS: &[&str] = &[
    "not", "no longer", "never", "stopped", "quit", "left",
    "changed", "moved", "divorced", "fired", "resigned",
    "broke up", "ended", "cancelled", "dropped", "switched",
    "former", "ex-", "previously", "used to", "no more",
];

/// Score thresholds.
/// SYNC: must match _NOOP_THRESHOLD/_MATCH_THRESHOLD in Python encoding/consolidator.py
const NOOP_THRESHOLD: f64 = 0.95;
const MATCH_THRESHOLD: f64 = 0.85;

/// Result of consolidation analysis.
#[derive(Debug, Clone)]
pub struct ConsolidationResult {
    pub action: ConsolidationActionType,
    pub matched_fact_id: Option<String>,
    pub reason: String,
}

/// Consolidate a new fact against a set of existing facts.
///
/// Returns the appropriate action (Add/Update/Supersede/Noop).
pub fn consolidate(
    new_fact: &AtomicFact,
    existing_facts: &[AtomicFact],
) -> ConsolidationResult {
    if existing_facts.is_empty() {
        return ConsolidationResult {
            action: ConsolidationActionType::Add,
            matched_fact_id: None,
            reason: "no matching facts".into(),
        };
    }

    // Find best candidate by entity overlap + content similarity
    let mut best_fact: Option<&AtomicFact> = None;
    let mut best_score: f64 = 0.0;

    for existing in existing_facts {
        let entity_overlap = jaccard_str(
            &new_fact.canonical_entities,
            &existing.canonical_entities,
        );
        let content_sim = word_overlap_similarity(&new_fact.content, &existing.content);
        let combined = 0.4 * entity_overlap + 0.6 * content_sim;

        if combined > best_score {
            best_score = combined;
            best_fact = Some(existing);
        }
    }

    let best = match best_fact {
        Some(f) => f,
        None => {
            return ConsolidationResult {
                action: ConsolidationActionType::Add,
                matched_fact_id: None,
                reason: "no matching facts".into(),
            };
        }
    };

    if best_score > NOOP_THRESHOLD {
        if is_contradicting(new_fact, best) {
            return ConsolidationResult {
                action: ConsolidationActionType::Supersede,
                matched_fact_id: Some(best.fact_id.clone()),
                reason: format!("contradiction detected (score={:.3})", best_score),
            };
        }
        return ConsolidationResult {
            action: ConsolidationActionType::Noop,
            matched_fact_id: Some(best.fact_id.clone()),
            reason: format!("near-duplicate (score={:.3})", best_score),
        };
    }

    if best_score > MATCH_THRESHOLD {
        if is_contradicting(new_fact, best) {
            return ConsolidationResult {
                action: ConsolidationActionType::Supersede,
                matched_fact_id: Some(best.fact_id.clone()),
                reason: format!("contradiction detected (score={:.3})", best_score),
            };
        }
        if new_fact.fact_type == best.fact_type {
            return ConsolidationResult {
                action: ConsolidationActionType::Update,
                matched_fact_id: Some(best.fact_id.clone()),
                reason: format!("refines existing (score={:.3})", best_score),
            };
        }
    }

    ConsolidationResult {
        action: ConsolidationActionType::Add,
        matched_fact_id: None,
        reason: format!("new information (best_score={:.3})", best_score),
    }
}

/// Keyword-based contradiction detection (Mode A).
pub fn is_contradicting(fact_a: &AtomicFact, fact_b: &AtomicFact) -> bool {
    let text_a = fact_a.content.to_lowercase();
    let text_b = fact_b.content.to_lowercase();

    for marker in NEGATION_MARKERS {
        let in_a = text_a.contains(marker);
        let in_b = text_b.contains(marker);
        if in_a != in_b {
            return true;
        }
    }

    // Opposing emotional valence with shared entities
    let shared: Vec<_> = fact_a
        .canonical_entities
        .iter()
        .filter(|e| fact_b.canonical_entities.contains(e))
        .collect();
    if !shared.is_empty() {
        let valence_diff = (fact_a.emotional_valence - fact_b.emotional_valence).abs();
        if valence_diff > 1.2 {
            return true;
        }
    }

    false
}

/// Simple word-overlap similarity (Jaccard on word sets).
fn word_overlap_similarity(a: &str, b: &str) -> f64 {
    let words_a: HashSet<String> = a.to_lowercase()
        .split_whitespace()
        .map(String::from)
        .collect();
    let words_b: HashSet<String> = b.to_lowercase()
        .split_whitespace()
        .map(String::from)
        .collect();
    if words_a.is_empty() && words_b.is_empty() {
        return 0.0;
    }
    let intersection = words_a.intersection(&words_b).count();
    let union = words_a.union(&words_b).count();
    if union == 0 { 0.0 } else { intersection as f64 / union as f64 }
}

/// Jaccard similarity for string slices.
fn jaccard_str(a: &[String], b: &[String]) -> f64 {
    let set_a: HashSet<&String> = a.iter().collect();
    let set_b: HashSet<&String> = b.iter().collect();
    if set_a.is_empty() && set_b.is_empty() {
        return 0.0;
    }
    let intersection = set_a.intersection(&set_b).count();
    let union = set_a.union(&set_b).count();
    if union == 0 { 0.0 } else { intersection as f64 / union as f64 }
}
