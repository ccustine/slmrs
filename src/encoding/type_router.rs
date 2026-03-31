//! Typed memory router - classifies facts into typed stores.
//!
//! Python source: encoding/type_router.py
//!
//! Mode A keyword-based classification (zero LLM).
//!
//! Functions:
//!   classify_keywords() -> TypeRouter.classify() - keyword pattern matching
//!   route_facts()       -> batch classification of fact_type field
//!
//! Python's TypeRouter is a class; Rust uses standalone functions since no
//! state is needed for Mode A keyword classification.
//! Regex patterns match Python's OPINION_MARKERS, TEMPORAL_MARKERS, EPISODIC_MARKERS.

use std::sync::LazyLock;
use regex::Regex;

use crate::models::{AtomicFact, FactType};

// Keyword patterns for Mode A classification.

static OPINION_MARKERS: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(
        r"(?i)\b(think|believe|feel|prefer|like|love|hate|dislike|enjoy|opinion|seems?|probably|maybe|might|could be|i guess|personally|in my view|i'd say)\b"
    ).unwrap()
});

static TEMPORAL_MARKERS: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(
        r"(?i)\b(scheduled|deadline|appointment|planned|tomorrow|next week|next month|upcoming|due date|starts?|ends?|will happen|going to|plan to)\b"
    ).unwrap()
});

static EPISODIC_MARKERS: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(
        r"(?i)\b(went|visited|traveled|attended|met|saw|did|happened|occurred|took place|experienced)\b"
    ).unwrap()
});

/// Classify a fact's content into a FactType using keyword markers.
pub fn classify_keywords(text: &str) -> FactType {
    if OPINION_MARKERS.is_match(text) {
        return FactType::Opinion;
    }
    if TEMPORAL_MARKERS.is_match(text) {
        return FactType::Temporal;
    }
    if EPISODIC_MARKERS.is_match(text) {
        return FactType::Episodic;
    }
    FactType::Semantic
}

/// Classify and update fact_type for a batch of facts.
///
/// Returns new facts with updated fact_type field.
pub fn route_facts(facts: Vec<AtomicFact>) -> Vec<AtomicFact> {
    facts.into_iter().map(|mut fact| {
        fact.fact_type = classify_keywords(&fact.content);
        fact
    }).collect()
}
