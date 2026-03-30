//! Query-adaptive strategy classifier.
//!
//! Python source: retrieval/strategy.py
//!
//! QueryStrategyClassifier -> class QueryStrategyClassifier (retrieval/strategy.py)
//!
//! classify() -> classify() - determines query type and adjusts channel weights
//!
//! Query types: general, temporal, multi_hop, aggregation
//! Each type has preset weight adjustments for the 4 retrieval channels.

use std::collections::{HashMap, HashSet};
use regex::Regex;

// ---------------------------------------------------------------------------
// Strategy presets - per query-type weight multipliers
// ---------------------------------------------------------------------------

/// SYNC: Python retrieval/strategy.py strategy_presets + spreading_activation multipliers
fn strategy_presets() -> HashMap<&'static str, HashMap<&'static str, f64>> {
    let mut m = HashMap::new();
    m.insert("temporal", HashMap::from([
        ("semantic", 0.8), ("bm25", 1.5), ("entity_graph", 0.8), ("temporal", 2.0),
        ("spreading_activation", 0.5),
    ]));
    m.insert("multi_hop", HashMap::from([
        ("semantic", 1.0), ("bm25", 0.8), ("entity_graph", 2.0), ("temporal", 0.5),
        ("spreading_activation", 2.0),
    ]));
    m.insert("aggregation", HashMap::from([
        ("semantic", 1.2), ("bm25", 1.5), ("entity_graph", 1.0), ("temporal", 0.5),
        ("spreading_activation", 0.8),
    ]));
    m.insert("opinion", HashMap::from([
        ("semantic", 1.8), ("bm25", 0.6), ("entity_graph", 0.8), ("temporal", 0.3),
        ("spreading_activation", 0.5),
    ]));
    m.insert("factual", HashMap::from([
        ("semantic", 1.2), ("bm25", 1.4), ("entity_graph", 1.0), ("temporal", 0.6),
        ("spreading_activation", 0.8),
    ]));
    m.insert("entity", HashMap::from([
        ("semantic", 1.0), ("bm25", 1.5), ("entity_graph", 1.2), ("temporal", 0.5),
        ("spreading_activation", 1.0),
    ]));
    m.insert("general", HashMap::new());
    m
}

// ---------------------------------------------------------------------------
// Keyword sets
// ---------------------------------------------------------------------------

fn temporal_words() -> HashSet<&'static str> {
    [
        "when", "date", "time", "year", "month", "ago", "before", "after",
        "during", "last", "next", "recently", "earlier", "later", "since",
        "until", "while", "between", "january", "february", "march",
        "april", "may", "june", "july", "august", "september", "october",
        "november", "december",
    ].into_iter().collect()
}

const MULTI_HOP_PHRASES: &[&str] = &[
    "and then", "after that", "because", "how did",
    "as a result", "led to", "connection between", "relationship between",
];

fn aggregation_words() -> HashSet<&'static str> {
    [
        "all", "list", "every", "everything", "various", "different",
        "many", "several", "multiple", "summarize", "overview",
    ].into_iter().collect()
}

const OPINION_WORDS: &[&str] = &[
    "think", "feel", "opinion", "prefer", "favorite", "best", "worst",
    "believe", "like about", "dislike", "enjoy", "hate", "love",
];

fn sentence_starters() -> HashSet<&'static str> {
    [
        "What", "Where", "Who", "Which", "How", "When",
        "Does", "Did", "Can", "Could", "Would", "Should",
        "Are", "Is", "Was", "Were", "Has", "Have", "The", "Tell",
    ].into_iter().collect()
}

// ---------------------------------------------------------------------------
// QueryStrategy
// ---------------------------------------------------------------------------

#[derive(Debug, Clone)]
pub struct QueryStrategy {
    pub query_type: String,
    pub weights: HashMap<String, f64>,
    pub confidence: f64,
}

impl Default for QueryStrategy {
    fn default() -> Self {
        Self {
            query_type: "general".into(),
            weights: HashMap::new(),
            confidence: 0.5,
        }
    }
}

// ---------------------------------------------------------------------------
// QueryStrategyClassifier
// ---------------------------------------------------------------------------

pub struct QueryStrategyClassifier;

impl QueryStrategyClassifier {
    pub fn new() -> Self {
        Self
    }

    /// Classify query and return adapted weights.
    pub fn classify(
        &self,
        query: &str,
        base_weights: &HashMap<String, f64>,
    ) -> QueryStrategy {
        let qtype = self.detect_type(query);
        let presets = strategy_presets();
        let mut adapted = base_weights.clone();

        if let Some(preset) = presets.get(qtype.as_str()) {
            for (ch, &w) in preset {
                let base = base_weights.get(*ch).copied().unwrap_or(1.0);
                adapted.insert(ch.to_string(), base * w);
            }
        }

        let confidence = if qtype != "general" { 0.7 } else { 0.5 };
        QueryStrategy {
            query_type: qtype,
            weights: adapted,
            confidence,
        }
    }

    fn detect_type(&self, query: &str) -> String {
        let q = query.to_lowercase();
        // Strip punctuation for word matching
        let stripped = Regex::new(r"[^\w\s'-]").unwrap().replace_all(&q, "");
        let words: HashSet<&str> = stripped.split_whitespace().collect();

        // Check multi_hop BEFORE temporal
        if MULTI_HOP_PHRASES.iter().any(|p| q.contains(p)) {
            return "multi_hop".into();
        }
        if !words.is_disjoint(&temporal_words()) {
            return "temporal".into();
        }
        if !words.is_disjoint(&aggregation_words()) {
            return "aggregation".into();
        }
        if OPINION_WORDS.iter().any(|w| q.contains(w)) {
            return "opinion".into();
        }

        // Proper nouns - exclude common sentence starters
        let starters = sentence_starters();
        let proper_re = Regex::new(r"\b[A-Z][a-z]{1,}\b").unwrap();
        let proper_nouns: Vec<&str> = proper_re
            .find_iter(query)
            .map(|m| m.as_str())
            .filter(|s| !starters.contains(s))
            .collect();
        if proper_nouns.len() >= 2 {
            return "entity".into();
        }

        if q.starts_with("what ")
            || q.starts_with("where ")
            || q.starts_with("who ")
            || q.starts_with("which ")
            || q.starts_with("how ")
        {
            return "factual".into();
        }

        "general".into()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_temporal_query() {
        let c = QueryStrategyClassifier::new();
        let base = HashMap::from([
            ("semantic".into(), 1.0),
            ("bm25".into(), 1.0),
        ]);
        let s = c.classify("When did Alice start working?", &base);
        assert_eq!(s.query_type, "temporal");
    }

    #[test]
    fn test_multi_hop_query() {
        let c = QueryStrategyClassifier::new();
        let base = HashMap::new();
        let s = c.classify("What is the connection between Alice and Bob?", &base);
        assert_eq!(s.query_type, "multi_hop");
    }

    #[test]
    fn test_general_query() {
        let c = QueryStrategyClassifier::new();
        let base = HashMap::new();
        let s = c.classify("hello", &base);
        assert_eq!(s.query_type, "general");
    }
}
