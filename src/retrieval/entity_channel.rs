//! Entity graph channel with spreading activation (SA-RAG pattern).
//!
//! Python source: retrieval/entity_channel.py
//!
//! EntityGraphChannel struct -> class EntityGraphChannel (retrieval/entity_channel.py)
//!
//! search() -> search() - extract query entities, spreading activation through graph
//!
//! extract_query_entities() -> extract_query_entities() - title-case + regex extraction
//!
//! Spreading activation: query entities seed activation, which propagates through
//! shared-entity edges with exponential decay. Facts accumulate activation scores.

use std::collections::{HashMap, HashSet};
use regex::Regex;

use crate::models::AtomicFact;

// ---------------------------------------------------------------------------
// Entity stop words (for query entity extraction)
// ---------------------------------------------------------------------------

fn entity_stop() -> HashSet<&'static str> {
    [
        "what", "when", "where", "who", "which", "how", "does", "did",
        "the", "that", "this", "there", "then", "than", "they", "them",
        "have", "has", "had", "been", "being", "about", "after", "before",
        "from", "into", "with", "some", "other", "would", "could", "should",
        "will", "because", "also", "just", "like", "know", "think",
        "feel", "want", "need", "make", "take", "give", "tell", "said",
        "wow", "gonna", "got", "by", "thanks", "thank", "hey", "hi",
        "hello", "bye", "good", "great", "nice", "cool", "right",
        "let", "can", "might", "much", "many", "more", "most",
        "something", "anything", "everything", "nothing", "someone",
        "it", "my", "your", "our", "their", "me", "you", "we", "us",
        "do", "if", "or", "no", "to", "at", "on", "in", "so",
        "go", "come", "see", "look", "say", "ask", "try", "keep",
        "yes", "yeah", "sure", "okay", "ok", "really", "actually",
        "maybe", "well", "still", "even", "very",
    ].into_iter().collect()
}

// ---------------------------------------------------------------------------
// Query entity extraction
// ---------------------------------------------------------------------------

/// Extract entity candidates from query (handles both cases).
/// Finds proper nouns in original + title-cased text, plus quoted phrases.
pub fn extract_query_entities(query: &str) -> Vec<String> {
    let stops = entity_stop();
    let proper_re = Regex::new(r"\b[A-Z][a-z]{1,}\b").unwrap();
    let quoted_re = Regex::new(r#""([^"]+)""#).unwrap();

    let mut candidates: Vec<String> = Vec::new();
    let mut seen: HashSet<String> = HashSet::new();

    let add = |name: &str, seen: &mut HashSet<String>, candidates: &mut Vec<String>| {
        let lo = name.to_lowercase();
        if !seen.contains(&lo) && !stops.contains(lo.as_str()) && name.len() >= 2 {
            seen.insert(lo);
            candidates.push(name.to_string());
        }
    };

    // Proper nouns from original text
    for m in proper_re.find_iter(query) {
        add(m.as_str(), &mut seen, &mut candidates);
    }

    // Proper nouns from title-cased text
    let title_cased = title_case(query);
    for m in proper_re.find_iter(&title_cased) {
        add(m.as_str(), &mut seen, &mut candidates);
    }

    // Quoted phrases
    for cap in quoted_re.captures_iter(query) {
        if let Some(m) = cap.get(1) {
            let phrase = m.as_str().trim();
            add(phrase, &mut seen, &mut candidates);
        }
    }

    candidates
}

fn title_case(s: &str) -> String {
    s.split_whitespace()
        .map(|word| {
            let mut chars = word.chars();
            match chars.next() {
                None => String::new(),
                Some(c) => {
                    let upper: String = c.to_uppercase().collect();
                    let rest: String = chars.collect();
                    format!("{}{}", upper, rest)
                }
            }
        })
        .collect::<Vec<_>>()
        .join(" ")
}

// ---------------------------------------------------------------------------
// EntityGraphChannel
// ---------------------------------------------------------------------------

/// Entity-fact adjacency: maps entity name (lowercased) -> set of fact indices.
struct EntityFactIndex {
    entity_to_facts: HashMap<String, Vec<usize>>,
    fact_entities: Vec<Vec<String>>,
}

impl EntityFactIndex {
    fn build(facts: &[AtomicFact]) -> Self {
        let mut entity_to_facts: HashMap<String, Vec<usize>> = HashMap::new();
        let mut fact_entities: Vec<Vec<String>> = Vec::with_capacity(facts.len());

        for (i, fact) in facts.iter().enumerate() {
            let mut entities = Vec::new();
            // Use canonical_entities if available, else entities
            let ent_list = if !fact.canonical_entities.is_empty() {
                &fact.canonical_entities
            } else {
                &fact.entities
            };
            for e in ent_list {
                let lo = e.to_lowercase();
                entity_to_facts.entry(lo.clone()).or_default().push(i);
                entities.push(lo);
            }
            fact_entities.push(entities);
        }

        Self { entity_to_facts, fact_entities }
    }
}

pub struct EntityGraphChannel {
    decay: f64,
    threshold: f64,
    max_hops: usize,
}

impl EntityGraphChannel {
    pub fn new(decay: f64, threshold: f64, max_hops: usize) -> Self {
        Self { decay, threshold, max_hops }
    }

    /// Search via entity graph with spreading activation.
    ///
    /// Returns (fact_id, activation_score) sorted descending.
    pub fn search(
        &self,
        query: &str,
        facts: &[AtomicFact],
        top_k: usize,
    ) -> Vec<(String, f64)> {
        let raw_entities = extract_query_entities(query);
        if raw_entities.is_empty() {
            return Vec::new();
        }

        let index = EntityFactIndex::build(facts);
        let query_ents: Vec<String> = raw_entities.iter().map(|e| e.to_lowercase()).collect();

        // Seed activation from direct entity-linked facts
        let mut activation: HashMap<usize, f64> = HashMap::new();

        for ent in &query_ents {
            if let Some(fact_indices) = index.entity_to_facts.get(ent) {
                for &idx in fact_indices {
                    let cur = activation.get(&idx).copied().unwrap_or(0.0);
                    activation.insert(idx, cur.max(1.0));
                }
            }
        }

        if activation.is_empty() {
            return Vec::new();
        }

        // Spreading activation through entity overlap
        let mut frontier: HashSet<usize> = activation.keys().copied().collect();
        let mut visited_entities: HashSet<String> = query_ents.into_iter().collect();

        for hop in 1..self.max_hops {
            let hop_decay = self.decay.powi(hop as i32);
            if hop_decay < self.threshold {
                break;
            }

            let mut next_frontier: HashSet<usize> = HashSet::new();

            // Discover new entities from frontier facts
            for &fid in &frontier {
                for ent in &index.fact_entities[fid] {
                    if visited_entities.contains(ent) {
                        continue;
                    }
                    visited_entities.insert(ent.clone());

                    // Activate all facts linked to this entity
                    if let Some(linked) = index.entity_to_facts.get(ent) {
                        for &linked_idx in linked {
                            let propagated = activation.get(&fid).copied().unwrap_or(0.0) * self.decay;
                            if propagated >= self.threshold
                                && propagated > activation.get(&linked_idx).copied().unwrap_or(0.0)
                            {
                                activation.insert(linked_idx, propagated);
                                next_frontier.insert(linked_idx);
                            }
                        }
                    }
                }
            }

            frontier = next_frontier;
            if frontier.is_empty() {
                break;
            }
        }

        let mut results: Vec<(String, f64)> = activation
            .into_iter()
            .filter(|(_, sc)| *sc >= self.threshold)
            .map(|(idx, sc)| (facts[idx].fact_id.clone(), sc))
            .collect();

        results.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
        results.truncate(top_k);
        results
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_extract_entities() {
        let entities = extract_query_entities("What did Alice and Bob do?");
        let names: Vec<&str> = entities.iter().map(|s| s.as_str()).collect();
        assert!(names.contains(&"Alice"));
        assert!(names.contains(&"Bob"));
    }

    #[test]
    fn test_extract_no_entities() {
        // Single-char words don't match the [A-Z][a-z]{1,} regex (need 2+ chars)
        // and "a" / "I" are in entity stop
        let entities = extract_query_entities("a]");
        assert!(entities.is_empty());
    }

    #[test]
    fn test_title_case() {
        assert_eq!(title_case("hello world"), "Hello World");
    }
}
