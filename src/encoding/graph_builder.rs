//! Knowledge graph construction - builds edges between AtomicFacts.
//!
//! Python source: encoding/graph_builder.py
//!
//! GraphBuilder struct -> class GraphBuilder (encoding/graph_builder.py)
//!
//! Key methods:
//!   build_edges()         -> build_edges() - orchestrator for all edge types
//!   build_entity_edges()  -> inline in build_edges() - shared canonical entities
//!   build_temporal_edges() -> inline in build_edges() - exp-decay, 1-week window
//!   build_causal_edges()  -> inline in build_edges() - causal language markers
//!
//! Edge types (3 of 4 from Python):
//!   ENTITY:   shared canonical entity, weight 1.0
//!   TEMPORAL: exp-decay within 168h (1 week), bidirectional
//!   CAUSAL:   causal markers ("because", "led to", etc.), weight 0.8
//!   SEMANTIC: ANN similarity > 0.7 (Python only, requires embeddings - not ported)
//!
//! Constants match Python:
//!   TEMPORAL_MAX_HOURS=168.0, CAUSAL_WEIGHT=0.8, ENTITY_WEIGHT=1.0

use chrono::NaiveDate;
use std::sync::LazyLock;
use regex::Regex;
use std::collections::HashSet;

use crate::models::{AtomicFact, EdgeType, GraphEdge, new_id, now_iso};

/// Maximum temporal window in hours (1 week).
/// SYNC: must match _TEMPORAL_MAX_HOURS in Python encoding/graph_builder.py
const TEMPORAL_MAX_HOURS: f64 = 168.0;

/// Exponential decay constant in days.
const TEMPORAL_DECAY_DAYS: f64 = 30.0;

/// Entity edge weight (always 1.0).
const ENTITY_WEIGHT: f64 = 1.0;

/// Causal edge weight.
/// SYNC: must match _CAUSAL_WEIGHT in Python encoding/graph_builder.py
const CAUSAL_WEIGHT: f64 = 0.8;

/// Causal cue patterns.
static CAUSAL_CUES: LazyLock<Vec<Regex>> = LazyLock::new(|| {
    [
        r"(?i)\bbecause of\b",
        r"(?i)\bas a result\b",
        r"(?i)\bresulted in\b",
        r"(?i)\bin order to\b",
        r"(?i)\bso that\b",
        r"(?i)\bcaused by\b",
        r"(?i)\bdue to\b",
        r"(?i)\bled to\b",
        r"(?i)\btherefore\b",
        r"(?i)\bconsequently\b",
        r"(?i)\bbecause\b",
    ]
    .iter()
    .map(|p| Regex::new(p).unwrap())
    .collect()
});

/// Build knowledge graph edges between facts.
pub struct GraphBuilder {
    profile_id: String,
}

impl GraphBuilder {
    pub fn new(profile_id: &str) -> Self {
        Self {
            profile_id: profile_id.to_string(),
        }
    }

    /// Build all relevant edges for a set of facts.
    ///
    /// Creates entity edges (shared entities), temporal edges (close dates),
    /// and causal edges (causal language markers).
    pub fn build_edges(&self, facts: &[AtomicFact]) -> Vec<GraphEdge> {
        let mut edges = Vec::new();
        edges.extend(self.build_entity_edges(facts));
        edges.extend(self.build_temporal_edges(facts));
        edges.extend(self.build_causal_edges(facts));
        edges
    }

    /// ENTITY edges: shared canonical entities between facts.
    fn build_entity_edges(&self, facts: &[AtomicFact]) -> Vec<GraphEdge> {
        let mut edges = Vec::new();
        let mut seen_pairs: HashSet<(String, String)> = HashSet::new();

        for i in 0..facts.len() {
            for j in (i + 1)..facts.len() {
                let has_shared = facts[i]
                    .canonical_entities
                    .iter()
                    .any(|e| facts[j].canonical_entities.contains(e));

                if has_shared {
                    let pair = ordered_pair(&facts[i].fact_id, &facts[j].fact_id);
                    if seen_pairs.insert(pair) {
                        edges.push(GraphEdge {
                            edge_id: new_id(),
                            profile_id: self.profile_id.clone(),
                            source_id: facts[i].fact_id.clone(),
                            target_id: facts[j].fact_id.clone(),
                            edge_type: EdgeType::Entity,
                            weight: ENTITY_WEIGHT,
                            created_at: now_iso(),
                        });
                    }
                }
            }
        }
        edges
    }

    /// TEMPORAL edges: bidirectional, exp-decay weight, 1-week window.
    fn build_temporal_edges(&self, facts: &[AtomicFact]) -> Vec<GraphEdge> {
        let mut edges = Vec::new();
        let mut seen_pairs: HashSet<(String, String)> = HashSet::new();

        for i in 0..facts.len() {
            let date_i = match facts[i].observation_date.as_deref().and_then(parse_date) {
                Some(d) => d,
                None => continue,
            };

            for j in (i + 1)..facts.len() {
                // Must share at least one entity for temporal edge
                let has_shared_entity = facts[i]
                    .canonical_entities
                    .iter()
                    .any(|e| facts[j].canonical_entities.contains(e));
                if !has_shared_entity {
                    continue;
                }

                let date_j = match facts[j].observation_date.as_deref().and_then(parse_date) {
                    Some(d) => d,
                    None => continue,
                };

                let delta_days = (date_i - date_j).num_days().unsigned_abs() as f64;
                let delta_hours = delta_days * 24.0;
                if delta_hours > TEMPORAL_MAX_HOURS {
                    continue;
                }

                let pair = ordered_pair(&facts[i].fact_id, &facts[j].fact_id);
                if !seen_pairs.insert(pair) {
                    continue;
                }

                let weight = (-(delta_days / TEMPORAL_DECAY_DAYS)).exp().max(0.01);
                let weight = (weight * 10000.0).round() / 10000.0;

                // Forward edge
                edges.push(GraphEdge {
                    edge_id: new_id(),
                    profile_id: self.profile_id.clone(),
                    source_id: facts[i].fact_id.clone(),
                    target_id: facts[j].fact_id.clone(),
                    edge_type: EdgeType::Temporal,
                    weight,
                    created_at: now_iso(),
                });

                // Reverse edge
                edges.push(GraphEdge {
                    edge_id: new_id(),
                    profile_id: self.profile_id.clone(),
                    source_id: facts[j].fact_id.clone(),
                    target_id: facts[i].fact_id.clone(),
                    edge_type: EdgeType::Temporal,
                    weight,
                    created_at: now_iso(),
                });
            }
        }
        edges
    }

    /// CAUSAL edges: causal markers + shared entity.
    fn build_causal_edges(&self, facts: &[AtomicFact]) -> Vec<GraphEdge> {
        let mut edges = Vec::new();

        for i in 0..facts.len() {
            let has_causal = CAUSAL_CUES.iter().any(|p| p.is_match(&facts[i].content));
            if !has_causal || facts[i].canonical_entities.is_empty() {
                continue;
            }

            for j in 0..facts.len() {
                if i == j {
                    continue;
                }
                let has_shared = facts[i]
                    .canonical_entities
                    .iter()
                    .any(|e| facts[j].canonical_entities.contains(e));
                if !has_shared {
                    continue;
                }

                // Direction: other -> this (cause -> effect)
                edges.push(GraphEdge {
                    edge_id: new_id(),
                    profile_id: self.profile_id.clone(),
                    source_id: facts[j].fact_id.clone(),
                    target_id: facts[i].fact_id.clone(),
                    edge_type: EdgeType::Causal,
                    weight: CAUSAL_WEIGHT,
                    created_at: now_iso(),
                });
            }
        }
        edges
    }
}

fn ordered_pair(a: &str, b: &str) -> (String, String) {
    if a < b {
        (a.to_string(), b.to_string())
    } else {
        (b.to_string(), a.to_string())
    }
}

fn parse_date(raw: &str) -> Option<NaiveDate> {
    if let Ok(d) = NaiveDate::parse_from_str(raw, "%Y-%m-%d") {
        return Some(d);
    }
    if let Ok(dt) = chrono::NaiveDateTime::parse_from_str(raw, "%Y-%m-%dT%H:%M:%S") {
        return Some(dt.date());
    }
    if let Ok(dt) = chrono::NaiveDateTime::parse_from_str(raw, "%Y-%m-%d %H:%M:%S") {
        return Some(dt.date());
    }
    None
}
