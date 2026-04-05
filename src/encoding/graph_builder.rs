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

    /// Build edges where at least one endpoint is a newly stored fact.
    ///
    /// This avoids O(n^2) re-creation of edges between existing facts on every
    /// store operation. `new_facts` are the just-stored facts, `all_facts`
    /// includes both new and existing, `new_ids` identifies which are new.
    pub fn build_edges_for_new(
        &self,
        _new_facts: &[AtomicFact],
        all_facts: &[AtomicFact],
        new_ids: &HashSet<&str>,
    ) -> Vec<GraphEdge> {
        let full_edges = self.build_edges(all_facts);
        // Keep only edges where at least one endpoint is new
        full_edges
            .into_iter()
            .filter(|e| {
                new_ids.contains(e.source_id.as_str())
                    || new_ids.contains(e.target_id.as_str())
            })
            .collect()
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
    ///
    /// Facts close in time are inherently related by temporal proximity.
    /// Shared entities boost weight but are not required.
    fn build_temporal_edges(&self, facts: &[AtomicFact]) -> Vec<GraphEdge> {
        let mut edges = Vec::new();
        let mut seen_pairs: HashSet<(String, String)> = HashSet::new();

        for i in 0..facts.len() {
            let date_i = match parse_fact_date(&facts[i]) {
                Some(d) => d,
                None => continue,
            };

            for j in (i + 1)..facts.len() {
                let date_j = match parse_fact_date(&facts[j]) {
                    Some(d) => d,
                    None => continue,
                };

                let delta_days = (date_i - date_j).num_days().unsigned_abs() as f64;
                let delta_hours = delta_days * 24.0;

                // Shared entities get full 1-week window
                let has_shared_entity = !facts[i].canonical_entities.is_empty()
                    && facts[i]
                        .canonical_entities
                        .iter()
                        .any(|e| facts[j].canonical_entities.contains(e));

                let same_session = !facts[i].session_id.is_empty()
                    && facts[i].session_id == facts[j].session_id;

                // Without shared entities: restrict to same session or same day
                if !has_shared_entity {
                    if !same_session && delta_hours > 24.0 {
                        continue;
                    }
                } else if delta_hours > TEMPORAL_MAX_HOURS {
                    continue;
                }

                let pair = ordered_pair(&facts[i].fact_id, &facts[j].fact_id);
                if !seen_pairs.insert(pair) {
                    continue;
                }

                let base_weight = (-(delta_days / TEMPORAL_DECAY_DAYS)).exp().max(0.01);
                let weight = if has_shared_entity {
                    base_weight // full weight when entities match
                } else {
                    base_weight * 0.5 // half weight for pure temporal proximity
                };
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

    /// CAUSAL edges: causal markers + shared entity or session proximity.
    ///
    /// Facts containing causal language ("because", "therefore", etc.) are
    /// connected to other facts that share entities or the same session.
    fn build_causal_edges(&self, facts: &[AtomicFact]) -> Vec<GraphEdge> {
        let mut edges = Vec::new();

        for i in 0..facts.len() {
            let has_causal = CAUSAL_CUES.iter().any(|p| p.is_match(&facts[i].content));
            if !has_causal {
                continue;
            }

            for j in 0..facts.len() {
                if i == j {
                    continue;
                }

                // Connect if: shared entity, same session, or same day
                let has_shared_entity = !facts[i].canonical_entities.is_empty()
                    && facts[i]
                        .canonical_entities
                        .iter()
                        .any(|e| facts[j].canonical_entities.contains(e));

                let same_session = !facts[i].session_id.is_empty()
                    && facts[i].session_id == facts[j].session_id;

                let same_day = match (parse_fact_date(&facts[i]), parse_fact_date(&facts[j])) {
                    (Some(di), Some(dj)) => di == dj,
                    _ => false,
                };

                if !has_shared_entity && !same_session && !same_day {
                    continue;
                }

                let weight = if has_shared_entity {
                    CAUSAL_WEIGHT
                } else {
                    CAUSAL_WEIGHT * 0.6 // lower weight for session-only proximity
                };

                // Direction: other -> this (cause -> effect)
                edges.push(GraphEdge {
                    edge_id: new_id(),
                    profile_id: self.profile_id.clone(),
                    source_id: facts[j].fact_id.clone(),
                    target_id: facts[i].fact_id.clone(),
                    edge_type: EdgeType::Causal,
                    weight,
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

/// Extract a date from a fact, trying observation_date first, then created_at.
fn parse_fact_date(fact: &AtomicFact) -> Option<NaiveDate> {
    if let Some(ref obs) = fact.observation_date {
        if let Some(d) = parse_date(obs) {
            return Some(d);
        }
    }
    // Fall back to created_at timestamp
    parse_date(&fact.created_at)
}

fn parse_date(raw: &str) -> Option<NaiveDate> {
    if let Ok(d) = NaiveDate::parse_from_str(raw, "%Y-%m-%d") {
        return Some(d);
    }
    // Strip trailing 'Z' for UTC timestamps
    let raw_no_z = raw.strip_suffix('Z').unwrap_or(raw);
    if let Ok(dt) = chrono::NaiveDateTime::parse_from_str(raw_no_z, "%Y-%m-%dT%H:%M:%S") {
        return Some(dt.date());
    }
    if let Ok(dt) = chrono::NaiveDateTime::parse_from_str(raw_no_z, "%Y-%m-%d %H:%M:%S") {
        return Some(dt.date());
    }
    // Try RFC 3339 (with timezone offset like +00:00)
    if let Ok(dt) = chrono::DateTime::parse_from_rfc3339(raw) {
        return Some(dt.naive_utc().date());
    }
    None
}
