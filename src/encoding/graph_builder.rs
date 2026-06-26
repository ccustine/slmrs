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

/// Max entity edges per shared entity during incremental build.
/// Lowered from uncapped to 5 to prevent graph explosion on popular entities.
/// SYNC: Python v3.4.59 lowered from 20 to 5 (_MAX_ENTITY_EDGES_PER_ENTITY).
const MAX_ENTITY_EDGES_PER_ENTITY: usize = 5;

/// Max causal edges per shared entity during incremental build.
/// SYNC: Python v3.4.59 lowered from 20 to 5 (_MAX_CAUSAL_EDGES_PER_ENTITY).
const MAX_CAUSAL_EDGES_PER_ENTITY: usize = 5;

/// Max temporal edges per fact. Without this, 15K facts in a 1-week window
/// produces O(n^2) = 225M bidirectional temporal edges.
const MAX_TEMPORAL_EDGES_PER_FACT: usize = 10;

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
    /// Only compares new facts against existing facts (and new-vs-new for
    /// multi-fact extractions), avoiding the O(n^2) all-vs-all scan.
    pub fn build_edges_for_new(
        &self,
        new_facts: &[AtomicFact],
        existing_facts: &[AtomicFact],
        _new_ids: &HashSet<&str>,
    ) -> Vec<GraphEdge> {
        let mut edges = Vec::new();
        edges.extend(self.build_entity_edges_incremental(new_facts, existing_facts));
        edges.extend(self.build_temporal_edges_incremental(new_facts, existing_facts));
        edges.extend(self.build_causal_edges_incremental(new_facts, existing_facts));
        edges
    }

    /// ENTITY edges: shared canonical entities between facts.
    /// Capped to MAX_ENTITY_EDGES_PER_ENTITY per entity per fact to prevent explosion.
    fn build_entity_edges(&self, facts: &[AtomicFact]) -> Vec<GraphEdge> {
        use std::collections::HashMap;
        let mut edges = Vec::new();
        let mut seen_pairs: HashSet<(String, String)> = HashSet::new();

        // Build entity -> fact indices map for efficient lookup
        let mut entity_facts: HashMap<String, Vec<usize>> = HashMap::new();
        for (i, fact) in facts.iter().enumerate() {
            for entity in &fact.canonical_entities {
                let lo = entity.to_lowercase();
                entity_facts.entry(lo).or_default().push(i);
            }
        }

        // For each fact, connect to up to MAX_ENTITY_EDGES_PER_ENTITY others per shared entity
        for (i, fact) in facts.iter().enumerate() {
            for entity in &fact.canonical_entities {
                let lo = entity.to_lowercase();
                let mut count = 0usize;
                if let Some(indices) = entity_facts.get(&lo) {
                    for &j in indices {
                        if count >= MAX_ENTITY_EDGES_PER_ENTITY {
                            break;
                        }
                        if j <= i {
                            continue;
                        }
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
                            count += 1;
                        }
                    }
                }
            }
        }
        edges
    }

    /// TEMPORAL edges: bidirectional, exp-decay weight, 1-week window.
    ///
    /// Matches Python: requires shared canonical entities AND observation_date.
    /// Without shared entities, no temporal edges are created (Python behavior).
    /// Capped to MAX_TEMPORAL_EDGES_PER_FACT per fact.
    fn build_temporal_edges(&self, facts: &[AtomicFact]) -> Vec<GraphEdge> {
        let mut edges = Vec::new();
        let mut seen_pairs: HashSet<(String, String)> = HashSet::new();
        let mut per_fact_count: Vec<usize> = vec![0; facts.len()];

        for i in 0..facts.len() {
            if per_fact_count[i] >= MAX_TEMPORAL_EDGES_PER_FACT {
                continue;
            }
            if facts[i].canonical_entities.is_empty() {
                continue;
            }
            let date_i = match parse_fact_date(&facts[i]) {
                Some(d) => d,
                None => continue,
            };

            for j in (i + 1)..facts.len() {
                if per_fact_count[i] >= MAX_TEMPORAL_EDGES_PER_FACT
                    || per_fact_count[j] >= MAX_TEMPORAL_EDGES_PER_FACT
                {
                    continue;
                }

                // Require shared entity (matches Python _build_temporal_edges)
                let has_shared_entity = facts[i]
                    .canonical_entities
                    .iter()
                    .any(|e| facts[j].canonical_entities.contains(e));
                if !has_shared_entity {
                    continue;
                }

                let date_j = match parse_fact_date(&facts[j]) {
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

                let base_weight = (-(delta_days / TEMPORAL_DECAY_DAYS)).exp().max(0.01);
                let weight = (base_weight * 10000.0).round() / 10000.0;

                per_fact_count[i] += 1;
                per_fact_count[j] += 1;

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

    /// Incremental entity edges: new-vs-existing and new-vs-new only.
    /// Capped to MAX_ENTITY_EDGES_PER_ENTITY per shared entity to prevent explosion.
    fn build_entity_edges_incremental(
        &self,
        new_facts: &[AtomicFact],
        existing_facts: &[AtomicFact],
    ) -> Vec<GraphEdge> {
        let mut edges = Vec::new();
        let mut seen_pairs: HashSet<(String, String)> = HashSet::new();

        // New-vs-existing (capped per entity)
        for new_f in new_facts {
            for entity in &new_f.canonical_entities {
                let mut count = 0usize;
                for existing_f in existing_facts {
                    if count >= MAX_ENTITY_EDGES_PER_ENTITY {
                        break;
                    }
                    if existing_f.canonical_entities.contains(entity) {
                        let pair = ordered_pair(&new_f.fact_id, &existing_f.fact_id);
                        if seen_pairs.insert(pair) {
                            edges.push(GraphEdge {
                                edge_id: new_id(),
                                profile_id: self.profile_id.clone(),
                                source_id: new_f.fact_id.clone(),
                                target_id: existing_f.fact_id.clone(),
                                edge_type: EdgeType::Entity,
                                weight: ENTITY_WEIGHT,
                                created_at: now_iso(),
                            });
                            count += 1;
                        }
                    }
                }
            }
        }

        // New-vs-new (multi-fact extractions)
        for i in 0..new_facts.len() {
            for j in (i + 1)..new_facts.len() {
                let has_shared = new_facts[i]
                    .canonical_entities
                    .iter()
                    .any(|e| new_facts[j].canonical_entities.contains(e));
                if has_shared {
                    let pair = ordered_pair(&new_facts[i].fact_id, &new_facts[j].fact_id);
                    if seen_pairs.insert(pair) {
                        edges.push(GraphEdge {
                            edge_id: new_id(),
                            profile_id: self.profile_id.clone(),
                            source_id: new_facts[i].fact_id.clone(),
                            target_id: new_facts[j].fact_id.clone(),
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

    /// Incremental temporal edges: new-vs-existing and new-vs-new only.
    fn build_temporal_edges_incremental(
        &self,
        new_facts: &[AtomicFact],
        existing_facts: &[AtomicFact],
    ) -> Vec<GraphEdge> {
        let mut edges = Vec::new();
        let mut seen_pairs: HashSet<(String, String)> = HashSet::new();

        let pairs_iter = new_facts.iter().flat_map(|nf| {
            existing_facts.iter().map(move |ef| (nf, ef))
        }).chain(
            (0..new_facts.len()).flat_map(|i| {
                ((i + 1)..new_facts.len()).map(move |j| (&new_facts[i], &new_facts[j]))
            })
        );

        for (fact_a, fact_b) in pairs_iter {
            let date_a = match parse_fact_date(fact_a) {
                Some(d) => d,
                None => continue,
            };
            let date_b = match parse_fact_date(fact_b) {
                Some(d) => d,
                None => continue,
            };

            let delta_days = (date_a - date_b).num_days().unsigned_abs() as f64;
            let delta_hours = delta_days * 24.0;

            let has_shared_entity = !fact_a.canonical_entities.is_empty()
                && fact_a
                    .canonical_entities
                    .iter()
                    .any(|e| fact_b.canonical_entities.contains(e));

            let same_session = !fact_a.session_id.is_empty()
                && fact_a.session_id == fact_b.session_id;

            if !has_shared_entity {
                if !same_session && delta_hours > 24.0 {
                    continue;
                }
            } else if delta_hours > TEMPORAL_MAX_HOURS {
                continue;
            }

            let pair = ordered_pair(&fact_a.fact_id, &fact_b.fact_id);
            if !seen_pairs.insert(pair) {
                continue;
            }

            let base_weight = (-(delta_days / TEMPORAL_DECAY_DAYS)).exp().max(0.01);
            let weight = if has_shared_entity {
                base_weight
            } else {
                base_weight * 0.5
            };
            let weight = (weight * 10000.0).round() / 10000.0;

            edges.push(GraphEdge {
                edge_id: new_id(),
                profile_id: self.profile_id.clone(),
                source_id: fact_a.fact_id.clone(),
                target_id: fact_b.fact_id.clone(),
                edge_type: EdgeType::Temporal,
                weight,
                created_at: now_iso(),
            });
            edges.push(GraphEdge {
                edge_id: new_id(),
                profile_id: self.profile_id.clone(),
                source_id: fact_b.fact_id.clone(),
                target_id: fact_a.fact_id.clone(),
                edge_type: EdgeType::Temporal,
                weight,
                created_at: now_iso(),
            });
        }

        edges
    }

    /// Incremental causal edges: only where a new fact has causal markers.
    /// Capped to MAX_CAUSAL_EDGES_PER_ENTITY per shared entity.
    fn build_causal_edges_incremental(
        &self,
        new_facts: &[AtomicFact],
        existing_facts: &[AtomicFact],
    ) -> Vec<GraphEdge> {
        let mut edges = Vec::new();
        let all_targets: Vec<&AtomicFact> = existing_facts.iter()
            .chain(new_facts.iter())
            .collect();

        for new_f in new_facts {
            let has_causal = CAUSAL_CUES.iter().any(|p| p.is_match(&new_f.content));
            if !has_causal {
                continue;
            }

            let mut causal_count = 0usize;
            for target in &all_targets {
                if causal_count >= MAX_CAUSAL_EDGES_PER_ENTITY {
                    break;
                }
                if target.fact_id == new_f.fact_id {
                    continue;
                }

                let has_shared_entity = !new_f.canonical_entities.is_empty()
                    && new_f
                        .canonical_entities
                        .iter()
                        .any(|e| target.canonical_entities.contains(e));

                let same_session = !new_f.session_id.is_empty()
                    && new_f.session_id == target.session_id;

                let same_day = match (parse_fact_date(new_f), parse_fact_date(target)) {
                    (Some(di), Some(dj)) => di == dj,
                    _ => false,
                };

                if !has_shared_entity && !same_session && !same_day {
                    continue;
                }

                let weight = if has_shared_entity {
                    CAUSAL_WEIGHT
                } else {
                    CAUSAL_WEIGHT * 0.6
                };

                edges.push(GraphEdge {
                    edge_id: new_id(),
                    profile_id: self.profile_id.clone(),
                    source_id: target.fact_id.clone(),
                    target_id: new_f.fact_id.clone(),
                    edge_type: EdgeType::Causal,
                    weight,
                    created_at: now_iso(),
                });
                causal_count += 1;
            }
        }

        // Also check existing facts with causal markers pointing to new facts
        for existing_f in existing_facts {
            let has_causal = CAUSAL_CUES.iter().any(|p| p.is_match(&existing_f.content));
            if !has_causal {
                continue;
            }

            for new_f in new_facts {
                let has_shared_entity = !existing_f.canonical_entities.is_empty()
                    && existing_f
                        .canonical_entities
                        .iter()
                        .any(|e| new_f.canonical_entities.contains(e));

                let same_session = !existing_f.session_id.is_empty()
                    && existing_f.session_id == new_f.session_id;

                let same_day = match (parse_fact_date(existing_f), parse_fact_date(new_f)) {
                    (Some(di), Some(dj)) => di == dj,
                    _ => false,
                };

                if !has_shared_entity && !same_session && !same_day {
                    continue;
                }

                let weight = if has_shared_entity {
                    CAUSAL_WEIGHT
                } else {
                    CAUSAL_WEIGHT * 0.6
                };

                edges.push(GraphEdge {
                    edge_id: new_id(),
                    profile_id: self.profile_id.clone(),
                    source_id: new_f.fact_id.clone(),
                    target_id: existing_f.fact_id.clone(),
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
