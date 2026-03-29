//! Bridge discovery - connects disconnected retrieval results via intermediate facts.
//!
//! Python source: retrieval/bridge_discovery.py
//!
//! BridgeDiscovery struct -> bridge discovery logic in retrieval/bridge_discovery.py
//!
//! discover() -> discover() - find bridging facts between seed results
//!
//! Looks at consecutive seed pairs, checks entity overlap, and discovers
//! intermediate facts that connect otherwise-disconnected results.
//! Uses spreading activation with typed mu values for edge-type weighting.

use std::collections::{HashMap, HashSet};

use crate::models::{AtomicFact, EdgeType};

// ---------------------------------------------------------------------------
// Constants
// ---------------------------------------------------------------------------

const DECAY: f64 = 0.7;
const MAX_DEPTH: usize = 4;
const NODE_BUDGET: usize = 50;

fn typed_mu(edge_type: EdgeType) -> f64 {
    match edge_type {
        EdgeType::Entity => 1.2,
        EdgeType::Causal => 1.3,
        EdgeType::Semantic => 0.8,
        EdgeType::Temporal => 0.9,
        EdgeType::Supersedes => 0.0,
        EdgeType::Contradiction => 0.5,
    }
}

// ---------------------------------------------------------------------------
// Edge for BFS
// ---------------------------------------------------------------------------

/// Simplified edge representation for bridge discovery.
#[derive(Debug, Clone)]
pub struct BridgeEdge {
    pub source_id: String,
    pub target_id: String,
    pub edge_type: EdgeType,
}

// ---------------------------------------------------------------------------
// BridgeDiscovery
// ---------------------------------------------------------------------------

pub struct BridgeDiscovery;

impl BridgeDiscovery {
    pub fn new() -> Self {
        Self
    }

    /// Find bridge facts connecting seed results.
    ///
    /// Looks at consecutive seed pairs, checks entity overlap,
    /// and finds bridging facts through shared entities.
    pub fn discover(
        &self,
        seed_ids: &[String],
        facts: &[AtomicFact],
        max_bridges: usize,
    ) -> Vec<(String, f64)> {
        if seed_ids.len() < 2 {
            return Vec::new();
        }

        let fact_map: HashMap<&str, &AtomicFact> = facts
            .iter()
            .map(|f| (f.fact_id.as_str(), f))
            .collect();

        let mut bridges: Vec<(String, f64)> = Vec::new();
        let mut seen: HashSet<&str> = seed_ids.iter().map(|s| s.as_str()).collect();

        // Check consecutive pairs for entity overlap
        for i in 0..seed_ids.len() - 1 {
            let fact_a = match fact_map.get(seed_ids[i].as_str()) {
                Some(f) => f,
                None => continue,
            };
            let fact_b = match fact_map.get(seed_ids[i + 1].as_str()) {
                Some(f) => f,
                None => continue,
            };

            let entities_a: HashSet<&str> = fact_a.canonical_entities.iter().map(|s| s.as_str()).collect();
            let entities_b: HashSet<&str> = fact_b.canonical_entities.iter().map(|s| s.as_str()).collect();

            // If they share entities, no bridge needed
            if !entities_a.is_disjoint(&entities_b) {
                continue;
            }

            // Strategy: entity bridge (union minus intersection)
            let bridge_entities: HashSet<&str> = entities_a
                .union(&entities_b)
                .copied()
                .filter(|e| !entities_a.contains(e) || !entities_b.contains(e))
                .collect();

            for eid in bridge_entities {
                // Find facts that mention this entity
                for fact in facts {
                    if seen.contains(fact.fact_id.as_str()) {
                        continue;
                    }
                    let has_entity = fact.canonical_entities.iter().any(|e| e == eid)
                        || fact.entities.iter().any(|e| e == eid);
                    if has_entity {
                        seen.insert(&fact.fact_id);
                        bridges.push((fact.fact_id.clone(), 0.7));
                        if bridges.len() >= max_bridges {
                            break;
                        }
                    }
                }
                if bridges.len() >= max_bridges {
                    break;
                }
            }
            if bridges.len() >= max_bridges {
                break;
            }
        }

        bridges.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
        bridges.truncate(max_bridges);
        bridges
    }

    /// Spreading activation from seed facts through edges.
    ///
    /// At each hop, activation decays by DECAY and is modulated by
    /// edge type via typed_mu.
    pub fn spreading_activation(
        &self,
        seed_ids: &[String],
        edges: &[BridgeEdge],
        max_depth: usize,
        budget: usize,
    ) -> Vec<(String, f64)> {
        let max_depth = if max_depth == 0 { MAX_DEPTH } else { max_depth };
        let budget = if budget == 0 { NODE_BUDGET } else { budget };

        let mut activations: HashMap<String, f64> = seed_ids
            .iter()
            .map(|id| (id.clone(), 1.0))
            .collect();
        let seed_set: HashSet<&str> = seed_ids.iter().map(|s| s.as_str()).collect();

        // Build adjacency list
        let mut adj: HashMap<&str, Vec<(&str, EdgeType)>> = HashMap::new();
        for edge in edges {
            adj.entry(edge.source_id.as_str())
                .or_default()
                .push((edge.target_id.as_str(), edge.edge_type));
            adj.entry(edge.target_id.as_str())
                .or_default()
                .push((edge.source_id.as_str(), edge.edge_type));
        }

        let mut frontier: Vec<String> = seed_ids.to_vec();

        for _depth in 0..max_depth {
            let mut next_frontier: Vec<String> = Vec::new();

            for fid in &frontier {
                let current_activation = activations.get(fid.as_str()).copied().unwrap_or(0.0);
                if current_activation < 0.01 {
                    continue;
                }

                if let Some(neighbors) = adj.get(fid.as_str()) {
                    for &(other_id, edge_type) in neighbors {
                        let mu = typed_mu(edge_type);
                        let propagated = current_activation * DECAY * mu;

                        if propagated > activations.get(other_id).copied().unwrap_or(0.0) {
                            activations.insert(other_id.to_string(), propagated);
                            if !seed_set.contains(other_id) {
                                next_frontier.push(other_id.to_string());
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

        // Return non-seed nodes
        let mut results: Vec<(String, f64)> = activations
            .into_iter()
            .filter(|(fid, score)| !seed_set.contains(fid.as_str()) && *score > 0.01)
            .collect();
        results.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
        results.truncate(budget);
        results
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_typed_mu_values() {
        assert!((typed_mu(EdgeType::Entity) - 1.2).abs() < 1e-10);
        assert!((typed_mu(EdgeType::Causal) - 1.3).abs() < 1e-10);
        assert!((typed_mu(EdgeType::Supersedes) - 0.0).abs() < 1e-10);
    }

    #[test]
    fn test_discover_too_few_seeds() {
        let bd = BridgeDiscovery::new();
        let results = bd.discover(&["f1".into()], &[], 10);
        assert!(results.is_empty());
    }
}
