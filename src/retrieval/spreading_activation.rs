//! SYNAPSE spreading activation -- 5th retrieval channel.
//!
//! Python source: retrieval/spreading_activation.py
//!
//! SYNAPSE (arXiv 2601.02744) 5-step algorithm adapted for SLM.
//! Pure math -- no LLM calls at query time. With M=7, T=3 the
//! computation is ~21 neighbor lookups.
//!
//! SpreadingActivationChannel -> class SpreadingActivation (retrieval/spreading_activation.py)
//! SpreadingActivationConfig  -> @dataclass SpreadingActivationConfig
//! UnifiedGraph               -> (inline in Python via _get_unified_neighbors SQL)
//! search()                   -> SpreadingActivation.search()
//! propagate()                -> SpreadingActivation._propagate() (5-step SYNAPSE)
//! fok_check()                -> SpreadingActivation._fok_check()
//!
//! Unlike Python, this takes pre-loaded edge data (no DB at query time).
//! The retrieval engine loads edges before calling search().

use std::collections::HashMap;

use crate::models::{AssociationEdge, GraphEdge};

// ---------------------------------------------------------------------------
// Configuration
// ---------------------------------------------------------------------------

/// Configuration for SYNAPSE spreading activation.
///
/// SYNC: Python retrieval/spreading_activation.py SpreadingActivationConfig
/// All hyperparameters from the SYNAPSE paper (arXiv 2601.02744).
#[derive(Debug, Clone)]
pub struct SpreadingActivationConfig {
    /// Seed scaling factor
    pub alpha: f64,
    /// Node retention / self-decay per iteration
    pub delta: f64,
    /// S: energy diffusion rate
    pub spreading_factor: f64,
    /// Activation threshold for sigmoid
    pub theta: f64,
    /// Lateral inhibition: max active nodes
    pub top_m: usize,
    /// T: propagation depth
    pub max_iterations: usize,
    /// FOK confidence gate
    pub tau_gate: f64,
    /// Channel enabled flag
    pub enabled: bool,
}

/// SYNC: all defaults must match Python SpreadingActivationConfig in
/// retrieval/spreading_activation.py
impl Default for SpreadingActivationConfig {
    fn default() -> Self {
        Self {
            alpha: 1.0,           // SYNC: alpha in SpreadingActivationConfig
            delta: 0.5,           // SYNC: delta in SpreadingActivationConfig
            spreading_factor: 0.8, // SYNC: spreading_factor (S) in SpreadingActivationConfig
            theta: 0.2,           // SYNC: theta - v3.3.21 recalibrated for 768d (was 0.5)
            top_m: 20,            // SYNC: top_m - v3.3.21 recalibrated (was 7)
            max_iterations: 3,    // SYNC: max_iterations (T) in SpreadingActivationConfig
            tau_gate: 0.05,       // SYNC: tau_gate - v3.3.21 recalibrated (was 0.12)
            enabled: true,
        }
    }
}

// ---------------------------------------------------------------------------
// Unified adjacency list
// ---------------------------------------------------------------------------

/// Pre-built adjacency list from both graph_edges and association_edges.
///
/// Built once before search, avoids DB access during propagation.
pub struct UnifiedGraph {
    /// node_id -> Vec<(neighbor_id, weight)>
    adj: HashMap<String, Vec<(String, f64)>>,
}

impl UnifiedGraph {
    /// Build from graph_edges + association_edges.
    ///
    /// Python source: SpreadingActivation._get_unified_neighbors()
    /// Uses bidirectional edges (both directions).
    pub fn build(
        graph_edges: &[GraphEdge],
        assoc_edges: &[AssociationEdge],
    ) -> Self {
        let mut adj: HashMap<String, Vec<(String, f64)>> = HashMap::new();

        // graph_edges (bidirectional)
        for e in graph_edges {
            adj.entry(e.source_id.clone())
                .or_default()
                .push((e.target_id.clone(), e.weight));
            adj.entry(e.target_id.clone())
                .or_default()
                .push((e.source_id.clone(), e.weight));
        }

        // association_edges (bidirectional)
        for e in assoc_edges {
            adj.entry(e.source_fact_id.clone())
                .or_default()
                .push((e.target_fact_id.clone(), e.weight));
            adj.entry(e.target_fact_id.clone())
                .or_default()
                .push((e.source_fact_id.clone(), e.weight));
        }

        Self { adj }
    }

    /// Get neighbors for a node.
    fn neighbors(&self, node_id: &str) -> &[(String, f64)] {
        self.adj.get(node_id).map(|v| v.as_slice()).unwrap_or(&[])
    }

    /// Out-degree for fan effect normalization.
    fn out_degree(&self, node_id: &str) -> usize {
        self.adj.get(node_id).map(|v| v.len()).unwrap_or(0).max(1)
    }

    /// Whether the graph has any nodes.
    pub fn is_empty(&self) -> bool {
        self.adj.is_empty()
    }
}

// ---------------------------------------------------------------------------
// SpreadingActivation Channel
// ---------------------------------------------------------------------------

/// SYNAPSE 5-step spreading activation as 5th retrieval channel.
///
/// Algorithm:
///   Step 1: Initialization with ALPHA seed scaling
///   Step 2: Propagation with fan effect (out-degree normalization)
///   Step 3: Lateral inhibition (top-M=7 pruning)
///   Step 4: Nonlinear sigmoid gating
///   Step 5: Iterate T=3 times, then FOK gate
pub struct SpreadingActivationChannel {
    config: SpreadingActivationConfig,
}

impl SpreadingActivationChannel {
    pub fn new(config: SpreadingActivationConfig) -> Self {
        Self { config }
    }

    /// Channel-compatible search interface.
    ///
    /// Python source: SpreadingActivation.search()
    ///
    /// `seeds`: initial nodes with similarity scores from semantic channel.
    /// `graph`: pre-built unified graph (graph_edges + association_edges).
    ///
    /// Returns: Vec<(fact_id, activation_score)> sorted by score descending.
    pub fn search(
        &self,
        seeds: &[(String, f64)],
        graph: &UnifiedGraph,
        top_k: usize,
    ) -> Vec<(String, f64)> {
        if !self.config.enabled || seeds.is_empty() || graph.is_empty() {
            return vec![];
        }

        // Run 5-step SYNAPSE propagation
        let activations = self.propagate(seeds, graph);

        // FOK gating
        if !self.fok_check(&activations) {
            return vec![];
        }

        // Return top-K sorted by activation
        let mut results: Vec<(String, f64)> = activations.into_iter().collect();
        results.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
        results.truncate(top_k);
        results
    }

    /// Execute the 5-step SYNAPSE algorithm.
    ///
    /// Python source: SpreadingActivation._propagate()
    ///
    /// Step 1: a_i^(0) = alpha * sim(h_i, h_q) for seeds, 0 otherwise
    /// Step 2: u_i^(t+1) = delta * a_i^(t) + S * SUM(w_ji/deg(j) * a_j^(t))
    /// Step 3: Lateral inhibition -- keep top-M=7 only
    /// Step 4: sigmoid(u - theta)
    /// Step 5: Iterate T=3 times
    fn propagate(
        &self,
        seeds: &[(String, f64)],
        graph: &UnifiedGraph,
    ) -> HashMap<String, f64> {
        let cfg = &self.config;

        // Step 1: Initialization
        let mut activations: HashMap<String, f64> = HashMap::new();
        for (fact_id, similarity) in seeds {
            activations.insert(fact_id.clone(), cfg.alpha * similarity);
        }

        // Steps 2-4, repeated T times
        for _iteration in 0..cfg.max_iterations {
            let mut new_activations: HashMap<String, f64> = HashMap::new();

            for (node_id, activation) in &activations {
                if *activation < 0.001 {
                    continue;
                }

                let neighbors = graph.neighbors(node_id);
                let out_degree = graph.out_degree(node_id) as f64;

                // Step 2: Propagation with fan effect
                for (neighbor_id, edge_weight) in neighbors {
                    let spread = cfg.spreading_factor
                        * (edge_weight / out_degree)
                        * activation;
                    *new_activations.entry(neighbor_id.clone()).or_default() += spread;
                }
            }

            // Add self-retention (delta * current activation)
            for (node_id, activation) in &activations {
                *new_activations.entry(node_id.clone()).or_default() += cfg.delta * activation;
            }

            // Step 3: Lateral inhibition -- keep only top-M
            let mut sorted_nodes: Vec<(String, f64)> = new_activations.into_iter().collect();
            sorted_nodes.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
            sorted_nodes.truncate(cfg.top_m);

            // Step 4: Nonlinear activation (sigmoid with threshold shift)
            activations = sorted_nodes
                .into_iter()
                .map(|(node_id, raw)| {
                    let gated = 1.0 / (1.0 + (-( raw - cfg.theta)).exp());
                    (node_id, gated)
                })
                .collect();
        }

        activations
    }

    /// Feeling-of-Knowing gate.
    ///
    /// Python source: SpreadingActivation._fok_check()
    ///
    /// If max activation < tau_gate (0.05), reject results as noise.
    fn fok_check(&self, activations: &HashMap<String, f64>) -> bool {
        if activations.is_empty() {
            return false;
        }
        activations.values().cloned().fold(f64::NEG_INFINITY, f64::max) >= self.config.tau_gate
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn simple_graph() -> UnifiedGraph {
        let graph_edges = vec![
            GraphEdge {
                edge_id: "e1".into(),
                profile_id: "default".into(),
                source_id: "A".into(),
                target_id: "B".into(),
                weight: 1.0,
                ..Default::default()
            },
            GraphEdge {
                edge_id: "e2".into(),
                profile_id: "default".into(),
                source_id: "B".into(),
                target_id: "C".into(),
                weight: 0.8,
                ..Default::default()
            },
        ];
        let assoc_edges = vec![
            AssociationEdge {
                edge_id: "ae1".into(),
                profile_id: "default".into(),
                source_fact_id: "A".into(),
                target_fact_id: "C".into(),
                weight: 0.6,
                ..Default::default()
            },
        ];
        UnifiedGraph::build(&graph_edges, &assoc_edges)
    }

    #[test]
    fn test_propagate_produces_activations() {
        let channel = SpreadingActivationChannel::new(SpreadingActivationConfig::default());
        let graph = simple_graph();
        let seeds = vec![("A".into(), 0.9)];

        let results = channel.search(&seeds, &graph, 10);
        assert!(!results.is_empty(), "should produce activations");

        // A should have activation (it's a seed)
        let a_score = results.iter().find(|(id, _)| id == "A").map(|(_, s)| *s);
        assert!(a_score.is_some(), "seed A should be in results");
    }

    #[test]
    fn test_propagation_reaches_neighbors() {
        let channel = SpreadingActivationChannel::new(SpreadingActivationConfig::default());
        let graph = simple_graph();
        let seeds = vec![("A".into(), 1.0)];

        let results = channel.search(&seeds, &graph, 10);

        // B and C should be reachable from A
        let has_b = results.iter().any(|(id, _)| id == "B");
        let has_c = results.iter().any(|(id, _)| id == "C");
        assert!(has_b || has_c, "propagation should reach neighbors of A");
    }

    #[test]
    fn test_fok_gate_rejects_weak_signal() {
        let config = SpreadingActivationConfig {
            tau_gate: 0.99, // Very high gate
            ..Default::default()
        };
        let channel = SpreadingActivationChannel::new(config);
        let graph = simple_graph();
        let seeds = vec![("A".into(), 0.01)]; // Very weak seed

        let results = channel.search(&seeds, &graph, 10);
        // With very weak seed and high gate, should be filtered out
        // (sigmoid of very small numbers minus 0.5 threshold)
        assert!(results.is_empty() || results.iter().all(|(_, s)| *s < 0.99));
    }

    #[test]
    fn test_disabled_returns_empty() {
        let config = SpreadingActivationConfig {
            enabled: false,
            ..Default::default()
        };
        let channel = SpreadingActivationChannel::new(config);
        let graph = simple_graph();
        let seeds = vec![("A".into(), 1.0)];

        assert!(channel.search(&seeds, &graph, 10).is_empty());
    }

    #[test]
    fn test_empty_seeds_returns_empty() {
        let channel = SpreadingActivationChannel::new(SpreadingActivationConfig::default());
        let graph = simple_graph();
        assert!(channel.search(&[], &graph, 10).is_empty());
    }

    #[test]
    fn test_lateral_inhibition_limits_nodes() {
        let config = SpreadingActivationConfig {
            top_m: 2, // Only keep 2 nodes per iteration
            ..Default::default()
        };
        let channel = SpreadingActivationChannel::new(config);
        let graph = simple_graph();
        let seeds = vec![("A".into(), 1.0)];

        let results = channel.search(&seeds, &graph, 10);
        assert!(results.len() <= 2, "lateral inhibition should limit to top_m=2");
    }

    #[test]
    fn test_unified_graph_bidirectional() {
        let graph = simple_graph();

        // A->B edge should also create B->A
        let a_neighbors = graph.neighbors("A");
        let b_neighbors = graph.neighbors("B");

        assert!(a_neighbors.iter().any(|(id, _)| id == "B"), "A should connect to B");
        assert!(b_neighbors.iter().any(|(id, _)| id == "A"), "B should connect to A");
    }
}
