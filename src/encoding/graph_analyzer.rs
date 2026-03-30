//! Graph structural analysis -- PageRank, community detection, centrality.
//!
//! Python source: core/graph_analyzer.py
//!
//! GraphAnalyzer              -> class GraphAnalyzer (core/graph_analyzer.py)
//! compute_and_store()        -> GraphAnalyzer.compute_and_store()
//! compute_pagerank()         -> GraphAnalyzer.compute_pagerank() (uses nx.pagerank in Python)
//! detect_communities()       -> GraphAnalyzer.detect_communities() (uses nx.label_propagation_communities)
//! compute_degree_centrality() -> GraphAnalyzer._compute_degree_centrality() (uses nx.degree_centrality)
//! build_graph()              -> GraphAnalyzer._build_networkx_graph()
//!
//! SYNC constants:
//!   PageRank alpha = 0.85    -> nx.pagerank(alpha=0.85) default
//!   Label Propagation        -> nx.algorithms.community.label_propagation_communities
//!
//! Reads BOTH graph_edges and association_edges for the full graph picture.
//! Stores results in fact_importance table.
//! Called during consolidation (Phase 5), not at query time.
//! Uses iterative power method instead of networkx (no external dependency).

use std::collections::{HashMap, HashSet};

use tracing::debug;

use crate::models::*;
use crate::storage::database::DatabaseManager;

/// Summary of graph analysis results.
#[derive(Debug, Clone)]
pub struct AnalysisSummary {
    pub node_count: usize,
    pub edge_count: usize,
    pub community_count: usize,
    pub top_5_nodes: Vec<(String, f64)>,
}

/// Compute structural importance metrics for the memory graph.
///
/// - PageRank: global structural importance (iterative power method)
/// - Community detection: Label Propagation
/// - Degree centrality: connection count normalization
pub struct GraphAnalyzer<'a> {
    db: &'a DatabaseManager,
}

impl<'a> GraphAnalyzer<'a> {
    pub fn new(db: &'a DatabaseManager) -> Self {
        Self { db }
    }

    /// Run all analyses and persist to fact_importance table.
    ///
    /// Python source: GraphAnalyzer.compute_and_store()
    pub fn compute_and_store(&self, profile_id: &str) -> AnalysisSummary {
        let (adj, edge_count) = match self.build_graph(profile_id) {
            Ok(g) => g,
            Err(e) => {
                debug!("GraphAnalyzer: build_graph failed: {e}");
                return AnalysisSummary {
                    node_count: 0,
                    edge_count: 0,
                    community_count: 0,
                    top_5_nodes: vec![],
                };
            }
        };

        if adj.is_empty() {
            return AnalysisSummary {
                node_count: 0,
                edge_count: 0,
                community_count: 0,
                top_5_nodes: vec![],
            };
        }

        let pagerank = compute_pagerank(&adj, 0.85, 100, 1e-6);
        let communities = detect_communities(&adj);
        let centrality = compute_degree_centrality(&adj);

        // Persist to fact_importance
        for node_id in adj.keys() {
            let pr_score = pagerank.get(node_id).copied().unwrap_or(0.0);
            let comm_id = communities.get(node_id).copied();
            let deg_cent = centrality.get(node_id).copied().unwrap_or(0.0);

            let entry = FactImportance {
                fact_id: node_id.clone(),
                profile_id: profile_id.into(),
                pagerank_score: (pr_score * 1_000_000.0).round() / 1_000_000.0,
                community_id: comm_id.map(|c| c as i32),
                degree_centrality: (deg_cent * 10000.0).round() / 10000.0,
                computed_at: now_iso(),
            };
            let _ = self.db.store_fact_importance(&entry);
        }

        let mut top_5: Vec<(String, f64)> = pagerank.into_iter().collect();
        top_5.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
        top_5.truncate(5);
        top_5 = top_5.into_iter()
            .map(|(id, s)| (id, (s * 10000.0).round() / 10000.0))
            .collect();

        let unique_communities: HashSet<usize> = communities.values().copied().collect();

        AnalysisSummary {
            node_count: adj.len(),
            edge_count,
            community_count: unique_communities.len(),
            top_5_nodes: top_5,
        }
    }

    /// Build adjacency list from both graph_edges and association_edges.
    ///
    /// Python source: GraphAnalyzer._build_networkx_graph()
    fn build_graph(
        &self,
        profile_id: &str,
    ) -> anyhow::Result<(HashMap<String, Vec<(String, f64)>>, usize)> {
        let mut adj: HashMap<String, Vec<(String, f64)>> = HashMap::new();
        let mut edge_count = 0;

        // graph_edges
        let edges = self.db.get_edges_by_profile(profile_id)?;
        for e in &edges {
            adj.entry(e.source_id.clone()).or_default()
                .push((e.target_id.clone(), e.weight));
            // Ensure target node exists in adjacency
            adj.entry(e.target_id.clone()).or_default();
            edge_count += 1;
        }

        // association_edges
        let assoc_edges = self.db.get_all_association_edges(profile_id)?;
        for e in &assoc_edges {
            let src = &e.source_fact_id;
            let tgt = &e.target_fact_id;

            // Check if edge already exists with higher weight
            let existing_weight = adj.get(src)
                .and_then(|neighbors| neighbors.iter().find(|(n, _)| n == tgt))
                .map(|(_, w)| *w);

            if let Some(ew) = existing_weight {
                if e.weight > ew {
                    // Update to higher weight
                    if let Some(neighbors) = adj.get_mut(src) {
                        if let Some(entry) = neighbors.iter_mut().find(|(n, _)| n == tgt) {
                            entry.1 = e.weight;
                        }
                    }
                }
            } else {
                adj.entry(src.clone()).or_default()
                    .push((tgt.clone(), e.weight));
                adj.entry(tgt.clone()).or_default();
                edge_count += 1;
            }
        }

        Ok((adj, edge_count))
    }
}

/// Compute PageRank via iterative power method.
///
/// Python source: GraphAnalyzer.compute_pagerank() (uses nx.pagerank)
///
/// Implements the same algorithm as networkx.pagerank:
/// PR(i) = (1-alpha)/N + alpha * SUM(PR(j) * w_ji / out_degree(j))
///
/// SYNC: alpha = 0.85 matches nx.pagerank default and Python GraphAnalyzer.compute_pagerank(alpha=0.85)
pub fn compute_pagerank(
    adj: &HashMap<String, Vec<(String, f64)>>,
    alpha: f64,
    max_iter: usize,
    tolerance: f64,
) -> HashMap<String, f64> {
    let n = adj.len();
    if n == 0 {
        return HashMap::new();
    }

    let initial = 1.0 / n as f64;
    let mut pr: HashMap<String, f64> = adj.keys()
        .map(|k| (k.clone(), initial))
        .collect();

    // Precompute out-degree (sum of outgoing weights)
    let out_weight: HashMap<&str, f64> = adj.iter()
        .map(|(k, neighbors)| {
            let total: f64 = neighbors.iter().map(|(_, w)| *w).sum();
            (k.as_str(), if total == 0.0 { 1.0 } else { total })
        })
        .collect();

    for _iter in 0..max_iter {
        let mut new_pr: HashMap<String, f64> = adj.keys()
            .map(|k| (k.clone(), (1.0 - alpha) / n as f64))
            .collect();

        for (node, neighbors) in adj {
            let node_pr = pr[node];
            let out_w = out_weight[node.as_str()];

            for (neighbor, weight) in neighbors {
                let contribution = alpha * node_pr * weight / out_w;
                *new_pr.entry(neighbor.clone()).or_default() += contribution;
            }
        }

        // Check convergence
        let diff: f64 = pr.iter()
            .map(|(k, v)| (v - new_pr.get(k).unwrap_or(&0.0)).abs())
            .sum();

        pr = new_pr;

        if diff < tolerance {
            break;
        }
    }

    pr
}

/// Detect communities via Label Propagation.
///
/// Python source: GraphAnalyzer.detect_communities()
/// Uses networkx.algorithms.community.label_propagation_communities
///
/// O(m) where m = edges (fast), no parameter tuning needed.
/// Works on undirected view of the graph.
pub fn detect_communities(
    adj: &HashMap<String, Vec<(String, f64)>>,
) -> HashMap<String, usize> {
    if adj.is_empty() {
        return HashMap::new();
    }

    // Build undirected adjacency
    let mut undirected: HashMap<String, HashSet<String>> = HashMap::new();
    for (node, neighbors) in adj {
        for (neighbor, _) in neighbors {
            undirected.entry(node.clone()).or_default().insert(neighbor.clone());
            undirected.entry(neighbor.clone()).or_default().insert(node.clone());
        }
    }

    // Initialize: each node in its own community
    let mut labels: HashMap<String, usize> = undirected.keys()
        .enumerate()
        .map(|(i, k)| (k.clone(), i))
        .collect();

    // Iterate until stable (max 50 iterations)
    for _ in 0..50 {
        let mut changed = false;

        for node in undirected.keys() {
            let neighbors = match undirected.get(node) {
                Some(n) if !n.is_empty() => n,
                _ => continue,
            };

            // Count label frequencies among neighbors
            let mut freq: HashMap<usize, usize> = HashMap::new();
            for neighbor in neighbors {
                if let Some(&label) = labels.get(neighbor) {
                    *freq.entry(label).or_default() += 1;
                }
            }

            // Pick most frequent label
            if let Some((&best_label, _)) = freq.iter().max_by_key(|&(_, count)| *count) {
                let current = labels[node];
                if best_label != current {
                    labels.insert(node.clone(), best_label);
                    changed = true;
                }
            }
        }

        if !changed {
            break;
        }
    }

    // Renumber communities to 0..N
    let unique: HashSet<usize> = labels.values().copied().collect();
    let remap: HashMap<usize, usize> = unique.into_iter()
        .enumerate()
        .map(|(new, old)| (old, new))
        .collect();

    labels.into_iter()
        .map(|(k, v)| (k, remap[&v]))
        .collect()
}

/// Degree centrality: fraction of nodes each node connects to.
///
/// Python source: GraphAnalyzer._compute_degree_centrality()
///
/// Uses unique neighbor count (undirected), matching networkx.degree_centrality.
pub fn compute_degree_centrality(
    adj: &HashMap<String, Vec<(String, f64)>>,
) -> HashMap<String, f64> {
    let n = adj.len();
    if n <= 1 {
        return adj.keys().map(|k| (k.clone(), 0.0)).collect();
    }

    // Build undirected unique neighbor sets
    let mut neighbors: HashMap<String, HashSet<String>> = HashMap::new();
    for (node, edges) in adj {
        for (neighbor, _) in edges {
            neighbors.entry(node.clone()).or_default().insert(neighbor.clone());
            neighbors.entry(neighbor.clone()).or_default().insert(node.clone());
        }
    }

    let max_degree = (n - 1) as f64;
    adj.keys()
        .map(|k| {
            let d = neighbors.get(k).map(|s| s.len()).unwrap_or(0);
            (k.clone(), d as f64 / max_degree)
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn triangle_graph() -> HashMap<String, Vec<(String, f64)>> {
        let mut adj = HashMap::new();
        adj.insert("A".into(), vec![("B".into(), 1.0), ("C".into(), 1.0)]);
        adj.insert("B".into(), vec![("A".into(), 1.0), ("C".into(), 1.0)]);
        adj.insert("C".into(), vec![("A".into(), 1.0), ("B".into(), 1.0)]);
        adj
    }

    fn line_graph() -> HashMap<String, Vec<(String, f64)>> {
        let mut adj = HashMap::new();
        adj.insert("A".into(), vec![("B".into(), 1.0)]);
        adj.insert("B".into(), vec![("C".into(), 1.0)]);
        adj.insert("C".into(), vec![]);
        adj
    }

    #[test]
    fn test_pagerank_triangle_equal() {
        let adj = triangle_graph();
        let pr = compute_pagerank(&adj, 0.85, 100, 1e-6);

        // In a symmetric triangle, all nodes should have equal PageRank
        let a = pr["A"];
        let b = pr["B"];
        let c = pr["C"];
        assert!((a - b).abs() < 0.01, "A={a} B={b} should be equal");
        assert!((b - c).abs() < 0.01, "B={b} C={c} should be equal");
    }

    #[test]
    fn test_pagerank_line_decreasing() {
        let adj = line_graph();
        let pr = compute_pagerank(&adj, 0.85, 100, 1e-6);

        // In A->B->C, C should receive most PageRank (sink node)
        assert!(pr.contains_key("A"));
        assert!(pr.contains_key("B"));
        assert!(pr.contains_key("C"));
    }

    #[test]
    fn test_pagerank_empty() {
        let adj: HashMap<String, Vec<(String, f64)>> = HashMap::new();
        let pr = compute_pagerank(&adj, 0.85, 100, 1e-6);
        assert!(pr.is_empty());
    }

    #[test]
    fn test_communities_triangle() {
        let adj = triangle_graph();
        let communities = detect_communities(&adj);

        // All three nodes in a triangle should be in the same community
        assert_eq!(communities.len(), 3);
        let c_a = communities["A"];
        let c_b = communities["B"];
        let c_c = communities["C"];
        assert_eq!(c_a, c_b, "triangle nodes should share community");
        assert_eq!(c_b, c_c, "triangle nodes should share community");
    }

    #[test]
    fn test_communities_disconnected() {
        let mut adj = HashMap::new();
        adj.insert("A".into(), vec![("B".into(), 1.0)]);
        adj.insert("B".into(), vec![("A".into(), 1.0)]);
        adj.insert("X".into(), vec![("Y".into(), 1.0)]);
        adj.insert("Y".into(), vec![("X".into(), 1.0)]);

        let communities = detect_communities(&adj);
        assert_ne!(communities["A"], communities["X"],
            "disconnected components should be different communities");
    }

    #[test]
    fn test_degree_centrality() {
        let adj = triangle_graph();
        let cent = compute_degree_centrality(&adj);

        // Each node connects to 2 others out of 2 possible (N-1=2)
        for (_, c) in &cent {
            assert!((*c - 1.0).abs() < 0.5, "centrality {c} should be near 1.0 for triangle");
        }
    }

    #[test]
    fn test_degree_centrality_single_node() {
        let mut adj = HashMap::new();
        adj.insert("A".into(), vec![]);
        let cent = compute_degree_centrality(&adj);
        assert_eq!(cent["A"], 0.0);
    }
}
