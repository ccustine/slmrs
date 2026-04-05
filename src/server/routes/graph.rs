//! Knowledge graph handlers for D3.js visualization.
//!
//! Routes:
//!   GET /api/graph            -> get_graph
//!   GET /api/graph/entities   -> get_entities
//!   GET /api/graph/edges      -> get_edges

use axum::extract::{Query, State};
use axum::Json;
use serde::Deserialize;
use serde_json::{json, Value};
use std::collections::HashSet;
use std::sync::Arc;

use crate::models::{EdgeType, GraphEdge};
use crate::server::AppState;

type SharedState = Arc<AppState>;

#[derive(Deserialize)]
pub struct GraphParams {
    pub limit: Option<usize>,
}

#[derive(Deserialize)]
pub struct EdgeFilterParams {
    pub edge_type: Option<String>,
}

/// D3.js-compatible graph: nodes from facts + entities, edges from graph_edges.
pub async fn get_graph(
    State(state): State<SharedState>,
    Query(params): Query<GraphParams>,
) -> Json<Value> {
    let engine = state.engine.lock().await;
    let profile_id = &engine.profile_id;
    let limit = params.limit.unwrap_or(100).min(1000);

    let facts = match engine.db.get_facts_by_profile(profile_id, limit as i64) {
        Ok(f) => f,
        Err(e) => return Json(json!({ "error": e.to_string() })),
    };

    // Merge graph_edges + association_edges for complete connectivity
    let mut edges: Vec<GraphEdge> = match engine.db.get_edges_by_profile(profile_id) {
        Ok(e) => e,
        Err(e) => return Json(json!({ "error": e.to_string() })),
    };
    if let Ok(assoc_edges) = engine.db.get_all_association_edges(profile_id) {
        edges.extend(assoc_edges.into_iter().map(|ae| GraphEdge {
            edge_id: ae.edge_id,
            profile_id: ae.profile_id,
            source_id: ae.source_fact_id,
            target_id: ae.target_fact_id,
            edge_type: EdgeType::Semantic,
            weight: ae.weight,
            created_at: ae.created_at,
        }));
    }

    // Build node set from facts
    let mut node_ids: HashSet<String> = HashSet::new();
    let mut nodes: Vec<Value> = Vec::new();

    // Sort facts by importance descending, take top N
    let mut sorted_facts = facts;
    sorted_facts.sort_by(|a, b| b.importance.partial_cmp(&a.importance).unwrap_or(std::cmp::Ordering::Equal));
    sorted_facts.truncate(limit);

    for fact in &sorted_facts {
        node_ids.insert(fact.fact_id.clone());
        nodes.push(json!({
            "id": fact.fact_id,
            "label": if fact.content.len() > 60 {
                format!("{}...", &fact.content[..60])
            } else {
                fact.content.clone()
            },
            "type": fact.fact_type.as_str(),
            "importance": fact.importance,
        }));
    }

    // Filter edges to only include nodes in our set, and add missing endpoint nodes
    let mut graph_edges: Vec<Value> = Vec::new();
    for edge in &edges {
        if node_ids.contains(&edge.source_id) || node_ids.contains(&edge.target_id) {
            // Add missing endpoint nodes as stubs
            if !node_ids.contains(&edge.source_id) {
                node_ids.insert(edge.source_id.clone());
                nodes.push(json!({
                    "id": edge.source_id,
                    "label": &edge.source_id[..8.min(edge.source_id.len())],
                    "type": "reference",
                    "importance": 0.0,
                }));
            }
            if !node_ids.contains(&edge.target_id) {
                node_ids.insert(edge.target_id.clone());
                nodes.push(json!({
                    "id": edge.target_id,
                    "label": &edge.target_id[..8.min(edge.target_id.len())],
                    "type": "reference",
                    "importance": 0.0,
                }));
            }

            graph_edges.push(json!({
                "source": edge.source_id,
                "target": edge.target_id,
                "type": edge.edge_type.as_str(),
                "weight": edge.weight,
            }));
        }
    }

    Json(json!({
        "nodes": nodes,
        "edges": graph_edges,
        "node_count": nodes.len(),
        "edge_count": graph_edges.len(),
    }))
}

/// List entities with fact counts.
pub async fn get_entities(State(state): State<SharedState>) -> Json<Value> {
    let engine = state.engine.lock().await;
    let profile_id = &engine.profile_id;

    let entities = match engine.db.get_entities_by_profile(profile_id) {
        Ok(e) => e,
        Err(e) => return Json(json!({ "error": e.to_string() })),
    };

    let items: Vec<Value> = entities
        .iter()
        .map(|e| {
            json!({
                "entity_id": e.entity_id,
                "canonical_name": e.canonical_name,
                "entity_type": e.entity_type,
                "fact_count": e.fact_count,
                "first_seen": e.first_seen,
                "last_seen": e.last_seen,
            })
        })
        .collect();

    Json(json!({
        "entities": items,
        "count": items.len(),
    }))
}

/// List graph edges with optional type filter.
pub async fn get_edges(
    State(state): State<SharedState>,
    Query(params): Query<EdgeFilterParams>,
) -> Json<Value> {
    let engine = state.engine.lock().await;
    let profile_id = &engine.profile_id;

    let edges = match engine.db.get_edges_by_profile(profile_id) {
        Ok(e) => e,
        Err(e) => return Json(json!({ "error": e.to_string() })),
    };

    let filtered: Vec<_> = edges
        .into_iter()
        .filter(|e| {
            if let Some(ref et) = params.edge_type {
                e.edge_type.as_str() == et.as_str()
            } else {
                true
            }
        })
        .collect();

    let items: Vec<Value> = filtered
        .iter()
        .map(|e| {
            json!({
                "edge_id": e.edge_id,
                "source_id": e.source_id,
                "target_id": e.target_id,
                "edge_type": e.edge_type.as_str(),
                "weight": e.weight,
                "created_at": e.created_at,
            })
        })
        .collect();

    Json(json!({
        "edges": items,
        "count": items.len(),
    }))
}
