//! Statistics and analytics handlers.
//!
//! Routes:
//!   GET /api/stats              -> get_stats
//!   GET /api/stats/timeline     -> get_timeline
//!   GET /api/stats/distribution -> get_distribution

use axum::extract::State;
use axum::Json;
use serde_json::{json, Value};
use std::collections::HashMap;
use std::sync::Arc;

use crate::server::AppState;

type SharedState = Arc<AppState>;

/// Overview statistics for the active profile.
pub async fn get_stats(State(state): State<SharedState>) -> Json<Value> {
    let engine = state.engine.lock().await;
    let profile_id = &engine.profile_id;

    let fact_count = engine.db.get_fact_count(profile_id).unwrap_or(0);
    let entity_count = engine.db.get_entity_count(profile_id).unwrap_or(0);
    let edge_count = engine.db.get_edge_count(profile_id).unwrap_or(0);
    let db_size_mb = engine.db.db_size_mb().unwrap_or(0.0);

    Json(json!({
        "fact_count": fact_count,
        "entity_count": entity_count,
        "edge_count": edge_count,
        "db_size_mb": (db_size_mb * 100.0).round() / 100.0,
        "mode": engine.config.mode.as_str().to_uppercase(),
        "profile": profile_id,
    }))
}

/// Group facts by creation date for a timeline chart.
pub async fn get_timeline(State(state): State<SharedState>) -> Json<Value> {
    let engine = state.engine.lock().await;
    let profile_id = &engine.profile_id;

    let facts = match engine.db.get_facts_by_profile(profile_id, 100_000) {
        Ok(f) => f,
        Err(e) => return Json(json!({ "error": e.to_string() })),
    };

    // Group by date (first 10 chars of created_at = YYYY-MM-DD)
    let mut date_counts: HashMap<String, usize> = HashMap::new();
    for fact in &facts {
        let date = if fact.created_at.len() >= 10 {
            fact.created_at[..10].to_string()
        } else {
            fact.created_at.clone()
        };
        *date_counts.entry(date).or_insert(0) += 1;
    }

    let mut timeline: Vec<Value> = date_counts
        .into_iter()
        .map(|(date, count)| json!({ "date": date, "count": count }))
        .collect();
    timeline.sort_by(|a, b| {
        a["date"]
            .as_str()
            .unwrap_or("")
            .cmp(b["date"].as_str().unwrap_or(""))
    });

    Json(json!({ "timeline": timeline, "total": facts.len() }))
}

/// Distribution of facts by type and lifecycle.
pub async fn get_distribution(State(state): State<SharedState>) -> Json<Value> {
    let engine = state.engine.lock().await;
    let profile_id = &engine.profile_id;

    let facts = match engine.db.get_facts_by_profile(profile_id, 100_000) {
        Ok(f) => f,
        Err(e) => return Json(json!({ "error": e.to_string() })),
    };

    let mut by_type: HashMap<String, usize> = HashMap::new();
    let mut by_lifecycle: HashMap<String, usize> = HashMap::new();

    for fact in &facts {
        *by_type.entry(fact.fact_type.as_str().to_string()).or_insert(0) += 1;
        *by_lifecycle
            .entry(fact.lifecycle.as_str().to_string())
            .or_insert(0) += 1;
    }

    Json(json!({
        "by_type": by_type,
        "by_lifecycle": by_lifecycle,
        "total": facts.len(),
    }))
}
