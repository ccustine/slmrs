//! Trust score handlers.
//!
//! Routes:
//!   GET /api/trust/scores          -> trust_scores
//!   GET /api/trust/signals/:agent_id -> trust_signals

use axum::extract::{Path, State};
use axum::Json;
use serde_json::{json, Value};
use std::sync::Arc;

use crate::server::AppState;

type SharedState = Arc<AppState>;

/// Trust scores for all agents in the active profile.
pub async fn trust_scores(State(state): State<SharedState>) -> Json<Value> {
    let engine = state.engine.lock().await;
    let profile_id = &engine.profile_id;

    let scores = match engine.db.get_trust_scores_by_profile(profile_id) {
        Ok(s) => s,
        Err(e) => return Json(json!({ "error": e.to_string() })),
    };

    let items: Vec<Value> = scores
        .iter()
        .map(|s| {
            json!({
                "entity_id": s.target_id,
                "target_type": s.target_type,
                "score": s.trust_score,
                "total_signals": s.evidence_count,
                "last_updated": s.last_updated,
            })
        })
        .collect();

    Json(json!({
        "scores": items,
        "count": items.len(),
    }))
}

/// Trust signal history for a specific agent.
pub async fn trust_signals(
    State(state): State<SharedState>,
    Path(agent_id): Path<String>,
) -> Json<Value> {
    let engine = state.engine.lock().await;
    let profile_id = &engine.profile_id;

    let scores = match engine.db.get_trust_scores_by_profile(profile_id) {
        Ok(s) => s,
        Err(e) => return Json(json!({ "error": e.to_string() })),
    };

    let agent_score = scores.iter().find(|s| s.target_id == agent_id);

    match agent_score {
        Some(s) => Json(json!({
            "entity_id": s.target_id,
            "target_type": s.target_type,
            "score": s.trust_score,
            "total_signals": s.evidence_count,
            "last_updated": s.last_updated,
        })),
        None => Json(json!({
            "error": "not_found",
            "message": format!("No trust score found for agent '{}'", agent_id),
        })),
    }
}
