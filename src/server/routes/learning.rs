//! Learning system handlers.
//!
//! Routes:
//!   GET /api/learning/status   -> learning_status
//!   GET /api/learning/patterns -> learning_patterns

use axum::extract::State;
use axum::Json;
use serde_json::{json, Value};
use std::sync::Arc;

use crate::server::AppState;

type SharedState = Arc<AppState>;

/// Learning system status: ranking phase, signal count, behavioral patterns summary.
pub async fn learning_status(State(state): State<SharedState>) -> Json<Value> {
    let engine = state.engine.lock().await;
    let profile_id = &engine.profile_id;

    let signal_count = engine.db.count_feedback(profile_id).unwrap_or(0);

    let ranking_phase = if signal_count < 20 {
        "baseline"
    } else if signal_count < 200 {
        "heuristic"
    } else {
        "ml"
    };

    let patterns = engine
        .db
        .get_behavioral_patterns(profile_id, 100)
        .unwrap_or_default();

    let pattern_count = patterns.len();
    let pattern_types: Vec<String> = patterns
        .iter()
        .map(|p| p.pattern_type.clone())
        .collect::<std::collections::HashSet<_>>()
        .into_iter()
        .collect();

    Json(json!({
        "ranking_phase": ranking_phase,
        "signal_count": signal_count,
        "behavioral_patterns": {
            "count": pattern_count,
            "types": pattern_types,
        },
    }))
}

/// List behavioral patterns for the active profile.
pub async fn learning_patterns(State(state): State<SharedState>) -> Json<Value> {
    let engine = state.engine.lock().await;
    let profile_id = &engine.profile_id;

    let patterns = match engine.db.get_behavioral_patterns(profile_id, 100) {
        Ok(p) => p,
        Err(e) => return Json(json!({ "error": e.to_string() })),
    };

    let items: Vec<Value> = patterns
        .iter()
        .map(|p| {
            json!({
                "pattern_type": p.pattern_type,
                "pattern_key": p.pattern_key,
                "pattern_value": p.pattern_value,
                "confidence": p.confidence,
                "observation_count": p.observation_count,
            })
        })
        .collect();

    Json(json!({
        "patterns": items,
        "count": items.len(),
    }))
}
