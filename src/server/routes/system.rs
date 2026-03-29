//! System and health handlers.
//!
//! Routes:
//!   GET  /api/health   -> health_check
//!   GET  /api/version  -> get_version
//!   GET  /api/mode     -> get_mode
//!   POST /api/mode     -> set_mode
//!   GET  /api/events   -> get_events

use axum::extract::{Query, State};
use axum::Json;
use serde::Deserialize;
use serde_json::{json, Value};
use std::sync::Arc;

use crate::config::{self, ForModeOpts, SLMConfig};
use crate::models::Mode;

use crate::server::AppState;

type SharedState = Arc<AppState>;

/// Basic health check - returns DB integrity status.
pub async fn health_check(State(state): State<SharedState>) -> Json<Value> {
    let engine = state.engine.lock().await;

    let db_ok = engine.db.integrity_check().unwrap_or(false);
    let fact_count = engine.db.get_fact_count(&engine.profile_id).unwrap_or(0);

    Json(json!({
        "status": if db_ok { "healthy" } else { "degraded" },
        "db_integrity": db_ok,
        "fact_count": fact_count,
        "mode": engine.config.mode.as_str().to_uppercase(),
        "profile": engine.profile_id,
    }))
}

/// Return the build version.
pub async fn get_version() -> Json<Value> {
    let version = crate::build_version();
    Json(json!({ "version": version }))
}

/// Get the current operating mode.
pub async fn get_mode(State(state): State<SharedState>) -> Json<Value> {
    let engine = state.engine.lock().await;
    let caps = config::get_capabilities(engine.config.mode);

    Json(json!({
        "mode": engine.config.mode.as_str().to_uppercase(),
        "description": caps.description,
        "eu_compliant": caps.eu_ai_act_compliant,
        "data_local": caps.data_stays_local,
    }))
}

#[derive(Deserialize)]
pub struct SetModeBody {
    pub mode: String,
}

/// Set the operating mode (a, b, or c).
pub async fn set_mode(
    State(state): State<SharedState>,
    Json(body): Json<SetModeBody>,
) -> Json<Value> {
    let new_mode: Mode = match body.mode.parse() {
        Ok(m) => m,
        Err(_) => {
            return Json(json!({
                "error": "invalid_mode",
                "message": format!("Invalid mode: '{}'. Use a, b, or c.", body.mode),
            }));
        }
    };

    let mut engine = state.engine.lock().await;
    let old_mode = engine.config.mode.as_str().to_uppercase();

    let updated = SLMConfig::for_mode(
        new_mode,
        Some(&engine.config.base_dir),
        ForModeOpts {
            llm_provider: engine.config.llm.provider.clone(),
            llm_model: engine.config.llm.model.clone(),
            llm_api_key: engine.config.llm.api_key.clone(),
            llm_api_base: engine.config.llm.api_base.clone(),
            ..Default::default()
        },
    );

    if let Err(e) = updated.save(None) {
        return Json(json!({ "error": format!("Failed to save config: {}", e) }));
    }

    engine.config.mode = new_mode;

    Json(json!({
        "previous_mode": old_mode,
        "current_mode": new_mode.as_str().to_uppercase(),
    }))
}

#[derive(Deserialize)]
pub struct EventParams {
    pub limit: Option<i64>,
    pub event_type: Option<String>,
}

/// Query persisted events from the event bus.
pub async fn get_events(
    State(state): State<SharedState>,
    Query(params): Query<EventParams>,
) -> Json<Value> {
    let engine = state.engine.lock().await;
    let limit = params.limit.unwrap_or(50).min(1000);

    let events = match engine
        .db
        .get_events(limit, params.event_type.as_deref())
    {
        Ok(e) => e,
        Err(e) => return Json(json!({ "error": e.to_string() })),
    };

    let items: Vec<Value> = events
        .iter()
        .map(|e| {
            json!({
                "event_id": e.event_id,
                "event_type": e.event_type,
                "payload": e.payload,
                "source_agent": e.source_agent,
                "timestamp": e.timestamp,
            })
        })
        .collect();

    Json(json!({
        "events": items,
        "count": items.len(),
    }))
}
