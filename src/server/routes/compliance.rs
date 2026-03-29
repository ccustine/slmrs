//! Compliance and audit handlers.
//!
//! Routes:
//!   GET /api/compliance/status -> compliance_status
//!   GET /api/compliance/audit  -> compliance_audit

use axum::extract::{Query, State};
use axum::Json;
use serde::Deserialize;
use serde_json::{json, Value};
use std::sync::Arc;

use crate::config;
use crate::server::AppState;

type SharedState = Arc<AppState>;

/// Compliance overview: mode, EU AI Act status, audit count.
pub async fn compliance_status(State(state): State<SharedState>) -> Json<Value> {
    let engine = state.engine.lock().await;
    let profile_id = &engine.profile_id;
    let caps = config::get_capabilities(engine.config.mode);

    let audit_count = engine
        .db
        .get_audit_entries(profile_id, i64::MAX)
        .map(|e| e.len())
        .unwrap_or(0);

    Json(json!({
        "mode": engine.config.mode.as_str().to_uppercase(),
        "eu_ai_act_compliant": caps.eu_ai_act_compliant,
        "data_stays_local": caps.data_stays_local,
        "audit_entry_count": audit_count,
    }))
}

#[derive(Deserialize)]
pub struct AuditParams {
    pub limit: Option<i64>,
}

/// Query compliance audit trail.
pub async fn compliance_audit(
    State(state): State<SharedState>,
    Query(params): Query<AuditParams>,
) -> Json<Value> {
    let engine = state.engine.lock().await;
    let profile_id = &engine.profile_id;
    let limit = params.limit.unwrap_or(50).min(1000);

    let entries = match engine.db.get_audit_entries(profile_id, limit) {
        Ok(e) => e,
        Err(e) => return Json(json!({ "error": e.to_string() })),
    };

    let items: Vec<Value> = entries
        .iter()
        .map(|e| {
            json!({
                "audit_id": e.audit_id,
                "action": e.action,
                "target_type": e.target_type,
                "target_id": e.target_id,
                "details": e.details,
                "timestamp": e.timestamp,
            })
        })
        .collect();

    Json(json!({
        "entries": items,
        "count": items.len(),
    }))
}
