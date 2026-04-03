//! Lifecycle state handlers.
//!
//! Routes:
//!   GET  /api/lifecycle/status  -> lifecycle_status
//!   POST /api/lifecycle/compact -> lifecycle_compact

use axum::extract::State;
use axum::Json;
use serde::Deserialize;
use serde_json::{json, Value};
use std::collections::HashMap;
use std::sync::Arc;

use crate::compliance::lifecycle::LifecycleManager;
use crate::models::MemoryLifecycle;
use crate::server::AppState;

type SharedState = Arc<AppState>;

/// Lifecycle state distribution across all facts.
pub async fn lifecycle_status(State(state): State<SharedState>) -> Json<Value> {
    let engine = state.engine.lock().await;
    let profile_id = &engine.profile_id;

    let facts = match engine.db.get_facts_by_profile(profile_id, 100_000) {
        Ok(f) => f,
        Err(e) => return Json(json!({ "error": e.to_string() })),
    };

    let mut distribution: HashMap<&str, usize> = HashMap::new();
    distribution.insert("active", 0);
    distribution.insert("warm", 0);
    distribution.insert("cold", 0);
    distribution.insert("archived", 0);

    for fact in &facts {
        let key = fact.lifecycle.as_str();
        *distribution.entry(key).or_insert(0) += 1;
    }

    Json(json!({
        "distribution": distribution,
        "total": facts.len(),
    }))
}

#[derive(Deserialize)]
pub struct CompactBody {
    #[serde(default)]
    pub dry_run: bool,
}

/// Trigger lifecycle compaction - archive or delete cold/stale facts.
pub async fn lifecycle_compact(
    State(state): State<SharedState>,
    Json(body): Json<CompactBody>,
) -> Json<Value> {
    let engine = state.engine.lock().await;
    let profile_id = &engine.profile_id;

    let facts = match engine.db.get_facts_by_profile(profile_id, 100_000) {
        Ok(f) => f,
        Err(e) => return Json(json!({ "error": e.to_string() })),
    };

    let facts_with_age: Vec<_> = facts
        .iter()
        .map(|f| {
            let days = LifecycleManager::days_since(&f.created_at);
            (f.clone(), days)
        })
        .collect();

    let manager = LifecycleManager::new();
    let (transitions, result) = manager.compute_transitions(&facts_with_age);

    let transition_items: Vec<Value> = transitions
        .iter()
        .map(|t| {
            json!({
                "fact_id": t.fact_id,
                "old_state": t.old_state.as_str(),
                "new_state": t.new_state.as_str(),
            })
        })
        .collect();

    if !body.dry_run {
        // Apply transitions: delete archived facts
        for fact in &facts {
            if fact.lifecycle == MemoryLifecycle::Archived {
                let _ = engine.delete(&fact.fact_id, "lifecycle_compact");
            }
        }
    }

    let archived_count = facts
        .iter()
        .filter(|f| f.lifecycle == MemoryLifecycle::Archived)
        .count();

    Json(json!({
        "dry_run": body.dry_run,
        "total_facts": facts.len(),
        "archived_facts": archived_count,
        "compacted": if body.dry_run { 0 } else { archived_count },
        "transitions": transition_items,
        "distribution": {
            "active": result.active_count,
            "warm": result.warm_count,
            "cold": result.cold_count,
            "archived": result.archived_count,
        },
    }))
}
