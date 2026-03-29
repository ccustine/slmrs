//! Memory CRUD and search handlers.
//!
//! Routes:
//!   GET    /api/memories         -> list_memories
//!   GET    /api/memories/:id     -> get_memory
//!   POST   /api/memories/search  -> search_memories
//!   PUT    /api/memories/:id     -> update_memory
//!   DELETE /api/memories/:id     -> delete_memory

use axum::extract::{Path, Query, State};
use axum::Json;
use serde::Deserialize;
use serde_json::{json, Value};
use std::sync::Arc;

use crate::server::AppState;

type SharedState = Arc<AppState>;

#[derive(Deserialize)]
pub struct ListParams {
    pub fact_type: Option<String>,
    pub lifecycle: Option<String>,
    pub limit: Option<i64>,
    pub offset: Option<i64>,
}

#[derive(Deserialize)]
pub struct SearchBody {
    pub query: String,
    pub limit: Option<usize>,
}

#[derive(Deserialize)]
pub struct UpdateBody {
    pub content: String,
}

/// List memories for the active profile, with optional filtering.
pub async fn list_memories(
    State(state): State<SharedState>,
    Query(params): Query<ListParams>,
) -> Json<Value> {
    let engine = state.engine.lock().await;
    let limit = params.limit.unwrap_or(50);
    let offset = params.offset.unwrap_or(0);

    let facts = match engine.db.get_facts_by_profile(&engine.profile_id, limit + offset) {
        Ok(f) => f,
        Err(e) => return Json(json!({ "error": e.to_string() })),
    };

    // Apply offset manually (DB query doesn't support OFFSET directly)
    let offset = offset as usize;
    let sliced: Vec<_> = facts.into_iter().skip(offset).collect();

    // Apply optional filters
    let filtered: Vec<_> = sliced
        .into_iter()
        .filter(|f| {
            if let Some(ref ft) = params.fact_type {
                if f.fact_type.as_str() != ft.as_str() {
                    return false;
                }
            }
            if let Some(ref lc) = params.lifecycle {
                if f.lifecycle.as_str() != lc.as_str() {
                    return false;
                }
            }
            true
        })
        .collect();

    let items: Vec<Value> = filtered
        .iter()
        .map(|f| {
            json!({
                "fact_id": f.fact_id,
                "content": f.content,
                "fact_type": f.fact_type.as_str(),
                "importance": f.importance,
                "confidence": f.confidence,
                "lifecycle": f.lifecycle.as_str(),
                "entities": f.entities,
                "access_count": f.access_count,
                "created_at": f.created_at,
            })
        })
        .collect();

    Json(json!({
        "memories": items,
        "count": items.len(),
        "limit": limit,
        "offset": offset,
    }))
}

/// Get a single memory by fact ID.
pub async fn get_memory(
    State(state): State<SharedState>,
    Path(fact_id): Path<String>,
) -> Json<Value> {
    let engine = state.engine.lock().await;

    match engine.db.get_fact_by_id(&fact_id) {
        Ok(Some(f)) => Json(json!({
            "fact_id": f.fact_id,
            "memory_id": f.memory_id,
            "content": f.content,
            "fact_type": f.fact_type.as_str(),
            "importance": f.importance,
            "confidence": f.confidence,
            "lifecycle": f.lifecycle.as_str(),
            "entities": f.entities,
            "canonical_entities": f.canonical_entities,
            "access_count": f.access_count,
            "evidence_count": f.evidence_count,
            "signal_type": f.signal_type.as_str(),
            "emotional_valence": f.emotional_valence,
            "emotional_arousal": f.emotional_arousal,
            "session_id": f.session_id,
            "created_at": f.created_at,
        })),
        Ok(None) => Json(json!({ "error": "not_found", "fact_id": fact_id })),
        Err(e) => Json(json!({ "error": e.to_string() })),
    }
}

/// Search memories using the engine's full recall pipeline.
///
/// Runs recall in a blocking task because MemoryEngine.recall() uses
/// block_on internally for embeddings, which can't nest inside tokio.
pub async fn search_memories(
    State(state): State<SharedState>,
    Json(body): Json<SearchBody>,
) -> Json<Value> {
    let query = body.query.clone();
    let limit = body.limit.unwrap_or(10);
    let engine_arc = state.engine.clone();

    let result = tokio::task::spawn_blocking(move || {
        let rt = tokio::runtime::Handle::current();
        let engine = rt.block_on(engine_arc.lock());
        engine.recall(&query, limit, &rt)
    }).await;

    match result.unwrap_or_else(|e| Err(anyhow::anyhow!("task join error: {e}"))) {
        Ok(rr) => {
            let results: Vec<Value> = rr
                .response
                .results
                .iter()
                .map(|r| {
                    json!({
                        "fact_id": r.fact.fact_id,
                        "content": r.fact.content,
                        "score": (r.score * 10000.0).round() / 10000.0,
                        "fact_type": r.fact.fact_type.as_str(),
                        "confidence": r.confidence,
                        "trust_score": r.trust_score,
                        "channel_scores": r.channel_scores,
                        "created_at": r.fact.created_at,
                    })
                })
                .collect();

            Json(json!({
                "results": results,
                "count": results.len(),
                "query": body.query,
                "retrieval_mode": rr.retrieval_mode,
                "query_type": rr.response.query_type,
                "has_semantic": rr.has_semantic,
                "retrieval_time_ms": (rr.response.retrieval_time_ms * 100.0).round() / 100.0,
            }))
        }
        Err(e) => Json(json!({ "error": e.to_string() })),
    }
}

/// Update a memory's content by fact ID.
pub async fn update_memory(
    State(state): State<SharedState>,
    Path(fact_id): Path<String>,
    Json(body): Json<UpdateBody>,
) -> Json<Value> {
    let engine = state.engine.lock().await;

    match engine.db.update_fact_content(&fact_id, &body.content) {
        Ok(true) => Json(json!({
            "updated": true,
            "fact_id": fact_id,
            "new_content": body.content,
        })),
        Ok(false) => Json(json!({ "error": "not_found", "fact_id": fact_id })),
        Err(e) => Json(json!({ "error": e.to_string() })),
    }
}

/// Delete a memory by fact ID.
pub async fn delete_memory(
    State(state): State<SharedState>,
    Path(fact_id): Path<String>,
) -> Json<Value> {
    let engine = state.engine.lock().await;

    match engine.db.delete_fact(&fact_id) {
        Ok(true) => Json(json!({ "deleted": true, "fact_id": fact_id })),
        Ok(false) => Json(json!({ "error": "not_found", "fact_id": fact_id })),
        Err(e) => Json(json!({ "error": e.to_string() })),
    }
}
