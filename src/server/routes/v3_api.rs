//! V3.2 API endpoints for associative memory features.
//!
//! Python source: server/routes/v3_api.py
//!
//! v3_dashboard()           -> v3_api.dashboard() (server/routes/v3_api.py)
//! get_associations()       -> (no direct Python equiv, reads association_edges)
//! get_association_stats()  -> (no direct Python equiv, aggregates association_edges)
//! consolidation_status()   -> v3_api.get_consolidation_status() (partial)
//! trigger_consolidation()  -> v3_api.run_consolidation()
//! get_auto_invoke_config() -> v3_api.get_auto_recall_config()
//! set_auto_invoke_config() -> v3_api.set_auto_recall_config()
//! get_core_memory()        -> (reads core_memory_blocks table)
//! temporal_status()        -> (reads fact_temporal_validity table)
//!
//! Routes:
//!   GET  /api/v3/dashboard              -> v3_dashboard (v3.2 overview)
//!   GET  /api/v3/associations           -> get_associations
//!   GET  /api/v3/associations/stats     -> get_association_stats
//!   GET  /api/v3/consolidation/status   -> consolidation_status
//!   POST /api/v3/consolidation/trigger  -> trigger_consolidation
//!   GET  /api/v3/auto-invoke/config     -> get_auto_invoke_config
//!   PUT  /api/v3/auto-invoke/config     -> set_auto_invoke_config
//!   GET  /api/v3/core-memory            -> get_core_memory
//!   GET  /api/v3/temporal/status        -> temporal_status
//!
//! Not ported from Python v3_api.py (depend on unported modules):
//!   /api/v3/mode/set        -> uses WorkerPool (Python subprocess infra)
//!   /api/v3/provider/*      -> provider testing (httpx connectivity checks)
//!   /api/v3/ollama/status   -> Ollama status check
//!   /api/v3/auto-capture/*  -> depends on hooks/rules_engine.py
//!   /api/v3/ide/*           -> depends on hooks/ide_connector.py
//!   /api/v3/recall/trace    -> uses WorkerPool
//!   /api/v3/learning/*      -> depends on learning/signals.py, consolidation_worker.py

use axum::extract::{Query, State};
use axum::Json;
use serde::Deserialize;
use serde_json::{json, Value};
use std::sync::Arc;

use crate::encoding::consolidation_engine::ConsolidationEngine;
use crate::server::AppState;

type SharedState = Arc<AppState>;

/// V3.2 dashboard overview: mode, memory count, association count, core memory.
///
/// Python source: v3_api.py dashboard()
pub async fn v3_dashboard(State(state): State<SharedState>) -> Json<Value> {
    let engine = state.engine.lock().await;
    let profile_id = &engine.profile_id;

    let fact_count = engine.db.get_fact_count(profile_id).unwrap_or(0);
    let edge_count = engine.db.get_edge_count(profile_id).unwrap_or(0);
    let assoc_count = engine.db.get_all_association_edges(profile_id)
        .map(|e| e.len())
        .unwrap_or(0);

    let core_blocks = engine.db.get_core_blocks(profile_id).unwrap_or_default();
    let block_summary: Vec<Value> = core_blocks.iter().map(|b| {
        json!({
            "block_type": b.block_type.as_str(),
            "char_count": b.char_count,
            "version": b.version,
        })
    }).collect();

    let mode_name = match engine.config.mode.as_str() {
        "a" => "Local Guardian",
        "b" => "Smart Local",
        "c" => "Full Power",
        _ => "Unknown",
    };

    Json(json!({
        "mode": engine.config.mode.as_str(),
        "mode_name": mode_name,
        "provider": engine.config.llm.provider,
        "model": engine.config.llm.model,
        "fact_count": fact_count,
        "graph_edge_count": edge_count,
        "association_edge_count": assoc_count,
        "profile": profile_id,
        "core_memory_blocks": block_summary,
        "version": crate::build_version(),
        "v3_features": {
            "context_generator": true,
            "auto_linker": true,
            "spreading_activation": true,
            "temporal_validator": engine.config.temporal_validator.enabled,
            "auto_invoke": engine.config.auto_invoke.enabled,
            "consolidation": engine.config.consolidation.enabled,
        },
    }))
}

/// Get all association edges for the active profile.
///
/// Python source: v3_api.py (no direct equivalent, reads association_edges)
pub async fn get_associations(State(state): State<SharedState>) -> Json<Value> {
    let engine = state.engine.lock().await;
    let profile_id = &engine.profile_id;

    let edges = match engine.db.get_all_association_edges(profile_id) {
        Ok(e) => e,
        Err(e) => return Json(json!({ "error": e.to_string() })),
    };

    let items: Vec<Value> = edges.iter().map(|e| {
        json!({
            "edge_id": e.edge_id,
            "source_fact_id": e.source_fact_id,
            "target_fact_id": e.target_fact_id,
            "association_type": e.association_type.as_str(),
            "weight": e.weight,
            "co_access_count": e.co_access_count,
            "created_at": e.created_at,
            "last_strengthened": e.last_strengthened,
        })
    }).collect();

    Json(json!({
        "associations": items,
        "count": items.len(),
    }))
}

/// Association edge statistics.
pub async fn get_association_stats(State(state): State<SharedState>) -> Json<Value> {
    let engine = state.engine.lock().await;
    let profile_id = &engine.profile_id;

    let edges = engine.db.get_all_association_edges(profile_id).unwrap_or_default();

    let total = edges.len();
    let auto_link = edges.iter().filter(|e| e.association_type.as_str() == "auto_link").count();
    let hebbian = edges.iter().filter(|e| e.association_type.as_str() == "hebbian").count();
    let consolidation = edges.iter().filter(|e| e.association_type.as_str() == "consolidation").count();

    let avg_weight = if total > 0 {
        edges.iter().map(|e| e.weight).sum::<f64>() / total as f64
    } else {
        0.0
    };
    let max_weight = edges.iter().map(|e| e.weight).fold(0.0_f64, f64::max);

    Json(json!({
        "total": total,
        "by_type": {
            "auto_link": auto_link,
            "hebbian": hebbian,
            "consolidation": consolidation,
            "user_defined": total - auto_link - hebbian - consolidation,
        },
        "avg_weight": (avg_weight * 1000.0).round() / 1000.0,
        "max_weight": (max_weight * 1000.0).round() / 1000.0,
    }))
}

/// Get consolidation status and core memory blocks.
///
/// Python source: v3_api.py (consolidation related endpoints)
pub async fn consolidation_status(State(state): State<SharedState>) -> Json<Value> {
    let engine = state.engine.lock().await;
    let profile_id = &engine.profile_id;

    let blocks = engine.db.get_core_blocks(profile_id).unwrap_or_default();
    let block_details: Vec<Value> = blocks.iter().map(|b| {
        json!({
            "block_id": b.block_id,
            "block_type": b.block_type.as_str(),
            "content": b.content,
            "char_count": b.char_count,
            "version": b.version,
            "compiled_by": b.compiled_by,
            "created_at": b.created_at,
            "updated_at": b.updated_at,
        })
    }).collect();

    let top_facts = engine.db.get_top_facts_by_pagerank(profile_id, 5).unwrap_or_default();
    let top_nodes: Vec<Value> = top_facts.iter().map(|f| {
        json!({
            "fact_id": f.fact_id,
            "pagerank_score": f.pagerank_score,
            "community_id": f.community_id,
            "degree_centrality": f.degree_centrality,
        })
    }).collect();

    Json(json!({
        "enabled": engine.config.consolidation.enabled,
        "config": {
            "step_count_trigger": engine.config.consolidation.step_count_trigger,
            "compression_similarity": engine.config.consolidation.compression_similarity,
            "promotion_min_access": engine.config.consolidation.promotion_min_access,
            "decay_days_threshold": engine.config.consolidation.decay_days_threshold,
        },
        "core_memory_blocks": block_details,
        "block_count": block_details.len(),
        "top_facts_by_pagerank": top_nodes,
    }))
}

#[derive(Deserialize)]
pub struct ConsolidationTriggerBody {
    #[serde(default)]
    pub lightweight: bool,
}

/// Trigger a consolidation run.
///
/// Python source: v3_api.py run_consolidation()
pub async fn trigger_consolidation(
    State(state): State<SharedState>,
    Json(body): Json<ConsolidationTriggerBody>,
) -> Json<Value> {
    let engine = state.engine.lock().await;
    let profile_id = engine.profile_id.clone();

    let ce = ConsolidationEngine::new(
        &engine.db,
        engine.config.consolidation.clone(),
        engine.config.mode.as_str(),
    );
    let result = ce.consolidate(&profile_id, body.lightweight);

    Json(json!({
        "success": result.success,
        "lightweight": result.lightweight,
        "blocks": result.blocks,
        "promoted": result.promoted,
        "decayed": result.decayed,
        "graph_stats": result.graph_stats,
        "new_associations": result.new_associations,
    }))
}

/// Get auto-invoke configuration.
pub async fn get_auto_invoke_config(State(state): State<SharedState>) -> Json<Value> {
    let engine = state.engine.lock().await;
    let config = &engine.config.auto_invoke;

    Json(json!({
        "enabled": config.enabled,
        "fok_threshold": config.fok_threshold,
        "max_memories_injected": config.max_memories_injected,
        "candidate_multiplier": config.candidate_multiplier,
        "use_act_r": config.use_act_r,
        "weights": config.weights,
        "mode_a_weights": config.mode_a_weights,
        "relevance_threshold": config.relevance_threshold,
    }))
}

#[derive(Deserialize)]
pub struct AutoInvokeConfigBody {
    pub enabled: Option<bool>,
    pub fok_threshold: Option<f64>,
    pub max_memories_injected: Option<usize>,
}

/// Update auto-invoke configuration.
pub async fn set_auto_invoke_config(
    State(state): State<SharedState>,
    Json(body): Json<AutoInvokeConfigBody>,
) -> Json<Value> {
    let mut engine = state.engine.lock().await;

    if let Some(enabled) = body.enabled {
        engine.config.auto_invoke.enabled = enabled;
    }
    if let Some(fok) = body.fok_threshold {
        engine.config.auto_invoke.fok_threshold = fok;
    }
    if let Some(max) = body.max_memories_injected {
        engine.config.auto_invoke.max_memories_injected = max;
    }

    Json(json!({
        "success": true,
        "config": {
            "enabled": engine.config.auto_invoke.enabled,
            "fok_threshold": engine.config.auto_invoke.fok_threshold,
            "max_memories_injected": engine.config.auto_invoke.max_memories_injected,
        },
    }))
}

/// Get core memory blocks for the active profile.
pub async fn get_core_memory(State(state): State<SharedState>) -> Json<Value> {
    let engine = state.engine.lock().await;
    let profile_id = &engine.profile_id;

    let ce = ConsolidationEngine::new(
        &engine.db,
        engine.config.consolidation.clone(),
        engine.config.mode.as_str(),
    );
    let memory = ce.get_core_memory(profile_id);

    Json(json!({
        "core_memory": memory,
        "block_count": memory.len(),
    }))
}

/// Temporal validity status for the active profile.
pub async fn temporal_status(State(state): State<SharedState>) -> Json<Value> {
    let engine = state.engine.lock().await;
    let profile_id = &engine.profile_id;

    let valid_facts = engine.db.get_valid_facts(profile_id).unwrap_or_default();

    Json(json!({
        "enabled": engine.config.temporal_validator.enabled,
        "config": {
            "contradiction_threshold": engine.config.temporal_validator.contradiction_threshold,
            "max_llm_checks": engine.config.temporal_validator.max_llm_checks,
            "include_expired_in_history": engine.config.temporal_validator.include_expired_in_history,
        },
        "valid_fact_count": valid_facts.len(),
    }))
}
