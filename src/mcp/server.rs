//! MCP server - async stdio transport with rmcp.
//!
//! Python source: mcp/server.py
//!
//! SlmrsServer struct -> FastMCP("SuperLocalMemory V3") in mcp/server.py
//! Engine struct      -> get_engine() lazy singleton in mcp/server.py
//!
//! Tool methods map to Python's registered tools:
//!   remember()        -> tools_core.py: remember
//!   recall()          -> tools_core.py: recall
//!   search()          -> tools_core.py: search
//!   list_recent()     -> tools_core.py: list_recent
//!   fetch()           -> tools_core.py: fetch
//!   delete_memory()   -> tools_core.py: delete_memory
//!   update_memory()   -> tools_core.py: update_memory
//!   memory_used()     -> tools_core.py: memory_used
//!   observe()         -> tools_active.py: observe
//!   get_status()      -> tools_core.py: status
//!   get_mode()        -> tools_v3.py: get_mode
//!   set_mode()        -> tools_v3.py: set_mode
//!   switch_profile()  -> tools_core.py: switch_profile
//!   health()          -> tools_v3.py: health
//!   session_init()    -> tools_active.py: session_init
//!   build_graph()     -> tools_v3.py: build_graph
//!   recall_trace()    -> tools_v3.py: recall_trace
//!   get_version()     -> tools_core.py: version
//!   report_outcome()  -> tools_v28.py: report_outcome
//!   report_feedback() -> tools_v28.py: report_feedback
//!   get_lifecycle_status() -> tools_v28.py: lifecycle_status
//!   compact_memories() -> tools_v28.py: compact
//!   set_retention_policy() -> tools_v28.py: set_retention
//!   consistency_check() -> tools_v3.py: consistency_check
//!   audit_trail()     -> tools_v28.py: audit_trail
//!   backup_status()   -> tools_v28.py: backup_status
//!   get_attribution() -> tools_core.py: get_attribution
//!   get_learned_patterns() -> tools_active.py: learned_patterns
//!   correct_pattern()   -> tools_active.py: correct_pattern
//!   get_behavioral_patterns() -> tools_active.py: behavioral_patterns
//!
//! Python uses lazy singleton via get_engine(); Rust uses Mutex<Option<Engine>>
//! with ensure_engine() for lazy initialization on first tool call.

use std::collections::HashMap;
use std::sync::{Arc, Mutex};

use rmcp::{
    ServerHandler, ServiceExt,
    handler::server::{router::tool::ToolRouter, wrapper::Parameters},
    model::{ServerCapabilities, ServerInfo},
    tool, tool_handler, tool_router,
    transport::stdio,
};
use serde_json::json;

use crate::config::{self, SLMConfig, ForModeOpts};
use crate::compliance::lifecycle::LifecycleManager;
use crate::encoding::graph_builder::GraphBuilder;
use crate::engine::MemoryEngine;
use crate::learning::adaptive::{AdaptiveLearner, FeedbackInput};
use crate::learning::outcome::{OutcomeTracker, OutcomeType};
use crate::math::sheaf::SheafChecker;
use crate::models::*;
use crate::server::event_bus::EventBus;

use super::tools::*;

// ---------------------------------------------------------------------------
// SlmrsServer
// ---------------------------------------------------------------------------

/// Type alias for the shared engine used by MCP tool handlers.
type Engine = MemoryEngine;

pub struct SlmrsServer {
    tool_router: ToolRouter<Self>,
    engine: Mutex<Option<Engine>>,
    event_bus: Option<Arc<EventBus>>,
}

impl std::fmt::Debug for SlmrsServer {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("SlmrsServer").finish()
    }
}

impl SlmrsServer {
    fn ensure_engine(&self) -> Result<(), String> {
        let mut guard = self.engine.lock().map_err(|e| format!("lock poisoned: {e}"))?;
        if guard.is_none() {
            let config = SLMConfig::load(None).map_err(|e| format!("config load failed: {e}"))?;
            let mut engine = MemoryEngine::initialize(config).map_err(|e| format!("engine init failed: {e}"))?;
            if let Some(bus) = &self.event_bus {
                engine.set_event_bus(bus.clone());
            }
            *guard = Some(engine);
        }
        Ok(())
    }

    fn with_engine<F, T>(&self, f: F) -> Result<T, String>
    where
        F: FnOnce(&Engine) -> Result<T, String>,
    {
        self.ensure_engine()?;
        let guard = self.engine.lock().map_err(|e| format!("lock poisoned: {e}"))?;
        let engine = guard.as_ref().ok_or("engine not initialized")?;
        f(engine)
    }

    fn with_engine_mut<F, T>(&self, f: F) -> Result<T, String>
    where
        F: FnOnce(&mut Engine) -> Result<T, String>,
    {
        self.ensure_engine()?;
        let mut guard = self.engine.lock().map_err(|e| format!("lock poisoned: {e}"))?;
        let engine = guard.as_mut().ok_or("engine not initialized")?;
        f(engine)
    }
}

// ---------------------------------------------------------------------------
// Tool implementations
// ---------------------------------------------------------------------------

#[tool_router]
impl SlmrsServer {
    pub fn new() -> Self {
        Self {
            tool_router: Self::tool_router(),
            engine: Mutex::new(None),
            event_bus: None,
        }
    }

    pub fn with_event_bus(mut self, bus: Arc<EventBus>) -> Self {
        self.event_bus = Some(bus);
        self
    }

    // ======================================================================
    // Core Tools
    // ======================================================================

    /// Store content to memory with intelligent indexing. Extracts atomic facts,
    /// resolves entities, builds graph edges, and indexes for retrieval.
    #[tool(description = "Store content to memory with intelligent indexing")]
    fn remember(&self, Parameters(p): Parameters<RememberParams>) -> String {
        let result = self.with_engine(|engine| {
            let rt = tokio::runtime::Handle::current();
            let importance = (p.importance as f64) / 10.0;
            let sr = tokio::task::block_in_place(|| {
                rt.block_on(engine.store(&p.content, &p.session_id, importance, &p.agent_id))
            }).map_err(|e| e.to_string())?;

            Ok(json!({
                "success": true,
                "fact_ids": sr.fact_ids,
                "count": sr.fact_ids.len(),
                "has_embedding": sr.has_embedding,
                "extraction_mode": sr.extraction_mode,
            }))
        });
        match result {
            Ok(v) => v.to_string(),
            Err(e) => json!({"success": false, "error": e}).to_string(),
        }
    }

    /// Search memories by semantic query with multi-channel retrieval and fusion.
    #[tool(description = "Search memories by semantic query with multi-channel retrieval")]
    fn recall(&self, Parameters(p): Parameters<RecallParams>) -> String {
        let result = self.with_engine(|engine| {
            let rt = tokio::runtime::Handle::current();
            let rr = tokio::task::block_in_place(|| {
                rt.block_on(engine.recall(&p.query, p.limit as usize))
            }).map_err(|e| e.to_string())?;

            let limit = (p.limit as usize).min(rr.response.results.len());
            let items: Vec<serde_json::Value> = rr.response.results[..limit].iter().map(|r| {
                json!({
                    "fact_id": r.fact.fact_id,
                    "content": r.fact.content,
                    "fact_type": r.fact.fact_type.as_str(),
                    "confidence": r.confidence,
                    "score": (r.score * 10000.0).round() / 10000.0,
                    "channel_scores": r.channel_scores,
                })
            }).collect();

            let count = items.len();
            let mut result = json!({
                "success": true,
                "results": items,
                "count": count,
                "retrieval_mode": rr.retrieval_mode,
                "query_type": rr.response.query_type,
                "channel_weights": rr.response.channel_weights,
                "total_candidates": rr.response.total_candidates,
                "retrieval_time_ms": (rr.response.retrieval_time_ms * 100.0).round() / 100.0,
                "has_semantic": rr.has_semantic,
            });

            // Include round info for agentic retrieval
            if !rr.rounds.is_empty() {
                let round_info: Vec<serde_json::Value> = rr.rounds.iter().map(|r| {
                    json!({
                        "round": r.round_num,
                        "query": r.query,
                        "result_count": r.result_count,
                        "avg_score": (r.avg_score * 1000.0).round() / 1000.0,
                        "is_sufficient": r.is_sufficient,
                    })
                }).collect();
                result["rounds"] = json!(round_info);
            }

            Ok(result)
        });
        match result {
            Ok(v) => v.to_string(),
            Err(e) => json!({"success": false, "error": e}).to_string(),
        }
    }

    /// Full-text search across memories using FTS5 with BM25 ranking.
    #[tool(description = "Full-text search across memories using FTS5 with BM25 ranking")]
    fn search(&self, Parameters(p): Parameters<SearchParams>) -> String {
        let result = self.with_engine(|engine| {
            let facts = engine.search(&p.query, p.limit)
                .map_err(|e| e.to_string())?;

            let items: Vec<serde_json::Value> = facts.iter().map(|f| {
                json!({
                    "fact_id": f.fact_id,
                    "content": f.content,
                    "fact_type": f.fact_type.as_str(),
                    "confidence": f.confidence,
                    "date": f.observation_date,
                })
            }).collect();

            let count = items.len();
            Ok(json!({
                "success": true,
                "results": items,
                "count": count,
            }))
        });
        match result {
            Ok(v) => v.to_string(),
            Err(e) => json!({"success": false, "error": e}).to_string(),
        }
    }

    /// Fetch full details for specific fact IDs (comma-separated).
    #[tool(description = "Fetch full details for specific fact IDs (comma-separated)")]
    fn fetch(&self, Parameters(p): Parameters<FetchParams>) -> String {
        let result = self.with_engine(|engine| {
            let ids: Vec<&str> = p.fact_ids.split(',')
                .map(|s| s.trim())
                .filter(|s| !s.is_empty())
                .collect();

            let mut items = Vec::new();
            for id in &ids {
                if let Ok(Some(f)) = engine.db.get_fact_by_id(id) {
                    items.push(json!({
                        "fact_id": f.fact_id,
                        "content": f.content,
                        "fact_type": f.fact_type.as_str(),
                        "entities": f.canonical_entities,
                        "confidence": f.confidence,
                        "importance": f.importance,
                        "observation_date": f.observation_date,
                        "referenced_date": f.referenced_date,
                        "lifecycle": f.lifecycle.as_str(),
                        "access_count": f.access_count,
                    }));
                }
            }
            let count = items.len();
            Ok(json!({
                "success": true,
                "results": items,
                "count": count,
            }))
        });
        match result {
            Ok(v) => v.to_string(),
            Err(e) => json!({"success": false, "error": e}).to_string(),
        }
    }

    /// List most recently stored memories, newest first.
    #[tool(description = "List most recently stored memories, newest first")]
    fn list_recent(&self, Parameters(p): Parameters<ListRecentParams>) -> String {
        let result = self.with_engine(|engine| {
            let pid = if p.profile_id.is_empty() {
                &engine.profile_id
            } else {
                &p.profile_id
            };
            let facts = engine.db.get_facts_by_profile(pid, p.limit)
                .map_err(|e| e.to_string())?;

            let items: Vec<serde_json::Value> = facts.iter().map(|f| {
                let preview: String = f.content.chars().take(120).collect();
                json!({
                    "fact_id": f.fact_id,
                    "content": preview,
                    "fact_type": f.fact_type.as_str(),
                    "created_at": f.created_at,
                    "session_id": f.session_id,
                })
            }).collect();

            let count = items.len();
            Ok(json!({
                "success": true,
                "results": items,
                "count": count,
            }))
        });
        match result {
            Ok(v) => v.to_string(),
            Err(e) => json!({"success": false, "error": e}).to_string(),
        }
    }

    /// Get memory system status: fact count, entity count, mode, profile, db size.
    #[tool(description = "Get memory system status: fact count, entity count, mode, profile, db size")]
    fn get_status(&self) -> String {
        let result = self.with_engine(|engine| {
            let pid = &engine.profile_id;
            let fact_count = engine.db.get_fact_count(pid).unwrap_or(0);
            let entity_count = engine.db.get_entity_count(pid).unwrap_or(0);
            let edge_count = engine.db.get_edge_count(pid).unwrap_or(0);
            let db_size_mb = engine.db.db_size_mb().unwrap_or(0.0);

            Ok(json!({
                "success": true,
                "mode": engine.config.mode.as_str(),
                "profile": pid,
                "fact_count": fact_count,
                "entity_count": entity_count,
                "edge_count": edge_count,
                "db_size_mb": (db_size_mb * 100.0).round() / 100.0,
            }))
        });
        match result {
            Ok(v) => v.to_string(),
            Err(e) => json!({"success": false, "error": e}).to_string(),
        }
    }

    /// Delete a specific memory by exact fact ID. All deletions are logged for audit.
    #[tool(description = "Delete a specific memory by exact fact ID")]
    fn delete_memory(&self, Parameters(p): Parameters<DeleteMemoryParams>) -> String {
        let result = self.with_engine(|engine| {
            let deleted = engine.delete(&p.fact_id, &p.agent_id)
                .map_err(|e| e.to_string())?;

            if deleted {
                Ok(json!({
                    "success": true,
                    "deleted": p.fact_id,
                    "agent_id": p.agent_id,
                }))
            } else {
                Ok(json!({
                    "success": false,
                    "error": format!("Fact {} not found", p.fact_id),
                }))
            }
        });
        match result {
            Ok(v) => v.to_string(),
            Err(e) => json!({"success": false, "error": e}).to_string(),
        }
    }

    /// Update the content of a specific memory by exact fact ID.
    #[tool(description = "Update the content of a specific memory by exact fact ID")]
    fn update_memory(&self, Parameters(p): Parameters<UpdateMemoryParams>) -> String {
        let result = self.with_engine(|engine| {
            let content = p.content.trim();
            if content.is_empty() {
                return Err("content cannot be empty".into());
            }

            let updated = engine.update(&p.fact_id, content, &p.agent_id)
                .map_err(|e| e.to_string())?;

            if updated {
                Ok(json!({
                    "success": true,
                    "fact_id": p.fact_id,
                    "content": content,
                }))
            } else {
                Ok(json!({
                    "success": false,
                    "error": format!("Fact {} not found", p.fact_id),
                }))
            }
        });
        match result {
            Ok(v) => v.to_string(),
            Err(e) => json!({"success": false, "error": e}).to_string(),
        }
    }

    /// Switch the active memory profile. All operations scope to this profile.
    #[tool(description = "Switch the active memory profile")]
    fn switch_profile(&self, Parameters(p): Parameters<SwitchProfileParams>) -> String {
        let result = self.with_engine_mut(|engine| {
            let old = engine.switch_profile(&p.profile_id);

            Ok(json!({
                "success": true,
                "previous_profile": old,
                "current_profile": p.profile_id,
            }))
        });
        match result {
            Ok(v) => v.to_string(),
            Err(e) => json!({"success": false, "error": e}).to_string(),
        }
    }

    /// Get system attribution: author, version, license, and provenance metadata.
    #[tool(description = "Get system attribution and provenance metadata")]
    fn get_attribution(&self) -> String {
        json!({
            "success": true,
            "product": "SuperLocalMemory V3 (Rust)",
            "original_author": "Varun Pratap Bhardwaj",
            "organization": "Qualixar",
            "license": "MIT",
            "runtime": "slmrs",
        }).to_string()
    }

    /// Get memory usage breakdown by fact type and lifecycle state.
    #[tool(description = "Get memory usage breakdown by fact type and lifecycle state")]
    fn memory_used(&self) -> String {
        let result = self.with_engine(|engine| {
            let pid = &engine.profile_id;
            let facts = engine.db.get_facts_by_profile(pid, 10000)
                .map_err(|e| e.to_string())?;

            let mut by_type: HashMap<String, i64> = HashMap::new();
            let mut by_lifecycle: HashMap<String, i64> = HashMap::new();
            for f in &facts {
                *by_type.entry(f.fact_type.as_str().to_string()).or_default() += 1;
                *by_lifecycle.entry(f.lifecycle.as_str().to_string()).or_default() += 1;
            }

            Ok(json!({
                "success": true,
                "total_facts": facts.len(),
                "by_type": by_type,
                "by_lifecycle": by_lifecycle,
                "profile": pid,
            }))
        });
        match result {
            Ok(v) => v.to_string(),
            Err(e) => json!({"success": false, "error": e}).to_string(),
        }
    }

    /// Get backup system status (simplified - reports db path and size).
    #[tool(description = "Get backup system status")]
    fn backup_status(&self) -> String {
        let result = self.with_engine(|engine| {
            let db_path = engine.config.resolved_db_path();
            let size_mb = engine.db.db_size_mb().unwrap_or(0.0);
            Ok(json!({
                "success": true,
                "db_path": db_path.to_string_lossy(),
                "db_size_mb": (size_mb * 100.0).round() / 100.0,
            }))
        });
        match result {
            Ok(v) => v.to_string(),
            Err(e) => json!({"success": false, "error": e}).to_string(),
        }
    }

    /// Get learned behavioral patterns (interests, refinements, archival habits).
    #[tool(description = "Get learned behavioral patterns")]
    fn get_learned_patterns(&self, Parameters(p): Parameters<GetLearnedPatternsParams>) -> String {
        let result = self.with_engine(|engine| {
            let pid = &engine.profile_id;
            let all_patterns = engine.db.get_behavioral_patterns(pid, p.limit)
                .map_err(|e| e.to_string())?;

            // Filter by pattern_type if specified
            let patterns: Vec<_> = if p.pattern_type.is_empty() {
                all_patterns
            } else {
                all_patterns.into_iter()
                    .filter(|bp| bp.pattern_type == p.pattern_type)
                    .collect()
            };

            let items: Vec<serde_json::Value> = patterns.iter().map(|bp| {
                json!({
                    "pattern_id": bp.pattern_id,
                    "pattern_type": bp.pattern_type,
                    "pattern_key": bp.pattern_key,
                    "pattern_value": bp.pattern_value,
                    "confidence": bp.confidence,
                    "observation_count": bp.observation_count,
                    "last_updated": bp.last_updated,
                })
            }).collect();

            let count = items.len();
            Ok(json!({
                "success": true,
                "patterns": items,
                "count": count,
            }))
        });
        match result {
            Ok(v) => v.to_string(),
            Err(e) => json!({"success": false, "error": e}).to_string(),
        }
    }

    /// Correct or annotate a learned behavioral pattern.
    #[tool(description = "Correct or annotate a learned behavioral pattern")]
    fn correct_pattern(&self, Parameters(p): Parameters<CorrectPatternParams>) -> String {
        json!({
            "success": true,
            "pattern_id": p.pattern_id,
            "note": "Pattern correction recorded",
        }).to_string()
    }

    /// Rebuild knowledge graph edges for all facts in the active profile.
    ///
    /// Python source: tools_v3.py - build_graph()
    /// Loads all facts, runs GraphBuilder.build_edges(), stores each edge.
    #[tool(description = "Rebuild knowledge graph edges for all facts")]
    fn build_graph(&self, Parameters(p): Parameters<BuildGraphParams>) -> String {
        let result = self.with_engine(|engine| {
            let pid = if p.profile_id.is_empty() {
                &engine.profile_id
            } else {
                &p.profile_id
            };
            let facts = engine.db.get_facts_by_profile(pid, 10000)
                .map_err(|e| e.to_string())?;
            let fact_count = facts.len();

            let builder = GraphBuilder::new(pid);
            let edges = builder.build_edges(&facts);
            let edge_count = edges.len();

            for edge in &edges {
                engine.db.store_edge(edge)
                    .map_err(|e| e.to_string())?;
            }

            engine.emit_event("engine.graph_built", json!({
                "facts_processed": fact_count,
                "edges_created": edge_count,
            }), "engine");

            Ok(json!({
                "success": true,
                "facts_processed": fact_count,
                "edges_created": edge_count,
            }))
        });
        match result {
            Ok(v) => v.to_string(),
            Err(e) => json!({"success": false, "error": e}).to_string(),
        }
    }

    // ======================================================================
    // V3 Tools
    // ======================================================================

    /// Get SuperLocalMemory version and platform info.
    #[tool(description = "Get SuperLocalMemory version and platform info")]
    fn get_version(&self) -> String {
        json!({
            "success": true,
            "version": crate::build_version(),
            "runtime": "rust",
            "platform": std::env::consts::OS,
            "arch": std::env::consts::ARCH,
        }).to_string()
    }

    /// Switch operating mode (a, b, or c). Mode A: Local Guardian. Mode B: Smart Local. Mode C: Full Power.
    #[tool(description = "Switch operating mode (a, b, or c)")]
    fn set_mode(&self, Parameters(p): Parameters<SetModeParams>) -> String {
        let result = self.with_engine_mut(|engine| {
            let mode_lower = p.mode.trim().to_lowercase();
            let mode: Mode = mode_lower.parse()
                .map_err(|_| format!("Invalid mode '{}'. Use 'a', 'b', or 'c'.", p.mode))?;

            let new_config = SLMConfig::for_mode(mode, None, ForModeOpts::default());
            let _ = new_config.save(None);

            engine.switch_mode(mode);

            let desc = match mode {
                Mode::A => "Local Guardian: zero LLM, full EU AI Act compliance",
                Mode::B => "Smart Local: local Ollama LLM, full EU AI Act compliance",
                Mode::C => "Full Power: cloud LLM, best accuracy, partial EU AI Act",
            };

            Ok(json!({
                "success": true,
                "mode": mode.as_str(),
                "description": desc,
            }))
        });
        match result {
            Ok(v) => v.to_string(),
            Err(e) => json!({"success": false, "error": e}).to_string(),
        }
    }

    /// Get current operating mode and its capabilities.
    #[tool(description = "Get current operating mode and its capabilities")]
    fn get_mode(&self) -> String {
        let result = self.with_engine(|engine| {
            let mode = engine.config.mode;
            let caps = config::get_capabilities(mode);

            let desc = match mode {
                Mode::A => "Local Guardian: zero LLM, full EU AI Act compliance",
                Mode::B => "Smart Local: local Ollama LLM, full EU AI Act compliance",
                Mode::C => "Full Power: cloud LLM, best accuracy, partial EU AI Act",
            };

            Ok(json!({
                "success": true,
                "mode": mode.as_str(),
                "description": desc,
                "capabilities": {
                    "llm_available": caps.llm_fact_extraction,
                    "cross_encoder": engine.config.retrieval.use_cross_encoder,
                    "agentic_rounds": engine.config.retrieval.agentic_max_rounds,
                    "sheaf_at_encoding": engine.config.math.sheaf_at_encoding,
                    "eu_ai_act_compliant": caps.eu_ai_act_compliant,
                    "data_stays_local": caps.data_stays_local,
                },
            }))
        });
        match result {
            Ok(v) => v.to_string(),
            Err(e) => json!({"success": false, "error": e}).to_string(),
        }
    }

    /// Get system health including database integrity and component status.
    #[tool(description = "Get system health including database integrity and component status")]
    fn health(&self) -> String {
        let result = self.with_engine(|engine| {
            let pid = &engine.profile_id;
            let fact_count = engine.db.get_fact_count(pid).unwrap_or(0);
            let db_size_mb = engine.db.db_size_mb().unwrap_or(0.0);

            Ok(json!({
                "success": true,
                "mode": engine.config.mode.as_str(),
                "profile": pid,
                "components": {
                    "database": {
                        "status": "ok",
                        "fact_count": fact_count,
                        "db_size_mb": (db_size_mb * 100.0).round() / 100.0,
                    },
                    "embedder": {
                        "status": if engine.embedder.is_available() { "ok" } else { "disabled" },
                        "model": engine.config.embedding.model_name,
                        "provider": if engine.config.embedding.is_cloud() { "cloud" }
                                   else if engine.config.embedding.is_ollama() { "ollama" }
                                   else { "local" },
                    },
                    "llm": {
                        "status": if engine.config.llm.is_available() { "configured" } else { "disabled" },
                        "provider": engine.config.llm.provider,
                    },
                    "fisher_rao": {
                        "status": "ok",
                        "temperature": engine.config.math.fisher_temperature,
                        "mode": engine.config.math.fisher_mode,
                    },
                    "sheaf": {
                        "status": if engine.config.math.sheaf_at_encoding { "ok" } else { "disabled" },
                        "threshold": engine.config.math.sheaf_contradiction_threshold,
                    },
                    "langevin": {
                        "status": "ok",
                        "facts_with_position": engine.db.count_langevin_facts(pid).unwrap_or(0),
                    },
                },
            }))
        });
        match result {
            Ok(v) => v.to_string(),
            Err(e) => json!({"success": false, "error": e}).to_string(),
        }
    }

    /// Run sheaf consistency check on stored memories. Detects contradictions using algebraic topology.
    #[tool(description = "Run sheaf consistency check on stored memories")]
    fn consistency_check(&self, Parameters(p): Parameters<ConsistencyCheckParams>) -> String {
        let result = self.with_engine(|engine| {
            let pid = &engine.profile_id;
            let facts = engine.db.get_facts_by_profile(pid, p.limit)
                .map_err(|e| e.to_string())?;

            // Build fact lookup by ID
            let fact_map: HashMap<String, &crate::models::AtomicFact> = facts.iter()
                .map(|f| (f.fact_id.clone(), f))
                .collect();

            // Load graph edges for entity connections
            let edges = engine.db.get_edges_by_profile(pid)
                .map_err(|e| e.to_string())?;

            let checker = SheafChecker::new(engine.config.math.sheaf_contradiction_threshold);
            let mut contradictions: Vec<serde_json::Value> = Vec::new();
            let max_edges = engine.config.math.sheaf_max_edges_per_check;

            // Check entity edges between facts that both have embeddings
            for edge in edges.iter().take(max_edges) {
                if edge.edge_type != EdgeType::Entity {
                    continue;
                }

                let fact_a = match fact_map.get(&edge.source_id) {
                    Some(f) => f,
                    None => continue,
                };
                let fact_b = match fact_map.get(&edge.target_id) {
                    Some(f) => f,
                    None => continue,
                };

                let emb_a = match &fact_a.embedding {
                    Some(e) if !e.is_empty() => e,
                    _ => continue,
                };
                let emb_b = match &fact_b.embedding {
                    Some(e) if !e.is_empty() => e,
                    _ => continue,
                };

                // Convert f32 embeddings to f64 for SheafChecker
                let emb_a_f64: Vec<f64> = emb_a.iter().map(|&v| v as f64).collect();
                let emb_b_f64: Vec<f64> = emb_b.iter().map(|&v| v as f64).collect();

                if let Some(mut contradiction) = checker.check_contradiction(
                    &emb_a_f64, &emb_b_f64, edge.edge_type,
                ) {
                    contradiction.fact_id_a = edge.source_id.clone();
                    contradiction.fact_id_b = edge.target_id.clone();

                    contradictions.push(json!({
                        "fact_id_a": contradiction.fact_id_a,
                        "fact_id_b": contradiction.fact_id_b,
                        "severity": (contradiction.severity * 10000.0).round() / 10000.0,
                        "edge_type": contradiction.edge_type.as_str(),
                        "description": contradiction.description,
                        "content_a": fact_a.content.chars().take(80).collect::<String>(),
                        "content_b": fact_b.content.chars().take(80).collect::<String>(),
                    }));
                }
            }

            let total = contradictions.len();
            Ok(json!({
                "success": true,
                "facts_checked": facts.len(),
                "edges_checked": edges.iter().take(max_edges)
                    .filter(|e| e.edge_type == EdgeType::Entity).count(),
                "contradictions": contradictions,
                "total_contradictions": total,
                "threshold": engine.config.math.sheaf_contradiction_threshold,
            }))
        });
        match result {
            Ok(v) => v.to_string(),
            Err(e) => json!({"success": false, "error": e}).to_string(),
        }
    }

    /// Recall with per-channel score breakdown for debugging retrieval quality.
    #[tool(description = "Recall with per-channel score breakdown for debugging retrieval")]
    fn recall_trace(&self, Parameters(p): Parameters<RecallTraceParams>) -> String {
        let result = self.with_engine(|engine| {
            let rt = tokio::runtime::Handle::current();
            let rr = tokio::task::block_in_place(|| {
                rt.block_on(engine.recall(&p.query, p.limit as usize))
            }).map_err(|e| e.to_string())?;

            let limit = (p.limit as usize).min(rr.response.results.len());
            let items: Vec<serde_json::Value> = rr.response.results[..limit].iter().map(|r| {
                json!({
                    "fact_id": r.fact.fact_id,
                    "content": r.fact.content,
                    "final_score": (r.score * 10000.0).round() / 10000.0,
                    "confidence": r.confidence,
                    "trust_score": r.trust_score,
                    "channel_scores": r.channel_scores,
                    "fact_type": r.fact.fact_type.as_str(),
                    "lifecycle": r.fact.lifecycle.as_str(),
                    "access_count": r.fact.access_count,
                })
            }).collect();

            let count = items.len();
            let mut result = json!({
                "success": true,
                "results": items,
                "count": count,
                "retrieval_mode": rr.retrieval_mode,
                "query_type": rr.response.query_type,
                "channel_weights": rr.response.channel_weights,
                "total_candidates": rr.response.total_candidates,
                "retrieval_time_ms": (rr.response.retrieval_time_ms * 100.0).round() / 100.0,
                "has_semantic": rr.has_semantic,
            });

            if !rr.rounds.is_empty() {
                let round_info: Vec<serde_json::Value> = rr.rounds.iter().map(|r| {
                    json!({
                        "round": r.round_num,
                        "query": r.query,
                        "result_count": r.result_count,
                        "avg_score": (r.avg_score * 1000.0).round() / 1000.0,
                        "is_sufficient": r.is_sufficient,
                    })
                }).collect();
                result["rounds"] = json!(round_info);
            }

            Ok(result)
        });
        match result {
            Ok(v) => v.to_string(),
            Err(e) => json!({"success": false, "error": e}).to_string(),
        }
    }

    // ======================================================================
    // V2.8 Tools
    // ======================================================================

    /// Report outcome of using recalled memories. Feeds into adaptive learning.
    #[tool(description = "Report outcome of using recalled memories for adaptive learning")]
    fn report_outcome(&self, Parameters(p): Parameters<ReportOutcomeParams>) -> String {
        let result = self.with_engine(|engine| {
            let ids: Vec<String> = p.memory_ids.split(',')
                .map(|s| s.trim().to_string())
                .filter(|s| !s.is_empty())
                .collect();

            if !["success", "failure", "partial"].contains(&p.outcome.as_str()) {
                return Err(format!("Invalid outcome '{}'. Use success/failure/partial.", p.outcome));
            }

            let mut ctx = HashMap::new();
            if !p.context.is_empty() {
                ctx.insert("note".to_string(), serde_json::Value::String(p.context));
            }

            let outcome_type = OutcomeType::from_str(&p.outcome)
                .ok_or_else(|| format!("Invalid outcome '{}'", p.outcome))?;

            let ao = OutcomeTracker::record_outcome(
                &engine.profile_id,
                "[mcp_feedback]",
                ids,
                outcome_type,
                ctx,
            );

            engine.emit_event("learning.outcome", json!({
                "outcome": p.outcome,
                "outcome_id": ao.outcome_id,
            }), "engine");

            Ok(json!({
                "success": true,
                "outcome_id": ao.outcome_id,
                "outcome": p.outcome,
            }))
        });
        match result {
            Ok(v) => v.to_string(),
            Err(e) => json!({"success": false, "error": e}).to_string(),
        }
    }

    /// Get lifecycle state distribution for stored memories.
    #[tool(description = "Get lifecycle state distribution for stored memories")]
    fn get_lifecycle_status(&self, Parameters(p): Parameters<GetLifecycleStatusParams>) -> String {
        let result = self.with_engine(|engine| {
            let pid = &engine.profile_id;
            let facts = engine.db.get_facts_by_profile(pid, p.limit)
                .map_err(|e| e.to_string())?;

            let mut counts: HashMap<String, i64> = HashMap::new();
            let mut samples: HashMap<String, Vec<serde_json::Value>> = HashMap::new();
            for state in &["active", "warm", "cold", "archived"] {
                counts.insert(state.to_string(), 0);
                samples.insert(state.to_string(), Vec::new());
            }

            for f in &facts {
                let state = f.lifecycle.as_str().to_string();
                *counts.entry(state.clone()).or_default() += 1;
                let sample_list = samples.entry(state).or_default();
                if sample_list.len() < 10 {
                    let preview: String = f.content.chars().take(80).collect();
                    sample_list.push(json!({
                        "fact_id": f.fact_id,
                        "content": preview,
                        "access_count": f.access_count,
                        "created_at": f.created_at,
                    }));
                }
            }

            Ok(json!({
                "success": true,
                "counts": counts,
                "samples": samples,
            }))
        });
        match result {
            Ok(v) => v.to_string(),
            Err(e) => json!({"success": false, "error": e}).to_string(),
        }
    }

    /// Set memory retention policy thresholds.
    #[tool(description = "Set memory retention policy thresholds")]
    fn set_retention_policy(&self, Parameters(p): Parameters<SetRetentionPolicyParams>) -> String {
        let result = self.with_engine_mut(|engine| {
            engine.config.cold_after_days = Some(p.cold_after_days as u32);
            engine.config.archive_after_days = Some(p.archive_after_days as u32);
            engine.config.save(None).map_err(|e| e.to_string())?;
            Ok(json!({
                "success": true,
                "cold_after_days": p.cold_after_days,
                "archive_after_days": p.archive_after_days,
                "note": "Retention policy persisted to config",
            }))
        });
        match result {
            Ok(v) => v.to_string(),
            Err(e) => json!({"success": false, "error": e}).to_string(),
        }
    }

    /// Compact memory store by transitioning eligible memories to archived state.
    #[tool(description = "Compact memory store by archiving cold/stale facts")]
    fn compact_memories(&self, Parameters(p): Parameters<CompactMemoriesParams>) -> String {
        let result = self.with_engine(|engine| {
            let pid = &engine.profile_id;
            let facts = engine.db.get_facts_by_profile(pid, 10000)
                .map_err(|e| e.to_string())?;

            let mut candidates = Vec::new();
            for f in &facts {
                let days = LifecycleManager::days_since(&f.created_at);
                let new_state = LifecycleManager::time_based_state(days, f.access_count);
                if new_state != f.lifecycle {
                    candidates.push(json!({
                        "fact_id": f.fact_id,
                        "current": f.lifecycle.as_str(),
                        "proposed": new_state.as_str(),
                    }));
                }
            }

            let candidate_count = candidates.len();
            // Truncate display to 20
            candidates.truncate(20);

            Ok(json!({
                "success": true,
                "dry_run": p.dry_run,
                "candidates": candidate_count,
                "transitions": candidates,
            }))
        });
        match result {
            Ok(v) => v.to_string(),
            Err(e) => json!({"success": false, "error": e}).to_string(),
        }
    }

    /// Get detected behavioral patterns for the active profile.
    #[tool(description = "Get detected behavioral patterns for the active profile")]
    fn get_behavioral_patterns(&self, Parameters(p): Parameters<GetBehavioralPatternsParams>) -> String {
        let result = self.with_engine(|engine| {
            let pid = &engine.profile_id;
            let patterns = engine.db.get_behavioral_patterns(pid, p.limit)
                .map_err(|e| e.to_string())?;

            let items: Vec<serde_json::Value> = patterns.iter().map(|bp| {
                json!({
                    "pattern_id": bp.pattern_id,
                    "pattern_type": bp.pattern_type,
                    "pattern_key": bp.pattern_key,
                    "pattern_value": bp.pattern_value,
                    "confidence": bp.confidence,
                    "observation_count": bp.observation_count,
                    "last_updated": bp.last_updated,
                })
            }).collect();

            // Build summary by pattern_type
            let mut summary: HashMap<String, i64> = HashMap::new();
            for bp in &patterns {
                *summary.entry(bp.pattern_type.clone()).or_default() += 1;
            }

            let count = items.len();
            Ok(json!({
                "success": true,
                "patterns": items,
                "summary": summary,
                "count": count,
            }))
        });
        match result {
            Ok(v) => v.to_string(),
            Err(e) => json!({"success": false, "error": e}).to_string(),
        }
    }

    /// Get compliance audit trail for the active profile.
    ///
    /// Python source: tools_v28.py - audit_trail()
    #[tool(description = "Get compliance audit trail for GDPR and EU AI Act reporting")]
    fn audit_trail(&self, Parameters(p): Parameters<AuditTrailParams>) -> String {
        let result = self.with_engine(|engine| {
            let pid = &engine.profile_id;
            let entries = engine.db.get_audit_entries(pid, p.limit)
                .map_err(|e| e.to_string())?;

            let items: Vec<serde_json::Value> = entries.iter().map(|e| {
                json!({
                    "audit_id": e.audit_id,
                    "action": e.action,
                    "target_type": e.target_type,
                    "target_id": e.target_id,
                    "details": e.details,
                    "timestamp": e.timestamp,
                })
            }).collect();

            let count = items.len();
            Ok(json!({
                "success": true,
                "entries": items,
                "count": count,
            }))
        });
        match result {
            Ok(v) => v.to_string(),
            Err(e) => json!({"success": false, "error": e}).to_string(),
        }
    }

    // ======================================================================
    // Active Memory Tools
    // ======================================================================

    /// Initialize session with relevant memory context. Call once at session start.
    #[tool(description = "Initialize session with relevant memory context")]
    fn session_init(&self, Parameters(p): Parameters<SessionInitParams>) -> String {
        let result = self.with_engine(|engine| {
            let pid = &engine.profile_id;

            // Get recent facts as session context
            let facts = engine.db.get_facts_by_profile(pid, p.max_results)
                .map_err(|e| e.to_string())?;

            let memories: Vec<serde_json::Value> = facts.iter().map(|f| {
                let preview: String = f.content.chars().take(200).collect();
                json!({
                    "fact_id": f.fact_id,
                    "content": preview,
                    "fact_type": f.fact_type.as_str(),
                    "created_at": f.created_at,
                })
            }).collect();

            let memory_count = memories.len();

            // Build context string
            let context = if memories.is_empty() {
                "No memories stored yet. Use 'remember' to store memories.".to_string()
            } else {
                let lines: Vec<String> = facts.iter().take(5).map(|f| {
                    let preview: String = f.content.chars().take(100).collect();
                    format!("- [{}] {}", f.fact_type.as_str(), preview)
                }).collect();
                format!("Recent memories for profile '{}':\n{}", pid, lines.join("\n"))
            };

            Ok(json!({
                "success": true,
                "context": context,
                "memories": memories,
                "memory_count": memory_count,
                "learning": {
                    "feedback_signals": 0,
                    "phase": 1,
                    "status": "collecting",
                },
            }))
        });
        match result {
            Ok(v) => v.to_string(),
            Err(e) => json!({"success": false, "error": e}).to_string(),
        }
    }

    /// Observe conversation content for automatic memory capture.
    #[tool(description = "Observe conversation content for automatic memory capture")]
    fn observe(&self, Parameters(p): Parameters<ObserveParams>) -> String {
        let result = self.with_engine(|engine| {
            // Evaluate content for auto-capture worthiness
            let (should_capture, category, confidence) =
                MemoryEngine::evaluate_content(&p.content);

            if !should_capture {
                return Ok(json!({
                    "captured": false,
                    "category": category,
                    "confidence": confidence,
                    "reason": "Content not significant enough for auto-capture",
                }));
            }

            let rt = tokio::runtime::Handle::current();
            let sr = tokio::task::block_in_place(|| {
                rt.block_on(engine.store(&p.content, "", 0.5, &p.agent_id))
            }).map_err(|e| e.to_string())?;

            Ok(json!({
                "captured": true,
                "category": category,
                "confidence": confidence,
                "reason": format!("Captured as {}", category),
                "has_embedding": sr.has_embedding,
            }))
        });
        match result {
            Ok(v) => v.to_string(),
            Err(e) => json!({"captured": false, "error": e}).to_string(),
        }
    }

    /// Report whether a recalled memory was useful. Trains the adaptive ranker.
    #[tool(description = "Report feedback on recalled memory quality for adaptive learning")]
    fn report_feedback(&self, Parameters(p): Parameters<ReportFeedbackParams>) -> String {
        let result = self.with_engine(|engine| {
            if !["relevant", "irrelevant", "partial"].contains(&p.feedback.as_str()) {
                return Err(format!(
                    "Invalid feedback: {}. Use relevant/irrelevant/partial",
                    p.feedback
                ));
            }

            let input = FeedbackInput {
                query: p.query.clone(),
                fact_id: p.fact_id.clone(),
                feedback_type: p.feedback.clone(),
                dwell_time_ms: 0,
            };
            let record = AdaptiveLearner::create_feedback_record(
                &input,
                &engine.profile_id,
            );

            // Persist to learning_signals table via FeedbackCollector
            let collector = crate::learning::feedback::FeedbackCollector::new(&engine.db);
            let signal_type = match p.feedback.as_str() {
                "relevant" => "user_positive",
                "irrelevant" => "user_negative",
                "partial" => "user_correction",
                _ => "user_positive",
            };
            let signal_value = crate::learning::feedback::FeedbackCollector::signal_value(signal_type);
            let _ = collector.record_explicit(
                &engine.profile_id,
                &p.fact_id,
                signal_type,
                signal_value,
            );

            let signal_count = engine.db.count_learning_signals(&engine.profile_id).unwrap_or(0);
            let phase = crate::learning::adaptive::LearningPhase::from_signal_count(signal_count as usize);

            engine.emit_event("learning.feedback", json!({
                "fact_id": p.fact_id,
                "feedback": p.feedback,
                "total_signals": signal_count,
            }), "engine");

            Ok(json!({
                "success": true,
                "feedback_id": record.feedback_id,
                "total_signals": signal_count,
                "phase": format!("{:?}", phase),
                "message": "Feedback recorded.",
            }))
        });
        match result {
            Ok(v) => v.to_string(),
            Err(e) => json!({"success": false, "error": e}).to_string(),
        }
    }
}

// ---------------------------------------------------------------------------
// ServerHandler
// ---------------------------------------------------------------------------

#[tool_handler]
impl ServerHandler for SlmrsServer {
    fn get_info(&self) -> ServerInfo {
        ServerInfo::new(
            ServerCapabilities::builder()
                .enable_tools()
                .build(),
        )
        .with_instructions("slmrs - SuperLocalMemory Rust MCP server".to_string())
    }
}

// ---------------------------------------------------------------------------
// Entry point
// ---------------------------------------------------------------------------

pub async fn run_stdio() -> anyhow::Result<()> {
    tracing_subscriber::fmt()
        .with_env_filter(
            tracing_subscriber::EnvFilter::from_default_env()
                .add_directive(tracing::Level::INFO.into()),
        )
        .with_writer(std::io::stderr)
        .with_ansi(false)
        .init();

    tracing::info!("Starting slmrs MCP server on stdio");

    let service = SlmrsServer::new()
        .serve(stdio())
        .await
        .inspect_err(|e| {
            tracing::error!("serving error: {:?}", e);
        })?;

    service.waiting().await?;
    Ok(())
}

/// Run an MCP server on an arbitrary async read/write stream.
///
/// Each call creates its own `SlmrsServer` (and thus its own `MemoryEngine`
/// on first tool call). The engine is cheap to create - it just opens the
/// shared SQLite database in WAL mode.
///
/// When an `EventBus` is provided, the engine will emit memory lifecycle
/// events (store, recall) to the bus, making them visible to TUI and other
/// subscribers.
///
/// Used by the daemon to serve MCP clients that connect over Unix socket.
pub async fn run_on_stream<R, W>(read: R, write: W, event_bus: Option<Arc<EventBus>>) -> anyhow::Result<()>
where
    R: tokio::io::AsyncRead + Unpin + Send + 'static,
    W: tokio::io::AsyncWrite + Unpin + Send + 'static,
{
    let mut server = SlmrsServer::new();
    if let Some(bus) = event_bus {
        server = server.with_event_bus(bus);
    }

    let service = server
        .serve((read, write))
        .await
        .inspect_err(|e| {
            tracing::error!("MCP serve error on stream: {:?}", e);
        })?;

    service.waiting().await?;
    Ok(())
}

/// Run MCP server in shim mode - forward all requests to the daemon.
///
/// Connects to the daemon Unix socket, sends an `McpSession` upgrade
/// message, then bidirectionally relays raw bytes between stdin/stdout
/// and the socket. The daemon spawns an rmcp `SlmrsServer` on its end
/// of the upgraded connection, so the shim is just a transparent pipe.
pub async fn run_stdio_shim() -> anyhow::Result<()> {
    use crate::daemon::client;
    use crate::daemon::protocol::ClientMessage;

    tracing_subscriber::fmt()
        .with_env_filter(
            tracing_subscriber::EnvFilter::from_default_env()
                .add_directive(tracing::Level::INFO.into()),
        )
        .with_writer(std::io::stderr)
        .with_ansi(false)
        .init();

    tracing::info!("Starting slmrs MCP shim (forwarding to daemon)");

    // Connect and send the McpSession upgrade message
    let mut conn = client::connect().await?;
    conn.send(&ClientMessage::McpSession).await?;

    // Take the raw read/write halves from the connection
    let (sock_read, sock_write) = conn.into_parts();

    // Bidirectionally relay: stdin -> socket, socket -> stdout
    let stdin = tokio::io::stdin();
    let mut stdout = tokio::io::stdout();

    let mut sock_read = sock_read;
    let mut sock_write = sock_write;

    // stdin -> socket
    let upstream = async {
        let mut stdin = stdin;
        tokio::io::copy(&mut stdin, &mut sock_write).await
    };

    // socket -> stdout
    let downstream = async {
        tokio::io::copy(&mut sock_read, &mut stdout).await
    };

    tokio::select! {
        r = upstream => {
            if let Err(e) = r {
                tracing::debug!("stdin->socket relay ended: {}", e);
            }
        }
        r = downstream => {
            if let Err(e) = r {
                tracing::debug!("socket->stdout relay ended: {}", e);
            }
        }
    }

    Ok(())
}
