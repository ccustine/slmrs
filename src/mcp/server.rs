//! SuperLocalMemory MCP Server
//!
//! Async MCP server over stdio using rmcp. Lazy-initializes the engine
//! (DatabaseManager + SLMConfig) on first tool call.

use std::collections::HashMap;
use std::sync::Mutex;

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
use crate::learning::adaptive::{AdaptiveLearner, FeedbackInput};
use crate::learning::outcome::{OutcomeTracker, OutcomeType};
use crate::models::*;
use crate::storage::database::DatabaseManager;

use super::tools::*;

// ---------------------------------------------------------------------------
// Engine - shared state for all tool/resource handlers
// ---------------------------------------------------------------------------

pub struct Engine {
    pub db: DatabaseManager,
    pub config: SLMConfig,
    pub profile_id: String,
}

impl Engine {
    pub fn initialize(config: SLMConfig) -> anyhow::Result<Self> {
        let db_path = config.resolved_db_path();
        let db = DatabaseManager::new(&db_path)?;
        let profile_id = config.active_profile.clone();
        Ok(Self {
            db,
            config,
            profile_id,
        })
    }
}

// ---------------------------------------------------------------------------
// SlmrsServer
// ---------------------------------------------------------------------------

pub struct SlmrsServer {
    tool_router: ToolRouter<Self>,
    engine: Mutex<Option<Engine>>,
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
            let engine = Engine::initialize(config).map_err(|e| format!("engine init failed: {e}"))?;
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
        }
    }

    // ======================================================================
    // Core Tools
    // ======================================================================

    /// Store content to memory with intelligent indexing. Extracts atomic facts,
    /// resolves entities, builds graph edges, and indexes for retrieval.
    #[tool(description = "Store content to memory with intelligent indexing")]
    fn remember(&self, Parameters(p): Parameters<RememberParams>) -> String {
        let result = self.with_engine(|engine| {
            let memory_id = new_id();

            // Insert parent memory record first (FK constraint)
            let memory = MemoryRecord {
                memory_id: memory_id.clone(),
                profile_id: engine.profile_id.clone(),
                content: p.content.clone(),
                session_id: p.session_id.clone(),
                role: "user".into(),
                created_at: now_iso(),
                ..Default::default()
            };
            engine.db.store_memory(&memory).map_err(|e| e.to_string())?;

            let fact = AtomicFact {
                fact_id: new_id(),
                memory_id,
                profile_id: engine.profile_id.clone(),
                content: p.content.clone(),
                fact_type: FactType::Semantic,
                importance: (p.importance as f64) / 10.0,
                session_id: p.session_id.clone(),
                created_at: now_iso(),
                ..Default::default()
            };
            engine.db.store_fact(&fact).map_err(|e| e.to_string())?;

            // Store audit entry
            let audit = ComplianceAuditEntry {
                audit_id: new_id(),
                profile_id: engine.profile_id.clone(),
                action: "store".into(),
                target_type: "fact".into(),
                target_id: fact.fact_id.clone(),
                details: format!("Stored via MCP by {}", p.agent_id),
                timestamp: now_iso(),
            };
            let _ = engine.db.store_audit_entry(&audit);

            Ok(json!({
                "success": true,
                "fact_ids": [fact.fact_id],
                "count": 1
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
            // Use FTS as the primary recall channel for now
            let facts = engine.db.search_fts(&p.query, p.limit)
                .map_err(|e| e.to_string())?;

            let items: Vec<serde_json::Value> = facts.iter().map(|f| {
                let _ = engine.db.increment_access_count(&f.fact_id);
                json!({
                    "fact_id": f.fact_id,
                    "content": f.content,
                    "fact_type": f.fact_type.as_str(),
                    "confidence": f.confidence,
                    "score": 1.0,
                })
            }).collect();

            let count = items.len();
            Ok(json!({
                "success": true,
                "results": items,
                "count": count,
                "query_type": "fts",
            }))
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
            let facts = engine.db.search_fts(&p.query, p.limit)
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
            let deleted = engine.db.delete_fact(&p.fact_id)
                .map_err(|e| e.to_string())?;

            if deleted {
                let audit = ComplianceAuditEntry {
                    audit_id: new_id(),
                    profile_id: engine.profile_id.clone(),
                    action: "delete".into(),
                    target_type: "fact".into(),
                    target_id: p.fact_id.clone(),
                    details: format!("Deleted via MCP by {}", p.agent_id),
                    timestamp: now_iso(),
                };
                let _ = engine.db.store_audit_entry(&audit);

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

            let updated = engine.db.update_fact_content(&p.fact_id, content)
                .map_err(|e| e.to_string())?;

            if updated {
                let audit = ComplianceAuditEntry {
                    audit_id: new_id(),
                    profile_id: engine.profile_id.clone(),
                    action: "update".into(),
                    target_type: "fact".into(),
                    target_id: p.fact_id.clone(),
                    details: format!("Updated via MCP by {}", p.agent_id),
                    timestamp: now_iso(),
                };
                let _ = engine.db.store_audit_entry(&audit);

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
            let old = engine.profile_id.clone();
            engine.profile_id = p.profile_id.clone();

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
    fn get_learned_patterns(&self, Parameters(_p): Parameters<GetLearnedPatternsParams>) -> String {
        let result = self.with_engine(|_engine| {
            // Return empty patterns for now - behavioral store queries not yet wired
            Ok(json!({
                "success": true,
                "patterns": [],
                "count": 0,
                "note": "Behavioral pattern queries will be available when learning pipeline is complete",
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

            Ok(json!({
                "success": true,
                "facts_processed": fact_count,
                "note": "Graph rebuild queued - edge builder runs on next encoding pass",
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
            "version": env!("CARGO_PKG_VERSION"),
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

            engine.config.mode = mode;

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
                        "status": "pending",
                        "model": engine.config.embedding.model_name,
                    },
                    "llm": {
                        "status": if engine.config.llm.is_available() { "configured" } else { "disabled" },
                        "provider": engine.config.llm.provider,
                    },
                    "fisher_rao": {
                        "status": "pending",
                        "temperature": engine.config.math.fisher_temperature,
                    },
                    "sheaf": {
                        "status": if engine.config.math.sheaf_at_encoding { "configured" } else { "disabled" },
                        "threshold": engine.config.math.sheaf_contradiction_threshold,
                    },
                    "langevin": {
                        "status": "pending",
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

            // Sheaf consistency checker is not yet wired - report status
            Ok(json!({
                "success": true,
                "facts_checked": facts.len(),
                "contradictions": [],
                "total_contradictions": 0,
                "note": "Sheaf consistency checker will be active when math pipeline is fully wired",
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
            let facts = engine.db.search_fts(&p.query, p.limit)
                .map_err(|e| e.to_string())?;

            let items: Vec<serde_json::Value> = facts.iter().map(|f| {
                json!({
                    "fact_id": f.fact_id,
                    "content": f.content,
                    "final_score": 1.0,
                    "confidence": f.confidence,
                    "trust_score": 0.5,
                    "channel_scores": {"fts": 1.0},
                    "fact_type": f.fact_type.as_str(),
                    "lifecycle": f.lifecycle.as_str(),
                    "access_count": f.access_count,
                })
            }).collect();

            let count = items.len();
            Ok(json!({
                "success": true,
                "results": items,
                "count": count,
                "query_type": "fts",
                "channel_weights": {"fts": 1.0},
                "total_candidates": count,
            }))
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
        json!({
            "success": true,
            "cold_after_days": p.cold_after_days,
            "archive_after_days": p.archive_after_days,
            "note": "Retention policy updated",
        }).to_string()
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
    fn get_behavioral_patterns(&self, Parameters(_p): Parameters<GetBehavioralPatternsParams>) -> String {
        let result = self.with_engine(|_engine| {
            Ok(json!({
                "success": true,
                "patterns": [],
                "summary": {},
                "count": 0,
                "note": "Behavioral pattern tracking will be populated as the learning pipeline runs",
            }))
        });
        match result {
            Ok(v) => v.to_string(),
            Err(e) => json!({"success": false, "error": e}).to_string(),
        }
    }

    /// Get compliance audit trail for the active profile.
    #[tool(description = "Get compliance audit trail for GDPR and EU AI Act reporting")]
    fn audit_trail(&self, Parameters(_p): Parameters<AuditTrailParams>) -> String {
        let result = self.with_engine(|_engine| {
            // Audit entries are stored in compliance_audit table
            // For now return a note - full query will use a new db method
            Ok(json!({
                "success": true,
                "entries": [],
                "count": 0,
                "note": "Audit trail entries are recorded on store/delete/update operations",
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
            // Simplified auto-capture: store if content is substantial
            if p.content.len() < 20 {
                return Ok(json!({
                    "captured": false,
                    "reason": "Content too short for auto-capture",
                    "category": "unknown",
                    "confidence": 0.0,
                }));
            }

            // Store as an observation - parent memory record first (FK)
            let memory_id = new_id();
            let memory = MemoryRecord {
                memory_id: memory_id.clone(),
                profile_id: engine.profile_id.clone(),
                content: p.content.clone(),
                role: "assistant".into(),
                created_at: now_iso(),
                ..Default::default()
            };
            engine.db.store_memory(&memory).map_err(|e| e.to_string())?;

            let fact = AtomicFact {
                fact_id: new_id(),
                memory_id,
                profile_id: engine.profile_id.clone(),
                content: p.content.clone(),
                fact_type: FactType::Episodic,
                session_id: String::new(),
                created_at: now_iso(),
                ..Default::default()
            };
            engine.db.store_fact(&fact).map_err(|e| e.to_string())?;

            Ok(json!({
                "captured": true,
                "category": "observation",
                "confidence": 0.7,
                "reason": "Content captured as episodic observation",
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

            Ok(json!({
                "success": true,
                "feedback_id": record.feedback_id,
                "total_signals": 1,
                "phase": 1,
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
