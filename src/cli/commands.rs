//! Command handler implementations.
//!
//! Python source: cli/commands.py
//!
//! CmdCtx struct -> execution context (config + DB + profile, built per command)
//!
//! Command handlers:
//!   cmd_remember()         -> cmd_remember() in cli/commands.py
//!   cmd_recall()           -> cmd_recall() in cli/commands.py
//!   cmd_search()           -> cmd_search() in cli/commands.py
//!   cmd_status()           -> cmd_status() in cli/commands.py
//!   cmd_mode()             -> cmd_mode() in cli/commands.py
//!   cmd_profile()          -> cmd_profile() in cli/commands.py
//!   cmd_health()           -> cmd_health() in cli/commands.py
//!   cmd_version()          -> handled inline in cli/main.py
//!   cmd_export()           -> cmd_export() in cli/commands.py (GDPR Art. 15)
//!   cmd_compact()          -> cmd_compact() in cli/commands.py
//!   cmd_list()             -> cmd_list() in cli/commands.py
//!   cmd_delete()           -> cmd_delete() in cli/commands.py
//!   cmd_trace()            -> cmd_trace() in cli/commands.py
//!   cmd_warmup()           -> cmd_warmup() in cli/commands.py
//!   cmd_connect()          -> cmd_connect() in cli/commands.py -> IDEConnector
//!   cmd_consolidate()      -> cmd_consolidate() in cli/commands.py
//!   cmd_migrate()          -> cmd_migrate() in cli/commands.py
//!   cmd_doctor()           -> cmd_doctor() in cli/commands.py
//!   cmd_rebuild_fts()      -> cmd_rebuild_fts() in cli/commands.py
//!   cmd_forget()           -> cmd_forget() in cli/commands.py
//!   cmd_update()           -> cmd_update() in cli/commands.py
//!   cmd_observe()          -> cmd_observe() in cli/commands.py
//!   cmd_backup()           -> infra/backup.py -> BackupManager
//!   cmd_session_context()  -> cmd_session_context() in cli/commands.py
//!   cmd_import_sessions()  -> cmd_import_sessions() in cli/commands.py
//!   cmd_re_embed()         -> cmd_re_embed() in cli/commands.py
//!   cmd_hooks()            -> cmd_hooks() in cli/commands.py -> hooks/claude_code_hooks.py
//!   cmd_dashboard()        -> server/api.py (web dashboard entry point)

use anyhow::{Context, Result};
use serde_json::json;

use crate::config::{self, SLMConfig};
use crate::engine::MemoryEngine;
use crate::models::Mode;
use crate::storage::database::DatabaseManager;

use super::output::{json_error, json_success, json_success_with_actions, NextAction};

/// Shared context passed to every command handler.
///
/// Wraps MemoryEngine so CLI and MCP share the same store/recall logic.
pub struct CmdCtx {
    pub engine: MemoryEngine,
    pub json: bool,
}

impl CmdCtx {
    pub fn new(profile_override: Option<&str>) -> Result<Self> {
        let mut config = SLMConfig::load(None)?;
        if let Some(profile) = profile_override {
            config.active_profile = profile.to_string();
        }
        let engine = MemoryEngine::initialize(config)?;
        Ok(Self {
            engine,
            json: false,
        })
    }

    // Convenience accessors to avoid changing every call site at once
    pub fn config(&self) -> &SLMConfig { &self.engine.config }
    pub fn db(&self) -> &DatabaseManager { &self.engine.db }
    pub fn profile_id(&self) -> &str { &self.engine.profile_id }
}

// ---------------------------------------------------------------------------
// remember
// ---------------------------------------------------------------------------

pub fn cmd_remember(ctx: &CmdCtx, content: &str, tags: &str, _importance: Option<f64>, _session_id: Option<&str>) -> Result<()> {
    use crate::models::{new_id, now_iso, AtomicFact, FactType, MemoryLifecycle, MemoryRecord, SignalType};

    let fact_id = new_id();
    let memory_id = new_id();
    let session_id = _session_id.unwrap_or("").to_string();

    // Insert parent memory record first (FK constraint)
    let memory = MemoryRecord {
        memory_id: memory_id.clone(),
        profile_id: ctx.profile_id().to_string(),
        content: content.to_string(),
        session_id: session_id.clone(),
        speaker: String::new(),
        role: "user".into(),
        session_date: None,
        created_at: now_iso(),
        metadata: Default::default(),
    };
    ctx.db().store_memory(&memory)?;

    let fact = AtomicFact {
        fact_id: fact_id.clone(),
        memory_id,
        profile_id: ctx.profile_id().to_string(),
        content: content.to_string(),
        fact_type: FactType::Semantic,
        entities: Vec::new(),
        canonical_entities: Vec::new(),
        observation_date: None,
        referenced_date: None,
        interval_start: None,
        interval_end: None,
        confidence: 1.0,
        importance: _importance.unwrap_or(0.5),
        evidence_count: 1,
        access_count: 0,
        source_turn_ids: Vec::new(),
        session_id: session_id.clone(),
        embedding: None,
        fisher_mean: None,
        fisher_variance: None,
        lifecycle: MemoryLifecycle::Active,
        langevin_position: Some(
            crate::math::langevin::LangevinDynamics::init_langevin_position(8)
                .iter().map(|&x| x as f32).collect()
        ),
        emotional_valence: 0.0,
        emotional_arousal: 0.0,
        signal_type: SignalType::Factual,
        created_at: now_iso(),
    };

    ctx.db().store_fact(&fact)?;

    // Update FTS index
    let _ = ctx.db().update_fact_content(&fact_id, content);

    // Build graph edges for the new fact against existing facts
    {
        use crate::encoding::graph_builder::GraphBuilder;
        use std::collections::HashSet;

        let all_facts = ctx.db().get_facts_by_profile(ctx.profile_id(), 500)
            .unwrap_or_default();
        let new_ids: HashSet<&str> = [fact_id.as_str()].into_iter().collect();
        let builder = GraphBuilder::new(ctx.profile_id());
        let edges = builder.build_edges_for_new(&[fact.clone()], &all_facts, &new_ids);
        for edge in &edges {
            let _ = ctx.db().store_edge(edge);
        }
    }

    if ctx.json {
        json_success_with_actions(
            "remember",
            json!({
                "fact_ids": [fact_id],
                "count": 1,
                "tags": tags,
            }),
            vec![
                NextAction {
                    command: "slm recall '<query>' --json".into(),
                    description: "Search your memories".into(),
                },
                NextAction {
                    command: "slm list --json -n 5".into(),
                    description: "See recent memories".into(),
                },
            ],
        );
    } else {
        println!("Stored 1 fact.");
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// recall
// ---------------------------------------------------------------------------

pub fn cmd_recall(ctx: &CmdCtx, query: &str, limit: i64) -> Result<()> {
    let rt = tokio::runtime::Runtime::new()?;
    let rr = rt.block_on(ctx.engine.recall(query, limit as usize))?;

    let top_k = (limit as usize).min(rr.response.results.len());

    if ctx.json {
        let items: Vec<_> = rr.response.results[..top_k]
            .iter()
            .map(|r| {
                json!({
                    "fact_id": r.fact.fact_id,
                    "content": r.fact.content,
                    "score": (r.score * 10000.0).round() / 10000.0,
                    "channel_scores": r.channel_scores,
                })
            })
            .collect();
        json_success_with_actions(
            "recall",
            json!({
                "results": items,
                "count": top_k,
                "retrieval_mode": rr.retrieval_mode,
                "query_type": rr.response.query_type,
                "channel_weights": rr.response.channel_weights,
                "retrieval_time_ms": (rr.response.retrieval_time_ms * 100.0).round() / 100.0,
                "has_semantic": rr.has_semantic,
            }),
            vec![NextAction {
                command: "slm list --json".into(),
                description: "List recent memories".into(),
            }],
        );
    } else if rr.response.results.is_empty() {
        println!("No memories found.");
    } else {
        println!("Query type: {} | Mode: {} | Channels: {} | {:.1}ms",
            rr.response.query_type,
            rr.retrieval_mode,
            if rr.has_semantic { "semantic+bm25+entity+temporal" } else { "bm25+entity+temporal" },
            rr.response.retrieval_time_ms,
        );
        for (i, r) in rr.response.results[..top_k].iter().enumerate() {
            let preview = if r.fact.content.len() > 120 {
                &r.fact.content[..120]
            } else {
                &r.fact.content
            };
            println!("  {}. [{:.3}] {}", i + 1, r.score, preview);
        }
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// search
// ---------------------------------------------------------------------------

pub fn cmd_search(ctx: &CmdCtx, query: &str, limit: i64) -> Result<()> {
    let facts = ctx.db().search_fts(query, limit)?;

    if ctx.json {
        let items: Vec<_> = facts
            .iter()
            .map(|f| {
                json!({
                    "fact_id": f.fact_id,
                    "content": f.content,
                    "fact_type": f.fact_type.as_str(),
                    "created_at": &f.created_at[..19.min(f.created_at.len())],
                })
            })
            .collect();
        json_success("search", json!({ "results": items, "count": facts.len() }));
    } else if facts.is_empty() {
        println!("No memories found.");
    } else {
        for (i, f) in facts.iter().enumerate() {
            let preview = if f.content.len() > 120 {
                &f.content[..120]
            } else {
                &f.content
            };
            println!("  {}. [{}] {}", i + 1, f.fact_type, preview);
        }
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// status
// ---------------------------------------------------------------------------

pub fn cmd_status(ctx: &CmdCtx) -> Result<()> {
    let db_size = ctx.db().db_size_mb()?;
    let fact_count = ctx.db().get_fact_count(&ctx.profile_id())?;

    if ctx.json {
        json_success_with_actions(
            "status",
            json!({
                "mode": ctx.config().mode.as_str().to_uppercase(),
                "provider": if ctx.config().llm.provider.is_empty() { "none" } else { &ctx.config().llm.provider },
                "profile": ctx.profile_id(),
                "base_dir": ctx.config().base_dir.display().to_string(),
                "db_size_mb": (db_size * 100.0).round() / 100.0,
                "fact_count": fact_count,
            }),
            vec![
                NextAction {
                    command: "slm health --json".into(),
                    description: "Check math layer health".into(),
                },
                NextAction {
                    command: "slm list --json".into(),
                    description: "List recent memories".into(),
                },
            ],
        );
    } else {
        println!("SuperLocalMemory V3");
        println!("  Mode: {}", ctx.config().mode.as_str().to_uppercase());
        println!(
            "  Provider: {}",
            if ctx.config().llm.provider.is_empty() {
                "none"
            } else {
                &ctx.config().llm.provider
            }
        );
        println!("  Profile: {}", ctx.profile_id());
        println!("  Base dir: {}", ctx.config().base_dir.display());
        println!("  DB size: {:.2} MB", db_size);
        println!("  Facts: {}", fact_count);
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// mode
// ---------------------------------------------------------------------------

pub fn cmd_mode(ctx: &CmdCtx, action: Option<&str>, value: Option<&str>) -> Result<()> {
    let should_set = match action {
        Some("set") => true,
        Some("get") | None => false,
        Some(v) => {
            // Allow `slm mode a` as shorthand for `slm mode set a`
            if ["a", "b", "c"].contains(&v) {
                return cmd_mode_set(ctx, v);
            }
            if ctx.json {
                json_error("mode", "INVALID_ACTION", &format!("Unknown action: {}", v));
            } else {
                eprintln!("Unknown action: {}. Use 'get', 'set', or a mode letter (a/b/c).", v);
            }
            return Ok(());
        }
    };

    if should_set {
        match value {
            Some(v) => cmd_mode_set(ctx, v),
            None => {
                if ctx.json {
                    json_error("mode", "MISSING_VALUE", "Mode value required for 'set'");
                } else {
                    eprintln!("Usage: slm mode set <a|b|c>");
                }
                Ok(())
            }
        }
    } else {
        if ctx.json {
            json_success_with_actions(
                "mode",
                json!({ "current_mode": ctx.config().mode.as_str().to_uppercase() }),
                vec![
                    NextAction {
                        command: "slm mode set a --json".into(),
                        description: "Switch to zero-cloud mode".into(),
                    },
                    NextAction {
                        command: "slm mode set c --json".into(),
                        description: "Switch to full-power mode".into(),
                    },
                ],
            );
        } else {
            println!("Current mode: {}", ctx.config().mode.as_str().to_uppercase());
        }
        Ok(())
    }
}

fn cmd_mode_set(ctx: &CmdCtx, mode_str: &str) -> Result<()> {
    let new_mode: Mode = mode_str
        .parse()
        .map_err(|_| anyhow::anyhow!("Invalid mode: {}. Use a, b, or c.", mode_str))?;

    let old_mode = ctx.config().mode.as_str().to_uppercase();
    let updated = SLMConfig::for_mode(
        new_mode,
        Some(&ctx.config().base_dir),
        config::ForModeOpts {
            llm_provider: ctx.config().llm.provider.clone(),
            llm_model: ctx.config().llm.model.clone(),
            llm_api_key: ctx.config().llm.api_key.clone(),
            llm_api_base: ctx.config().llm.api_base.clone(),
            embedding_provider: ctx.config().embedding.provider.clone(),
            embedding_endpoint: ctx.config().embedding.api_endpoint.clone(),
            embedding_key: ctx.config().embedding.api_key.clone(),
            embedding_deployment: ctx.config().embedding.deployment_name.clone(),
        },
    );
    updated.save(None)?;

    if ctx.json {
        json_success_with_actions(
            "mode",
            json!({
                "previous_mode": old_mode,
                "current_mode": new_mode.as_str().to_uppercase(),
            }),
            vec![NextAction {
                command: "slm status --json".into(),
                description: "Check system status".into(),
            }],
        );
    } else {
        println!("Mode set to: {}", new_mode.as_str().to_uppercase());
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// profile
// ---------------------------------------------------------------------------

pub fn cmd_profile(ctx: &CmdCtx, action: &str, name: Option<&str>) -> Result<()> {
    match action {
        "list" => {
            // List all profiles by checking the DB profiles table
            let default_profile = ctx.db().get_profile(&ctx.profile_id())?;
            let profiles = if let Some(p) = default_profile {
                vec![json!({
                    "profile_id": p.profile_id,
                    "name": p.name,
                })]
            } else {
                vec![json!({
                    "profile_id": ctx.profile_id(),
                    "name": ctx.profile_id(),
                })]
            };

            if ctx.json {
                json_success_with_actions(
                    "profile",
                    json!({ "profiles": profiles, "count": profiles.len() }),
                    vec![NextAction {
                        command: "slm profile set <name> --json".into(),
                        description: "Switch profile".into(),
                    }],
                );
            } else {
                println!("Profiles:");
                for p in &profiles {
                    println!(
                        "  - {}: {}",
                        p["profile_id"].as_str().unwrap_or(""),
                        p["name"].as_str().unwrap_or("")
                    );
                }
            }
        }
        "get" => {
            if ctx.json {
                json_success("profile", json!({ "active_profile": ctx.profile_id() }));
            } else {
                println!("Active profile: {}", ctx.profile_id());
            }
        }
        "set" => {
            let profile_name = match name {
                Some(n) => n,
                None => {
                    if ctx.json {
                        json_error("profile", "MISSING_NAME", "Profile name required");
                    } else {
                        eprintln!("Usage: slm profile set <name>");
                    }
                    return Ok(());
                }
            };

            let mut config = SLMConfig::load(None)?;
            config.active_profile = profile_name.to_string();
            config.save(None)?;

            if ctx.json {
                json_success(
                    "profile",
                    json!({ "action": "switched", "profile": profile_name }),
                );
            } else {
                println!("Switched to profile: {}", profile_name);
            }
        }
        "delete" => {
            let profile_name = match name {
                Some(n) => n,
                None => {
                    if ctx.json {
                        json_error("profile", "MISSING_NAME", "Profile name required");
                    } else {
                        eprintln!("Usage: slm profile delete <name>");
                    }
                    return Ok(());
                }
            };

            if profile_name == "default" {
                if ctx.json {
                    json_error("profile", "CANNOT_DELETE_DEFAULT", "Cannot delete the default profile");
                } else {
                    eprintln!("Cannot delete the default profile.");
                }
                return Ok(());
            }

            let deleted = ctx.db().delete_profile(profile_name)?;

            if ctx.json {
                if deleted {
                    json_success(
                        "profile",
                        json!({ "action": "deleted", "profile": profile_name }),
                    );
                } else {
                    json_error("profile", "NOT_FOUND", &format!("Profile '{}' not found", profile_name));
                }
            } else if deleted {
                println!("Deleted profile: {}", profile_name);
            } else {
                eprintln!("Profile '{}' not found.", profile_name);
            }
        }
        "rename" => {
            let (old_name, new_name) = match name {
                Some(n) if n.contains(' ') => {
                    let parts: Vec<&str> = n.splitn(2, ' ').collect();
                    (parts[0], parts[1])
                }
                _ => {
                    if ctx.json {
                        json_error("profile", "INVALID_ARGS", "Usage: slm profile rename <old_name> <new_name>");
                    } else {
                        eprintln!("Usage: slm profile rename <old_name> <new_name>");
                    }
                    return Ok(());
                }
            };

            match ctx.db().rename_profile(old_name, new_name) {
                Ok(true) => {
                    if ctx.json {
                        json_success(
                            "profile",
                            json!({ "action": "renamed", "old_profile": old_name, "new_profile": new_name }),
                        );
                    } else {
                        println!("Renamed profile '{}' to '{}'.", old_name, new_name);
                    }
                }
                Ok(false) => {
                    if ctx.json {
                        json_error("profile", "NOT_FOUND", &format!("Profile '{}' not found", old_name));
                    } else {
                        eprintln!("Profile '{}' not found.", old_name);
                    }
                }
                Err(e) => {
                    if ctx.json {
                        json_error("profile", "RENAME_FAILED", &e.to_string());
                    } else {
                        eprintln!("Rename failed: {}", e);
                    }
                }
            }
        }
        other => {
            if ctx.json {
                json_error(
                    "profile",
                    "INVALID_ACTION",
                    &format!("Unknown action: {}. Use get, set, list, delete, or rename.", other),
                );
            } else {
                eprintln!(
                    "Unknown action: {}. Use get, set, list, delete, or rename.",
                    other
                );
            }
        }
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// health
// ---------------------------------------------------------------------------

pub fn cmd_health(ctx: &CmdCtx) -> Result<()> {
    let facts = ctx.db().get_facts_by_profile(&ctx.profile_id(), 100_000)?;
    let total = facts.len();
    let fisher_count = facts.iter().filter(|f| f.fisher_mean.is_some()).count();
    let langevin_count = facts
        .iter()
        .filter(|f| f.langevin_position.is_some())
        .count();

    if ctx.json {
        json_success_with_actions(
            "health",
            json!({
                "total_facts": total,
                "similarity_indexed": fisher_count,
                "lifecycle_positioned": langevin_count,
                "mode": ctx.config().mode.as_str().to_uppercase(),
            }),
            vec![
                NextAction {
                    command: "slm status --json".into(),
                    description: "Check system status".into(),
                },
                NextAction {
                    command: "slm recall '<query>' --json".into(),
                    description: "Test retrieval".into(),
                },
            ],
        );
    } else {
        println!("Math Layer Health:");
        println!("  Total facts: {}", total);
        println!("  Fisher-Rao indexed: {}/{}", fisher_count, total);
        println!("  Langevin positioned: {}/{}", langevin_count, total);
        println!(
            "  Mode: {}",
            ctx.config().mode.as_str().to_uppercase()
        );
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// version
// ---------------------------------------------------------------------------

pub fn cmd_version(ctx: &CmdCtx) -> Result<()> {
    let version = crate::build_version();
    if ctx.json {
        json_success("version", json!({ "version": version }));
    } else {
        println!("slmrs {}", version);
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// export (GDPR Article 15)
// ---------------------------------------------------------------------------

pub fn cmd_export(ctx: &CmdCtx) -> Result<()> {
    let facts = ctx.db().get_facts_by_profile(&ctx.profile_id(), 100_000)?;
    let entities = ctx.db().get_entities_by_profile(&ctx.profile_id())?;

    let export_data = json!({
        "profile_id": ctx.profile_id(),
        "export_date": crate::models::now_iso(),
        "facts": facts.iter().map(|f| json!({
            "fact_id": f.fact_id,
            "content": f.content,
            "fact_type": f.fact_type.as_str(),
            "created_at": f.created_at,
            "importance": f.importance,
            "confidence": f.confidence,
        })).collect::<Vec<_>>(),
        "entities": entities.iter().map(|e| json!({
            "entity_id": e.entity_id,
            "canonical_name": e.canonical_name,
            "entity_type": e.entity_type,
        })).collect::<Vec<_>>(),
        "total_facts": facts.len(),
        "total_entities": entities.len(),
    });

    if ctx.json {
        json_success("export", export_data);
    } else {
        // Write to file
        let filename = format!("slm_export_{}.json", &crate::models::now_iso()[..10]);
        std::fs::write(&filename, serde_json::to_string_pretty(&export_data)?)?;
        println!("Exported {} facts, {} entities to {}", facts.len(), entities.len(), filename);
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// compact
// ---------------------------------------------------------------------------

pub fn cmd_compact(ctx: &CmdCtx, dry_run: bool) -> Result<()> {
    let facts = ctx.db().get_facts_by_profile(&ctx.profile_id(), 100_000)?;
    let archived: Vec<_> = facts
        .iter()
        .filter(|f| f.lifecycle == crate::models::MemoryLifecycle::Archived)
        .collect();

    if ctx.json {
        json_success(
            "compact",
            json!({
                "total_facts": facts.len(),
                "archived_facts": archived.len(),
                "dry_run": dry_run,
                "compacted": if dry_run { 0 } else { archived.len() },
            }),
        );
    } else if dry_run {
        println!(
            "Dry run: would compact {} archived facts out of {} total.",
            archived.len(),
            facts.len()
        );
    } else {
        let count = archived.len();
        for f in &archived {
            ctx.db().delete_fact(&f.fact_id)?;
        }
        println!(
            "Compacted {} archived facts. {} facts remain.",
            count,
            facts.len() - count
        );
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// list
// ---------------------------------------------------------------------------

pub fn cmd_list(ctx: &CmdCtx, limit: i64) -> Result<()> {
    let facts = ctx.db().get_facts_by_profile(&ctx.profile_id(), limit)?;

    if ctx.json {
        let items: Vec<_> = facts
            .iter()
            .map(|f| {
                json!({
                    "fact_id": f.fact_id,
                    "content": f.content,
                    "fact_type": f.fact_type.as_str(),
                    "created_at": &f.created_at[..19.min(f.created_at.len())],
                })
            })
            .collect();
        json_success_with_actions(
            "list",
            json!({ "results": items, "count": facts.len() }),
            vec![
                NextAction {
                    command: "slm recall '<query>' --json".into(),
                    description: "Search memories".into(),
                },
                NextAction {
                    command: "slm delete <fact_id> --json --yes".into(),
                    description: "Delete a memory".into(),
                },
            ],
        );
    } else if facts.is_empty() {
        println!("No memories stored yet.");
    } else {
        println!("Recent memories ({}):\n", facts.len());
        for (i, f) in facts.iter().enumerate() {
            let date = &f.created_at[..19.min(f.created_at.len())];
            let content = if f.content.len() > 100 {
                format!("{}...", &f.content[..100])
            } else {
                f.content.clone()
            };
            println!("  {:3}. [{}] ({}) {}", i + 1, date, f.fact_type, content);
        }
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// delete
// ---------------------------------------------------------------------------

pub fn cmd_delete(ctx: &CmdCtx, fact_id: &str, yes: bool) -> Result<()> {
    let fact = ctx.db().get_fact_by_id(fact_id)?;

    match fact {
        None => {
            if ctx.json {
                json_error("delete", "NOT_FOUND", &format!("Memory not found: {}", fact_id));
            } else {
                println!("Memory not found: {}", fact_id);
            }
        }
        Some(f) => {
            let preview = if f.content.len() > 120 {
                &f.content[..120]
            } else {
                &f.content
            };

            if !yes {
                if ctx.json {
                    json_success_with_actions(
                        "delete",
                        json!({
                            "fact_id": fact_id,
                            "content": preview,
                            "deleted": false,
                            "hint": "Add --yes to confirm deletion",
                        }),
                        vec![NextAction {
                            command: format!("slm delete {} --json --yes", fact_id),
                            description: "Confirm deletion".into(),
                        }],
                    );
                } else {
                    println!("Memory: {}", preview);
                    println!("Use --yes to confirm deletion.");
                }
            } else {
                ctx.db().delete_fact(fact_id)?;
                if ctx.json {
                    json_success_with_actions(
                        "delete",
                        json!({ "deleted": fact_id, "content": preview }),
                        vec![NextAction {
                            command: "slm list --json".into(),
                            description: "Verify remaining memories".into(),
                        }],
                    );
                } else {
                    println!("Deleted: {}", fact_id);
                }
            }
        }
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// trace
// ---------------------------------------------------------------------------

pub fn cmd_trace(ctx: &CmdCtx, query: &str) -> Result<()> {
    let rt = tokio::runtime::Runtime::new()?;
    let rr = rt.block_on(ctx.engine.recall(query, 10))?;

    let top_k = 10.min(rr.response.results.len());

    if ctx.json {
        let items: Vec<_> = rr.response.results[..top_k]
            .iter()
            .map(|r| {
                json!({
                    "fact_id": r.fact.fact_id,
                    "content": r.fact.content,
                    "score": (r.score * 10000.0).round() / 10000.0,
                    "confidence": r.confidence,
                    "trust_score": r.trust_score,
                    "channel_scores": r.channel_scores,
                    "fact_type": r.fact.fact_type.as_str(),
                    "lifecycle": r.fact.lifecycle.as_str(),
                })
            })
            .collect();
        json_success_with_actions(
            "trace",
            json!({
                "query": query,
                "retrieval_mode": rr.retrieval_mode,
                "query_type": rr.response.query_type,
                "results": items,
                "count": top_k,
                "channel_weights": rr.response.channel_weights,
                "retrieval_time_ms": (rr.response.retrieval_time_ms * 100.0).round() / 100.0,
                "has_semantic": rr.has_semantic,
                "total_candidates": rr.response.total_candidates,
            }),
            vec![NextAction {
                command: "slm recall '<query>' --json".into(),
                description: "Standard recall".into(),
            }],
        );
    } else {
        println!("Query: {}", query);
        println!("Type: {} | Mode: {} | Semantic: {} | Candidates: {} | {:.1}ms",
            rr.response.query_type,
            rr.retrieval_mode,
            if rr.has_semantic { "yes" } else { "no" },
            rr.response.total_candidates,
            rr.response.retrieval_time_ms,
        );
        println!("Weights: {:?}", rr.response.channel_weights);
        println!();
        for (i, r) in rr.response.results[..top_k].iter().enumerate() {
            let preview = if r.fact.content.len() > 100 {
                &r.fact.content[..100]
            } else {
                &r.fact.content
            };
            println!("  {}. [{:.4}] {} ({})", i + 1, r.score, preview, r.fact.fact_type);
            if !r.channel_scores.is_empty() {
                let scores: Vec<String> = r.channel_scores.iter()
                    .map(|(k, v)| format!("{}={:.3}", k, v))
                    .collect();
                println!("     channels: {}", scores.join(", "));
            }
        }
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// warmup
// ---------------------------------------------------------------------------

/// Download ONNX models for local embedding and reranking.
///
/// Python source: cmd_warmup() in cli/commands.py
///
/// Downloads from HuggingFace:
///   - nomic-ai/nomic-embed-text-v1.5 (ONNX, ~137MB quantized)
///   - Tokenizer for the embedding model
///
/// Checks for (requires separate Python conversion):
///   - BAAI/bge-reranker-v2-m3 (ONNX, cross-encoder reranker)
///   - Convert via: python scripts/convert_reranker.py
///
/// Files are stored in ~/.slmrs/models/<model-name>/
pub fn cmd_warmup(ctx: &CmdCtx) -> Result<()> {
    let rt = tokio::runtime::Runtime::new()?;

    println!("slmrs - Model Warmup");
    println!("====================");
    println!();

    let models_dir = crate::config::default_base_dir().join("models");
    std::fs::create_dir_all(&models_dir)?;

    // Model definitions: (display_name, hf_repo, subdir, files)
    let models: Vec<ModelDownload> = vec![
        ModelDownload {
            name: "nomic-embed-text-v1.5 (embedding, 768d)".into(),
            repo: "nomic-ai/nomic-embed-text-v1.5".into(),
            local_dir: "nomic-embed-text-v1.5".into(),
            files: vec![
                HfFile { remote: "onnx/model_quantized.onnx".into(), local: "model.onnx".into(), size_hint: "~137MB".into() },
                HfFile { remote: "tokenizer.json".into(), local: "tokenizer.json".into(), size_hint: "~700KB".into() },
                HfFile { remote: "config.json".into(), local: "config.json".into(), size_hint: "~1KB".into() },
            ],
        },
    ];

    let client = reqwest::Client::builder()
        .timeout(std::time::Duration::from_secs(300))
        .build()?;

    let mut all_ok = true;

    for model in &models {
        let model_dir = models_dir.join(&model.local_dir);
        std::fs::create_dir_all(&model_dir)?;

        println!("Model: {}", model.name);

        let mut model_ok = true;
        for file in &model.files {
            let local_path = model_dir.join(&file.local);

            if local_path.exists() {
                let size = std::fs::metadata(&local_path)
                    .map(|m| m.len())
                    .unwrap_or(0);
                println!("  [OK] {} ({:.1}MB, already downloaded)", file.local, size as f64 / 1_048_576.0);
                continue;
            }

            let url = format!(
                "https://huggingface.co/{}/resolve/main/{}",
                model.repo, file.remote
            );

            print!("  Downloading {} ({})...", file.local, file.size_hint);
            std::io::Write::flush(&mut std::io::stdout()).ok();

            match rt.block_on(download_file(&client, &url, &local_path)) {
                Ok(bytes) => {
                    println!(" done ({:.1}MB)", bytes as f64 / 1_048_576.0);
                }
                Err(e) => {
                    println!(" FAILED: {e}");
                    model_ok = false;
                    all_ok = false;
                }
            }
        }

        if model_ok {
            // Verify the model loads
            print!("  Verifying ONNX model...");
            std::io::Write::flush(&mut std::io::stdout()).ok();
            let model_path = model_dir.join("model.onnx");
            match (|| -> Result<ort::session::Session, Box<dyn std::error::Error>> {
                Ok(ort::session::Session::builder()?
                    .with_intra_threads(1)?
                    .commit_from_file(&model_path)?)
            })() {
                Ok(_) => println!(" OK"),
                Err(e) => {
                    println!(" FAILED: {e}");
                    all_ok = false;
                }
            }
        }

        println!();
    }

    // Check for reranker model (requires Python conversion, not a direct download)
    let reranker_dir = models_dir.join("bge-reranker-v2-m3");
    let reranker_onnx = reranker_dir.join("model.onnx");
    let reranker_tokenizer = reranker_dir.join("tokenizer.json");

    println!("Model: bge-reranker-v2-m3 (reranker, cross-encoder)");

    if reranker_onnx.exists() && reranker_tokenizer.exists() {
        let onnx_size = std::fs::metadata(&reranker_onnx).map(|m| m.len()).unwrap_or(0);
        let tok_size = std::fs::metadata(&reranker_tokenizer).map(|m| m.len()).unwrap_or(0);
        println!("  [OK] model.onnx ({:.1}MB, already converted)", onnx_size as f64 / 1_048_576.0);
        println!("  [OK] tokenizer.json ({:.1}KB)", tok_size as f64 / 1024.0);

        // Verify the model loads
        print!("  Verifying ONNX model...");
        std::io::Write::flush(&mut std::io::stdout()).ok();
        match (|| -> Result<ort::session::Session, Box<dyn std::error::Error>> {
            Ok(ort::session::Session::builder()?
                .with_intra_threads(1)?
                .commit_from_file(&reranker_onnx)?)
        })() {
            Ok(_) => println!(" OK"),
            Err(e) => {
                println!(" FAILED: {e}");
                all_ok = false;
            }
        }
    } else {
        println!("  [MISSING] This model requires Python conversion from SafeTensors to ONNX.");
        println!("  To install, run:");
        println!();
        println!("    pip install optimum[exporters] onnx");
        println!("    python scripts/convert_reranker.py");
        println!();
        println!("  The script will export BAAI/bge-reranker-v2-m3 and save it to:");
        println!("    {}", reranker_dir.display());
        all_ok = false;
    }

    println!();

    if all_ok {
        println!("All models ready. Local embedding and reranking available for Mode A/B.");
        println!();
        println!("To use local models, set your config:");
        println!("  Mode A/B: embeddings and reranking will use local ONNX models automatically.");
        println!("  Mode C:   cloud models are used (no local models needed).");
    } else {
        println!("Some models are missing or failed. See instructions above.");
    }

    if ctx.json {
        json_success("warmup", json!({
            "models_dir": models_dir.to_string_lossy(),
            "all_ok": all_ok,
            "reranker_ready": reranker_onnx.exists() && reranker_tokenizer.exists(),
        }));
    }

    Ok(())
}

struct ModelDownload {
    name: String,
    repo: String,
    local_dir: String,
    files: Vec<HfFile>,
}

struct HfFile {
    remote: String,
    local: String,
    size_hint: String,
}

async fn download_file(
    client: &reqwest::Client,
    url: &str,
    dest: &std::path::Path,
) -> Result<u64> {
    let resp = client.get(url).send().await?;

    if !resp.status().is_success() {
        anyhow::bail!("HTTP {}: {}", resp.status(), url);
    }

    let bytes = resp.bytes().await?;
    let len = bytes.len() as u64;

    // Write to temp file, then rename (atomic)
    let tmp = dest.with_extension("tmp");
    std::fs::write(&tmp, &bytes)?;
    std::fs::rename(&tmp, dest)?;

    Ok(len)
}

// ---------------------------------------------------------------------------
// forget
// ---------------------------------------------------------------------------

/// Rebuild FTS5 search indexes.
///
/// Backs up the database first, then drops Python-created FTS5 virtual
/// tables (incompatible with rusqlite's bundled sqlite) and recreates them.
/// Repopulates from atomic_facts.
pub fn cmd_rebuild_fts(ctx: &CmdCtx) -> Result<()> {
    // Create backup before destructive operation
    let db_path = ctx.config().resolved_db_path();
    let backup_path = db_path.with_extension("db.pre-fts-rebuild");

    print!("Backing up database to {}...", backup_path.display());
    std::io::Write::flush(&mut std::io::stdout()).ok();
    std::fs::copy(&db_path, &backup_path)
        .with_context(|| format!("failed to back up database to {}", backup_path.display()))?;
    println!(" done ({:.1}MB)", std::fs::metadata(&backup_path).map(|m| m.len() as f64 / 1_048_576.0).unwrap_or(0.0));

    println!("Rebuilding FTS5 search indexes...");

    match ctx.db().rebuild_fts() {
        Ok(count) => {
            if ctx.json {
                json_success("rebuild-fts", json!({
                    "facts_indexed": count,
                    "backup": backup_path.to_string_lossy(),
                    "status": "ok",
                }));
            } else {
                println!("Done. Indexed {} facts.", count);
                println!("FTS5 tables are now compatible with this slmrs build.");
                println!("\nBackup saved at: {}", backup_path.display());
                println!("You can delete it once you've verified everything works.");
            }
            Ok(())
        }
        Err(e) => {
            eprintln!("FTS rebuild failed: {e}");
            eprintln!("Restoring from backup...");
            if let Err(restore_err) = std::fs::copy(&backup_path, &db_path) {
                eprintln!("CRITICAL: Restore also failed: {restore_err}");
                eprintln!("Manual restore: cp {} {}", backup_path.display(), db_path.display());
            } else {
                eprintln!("Database restored from backup.");
            }
            Err(e)
        }
    }
}

// ---------------------------------------------------------------------------
// prune-graph
// ---------------------------------------------------------------------------

/// Prune graph edges to reduce explosion.
///
/// Default: drop all edges and rebuild with capped entity/causal limits (5 per entity).
/// --cap-only: skip rebuild, just cap existing node degrees to max_degree.
pub fn cmd_prune_graph(ctx: &CmdCtx, max_degree: usize, dry_run: bool) -> Result<()> {
    use crate::encoding::graph_builder::GraphBuilder;

    let config = ctx.config();
    let db_path = config.resolved_db_path();
    let db = crate::storage::database::DatabaseManager::new(&db_path)?;
    let profile_id = &config.active_profile;

    let before_count = db.get_edge_count(profile_id)?;
    println!("Graph edges before: {}", before_count);

    if dry_run {
        let excess = db.prune_graph_edges(profile_id, max_degree, true)?;
        println!("(dry-run) Degree cap (max_degree={}): ~{} excess edges from hub nodes", max_degree, excess);
        println!("(dry-run) No changes made.");
        return Ok(());
    }

    // Drop all edges and rebuild with capped builder
    println!("Dropping all edges...");
    let t0 = std::time::Instant::now();
    db.delete_all_edges(profile_id)?;
    println!("Dropped {} edges in {:.1}s", before_count, t0.elapsed().as_secs_f64());

    println!("Rebuilding with capped entity/causal limits...");
    let t0 = std::time::Instant::now();
    let facts = db.get_facts_by_profile(profile_id, 50000)?;
    println!("Loaded {} facts in {:.1}s", facts.len(), t0.elapsed().as_secs_f64());

    let builder = GraphBuilder::new(profile_id);
    let t0 = std::time::Instant::now();
    let edges = builder.build_edges(&facts);
    println!("Built {} edges in {:.1}s", edges.len(), t0.elapsed().as_secs_f64());

    let t0 = std::time::Instant::now();
    for edge in &edges {
        db.store_edge(edge)?;
    }
    println!("Stored {} edges in {:.1}s", edges.len(), t0.elapsed().as_secs_f64());

    let after_count = db.get_edge_count(profile_id)?;
    println!("Graph edges after: {} (was {})", after_count, before_count);

    if ctx.json {
        println!("{}", serde_json::json!({
            "before": before_count,
            "after": after_count,
            "facts_processed": facts.len(),
            "max_degree": max_degree,
        }));
    }

    Ok(())
}

// ---------------------------------------------------------------------------
// backup
// ---------------------------------------------------------------------------

/// Create a timestamped backup of the memory database.
///
/// Python source: infra/backup.py -> BackupManager
pub fn cmd_backup(ctx: &CmdCtx) -> Result<()> {
    let db_path = ctx.config().resolved_db_path();
    let backups_dir = crate::config::default_base_dir().join("backups");
    std::fs::create_dir_all(&backups_dir)?;

    let timestamp = chrono::Utc::now().format("%Y%m%d-%H%M%S");
    let backup_name = format!("memory-{}.db", timestamp);
    let backup_path = backups_dir.join(&backup_name);

    print!("Backing up to {}...", backup_path.display());
    std::io::Write::flush(&mut std::io::stdout()).ok();
    std::fs::copy(&db_path, &backup_path)
        .with_context(|| format!("failed to back up to {}", backup_path.display()))?;

    let size_mb = std::fs::metadata(&backup_path)
        .map(|m| m.len() as f64 / 1_048_576.0)
        .unwrap_or(0.0);
    println!(" done ({:.1}MB)", size_mb);

    // List existing backups
    let mut backups: Vec<String> = std::fs::read_dir(&backups_dir)?
        .filter_map(|e| e.ok())
        .filter(|e| e.file_name().to_string_lossy().starts_with("memory-"))
        .map(|e| e.file_name().to_string_lossy().to_string())
        .collect();
    backups.sort();

    if ctx.json {
        json_success("backup", json!({
            "backup_path": backup_path.to_string_lossy(),
            "size_mb": (size_mb * 100.0).round() / 100.0,
            "total_backups": backups.len(),
        }));
    } else {
        println!("Total backups: {} (in {})", backups.len(), backups_dir.display());
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// import-sessions
// ---------------------------------------------------------------------------

/// Import Claude Code session transcripts as structured memories.
///
/// Scans transcript directories, extracts session metadata and user requests,
/// optionally uses LLM for fact extraction on interesting content.
/// Deduplicates by session_id to support re-running safely.
pub fn cmd_import_sessions(
    ctx: &CmdCtx,
    dir: Option<&str>,
    since: Option<&str>,
    dry_run: bool,
    skip_llm: bool,
) -> Result<()> {
    let rt = tokio::runtime::Runtime::new()?;

    // Discover transcript directories
    let home = dirs::home_dir().context("cannot determine home directory")?;
    let search_dirs: Vec<std::path::PathBuf> = if let Some(d) = dir {
        vec![std::path::PathBuf::from(d)]
    } else {
        [".claude", ".claude-personal", ".claude-redhat", ".claude-shared"]
            .iter()
            .map(|d| home.join(d).join("projects"))
            .filter(|p| p.exists())
            .collect()
    };

    let since_date = since.unwrap_or("");

    // Find all main session transcripts (exclude subagents)
    println!("Scanning transcript directories...");
    let mut transcripts: Vec<std::path::PathBuf> = Vec::new();
    for search_dir in &search_dirs {
        let mut count = 0;
        if let Ok(entries) = std::fs::read_dir(search_dir) {
            for entry in entries.flatten() {
                let path = entry.path();
                if path.is_dir() {
                    if let Ok(files) = std::fs::read_dir(&path) {
                        for file in files.flatten() {
                            let fp = file.path();
                            if fp.extension().map(|e| e == "jsonl").unwrap_or(false)
                                && !fp.to_string_lossy().contains("subagents")
                            {
                                transcripts.push(fp);
                                count += 1;
                            }
                        }
                    }
                }
            }
        }
        println!("  {}: {} sessions", search_dir.display(), count);
    }

    // Check which are already imported
    let mut to_import = Vec::new();
    let mut already_imported = 0;
    for path in &transcripts {
        let session_id = path.file_stem()
            .map(|s| s.to_string_lossy().to_string())
            .unwrap_or_default();
        if ctx.db().session_imported(&session_id).unwrap_or(false) {
            already_imported += 1;
        } else {
            to_import.push(path.clone());
        }
    }

    println!("  Total: {} sessions ({} already imported, {} to import)",
        transcripts.len(), already_imported, to_import.len());

    if to_import.is_empty() {
        println!("\nAll sessions already imported.");
        if ctx.json {
            json_success("import-sessions", json!({
                "imported": 0, "skipped": already_imported, "facts_created": 0,
            }));
        }
        return Ok(());
    }

    if dry_run {
        println!("\nDry run - would import {} sessions:", to_import.len());
        for (i, path) in to_import.iter().take(20).enumerate() {
            let meta = parse_session_metadata(path);
            println!("  [{}] {} ({}) - {} user messages",
                i + 1, meta.project, meta.date, meta.user_message_count);
        }
        if to_import.len() > 20 {
            println!("  ... and {} more", to_import.len() - 20);
        }
        return Ok(());
    }

    // Import sessions
    println!("\nImporting {} sessions...", to_import.len());
    let mut total_facts = 0;
    let mut imported = 0;

    for (i, path) in to_import.iter().enumerate() {
        let meta = parse_session_metadata(path);

        if !since_date.is_empty() && meta.date < since_date.to_string() {
            continue;
        }

        let summary = build_session_summary(&meta);
        if summary.is_empty() {
            continue;
        }

        let session_id = &meta.session_id;
        match rt.block_on(ctx.engine.store(&summary, session_id, 0.5, "import")) {
            Ok(result) => {
                let mut fact_count = result.fact_ids.len();
                total_facts += fact_count;
                imported += 1;

                // LLM extraction on interesting content (cap at 3 calls per session)
                if !skip_llm && ctx.engine.llm.is_some() && !meta.interesting_content.is_empty() {
                    let mut llm_calls = 0;
                    for chunk in &meta.interesting_content {
                        if llm_calls >= 3 { break; }
                        if let Ok(r) = rt.block_on(ctx.engine.store(chunk, session_id, 0.6, "import")) {
                            fact_count += r.fact_ids.len();
                            total_facts += r.fact_ids.len();
                        }
                        llm_calls += 1;
                    }
                }

                let mode = if !skip_llm && ctx.engine.llm.is_some() { "llm" } else { "summary" };
                println!("  [{}/{}] {} ({}) - {} facts ({})",
                    i + 1, to_import.len(), meta.project, meta.date, fact_count, mode);
            }
            Err(e) => {
                eprintln!("  [{}/{}] {} - ERROR: {}", i + 1, to_import.len(), meta.project, e);
            }
        }
    }

    println!("\nDone. Imported {} sessions, {} facts total. Skipped {} (already imported).",
        imported, total_facts, already_imported);

    if ctx.json {
        json_success("import-sessions", json!({
            "imported": imported,
            "skipped": already_imported,
            "facts_created": total_facts,
        }));
    }

    Ok(())
}

struct SessionMeta {
    session_id: String,
    project: String,
    date: String,
    user_messages: Vec<String>,
    user_message_count: usize,
    interesting_content: Vec<String>,
}

fn parse_session_metadata(path: &std::path::Path) -> SessionMeta {
    let session_id = path.file_stem()
        .map(|s| s.to_string_lossy().to_string())
        .unwrap_or_default();

    let mut project = String::new();
    let mut date = String::new();
    let mut user_messages: Vec<String> = Vec::new();
    let mut interesting_content: Vec<String> = Vec::new();

    if let Ok(file) = std::fs::File::open(path) {
        let reader = std::io::BufReader::new(file);
        use std::io::BufRead;
        for line in reader.lines().take(500) {
            let line = match line { Ok(l) => l, Err(_) => continue };
            let v: serde_json::Value = match serde_json::from_str(&line) { Ok(v) => v, Err(_) => continue };

            if project.is_empty() {
                if let Some(cwd) = v.get("cwd").and_then(|v| v.as_str()) {
                    project = extract_project_name(cwd);
                }
            }
            if date.is_empty() {
                if let Some(ts) = v.get("timestamp").and_then(|v| v.as_str()) {
                    date = ts.get(..10).unwrap_or(ts).to_string();
                }
            }

            let msg_type = v.get("type").and_then(|v| v.as_str()).unwrap_or("");

            if msg_type == "user" {
                if let Some(content) = v.get("message").and_then(|m| m.get("content")) {
                    let text = match content {
                        serde_json::Value::String(s) => s.clone(),
                        serde_json::Value::Array(arr) => {
                            arr.iter()
                                .filter_map(|c| {
                                    if c.get("type").and_then(|t| t.as_str()) == Some("text") {
                                        c.get("text").and_then(|t| t.as_str()).map(|s| s.to_string())
                                    } else { None }
                                })
                                .collect::<Vec<_>>()
                                .join("\n")
                        }
                        _ => String::new(),
                    };
                    if !text.is_empty()
                        && !text.starts_with("<local-command")
                        && !text.starts_with("<system-reminder")
                        && !text.starts_with("<teammate-message")
                        && !text.starts_with("<command-")
                    {
                        let truncated = if text.len() > 500 { text[..500].to_string() } else { text };
                        user_messages.push(truncated);
                    }
                }
            }

            if msg_type == "assistant" {
                if let Some(content) = v.get("message").and_then(|m| m.get("content")).and_then(|c| c.as_array()) {
                    for block in content {
                        if block.get("type").and_then(|t| t.as_str()) == Some("text") {
                            if let Some(text) = block.get("text").and_then(|t| t.as_str()) {
                                let lower = text.to_lowercase();
                                let is_interesting = ["decided", "chose", "bug", "fix", "error",
                                    "prefer", "recommend", "pattern", "convention", "approach",
                                    "architecture", "design", "important", "critical"]
                                    .iter()
                                    .any(|kw| lower.contains(kw));
                                if is_interesting && text.len() > 50 && text.len() < 3000 {
                                    interesting_content.push(text.to_string());
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    let user_message_count = user_messages.len();
    interesting_content.truncate(3);

    SessionMeta { session_id, project, date, user_messages, user_message_count, interesting_content }
}

fn extract_project_name(cwd: &str) -> String {
    let path = std::path::Path::new(cwd);
    let components: Vec<&str> = path.components()
        .filter_map(|c| c.as_os_str().to_str())
        .collect();

    for (i, c) in components.iter().enumerate() {
        if *c == "development" || *c == "projects" || *c == ".worktrees" {
            if i + 1 < components.len() {
                return components[i + 1..].join("-");
            }
        }
    }

    if components.len() >= 2 {
        components[components.len() - 2..].join("-")
    } else {
        components.last().unwrap_or(&"unknown").to_string()
    }
}

fn build_session_summary(meta: &SessionMeta) -> String {
    if meta.user_messages.is_empty() {
        return String::new();
    }

    let mut summary = format!("[Session {}] Project: {}\nUser requests:", meta.date, meta.project);

    for msg in meta.user_messages.iter().take(5) {
        let clean = msg.trim().replace('\n', " ").replace("  ", " ");
        let truncated = if clean.len() > 200 { &clean[..200] } else { &clean };
        summary.push_str(&format!("\n- {}", truncated));
    }

    if meta.user_messages.len() > 5 {
        summary.push_str(&format!("\n- ... and {} more requests", meta.user_messages.len() - 5));
    }

    summary
}

// ---------------------------------------------------------------------------
// forget
// ---------------------------------------------------------------------------

/// Delete memories matching a substring query.
///
/// Python source: cmd_forget() in cli/commands.py
///
/// Loads all facts for the profile and does a case-insensitive substring
/// match.  Shows up to 10 previews, then deletes if confirmed (--yes).
pub fn cmd_forget(ctx: &CmdCtx, query: &str, yes: bool) -> Result<()> {
    let facts = ctx.db().get_facts_by_profile(ctx.profile_id(), 100_000)?;
    let query_lower = query.to_lowercase();

    let matches: Vec<_> = facts
        .iter()
        .filter(|f| f.content.to_lowercase().contains(&query_lower))
        .collect();

    if matches.is_empty() {
        if ctx.json {
            json_success("forget", json!({ "matched": 0, "deleted": 0 }));
        } else {
            println!("No memories match \"{}\".", query);
        }
        return Ok(());
    }

    if !yes {
        if ctx.json {
            let previews: Vec<_> = matches.iter().take(10).map(|f| {
                let preview = if f.content.len() > 120 { &f.content[..120] } else { &f.content };
                json!({ "fact_id": f.fact_id, "content": preview })
            }).collect();
            json_success_with_actions(
                "forget",
                json!({
                    "matched": matches.len(),
                    "deleted": 0,
                    "previews": previews,
                    "hint": "Add --yes to confirm deletion",
                }),
                vec![NextAction {
                    command: format!("slm forget '{}' --json --yes", query),
                    description: "Confirm deletion".into(),
                }],
            );
        } else {
            println!("Found {} matching memories:", matches.len());
            for (i, f) in matches.iter().take(10).enumerate() {
                let preview = if f.content.len() > 100 {
                    format!("{}...", &f.content[..100])
                } else {
                    f.content.clone()
                };
                println!("  {}. {}", i + 1, preview);
            }
            if matches.len() > 10 {
                println!("  ... and {} more", matches.len() - 10);
            }
            println!("\nUse --yes to confirm deletion.");
        }
        return Ok(());
    }

    let count = matches.len();
    for f in &matches {
        ctx.db().delete_fact(&f.fact_id)?;
    }

    if ctx.json {
        json_success_with_actions(
            "forget",
            json!({ "matched": count, "deleted": count }),
            vec![NextAction {
                command: "slm list --json".into(),
                description: "Verify remaining memories".into(),
            }],
        );
    } else {
        println!("Deleted {} memories matching \"{}\".", count, query);
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// update
// ---------------------------------------------------------------------------

/// Edit the content of a memory by its fact ID.
///
/// Python source: cmd_update() in cli/commands.py
///
/// Looks up the fact, replaces its content, and updates the FTS index.
pub fn cmd_update(ctx: &CmdCtx, fact_id: &str, content: &str) -> Result<()> {
    let fact = ctx.db().get_fact_by_id(fact_id)?;

    match fact {
        None => {
            if ctx.json {
                json_error("update", "NOT_FOUND", &format!("Memory not found: {}", fact_id));
            } else {
                eprintln!("Memory not found: {}", fact_id);
            }
        }
        Some(f) => {
            let old_content = f.content.clone();
            ctx.db().update_fact_content(fact_id, content)?;

            if ctx.json {
                json_success_with_actions(
                    "update",
                    json!({
                        "fact_id": fact_id,
                        "old_content": old_content,
                        "new_content": content,
                    }),
                    vec![NextAction {
                        command: format!("slm recall '{}' --json", &content[..content.len().min(40)]),
                        description: "Verify updated memory".into(),
                    }],
                );
            } else {
                println!("Updated {}.", fact_id);
                println!("  Old: {}", old_content);
                println!("  New: {}", content);
            }
        }
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// observe
// ---------------------------------------------------------------------------

/// Auto-capture content for memory via the engine's store pipeline.
///
/// Python source: cmd_observe() in cli/commands.py
///
/// Reads from the positional arg or stdin, then stores via engine.store().
pub fn cmd_observe(ctx: &CmdCtx, content: Option<&str>, async_mode: bool) -> Result<()> {
    let raw = match content {
        Some(c) => c.to_string(),
        None => {
            let mut buf = String::new();
            std::io::Read::read_to_string(&mut std::io::stdin(), &mut buf)?;
            buf
        }
    };

    let raw = raw.trim();
    if raw.is_empty() {
        if ctx.json {
            json_error("observe", "EMPTY_INPUT", "No content to observe.");
        } else {
            println!("No content to observe.");
        }
        return Ok(());
    }

    // When called from Claude Code Stop hook, stdin is JSON with session metadata.
    // Extract last_assistant_message as the content to observe.
    let text = if raw.starts_with('{') {
        if let Ok(hook_data) = serde_json::from_str::<serde_json::Value>(raw) {
            hook_data.get("last_assistant_message")
                .and_then(|v| v.as_str())
                .unwrap_or(raw)
                .to_string()
        } else {
            raw.to_string()
        }
    } else {
        raw.to_string()
    };

    let text = text.trim();
    if text.is_empty() {
        if ctx.json {
            json_error("observe", "EMPTY_INPUT", "No content to observe.");
        } else {
            println!("No content to observe.");
        }
        return Ok(());
    }

    // Evaluate content for auto-capture (fast - keyword matching only, no I/O)
    let (should_capture, category, confidence) =
        crate::engine::MemoryEngine::evaluate_content(text);

    if !should_capture {
        if ctx.json {
            json_success("observe", json!({
                "captured": false,
                "category": category,
                "confidence": confidence,
                "reason": "Content not significant enough for auto-capture",
            }));
        } else {
            println!("Not captured: content not significant enough.");
        }
        return Ok(());
    }

    // In async mode, re-spawn ourselves detached to do the expensive work
    // (ONNX model loading, LLM calls, auto-linking) and return immediately.
    if async_mode {
        let exe = std::env::current_exe().context("find current executable")?;
        std::process::Command::new(&exe)
            .args(["observe", text])
            .stdin(std::process::Stdio::null())
            .stdout(std::process::Stdio::null())
            .stderr(std::process::Stdio::null())
            .spawn()
            .context("spawn background observe process")?;

        if ctx.json {
            json_success("observe", json!({
                "captured": true,
                "async": true,
                "category": category,
                "confidence": confidence,
            }));
        } else if std::env::var("CLAUDE_PROJECT_DIR").is_ok() {
            println!("{{\"decision\": \"approve\", \"reason\": \"Queued as {}\"}}", category);
        } else {
            println!("Queued for background capture: {} (confidence: {:.2})", category, confidence);
        }
        return Ok(());
    }

    let rt = tokio::runtime::Runtime::new()?;
    let result = rt.block_on(ctx.engine.store(text, "", 0.5, "cli"))?;

    if ctx.json {
        json_success_with_actions(
            "observe",
            json!({
                "captured": true,
                "category": category,
                "confidence": confidence,
                "fact_ids": result.fact_ids,
                "count": result.fact_ids.len(),
                "extraction_mode": result.extraction_mode,
                "has_embedding": result.has_embedding,
            }),
            vec![
                NextAction {
                    command: "slm list --json -n 5".into(),
                    description: "See recent memories".into(),
                },
            ],
        );
    } else {
        // When called from a Claude Code hook, output JSON decision on first line
        // so the hook system sees it as approved
        if std::env::var("CLAUDE_PROJECT_DIR").is_ok() {
            println!("{{\"decision\": \"approve\", \"reason\": \"Captured as {}\"}}", category);
        } else {
            println!("Auto-captured: {} (confidence: {:.2}) - {} fact(s).",
                category, confidence, result.fact_ids.len());
        }
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// session-context
// ---------------------------------------------------------------------------

/// Print session context for hook scripts.
///
/// Python source: cmd_session_context() in cli/commands.py
///
/// Uses engine.recall() with a default query, then prints each result as
/// a bullet point. Designed to be piped into other tools.
pub fn cmd_session_context(ctx: &CmdCtx, query: Option<&str>) -> Result<()> {
    let q = query.unwrap_or("recent decisions and important context");
    let rt = tokio::runtime::Runtime::new()?;
    let rr = rt.block_on(ctx.engine.recall(q, 10))?;

    if rr.response.results.is_empty() {
        println!("No relevant context found.");
        return Ok(());
    }

    for r in &rr.response.results {
        println!("- {}", r.fact.content);
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// hooks
// ---------------------------------------------------------------------------

/// Manage Claude Code hooks for invisible memory injection.
///
/// Python source: hooks/claude_code_hooks.py -> install_hooks, remove_hooks, check_status
// ---------------------------------------------------------------------------
// re-embed
// ---------------------------------------------------------------------------

/// Re-embed facts that have wrong-dimension or missing embeddings.
///
/// Scans all facts, finds those with embedding byte lengths that don't match
/// the majority (or a specified dimension), and re-embeds them using the
/// current embedding model.
pub fn cmd_re_embed(ctx: &CmdCtx, filter_dimension: Option<usize>, include_missing: bool, dry_run: bool) -> Result<()> {
    use crate::llm::embeddings::EmbeddingService;

    let rt = tokio::runtime::Runtime::new()?;
    let profile_id = ctx.profile_id();
    let all_facts = ctx.db().get_facts_by_profile(profile_id, 100_000)?;

    if all_facts.is_empty() {
        if ctx.json {
            json_success("re-embed", json!({ "scanned": 0, "to_embed": 0 }));
        } else {
            println!("No facts found.");
        }
        return Ok(());
    }

    // Determine the dominant embedding byte length (the "correct" one)
    let mut size_counts: std::collections::HashMap<usize, usize> = std::collections::HashMap::new();
    for f in &all_facts {
        if let Some(ref emb) = f.embedding {
            *size_counts.entry(emb.len()).or_default() += 1;
        }
    }
    let dominant_dim = size_counts.iter()
        .max_by_key(|(_, count)| *count)
        .map(|(dim, _)| *dim)
        .unwrap_or(0);

    // Collect facts to re-embed
    let to_embed: Vec<_> = all_facts.iter().filter(|f| {
        match &f.embedding {
            Some(emb) => {
                if let Some(target) = filter_dimension {
                    // User specified: re-embed facts with this exact dimension
                    emb.len() == target
                } else {
                    // Default: re-embed anything that doesn't match the dominant dimension
                    emb.len() != dominant_dim
                }
            }
            None => include_missing,
        }
    }).collect();

    if to_embed.is_empty() {
        if ctx.json {
            json_success("re-embed", json!({
                "scanned": all_facts.len(),
                "dominant_dimension": dominant_dim,
                "to_embed": 0,
                "message": "All embeddings are consistent",
            }));
        } else {
            println!("All {} facts have consistent embeddings (dimension {}).", all_facts.len(), dominant_dim);
        }
        return Ok(());
    }

    if dry_run {
        // Group by current dimension for summary
        let mut by_dim: std::collections::HashMap<String, usize> = std::collections::HashMap::new();
        for f in &to_embed {
            let key = match &f.embedding {
                Some(emb) => format!("{}d", emb.len()),
                None => "missing".to_string(),
            };
            *by_dim.entry(key).or_default() += 1;
        }

        if ctx.json {
            json_success("re-embed", json!({
                "scanned": all_facts.len(),
                "dominant_dimension": dominant_dim,
                "to_embed": to_embed.len(),
                "dry_run": true,
                "breakdown": by_dim,
                "samples": to_embed.iter().take(10).map(|f| json!({
                    "fact_id": f.fact_id,
                    "current_dimension": f.embedding.as_ref().map(|e| e.len()),
                    "content_preview": &f.content[..f.content.len().min(80)],
                })).collect::<Vec<_>>(),
            }));
        } else {
            println!("Dry run: would re-embed {} facts (scanned {})", to_embed.len(), all_facts.len());
            println!("Dominant dimension: {}  Target: {}", dominant_dim, dominant_dim);
            println!("\nBreakdown:");
            for (dim, count) in &by_dim {
                println!("  {}: {} facts", dim, count);
            }
            println!("\nRun without --dry-run to proceed.");
        }
        return Ok(());
    }

    if !ctx.engine.embedder.is_available() {
        if ctx.json {
            json_error("re-embed", "EMBEDDER_UNAVAILABLE",
                "Embedding service not available. Check config or run 'slm warmup'.");
        } else {
            eprintln!("Embedding service not available.");
        }
        return Ok(());
    }

    if !ctx.json {
        println!("Re-embedding {} facts...", to_embed.len());
    }

    let mut re_embedded = 0usize;
    let mut failed = 0usize;

    for (i, fact) in to_embed.iter().enumerate() {
        if !ctx.json && (i + 1) % 10 == 0 {
            println!("  [{}/{}]", i + 1, to_embed.len());
        }

        let texts = vec![fact.content.clone()];
        match rt.block_on(ctx.engine.embedder.embed(&texts)) {
            Ok(mut vecs) if !vecs.is_empty() && !vecs[0].is_empty() => {
                let emb = vecs.remove(0);
                let fisher = EmbeddingService::compute_fisher_params(&emb);

                match ctx.db().update_fact_embedding(
                    &fact.fact_id,
                    &emb,
                    &fisher.mean,
                    &fisher.variance,
                ) {
                    Ok(true) => re_embedded += 1,
                    Ok(false) => {
                        if !ctx.json {
                            eprintln!("  WARN: fact {} not found in DB", fact.fact_id);
                        }
                        failed += 1;
                    }
                    Err(e) => {
                        if !ctx.json {
                            eprintln!("  ERROR updating {}: {}", fact.fact_id, e);
                        }
                        failed += 1;
                    }
                }
            }
            Ok(_) => {
                if !ctx.json {
                    eprintln!("  ERROR: empty embedding for {}", fact.fact_id);
                }
                failed += 1;
            }
            Err(e) => {
                if !ctx.json {
                    eprintln!("  ERROR embedding {}: {}", fact.fact_id, e);
                }
                failed += 1;
            }
        }
    }

    if ctx.json {
        json_success("re-embed", json!({
            "scanned": all_facts.len(),
            "re_embedded": re_embedded,
            "failed": failed,
            "dominant_dimension": dominant_dim,
        }));
    } else {
        println!("\nDone. Re-embedded: {} | Failed: {}", re_embedded, failed);
    }

    Ok(())
}

// ---------------------------------------------------------------------------
// hooks
// ---------------------------------------------------------------------------

/// cli/commands.py -> cmd_hooks()
///
/// Installs SessionStart + Stop hooks into the Claude Code settings.json
/// for the target profile. Detects $CLAUDE_CONFIG_DIR or falls back to ~/.claude.
pub fn cmd_hooks(ctx: &CmdCtx, action: &str, config_dir: Option<&str>) -> Result<()> {
    let home = dirs::home_dir().context("cannot determine home directory")?;

    // Resolve the Claude Code config directory
    let claude_dir = if let Some(dir) = config_dir {
        std::path::PathBuf::from(dir)
    } else if let Ok(env_dir) = std::env::var("CLAUDE_CONFIG_DIR") {
        std::path::PathBuf::from(env_dir)
    } else {
        home.join(".claude")
    };

    let settings_path = claude_dir.join("settings.json");

    // Get the path to this binary for the hook commands
    let binary_path = std::env::current_exe()
        .unwrap_or_else(|_| std::path::PathBuf::from("slmrs"));
    let binary_str = binary_path.to_string_lossy().to_string();

    match action {
        "install" => hooks_install(ctx, &settings_path, &binary_str),
        "remove" => hooks_remove(ctx, &settings_path, &binary_str),
        "status" => hooks_status(ctx, &settings_path, &binary_str),
        other => {
            if ctx.json {
                json_error("hooks", "INVALID_ACTION", &format!("unknown action: {other}. Use install, remove, or status"));
            } else {
                eprintln!("Unknown action: {other}");
                eprintln!("Usage: slm hooks [install|remove|status]");
            }
            Ok(())
        }
    }
}

/// SLM tag used to identify our hooks in settings.json.
const HOOK_TAG: &str = "slmrs-managed";

/// Build the hook definitions we install.
fn build_hook_definitions(binary: &str) -> serde_json::Value {
    json!({
        "SessionStart": [
            {
                "_tag": HOOK_TAG,
                "hooks": [{
                    "type": "command",
                    "command": format!("{binary} session-context"),
                    "timeout": 15000
                }]
            }
        ],
        "Stop": [
            {
                "_tag": HOOK_TAG,
                "hooks": [{
                    "type": "command",
                    "command": format!("{binary} observe"),
                    "timeout": 15000
                }]
            }
        ]
    })
}

fn hooks_install(ctx: &CmdCtx, settings_path: &std::path::Path, binary: &str) -> Result<()> {
    // Read or create settings.json
    let mut settings: serde_json::Value = if settings_path.exists() {
        let data = std::fs::read_to_string(settings_path)
            .with_context(|| format!("cannot read {}", settings_path.display()))?;
        serde_json::from_str(&data)
            .with_context(|| format!("invalid JSON in {}", settings_path.display()))?
    } else {
        json!({})
    };

    let hooks_obj = settings
        .as_object_mut()
        .context("settings.json root is not an object")?
        .entry("hooks")
        .or_insert_with(|| json!({}));

    let our_hooks = build_hook_definitions(binary);
    let mut installed_count = 0;
    let mut already_count = 0;

    for (event, entries) in our_hooks.as_object().unwrap() {
        let event_arr = hooks_obj
            .as_object_mut()
            .unwrap()
            .entry(event)
            .or_insert_with(|| json!([]));

        let arr = event_arr.as_array_mut().context("hook event is not an array")?;

        // Check if we already have an slmrs-managed entry
        let already = arr.iter().any(|h| h.get("_tag").and_then(|t| t.as_str()) == Some(HOOK_TAG));
        if already {
            already_count += 1;
            continue;
        }

        // Append our entries
        for entry in entries.as_array().unwrap() {
            arr.push(entry.clone());
        }
        installed_count += 1;
    }

    // Write back
    if installed_count > 0 {
        if let Some(parent) = settings_path.parent() {
            std::fs::create_dir_all(parent)?;
        }
        let formatted = serde_json::to_string_pretty(&settings)?;
        std::fs::write(settings_path, formatted)
            .with_context(|| format!("cannot write {}", settings_path.display()))?;
    }

    if ctx.json {
        json_success("hooks", json!({
            "action": "install",
            "settings_path": settings_path.to_string_lossy(),
            "hooks_installed": installed_count,
            "hooks_already_present": already_count,
        }));
    } else {
        if installed_count > 0 {
            println!("slmrs hooks installed in {}", settings_path.display());
            println!("  SessionStart: auto-loads relevant context");
            println!("  Stop: auto-archives session observations");
        }
        if already_count > 0 {
            println!("  {} hook(s) already installed, skipped.", already_count);
        }
    }
    Ok(())
}

fn hooks_remove(ctx: &CmdCtx, settings_path: &std::path::Path, _binary: &str) -> Result<()> {
    if !settings_path.exists() {
        if ctx.json {
            json_success("hooks", json!({
                "action": "remove",
                "settings_path": settings_path.to_string_lossy(),
                "removed": false,
                "reason": "settings file not found",
            }));
        } else {
            println!("No settings file at {}", settings_path.display());
        }
        return Ok(());
    }

    let data = std::fs::read_to_string(settings_path)?;
    let mut settings: serde_json::Value = serde_json::from_str(&data)?;

    let mut removed_count = 0;

    if let Some(hooks_obj) = settings.get_mut("hooks").and_then(|h| h.as_object_mut()) {
        for (_event, entries) in hooks_obj.iter_mut() {
            if let Some(arr) = entries.as_array_mut() {
                let before = arr.len();
                arr.retain(|h| h.get("_tag").and_then(|t| t.as_str()) != Some(HOOK_TAG));
                removed_count += before - arr.len();
            }
        }

        // Clean up empty event arrays
        hooks_obj.retain(|_k, v| {
            v.as_array().map_or(true, |a| !a.is_empty())
        });
    }

    // Remove hooks key entirely if empty
    if settings.get("hooks").and_then(|h| h.as_object()).map_or(false, |h| h.is_empty()) {
        settings.as_object_mut().unwrap().remove("hooks");
    }

    let formatted = serde_json::to_string_pretty(&settings)?;
    std::fs::write(settings_path, formatted)?;

    if ctx.json {
        json_success("hooks", json!({
            "action": "remove",
            "settings_path": settings_path.to_string_lossy(),
            "hooks_removed": removed_count,
        }));
    } else {
        if removed_count > 0 {
            println!("Removed {} slmrs hook(s) from {}", removed_count, settings_path.display());
        } else {
            println!("No slmrs hooks found in {}", settings_path.display());
        }
    }
    Ok(())
}

fn hooks_status(ctx: &CmdCtx, settings_path: &std::path::Path, binary: &str) -> Result<()> {
    let mut found_events: Vec<String> = Vec::new();

    if settings_path.exists() {
        let data = std::fs::read_to_string(settings_path)?;
        if let Ok(settings) = serde_json::from_str::<serde_json::Value>(&data) {
            if let Some(hooks_obj) = settings.get("hooks").and_then(|h| h.as_object()) {
                for (event, entries) in hooks_obj {
                    if let Some(arr) = entries.as_array() {
                        if arr.iter().any(|h| h.get("_tag").and_then(|t| t.as_str()) == Some(HOOK_TAG)) {
                            found_events.push(event.clone());
                        }
                    }
                }
            }
        }
    }

    let installed = !found_events.is_empty();

    if ctx.json {
        json_success("hooks", json!({
            "installed": installed,
            "settings_path": settings_path.to_string_lossy(),
            "events": found_events,
            "binary": binary,
        }));
    } else {
        println!("slmrs hooks: {}", if installed { "INSTALLED" } else { "NOT INSTALLED" });
        println!("  Settings: {}", settings_path.display());
        if installed {
            for event in &found_events {
                println!("  {event}: active");
            }
        } else {
            println!("  Run: slmrs hooks install");
        }
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// dashboard
// ---------------------------------------------------------------------------

/// Start the web dashboard server.
///
/// Python source: server/api.py (main entry point for the web server)
///
/// Blocks until the server is terminated. Creates its own tokio runtime
/// since the CLI is synchronous.
pub fn cmd_dashboard(_ctx: &CmdCtx, port: u16) -> Result<()> {
    let rt = tokio::runtime::Runtime::new()?;
    rt.block_on(crate::server::start_server(port))
}

// ---------------------------------------------------------------------------
// connect
// ---------------------------------------------------------------------------

/// Auto-configure IDE integrations for MCP.
///
/// Python source: cmd_connect() in cli/commands.py -> IDEConnector class
///
/// Writes/merges an MCP server entry into each IDE's config file so the IDE
/// can discover and launch slmrs as an MCP tool server.
pub fn cmd_connect(ctx: &CmdCtx, ide: Option<&str>, list: bool) -> Result<()> {
    let binary_path = std::env::current_exe()
        .unwrap_or_else(|_| std::path::PathBuf::from("slm"));
    let binary_str = binary_path.to_string_lossy().to_string();

    let home = dirs::home_dir().unwrap_or_else(|| std::path::PathBuf::from("."));

    let ides: Vec<IdeTarget> = vec![
        IdeTarget {
            name: "claude-code",
            config_path: home.join(".claude.json"),
            description: "Claude Code (global)",
        },
        IdeTarget {
            name: "cursor",
            config_path: home.join(".cursor").join("mcp.json"),
            description: "Cursor",
        },
        IdeTarget {
            name: "windsurf",
            config_path: home.join(".codeium").join("windsurf").join("mcp_config.json"),
            description: "Windsurf",
        },
        IdeTarget {
            name: "vscode",
            config_path: home.join(".vscode").join("mcp.json"),
            description: "VS Code (global)",
        },
    ];

    if list {
        return cmd_connect_list(ctx, &ides);
    }

    let targets: Vec<&IdeTarget> = match ide {
        Some(name) => {
            let name_lower = name.to_lowercase();
            match ides.iter().find(|t| t.name == name_lower) {
                Some(t) => vec![t],
                None => {
                    let known: Vec<&str> = ides.iter().map(|t| t.name).collect();
                    if ctx.json {
                        json_error(
                            "connect",
                            "UNKNOWN_IDE",
                            &format!("Unknown IDE: {}. Known: {}", name, known.join(", ")),
                        );
                    } else {
                        eprintln!("Unknown IDE: {}. Known: {}", name, known.join(", "));
                    }
                    return Ok(());
                }
            }
        }
        None => {
            // Configure all IDEs where the parent directory exists
            ides.iter()
                .filter(|t| {
                    t.config_path
                        .parent()
                        .is_some_and(|p| p.exists())
                })
                .collect()
        }
    };

    let mut results = Vec::new();

    for target in &targets {
        match write_mcp_config(target, &binary_str) {
            Ok(merged) => {
                let status = if merged { "merged" } else { "created" };
                if !ctx.json {
                    println!("[OK] {} - {} ({})", target.description, target.config_path.display(), status);
                }
                results.push(json!({
                    "ide": target.name,
                    "config_path": target.config_path.to_string_lossy(),
                    "status": status,
                }));
            }
            Err(e) => {
                if !ctx.json {
                    eprintln!("[FAIL] {} - {}: {}", target.description, target.config_path.display(), e);
                }
                results.push(json!({
                    "ide": target.name,
                    "config_path": target.config_path.to_string_lossy(),
                    "status": "error",
                    "error": e.to_string(),
                }));
            }
        }
    }

    if targets.is_empty() && !ctx.json {
        println!("No IDE config directories found. Use --list to see available IDEs.");
    }

    if ctx.json {
        json_success_with_actions(
            "connect",
            json!({
                "binary": binary_str,
                "results": results,
                "configured": results.iter().filter(|r| r["status"] != "error").count(),
            }),
            vec![NextAction {
                command: "slm connect --list --json".into(),
                description: "Check IDE connection status".into(),
            }],
        );
    }

    Ok(())
}

struct IdeTarget {
    name: &'static str,
    config_path: std::path::PathBuf,
    description: &'static str,
}

fn cmd_connect_list(ctx: &CmdCtx, ides: &[IdeTarget]) -> Result<()> {
    if ctx.json {
        let items: Vec<_> = ides
            .iter()
            .map(|t| {
                let exists = t.config_path.exists();
                let has_slmrs = if exists {
                    std::fs::read_to_string(&t.config_path)
                        .ok()
                        .and_then(|s| serde_json::from_str::<serde_json::Value>(&s).ok())
                        .and_then(|v| v.get("mcpServers")?.get("slmrs").cloned())
                        .is_some()
                } else {
                    false
                };
                json!({
                    "ide": t.name,
                    "description": t.description,
                    "config_path": t.config_path.to_string_lossy(),
                    "config_exists": exists,
                    "slmrs_configured": has_slmrs,
                    "parent_exists": t.config_path.parent().is_some_and(|p| p.exists()),
                })
            })
            .collect();
        json_success_with_actions(
            "connect",
            json!({ "ides": items }),
            vec![NextAction {
                command: "slm connect --json".into(),
                description: "Configure all available IDEs".into(),
            }],
        );
    } else {
        println!("Available IDE integrations:\n");
        for t in ides {
            let exists = t.config_path.exists();
            let has_slmrs = if exists {
                std::fs::read_to_string(&t.config_path)
                    .ok()
                    .and_then(|s| serde_json::from_str::<serde_json::Value>(&s).ok())
                    .and_then(|v| v.get("mcpServers")?.get("slmrs").cloned())
                    .is_some()
            } else {
                false
            };
            let status = if has_slmrs {
                "configured"
            } else if exists {
                "exists, slmrs not configured"
            } else if t.config_path.parent().is_some_and(|p| p.exists()) {
                "ready to configure"
            } else {
                "not installed"
            };
            println!("  {:<14} [{}]  {}", t.name, status, t.config_path.display());
        }
        println!();
        println!("Run 'slm connect' to configure all, or 'slm connect <ide>' for one.");
    }
    Ok(())
}

/// Write or merge the slmrs MCP server entry into an IDE config file.
/// Returns Ok(true) if merged into existing file, Ok(false) if created new.
fn write_mcp_config(target: &IdeTarget, binary: &str) -> Result<bool> {
    let slmrs_entry = json!({
        "command": binary,
        "args": ["mcp"],
    });

    if target.config_path.exists() {
        let data = std::fs::read_to_string(&target.config_path)?;
        let mut root: serde_json::Value = serde_json::from_str(&data)
            .unwrap_or_else(|_| json!({}));

        let servers = root
            .as_object_mut()
            .ok_or_else(|| anyhow::anyhow!("config is not a JSON object"))?
            .entry("mcpServers")
            .or_insert_with(|| json!({}));

        servers
            .as_object_mut()
            .ok_or_else(|| anyhow::anyhow!("mcpServers is not a JSON object"))?
            .insert("slmrs".into(), slmrs_entry);

        let json_str = serde_json::to_string_pretty(&root)?;
        std::fs::write(&target.config_path, json_str)?;
        Ok(true)
    } else {
        if let Some(parent) = target.config_path.parent() {
            std::fs::create_dir_all(parent)?;
        }
        let root = json!({
            "mcpServers": {
                "slmrs": slmrs_entry,
            }
        });
        let json_str = serde_json::to_string_pretty(&root)?;
        std::fs::write(&target.config_path, json_str)?;
        Ok(false)
    }
}

// ---------------------------------------------------------------------------
// doctor
// ---------------------------------------------------------------------------

/// Backfill v3.2 data for existing facts.
///
/// Generates context descriptions and association edges for facts
/// that were stored before v3.2 code was deployed. Then runs a full
/// consolidation to populate core memory blocks and graph importance.
pub fn cmd_migrate(ctx: &CmdCtx) -> Result<()> {
    use crate::encoding::auto_linker::AutoLinker;
    use crate::encoding::context_generator::ContextGenerator;
    use crate::encoding::consolidation_engine::ConsolidationEngine;
    use crate::models::{FactContext, now_iso};

    let profile_id = ctx.profile_id();
    let db = ctx.db();

    // Step 1: Count what needs backfilling
    let all_facts = db.get_facts_by_profile(profile_id, 100_000)?;
    let existing_contexts = db.get_all_fact_contexts(profile_id)?;
    let context_ids: std::collections::HashSet<String> = existing_contexts
        .iter()
        .map(|c| c.fact_id.clone())
        .collect();

    let needs_context: Vec<_> = all_facts.iter()
        .filter(|f| !context_ids.contains(&f.fact_id))
        .collect();

    let facts_with_embeddings: Vec<_> = all_facts.iter()
        .filter(|f| f.embedding.is_some())
        .collect();

    let existing_edges = db.get_all_association_edges(profile_id)
        .unwrap_or_default();

    // Facts that have edges already (as source)
    let linked_ids: std::collections::HashSet<String> = existing_edges
        .iter()
        .map(|e| e.source_fact_id.clone())
        .collect();

    let needs_linking: Vec<_> = facts_with_embeddings.iter()
        .filter(|f| !linked_ids.contains(&f.fact_id))
        .collect();

    println!("v3.2 Migration for profile '{profile_id}':");
    println!("  Total facts: {}", all_facts.len());
    println!("  Facts needing context descriptions: {}", needs_context.len());
    println!("  Facts with embeddings: {}", facts_with_embeddings.len());
    println!("  Facts needing association edges: {}", needs_linking.len());
    println!();

    // Step 2: Backfill context descriptions (rules-based, fast)
    if !needs_context.is_empty() {
        print!("  Generating context descriptions...");
        let ctx_gen = ContextGenerator::new(None); // Mode A rules, no LLM
        let mut generated = 0;
        for fact in &needs_context {
            let result = ctx_gen.rules_based(fact); // Direct call, no async needed
            let fact_ctx = FactContext {
                fact_id: fact.fact_id.clone(),
                profile_id: profile_id.into(),
                contextual_description: result.description,
                keywords: Some(result.keywords.join(", ")),
                generated_by: result.generated_by,
                created_at: now_iso(),
            };
            if db.store_fact_context(&fact_ctx).is_ok() {
                generated += 1;
            }
        }
        println!(" {generated} done");
    }

    // Step 3: Backfill association edges (cosine similarity scan)
    if !needs_linking.is_empty() {
        print!("  Creating association edges...");
        let linker = AutoLinker::new(db);
        let mut total_linked = 0;

        // Process in batches to show progress
        for (i, fact) in needs_linking.iter().enumerate() {
            let linked = linker.link_new_fact(fact, profile_id, &all_facts);
            total_linked += linked.len();
            if (i + 1) % 500 == 0 {
                print!(" [{}/{}]", i + 1, needs_linking.len());
            }
        }
        println!(" {total_linked} edges created");
    }

    // Step 4: Run full consolidation
    println!("  Running consolidation...");
    let ce = ConsolidationEngine::new(
        db,
        ctx.config().consolidation.clone(),
        ctx.config().mode.as_str(),
    );
    let result = ce.consolidate(profile_id, false);

    if let Some(blocks) = &result.blocks {
        println!("    Core blocks compiled: {}", blocks.blocks_compiled);
    }
    if let Some(graph) = &result.graph_stats {
        println!("    Graph: {} nodes, {} edges, {} communities",
            graph.node_count, graph.edge_count, graph.community_count);
    }

    println!();
    println!("  Migration complete.");

    Ok(())
}

// ---------------------------------------------------------------------------

/// Run memory consolidation cycle.
///
/// Compiles core memory blocks, decays stale edges, recomputes graph metrics,
/// and derives new associations.
pub fn cmd_consolidate(ctx: &CmdCtx, lightweight: bool) -> Result<()> {
    use crate::encoding::consolidation_engine::ConsolidationEngine;

    let engine = ConsolidationEngine::new(ctx.db(), ctx.config().consolidation.clone(), ctx.config().mode.as_str());
    let result = engine.consolidate(ctx.profile_id(), lightweight);

    if ctx.json {
        let json_str = serde_json::to_string_pretty(&result)?;
        println!("{json_str}");
    } else {
        let mode = if lightweight { "lightweight" } else { "full" };
        println!("Consolidation ({mode}) for profile '{}':", result.profile_id);

        if let Some(blocks) = &result.blocks {
            println!("  Blocks compiled: {} (mode: {})", blocks.blocks_compiled, blocks.mode);
        }
        if let Some(promoted) = &result.promoted {
            println!("  Promoted: {}/{} candidates", promoted.promoted, promoted.candidates);
        }
        if let Some(decayed) = &result.decayed {
            println!("  Edges decayed: {}", decayed.decayed);
        }
        if let Some(graph) = &result.graph_stats {
            println!("  Graph: {} nodes, {} edges, {} communities",
                graph.node_count, graph.edge_count, graph.community_count);
        }
        if let Some(assoc) = &result.new_associations {
            println!("  New associations: {}", assoc.summary_facts_linked);
        }

        if result.success {
            println!("  Status: OK");
        } else if let Some(err) = &result.error {
            println!("  Status: FAILED - {err}");
        }
    }

    Ok(())
}

// ---------------------------------------------------------------------------

/// Pre-flight health checks for slmrs installation.
///
/// Python source: cmd_doctor() in cli/commands.py
///
/// Runs diagnostics on database, embedding model, LLM provider, disk space,
/// config, and operating mode. Reports [PASS]/[WARN]/[FAIL] for each.
pub fn cmd_doctor(ctx: &CmdCtx) -> Result<()> {
    let mut checks: Vec<DoctorCheck> = Vec::new();

    // 1. Database integrity
    checks.push(check_database(ctx));

    // 2. Embedding model
    checks.push(check_embedding_model());

    // 3. LLM provider
    checks.push(check_llm_provider(ctx));

    // 4. Disk space
    checks.push(check_disk_space());

    // 5. Config file
    checks.push(check_config_file());

    // 6. Current mode
    checks.push(check_mode(ctx));

    let passed = checks.iter().filter(|c| c.status == "PASS").count();
    let warned = checks.iter().filter(|c| c.status == "WARN").count();
    let failed = checks.iter().filter(|c| c.status == "FAIL").count();

    if ctx.json {
        let items: Vec<_> = checks
            .iter()
            .map(|c| {
                let mut obj = json!({
                    "name": c.name,
                    "status": c.status,
                    "message": c.message,
                });
                if let Some(fix) = &c.fix {
                    obj["fix"] = json!(fix);
                }
                obj
            })
            .collect();
        json_success_with_actions(
            "doctor",
            json!({
                "checks": items,
                "passed": passed,
                "warnings": warned,
                "failed": failed,
            }),
            vec![
                NextAction {
                    command: "slm status --json".into(),
                    description: "Check system status".into(),
                },
                NextAction {
                    command: "slm warmup".into(),
                    description: "Download ONNX models".into(),
                },
            ],
        );
    } else {
        println!("slmrs Doctor\n");
        for c in &checks {
            let tag = match c.status.as_str() {
                "PASS" => "[PASS]",
                "WARN" => "[WARN]",
                _ => "[FAIL]",
            };
            println!("  {} {}: {}", tag, c.name, c.message);
        }
        println!();
        println!("{} passed, {} warnings, {} failed", passed, warned, failed);

        let fixes: Vec<_> = checks.iter().filter_map(|c| {
            if c.status == "FAIL" {
                c.fix.as_ref().map(|f| format!("  - {}: {}", c.name, f))
            } else {
                None
            }
        }).collect();
        if !fixes.is_empty() {
            println!("\nSuggested fixes:");
            for f in &fixes {
                println!("{}", f);
            }
        }
    }

    Ok(())
}

struct DoctorCheck {
    name: &'static str,
    status: String,
    message: String,
    fix: Option<String>,
}

fn check_database(ctx: &CmdCtx) -> DoctorCheck {
    match ctx.db().integrity_check() {
        Ok(true) => DoctorCheck {
            name: "Database",
            status: "PASS".into(),
            message: "integrity_check OK".into(),
            fix: None,
        },
        Ok(false) => DoctorCheck {
            name: "Database",
            status: "FAIL".into(),
            message: "integrity_check failed".into(),
            fix: Some("Back up and recreate the database".into()),
        },
        Err(e) => DoctorCheck {
            name: "Database",
            status: "FAIL".into(),
            message: format!("cannot connect: {}", e),
            fix: Some("Check ~/.slmrs/memory.db permissions".into()),
        },
    }
}

fn check_embedding_model() -> DoctorCheck {
    let model_path = crate::config::default_base_dir()
        .join("models")
        .join("nomic-embed-text-v1.5")
        .join("model.onnx");

    if model_path.exists() {
        let size = std::fs::metadata(&model_path)
            .map(|m| m.len())
            .unwrap_or(0);
        DoctorCheck {
            name: "Embedding model",
            status: "PASS".into(),
            message: format!(
                "nomic-embed-text-v1.5 ({:.1}MB)",
                size as f64 / 1_048_576.0
            ),
            fix: None,
        }
    } else {
        DoctorCheck {
            name: "Embedding model",
            status: "WARN".into(),
            message: format!("not found at {}", model_path.display()),
            fix: Some("Run 'slm warmup' to download the model".into()),
        }
    }
}

fn check_llm_provider(ctx: &CmdCtx) -> DoctorCheck {
    let provider = &ctx.config().llm.provider;
    if provider.is_empty() {
        if ctx.config().mode == Mode::A {
            DoctorCheck {
                name: "LLM provider",
                status: "PASS".into(),
                message: "none (not required for Mode A)".into(),
                fix: None,
            }
        } else {
            DoctorCheck {
                name: "LLM provider",
                status: "WARN".into(),
                message: format!("no provider configured (Mode {} may need one)",
                    ctx.config().mode.as_str().to_uppercase()),
                fix: Some("Run 'slm mode set a' or configure an LLM provider".into()),
            }
        }
    } else {
        let has_key = !ctx.config().llm.api_key.is_empty()
            || provider == "ollama";
        if has_key {
            DoctorCheck {
                name: "LLM provider",
                status: "PASS".into(),
                message: format!("{} (model: {})",
                    provider,
                    if ctx.config().llm.model.is_empty() { "default" } else { &ctx.config().llm.model }),
                fix: None,
            }
        } else {
            DoctorCheck {
                name: "LLM provider",
                status: "WARN".into(),
                message: format!("{} configured but no API key set", provider),
                fix: Some("Set the API key in ~/.slmrs/config.json".into()),
            }
        }
    }
}

fn check_disk_space() -> DoctorCheck {
    let base_dir = crate::config::default_base_dir();
    let path_to_check = if base_dir.exists() {
        base_dir
    } else {
        dirs::home_dir().unwrap_or_else(|| std::path::PathBuf::from("/"))
    };

    match fs_free_bytes(&path_to_check) {
        Some(free) => {
            let free_gb = free as f64 / (1024.0 * 1024.0 * 1024.0);
            if free_gb < 2.0 {
                DoctorCheck {
                    name: "Disk space",
                    status: "WARN".into(),
                    message: format!("{:.1}GB free (< 2GB recommended)", free_gb),
                    fix: Some("Free up disk space".into()),
                }
            } else {
                DoctorCheck {
                    name: "Disk space",
                    status: "PASS".into(),
                    message: format!("{:.1}GB free", free_gb),
                    fix: None,
                }
            }
        }
        None => DoctorCheck {
            name: "Disk space",
            status: "WARN".into(),
            message: "could not determine free space".into(),
            fix: None,
        },
    }
}

#[cfg(unix)]
fn fs_free_bytes(path: &std::path::Path) -> Option<u64> {
    use std::ffi::CString;
    let c_path = CString::new(path.to_string_lossy().as_bytes()).ok()?;
    unsafe {
        let mut stat: libc::statvfs = std::mem::zeroed();
        if libc::statvfs(c_path.as_ptr(), &mut stat) == 0 {
            Some(stat.f_bavail as u64 * stat.f_frsize as u64)
        } else {
            None
        }
    }
}

#[cfg(not(unix))]
fn fs_free_bytes(_path: &std::path::Path) -> Option<u64> {
    None
}

fn check_config_file() -> DoctorCheck {
    let config_path = crate::config::default_base_dir().join("config.json");
    if !config_path.exists() {
        return DoctorCheck {
            name: "Config",
            status: "WARN".into(),
            message: "config.json not found (using defaults)".into(),
            fix: Some("Run 'slm mode set a' to create a config file".into()),
        };
    }

    match std::fs::read_to_string(&config_path) {
        Ok(data) => match serde_json::from_str::<serde_json::Value>(&data) {
            Ok(_) => DoctorCheck {
                name: "Config",
                status: "PASS".into(),
                message: format!("{}", config_path.display()),
                fix: None,
            },
            Err(e) => DoctorCheck {
                name: "Config",
                status: "FAIL".into(),
                message: format!("invalid JSON: {}", e),
                fix: Some("Fix or delete ~/.slmrs/config.json".into()),
            },
        },
        Err(e) => DoctorCheck {
            name: "Config",
            status: "FAIL".into(),
            message: format!("cannot read: {}", e),
            fix: Some("Check file permissions on ~/.slmrs/config.json".into()),
        },
    }
}

fn check_mode(ctx: &CmdCtx) -> DoctorCheck {
    let mode_str = ctx.config().mode.as_str().to_uppercase();
    let caps = crate::config::get_capabilities(ctx.config().mode);
    DoctorCheck {
        name: "Mode",
        status: "PASS".into(),
        message: format!("Mode {} - data_local={}, eu_compliant={}",
            mode_str, caps.data_stays_local, caps.eu_ai_act_compliant),
        fix: None,
    }
}
