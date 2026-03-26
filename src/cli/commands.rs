//! CLI command implementations.
//!
//! Each function handles one CLI command, outputting text or JSON.

use anyhow::Result;
use serde_json::json;

use crate::config::{self, SLMConfig};
use crate::models::Mode;
use crate::storage::database::DatabaseManager;

use super::output::{json_error, json_success, json_success_with_actions, NextAction};

/// Shared context passed to every command handler.
pub struct CmdCtx {
    pub config: SLMConfig,
    pub db: DatabaseManager,
    pub json: bool,
    pub profile_id: String,
}

impl CmdCtx {
    pub fn new(profile_override: Option<&str>) -> Result<Self> {
        let config = SLMConfig::load(None)?;
        let profile_id = profile_override
            .unwrap_or(&config.active_profile)
            .to_string();
        let db_path = config.resolved_db_path();
        let db = DatabaseManager::new(&db_path)?;
        Ok(Self {
            config,
            db,
            json: false,
            profile_id,
        })
    }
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
        profile_id: ctx.profile_id.clone(),
        content: content.to_string(),
        session_id: session_id.clone(),
        speaker: String::new(),
        role: "user".into(),
        session_date: None,
        created_at: now_iso(),
        metadata: Default::default(),
    };
    ctx.db.store_memory(&memory)?;

    let fact = AtomicFact {
        fact_id: fact_id.clone(),
        memory_id,
        profile_id: ctx.profile_id.clone(),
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
        langevin_position: None,
        emotional_valence: 0.0,
        emotional_arousal: 0.0,
        signal_type: SignalType::Factual,
        created_at: now_iso(),
    };

    ctx.db.store_fact(&fact)?;

    // Update FTS index
    let _ = ctx.db.update_fact_content(&fact_id, content);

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
    let facts = ctx.db.search_fts(query, limit)?;

    if ctx.json {
        let items: Vec<_> = facts
            .iter()
            .enumerate()
            .map(|(i, f)| {
                json!({
                    "fact_id": f.fact_id,
                    "content": f.content,
                    "score": 1.0 - (i as f64 * 0.05),
                })
            })
            .collect();
        json_success_with_actions(
            "recall",
            json!({
                "results": items,
                "count": facts.len(),
                "query_type": "fts",
            }),
            vec![NextAction {
                command: "slm list --json".into(),
                description: "List recent memories".into(),
            }],
        );
    } else if facts.is_empty() {
        println!("No memories found.");
    } else {
        for (i, f) in facts.iter().enumerate() {
            let preview = if f.content.len() > 120 {
                &f.content[..120]
            } else {
                &f.content
            };
            println!("  {}. {}", i + 1, preview);
        }
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// search
// ---------------------------------------------------------------------------

pub fn cmd_search(ctx: &CmdCtx, query: &str, limit: i64) -> Result<()> {
    let facts = ctx.db.search_fts(query, limit)?;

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
    let db_size = ctx.db.db_size_mb()?;
    let fact_count = ctx.db.get_fact_count(&ctx.profile_id)?;

    if ctx.json {
        json_success_with_actions(
            "status",
            json!({
                "mode": ctx.config.mode.as_str().to_uppercase(),
                "provider": if ctx.config.llm.provider.is_empty() { "none" } else { &ctx.config.llm.provider },
                "profile": ctx.profile_id,
                "base_dir": ctx.config.base_dir.display().to_string(),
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
        println!("  Mode: {}", ctx.config.mode.as_str().to_uppercase());
        println!(
            "  Provider: {}",
            if ctx.config.llm.provider.is_empty() {
                "none"
            } else {
                &ctx.config.llm.provider
            }
        );
        println!("  Profile: {}", ctx.profile_id);
        println!("  Base dir: {}", ctx.config.base_dir.display());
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
                json!({ "current_mode": ctx.config.mode.as_str().to_uppercase() }),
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
            println!("Current mode: {}", ctx.config.mode.as_str().to_uppercase());
        }
        Ok(())
    }
}

fn cmd_mode_set(ctx: &CmdCtx, mode_str: &str) -> Result<()> {
    let new_mode: Mode = mode_str
        .parse()
        .map_err(|_| anyhow::anyhow!("Invalid mode: {}. Use a, b, or c.", mode_str))?;

    let old_mode = ctx.config.mode.as_str().to_uppercase();
    let updated = SLMConfig::for_mode(
        new_mode,
        Some(&ctx.config.base_dir),
        config::ForModeOpts {
            llm_provider: ctx.config.llm.provider.clone(),
            llm_model: ctx.config.llm.model.clone(),
            llm_api_key: ctx.config.llm.api_key.clone(),
            llm_api_base: ctx.config.llm.api_base.clone(),
            ..Default::default()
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
            let default_profile = ctx.db.get_profile(&ctx.profile_id)?;
            let profiles = if let Some(p) = default_profile {
                vec![json!({
                    "profile_id": p.profile_id,
                    "name": p.name,
                })]
            } else {
                vec![json!({
                    "profile_id": ctx.profile_id,
                    "name": ctx.profile_id,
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
                json_success("profile", json!({ "active_profile": ctx.profile_id }));
            } else {
                println!("Active profile: {}", ctx.profile_id);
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
        other => {
            if ctx.json {
                json_error(
                    "profile",
                    "INVALID_ACTION",
                    &format!("Unknown action: {}. Use get, set, or list.", other),
                );
            } else {
                eprintln!(
                    "Unknown action: {}. Use get, set, or list.",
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
    let facts = ctx.db.get_facts_by_profile(&ctx.profile_id, 100_000)?;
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
                "mode": ctx.config.mode.as_str().to_uppercase(),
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
            ctx.config.mode.as_str().to_uppercase()
        );
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// version
// ---------------------------------------------------------------------------

pub fn cmd_version(ctx: &CmdCtx) -> Result<()> {
    let version = env!("CARGO_PKG_VERSION");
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
    let facts = ctx.db.get_facts_by_profile(&ctx.profile_id, 100_000)?;
    let entities = ctx.db.get_entities_by_profile(&ctx.profile_id)?;

    let export_data = json!({
        "profile_id": ctx.profile_id,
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
    let facts = ctx.db.get_facts_by_profile(&ctx.profile_id, 100_000)?;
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
            ctx.db.delete_fact(&f.fact_id)?;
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
    let facts = ctx.db.get_facts_by_profile(&ctx.profile_id, limit)?;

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
    let fact = ctx.db.get_fact_by_id(fact_id)?;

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
                ctx.db.delete_fact(fact_id)?;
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
    let facts = ctx.db.search_fts(query, 5)?;

    if ctx.json {
        let items: Vec<_> = facts
            .iter()
            .enumerate()
            .map(|(i, f)| {
                json!({
                    "fact_id": f.fact_id,
                    "content": if f.content.len() > 200 { &f.content[..200] } else { &f.content },
                    "score": 1.0 - (i as f64 * 0.1),
                })
            })
            .collect();
        json_success_with_actions(
            "trace",
            json!({
                "query": query,
                "query_type": "fts",
                "results": items,
                "count": facts.len(),
            }),
            vec![NextAction {
                command: "slm recall '<query>' --json".into(),
                description: "Standard recall".into(),
            }],
        );
    } else {
        println!("Query: {}", query);
        println!("Results: {}", facts.len());
        for (i, f) in facts.iter().enumerate() {
            let preview = if f.content.len() > 100 {
                &f.content[..100]
            } else {
                &f.content
            };
            println!("\n  {}. {}", i + 1, preview);
        }
    }
    Ok(())
}
