//! SuperLocalMemory V3 (slmrs) - Rust port of github.com/qualixar/superlocalmemory.
//!
//! Module structure mirrors the Python package layout:
//!   models    -> storage/models.py     (data types and enums)
//!   config    -> core/config.py + core/modes.py (unified config, mode capabilities)
//!   storage   -> storage/database.py + storage/schema.py (SQLite persistence)
//!   math      -> math/fisher.py, math/sheaf.py, math/langevin.py
//!   trust     -> trust/scorer.py, trust/provenance.py
//!   encoding  -> encoding/*.py (11-step encoding pipeline)
//!   retrieval -> retrieval/*.py (4-channel search + RRF fusion)
//!   learning  -> learning/adaptive.py, learning/behavioral.py, learning/outcomes.py
//!   compliance -> compliance/gdpr.py, compliance/eu_ai_act.py, compliance/lifecycle.py, compliance/retention.py
//!   llm       -> llm/backbone.py, core/embeddings.py
//!   mcp       -> mcp/server.py, mcp/tools_core.py, mcp/tools_v28.py, mcp/tools_v3.py
//!   cli       -> cli/main.py, cli/commands.py, cli/json_output.py
//!
//! Base commit for the port: 9d4eace (superlocalmemory v3.1.x).
//! Upstream repo: github.com/qualixar/superlocalmemory (remote "upstream")
//! Fork:          github.com/ccustine/superlocalmemory (remote "origin")
//! Local clone:   ~/development/superlocalmemory
//!
//! # Porting status
//!
//! ## Fully ported (Mode A functional parity)
//! - Data models, enums, config, mode capabilities
//! - SQLite storage with WAL, FTS5, schema, profile-scoped CRUD
//! - 11-step encoding pipeline (entropy gate through importance scoring)
//! - 4-channel retrieval (semantic, BM25, entity graph, temporal) + RRF fusion
//! - Trust scoring (Bayesian Beta), provenance (SHA-256 chain)
//! - Compliance: EU AI Act, GDPR, lifecycle management, retention policies
//! - Learning: adaptive weights, behavioral patterns, outcome tracking
//! - LLM backbone (multi-provider HTTP client)
//! - MCP server (28 tools via rmcp)
//! - CLI (14 subcommands)
//!
//! ## Not yet ported from Python
//! - Embeddings: subprocess worker (embedding_worker.py), cloud embeddings
//!   (using stub zeros; ONNX inference validated in spikes/onnx_inference.rs)
//! - Encoding: observation_builder.py, scene_builder.py, foresight.py
//! - Retrieval: ann_index.py (ANN for fast nearest-neighbor), agentic.py
//!   (multi-round LLM retrieval, Mode C), profile_channel.py
//! - Learning: ranker.py (ML reranking), features.py, engagement.py,
//!   cross_project.py, source_quality.py, bootstrap.py, and 6 more
//! - Trust: gate.py (trust gates), signals.py (burst detection)
//! - Compliance: audit.py (hash-chain audit), abac.py, scheduler.py
//! - Server: REST API (server/api.py + 14 route modules), dashboard UI
//! - Infra: cache_manager.py, event_bus.py, webhook_dispatcher.py, backup.py
//! - Hooks: auto_capture.py, auto_recall.py, ide_connector.py, rules_engine.py
//! - Attribution: mathematical_dna.py, signer.py, watermark.py
//! - CLI: setup wizard, forget, connect, audit, dashboard, warmup, doctor
//! - Dynamics: fisher_langevin_coupling.py (Fisher-Langevin unified model)
//! - Core: profiles.py (ProfileManager), registry.py (AgentRegistry),
//!   maintenance.py, summarizer.py
//!
//! ## Constants that must stay in sync with Python
//! See individual module doc comments for specific constant mappings.
//! Key thresholds to watch when porting upstream bugfixes:
//! - config.rs: Mode B default model (currently "llama3.2")
//! - consolidator.rs: NOOP_THRESHOLD=0.95, MATCH_THRESHOLD=0.85
//! - entity_resolver.rs: JARO_WINKLER_AUTO_MERGE=0.85
//! - fisher.rs: VARIANCE_FLOOR=0.05, VARIANCE_CEIL=2.0
//! - sheaf.rs: TEMPORAL_TOLERANCE=0.15
//! - scorer.rs: signal weights, DECAY_IDLE_DAYS=30
//! - lifecycle.rs: ACTIVE/WARM/COLD/ARCHIVED day thresholds
//! - graph_builder.rs: TEMPORAL_MAX_HOURS=168.0, CAUSAL_WEIGHT=0.8
//! - bm25_channel.rs: stopword list, tokenizer behavior
//!
//! ## Architecture differences from Python
//! - Python's MemoryEngine (core/engine.py) is a monolithic orchestrator.
//!   Rust splits it: encoding/pipeline.rs (store path), retrieval/engine.rs
//!   (recall path), mcp/server.rs Engine struct (state holder).
//! - Python uses subprocess for embeddings (stays < 60MB). Rust will use
//!   in-process ONNX via the ort crate.
//! - Python uses FastMCP; Rust uses rmcp with #[tool] macros.
//! - Python base dir: ~/.superlocalmemory; Rust base dir: ~/.slmrs
//! - Python DB: ~/.superlocalmemory/memory.db; Rust DB: ~/.slmrs/memory.db
//!   (schemas are compatible - both can read the same tables)

pub mod models;
pub mod config;
pub mod storage;
pub mod math;
pub mod trust;
pub mod encoding;
pub mod retrieval;
pub mod learning;
pub mod compliance;
pub mod llm;
pub mod engine;
pub mod server;
pub mod mcp;
pub mod cli;

/// Full version string including git hash, dirty flag, and build timestamp.
pub fn build_version() -> String {
    format!(
        "{} ({} {})",
        env!("CARGO_PKG_VERSION"),
        env!("SLMRS_GIT_INFO"),
        env!("SLMRS_BUILD_TIME"),
    )
}
