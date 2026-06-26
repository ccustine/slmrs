//! MemoryEngine - unified orchestrator for store and recall operations.
//!
//! Python source: core/engine.py
//!
//! MemoryEngine struct -> class MemoryEngine (core/engine.py)
//!
//! This is the single entry point for all memory operations. Both the CLI and
//! MCP server call into this engine - no duplicated orchestration logic.
//!
//! Public methods:
//!   initialize()       -> __init__() + initialize() - create engine from config
//!   set_event_bus()    -> attach EventBus for memory lifecycle events
//!   store()            -> store() - extract facts (LLM or rule-based), compute embeddings, persist
//!   recall()           -> recall() - 4-channel retrieval with optional agentic mode (Mode C)
//!   evaluate_content() -> AutoCapture.evaluate() - classify content for auto-capture
//!   embed_one()        -> compute embedding + Fisher params for a single text
//!
//! Python's engine also manages: ObservationBuilder, SceneBuilder, ANN index,
//! ProvenanceTracker, TrustScorer signals, adaptive ranking. These will be
//! added as the port progresses.

use std::cell::RefCell;
use std::collections::HashMap;
use std::sync::Arc;
use anyhow::{bail, Result};
use tracing::{debug, info, warn};

use crate::config::SLMConfig;
use crate::encoding;
use crate::learning;
use crate::learning::behavioral::BehavioralTracker;
use crate::llm::embeddings::EmbeddingService;
use crate::llm::LlmBackbone;
use crate::models::*;
use crate::retrieval;
use crate::retrieval::agentic::{AgenticRetriever, RetrievalRound};
use crate::retrieval::spreading_activation::UnifiedGraph;
use crate::server::event_bus::{Event, EventBus};
use crate::storage::database::DatabaseManager;

// ---------------------------------------------------------------------------
// Store result
// ---------------------------------------------------------------------------

/// Result of a store operation.
#[derive(Debug)]
pub struct StoreResult {
    pub fact_ids: Vec<String>,
    pub has_embedding: bool,
    pub extraction_mode: String, // "llm" or "rule"
}

// ---------------------------------------------------------------------------
// Recall result
// ---------------------------------------------------------------------------

/// Result of a recall operation.
#[derive(Debug)]
pub struct RecallResult {
    pub response: RecallResponse,
    pub has_semantic: bool,
    pub retrieval_mode: String, // "standard" or "agentic"
    pub rounds: Vec<RetrievalRound>,
}

// ---------------------------------------------------------------------------
// MemoryEngine
// ---------------------------------------------------------------------------

/// Unified memory engine - single orchestrator for all store/recall operations.
///
/// Both CLI and MCP call into this. Matches Python's MemoryEngine (core/engine.py).
/// Cached adjacency graph for spreading activation, invalidated when edge count changes.
/// V3.3.9: Caches the built UnifiedGraph (adjacency HashMap) instead of raw edge vectors.
/// Avoids re-iterating 53M+ edges per recall call.
struct EdgeCache {
    graph: UnifiedGraph,
    edge_count: usize,
    profile_id: String,
}

pub struct MemoryEngine {
    pub db: DatabaseManager,
    pub config: SLMConfig,
    pub profile_id: String,
    pub embedder: EmbeddingService,
    pub llm: Option<LlmBackbone>,
    event_bus: Option<Arc<EventBus>>,
    edge_cache: RefCell<Option<EdgeCache>>,
}

impl MemoryEngine {
    /// Initialize the engine from config.
    ///
    /// Python source: MemoryEngine.__init__() + initialize() in core/engine.py
    pub fn initialize(config: SLMConfig) -> Result<Self> {
        let db_path = config.resolved_db_path();
        let db = DatabaseManager::new(&db_path)?;
        let profile_id = config.active_profile.clone();

        let embedder = EmbeddingService::new(&config.embedding);
        if embedder.is_available() {
            info!(
                "Embedding service available (provider: {})",
                if config.embedding.is_gemini() { "gemini" }
                else if config.embedding.is_cloud() { "cloud" }
                else if config.embedding.is_ollama() { "ollama" }
                else { "local" }
            );
        } else {
            info!("Embedding service not available - semantic channel disabled");
        }

        let llm = if config.llm.is_available() {
            let backbone = LlmBackbone::new(&config.llm);
            info!(
                "LLM backbone available (provider: {}, model: {})",
                config.llm.provider, config.llm.model
            );
            Some(backbone)
        } else {
            info!("LLM backbone not available - using Mode A rule-based extraction");
            None
        };

        Ok(Self {
            db,
            config,
            profile_id,
            embedder,
            llm,
            event_bus: None,
            edge_cache: RefCell::new(None),
        })
    }

    /// Ensure the adjacency graph cache is fresh, rebuilding if edge count changed.
    /// V3.3.9: Builds UnifiedGraph once, reuses across recall calls.
    fn ensure_graph_cache(&self) {
        let current_count = self.db.get_edge_count(&self.profile_id).unwrap_or(0) as usize;
        let mut cache = self.edge_cache.borrow_mut();
        if let Some(ref c) = *cache {
            if c.profile_id == self.profile_id && c.edge_count == current_count {
                return;
            }
        }
        let t0 = std::time::Instant::now();
        let graph_edges = self.db.get_edges_by_profile(&self.profile_id).unwrap_or_default();
        let assoc_edges = self.db.get_all_association_edges(&self.profile_id).unwrap_or_default();
        let graph = UnifiedGraph::build(&graph_edges, &assoc_edges);
        debug!(
            "Built adjacency graph cache: {} graph edges + {} assoc edges in {:.1}ms",
            graph_edges.len(),
            assoc_edges.len(),
            t0.elapsed().as_secs_f64() * 1000.0,
        );
        *cache = Some(EdgeCache {
            graph,
            edge_count: current_count,
            profile_id: self.profile_id.clone(),
        });
    }

    /// Invalidate the edge cache (call after storing new edges).
    fn invalidate_edge_cache(&self) {
        *self.edge_cache.borrow_mut() = None;
    }

    /// Attach an event bus for emitting memory lifecycle events.
    pub fn set_event_bus(&mut self, bus: Arc<EventBus>) {
        self.event_bus = Some(bus);
    }

    /// Emit an event to the bus (no-op if no bus is attached).
    pub fn emit_event(&self, event_type: &str, payload: serde_json::Value, source_agent: &str) {
        if let Some(bus) = &self.event_bus {
            bus.emit(Event {
                event_id: new_id(),
                event_type: event_type.to_string(),
                payload,
                source_agent: source_agent.to_string(),
                timestamp: now_iso(),
            });
        }
    }

    /// Check the trust gate for an agent before allowing a write operation.
    ///
    /// Python source: trust/gates.py - check_write_gate()
    ///
    /// Looks up the agent's trust score in the trust_scores table.
    /// - If trust score < 0.2, the agent is blocked (returns error).
    /// - If no score is found, the agent is allowed (default trust).
    ///
    /// SYNC: threshold 0.2 matches TRUST_GATE_WRITE_MIN in Python trust/gates.py
    fn check_trust_gate(&self, agent_id: &str) -> Result<()> {
        const TRUST_GATE_WRITE_MIN: f64 = 0.2;

        match self.db.get_trust_score(&self.profile_id, agent_id)? {
            Some(score) if score < TRUST_GATE_WRITE_MIN => {
                warn!(
                    "Trust gate blocked agent '{}' (score={:.3}, min={:.1})",
                    agent_id, score, TRUST_GATE_WRITE_MIN
                );
                bail!(
                    "Trust gate: agent '{}' blocked (trust={:.3}, minimum={:.1})",
                    agent_id, score, TRUST_GATE_WRITE_MIN
                );
            }
            Some(score) => {
                info!("Trust gate passed for agent '{}' (score={:.3})", agent_id, score);
                Ok(())
            }
            None => {
                // No score on file - allow by default
                Ok(())
            }
        }
    }

    /// Store content to memory. Extracts facts, computes embeddings, persists.
    ///
    /// Python source: MemoryEngine.store() in core/engine.py
    ///
    /// In Mode B/C with LLM: extracts 2-5 structured facts via LLM.
    ///   - fact_type is set by the LLM (no keyword reclassification needed)
    ///   - importance is LLM-scored (normalized from 1-10 to 0.0-1.0)
    /// In Mode A or LLM fallback: creates a single fact from the content.
    ///   - fact_type defaults to Semantic
    ///   - importance uses the caller-provided value
    /// Computes embeddings + Fisher params if embedder is available.
    pub async fn store(
        &self,
        content: &str,
        session_id: &str,
        importance: f64,
        agent_id: &str,
    ) -> Result<StoreResult> {
        let store_start = std::time::Instant::now();

        // Trust gate: block untrusted agents before any work
        self.check_trust_gate(agent_id)?;

        let memory_id = new_id();

        // Insert parent memory record (FK constraint)
        let memory = MemoryRecord {
            memory_id: memory_id.clone(),
            profile_id: self.profile_id.clone(),
            content: content.to_string(),
            session_id: session_id.to_string(),
            role: "user".into(),
            created_at: now_iso(),
            ..Default::default()
        };
        self.db.store_memory(&memory)?;

        // Step 1: Extract facts - LLM for Mode B/C, single fact for Mode A
        let t0 = std::time::Instant::now();
        let use_llm = matches!(self.config.mode, Mode::B | Mode::C)
            && self.llm.is_some();

        let mut facts: Vec<AtomicFact> = if use_llm {
            let llm = self.llm.as_ref().unwrap();
            let turns = vec![content.to_string()];
            let llm_facts = encoding::llm_extractor::extract_with_llm(
                llm, &turns, session_id, None, "", "",
            ).await;
            if llm_facts.is_empty() {
                info!("LLM extraction returned no facts, falling back to single fact");
                vec![]
            } else {
                llm_facts
            }
        } else {
            vec![]
        };

        // Fallback: single fact if LLM returned nothing or Mode A
        if facts.is_empty() {
            facts.push(AtomicFact {
                fact_id: new_id(),
                content: content.to_string(),
                fact_type: FactType::Semantic,
                importance,
                session_id: session_id.to_string(),
                created_at: now_iso(),
                ..Default::default()
            });
        }

        debug!("store: fact extraction took {:?} ({} facts)", t0.elapsed(), facts.len());

        // Step 2: Batch embed all facts + parallel context generation
        let t1 = std::time::Instant::now();

        // Set memory_id and profile_id on all facts before parallel work
        for fact in &mut facts {
            fact.memory_id = memory_id.clone();
            fact.profile_id = self.profile_id.clone();
            fact.langevin_position = Some(
                crate::math::langevin::LangevinDynamics::init_langevin_position(8)
                    .iter().map(|&x| x as f32).collect()
            );
        }

        // Run batched embedding and parallel context generation concurrently
        let embed_available = self.embedder.is_available();
        let all_texts: Vec<String> = facts.iter().map(|f| f.content.clone()).collect();
        let mode_str = self.config.mode.as_str().to_string();
        let ctx_gen = encoding::context_generator::ContextGenerator::new(
            self.llm.as_ref(),
        );

        let (embeddings_result, ctx_results) = tokio::join!(
            // Batched embedding: single API call for all facts
            async {
                if embed_available {
                    self.embedder.embed(&all_texts).await.ok()
                } else {
                    None
                }
            },
            // Parallel context generation: all facts concurrently
            async {
                let futs: Vec<_> = facts.iter()
                    .map(|f| ctx_gen.generate(f, &mode_str))
                    .collect();
                futures::future::join_all(futs).await
            }
        );

        debug!("store: embed + context gen (parallel) took {:?}", t1.elapsed());

        // Apply embeddings to facts and persist
        let mut fact_ids = Vec::new();
        let mut has_embedding = false;

        if let Some(mut vecs) = embeddings_result {
            for (fact, emb) in facts.iter_mut().zip(vecs.drain(..)) {
                if !emb.is_empty() {
                    let fisher = EmbeddingService::compute_fisher_params(&emb);
                    fact.embedding = Some(emb);
                    fact.fisher_mean = Some(fisher.mean);
                    fact.fisher_variance = Some(fisher.variance);
                    has_embedding = true;
                }
            }
        }

        for fact in &facts {
            self.db.store_fact(fact)?;
            fact_ids.push(fact.fact_id.clone());
        }

        // Persist context results
        for (fact, ctx_result) in facts.iter().zip(ctx_results.iter()) {
            let fact_ctx = FactContext {
                fact_id: fact.fact_id.clone(),
                profile_id: self.profile_id.clone(),
                contextual_description: ctx_result.description.clone(),
                keywords: Some(ctx_result.keywords.join(", ")),
                generated_by: ctx_result.generated_by.clone(),
                created_at: now_iso(),
            };
            let _ = self.db.store_fact_context(&fact_ctx);
        }

        // Auto-link new facts to recent similar facts (30-day window)
        if has_embedding {
            let recent_facts = self.db.get_recent_facts_by_profile(
                &self.profile_id, 30,
            ).unwrap_or_default();
            let linker = encoding::auto_linker::AutoLinker::new(&self.db);
            for fact in &facts {
                linker.link_new_fact(fact, &self.profile_id, &recent_facts);
            }
        }

        // V3.2: Build graph edges for newly stored facts against recent existing facts
        let t3 = std::time::Instant::now();
        {
            let recent_facts = self.db.get_recent_facts_by_profile(
                &self.profile_id, 7,
            ).unwrap_or_default();
            let new_fact_ids: std::collections::HashSet<&str> =
                facts.iter().map(|f| f.fact_id.as_str()).collect();
            let existing_facts: Vec<_> = recent_facts.into_iter()
                .filter(|f| !new_fact_ids.contains(f.fact_id.as_str()))
                .collect();
            let builder = encoding::graph_builder::GraphBuilder::new(&self.profile_id);
            let edges = builder.build_edges_for_new(&facts, &existing_facts, &new_fact_ids);
            let edge_count = edges.len();
            for edge in &edges {
                let _ = self.db.store_edge(edge);
            }
            debug!("store: graph edges took {:?} ({} edges for {} existing facts)",
                t3.elapsed(), edge_count, existing_facts.len());
            if edge_count > 0 {
                info!("GraphBuilder created {} edges for {} new facts", edge_count, facts.len());
                self.invalidate_edge_cache();
            }
        }

        // V3.2: Temporal validation (contradiction detection)
        if self.config.temporal_validator.enabled {
            let tv = encoding::temporal_validator::TemporalValidator::new(
                &self.db,
                self.config.temporal_validator.clone(),
            );
            for fact in &facts {
                tv.validate_and_invalidate(fact, &self.profile_id);
            }
        }

        // Audit trail
        let audit = ComplianceAuditEntry {
            audit_id: new_id(),
            profile_id: self.profile_id.clone(),
            action: "store".into(),
            target_type: "fact".into(),
            target_id: fact_ids.join(","),
            details: format!("Stored {} facts by {}", fact_ids.len(), agent_id),
            timestamp: now_iso(),
        };
        let _ = self.db.store_audit_entry(&audit);

        let extraction_mode = if use_llm && fact_ids.len() > 1 {
            "llm".into()
        } else {
            "rule".into()
        };

        // Record engagement event for learning
        let _ = self.db.record_engagement(&self.profile_id, "store", 1.0);

        // Emit memory.stored event
        self.emit_event("memory.stored", serde_json::json!({
            "fact_ids": fact_ids,
            "memory_id": memory_id,
            "extraction_mode": extraction_mode,
        }), agent_id);

        debug!("store: total pipeline took {:?}", store_start.elapsed());

        Ok(StoreResult {
            fact_ids,
            has_embedding,
            extraction_mode,
        })
    }

    /// Recall memories by semantic query. Uses full 4-channel retrieval with
    /// optional agentic mode for Mode C.
    ///
    /// Python source: MemoryEngine.recall() in core/engine.py
    pub async fn recall(
        &self,
        query: &str,
        limit: usize,
    ) -> Result<RecallResult> {
        let facts = self.db.get_facts_by_profile(&self.profile_id, 100_000)?;

        if facts.is_empty() {
            return Ok(RecallResult {
                response: RecallResponse {
                    query: query.to_string(),
                    mode: self.config.mode,
                    results: vec![],
                    query_type: "empty".into(),
                    channel_weights: HashMap::new(),
                    total_candidates: 0,
                    retrieval_time_ms: 0.0,
                },
                has_semantic: false,
                retrieval_mode: "empty".into(),
                rounds: vec![],
            });
        }

        // Compute query embedding
        let query_embedding = if self.embedder.is_available() {
            let texts = vec![query.to_string()];
            match self.embedder.embed(&texts).await {
                Ok(mut vecs) if !vecs.is_empty() && !vecs[0].is_empty() => {
                    Some(vecs.remove(0))
                }
                Ok(_) => {
                    warn!("Embedding returned empty result for query");
                    None
                }
                Err(e) => {
                    warn!("Embedding failed: {}", e);
                    None
                }
            }
        } else {
            None
        };

        let has_semantic = query_embedding.is_some();
        let base_weights = self.config.channel_weights.as_map();

        let t0 = std::time::Instant::now();

        // Mode C + LLM: agentic retrieval
        let use_agentic = matches!(self.config.mode, Mode::C)
            && self.llm.is_some()
            && self.config.retrieval.agentic_max_rounds > 0;

        if use_agentic {
            let llm = self.llm.as_ref().unwrap();
            let agentic = AgenticRetriever::default_threshold();
            let (agentic_results, rounds) = agentic.retrieve(
                query,
                &facts,
                &self.config.retrieval,
                &base_weights,
                query_embedding.as_deref(),
                self.config.math.fisher_temperature,
                &self.config.math.fisher_mode,
                llm,
                limit,
            ).await;

            // Increment access counts + Fisher Bayesian variance update (v3.3.17)
            let q_fisher_var = query_embedding.as_ref().map(|qe| {
                EmbeddingService::compute_fisher_params(qe).variance
            });
            for (fact, _) in &agentic_results {
                if let Some(ref q_var) = q_fisher_var {
                    if let Some(ref f_var) = fact.fisher_variance {
                        if f_var.len() == q_var.len() && fact.access_count >= 3 {
                            let new_var: Vec<f32> = f_var.iter().zip(q_var.iter()).map(|(&fv, &qv)| {
                                let fv = (fv as f64).max(0.05);
                                let qv = (qv as f64).max(0.05);
                                let nv = 1.0 / (1.0 / fv + 1.0 / qv);
                                nv.clamp(0.05, 2.0) as f32
                            }).collect();
                            let _ = self.db.increment_access_and_update_fisher(&fact.fact_id, &new_var);
                            continue;
                        }
                    }
                }
                let _ = self.db.increment_access_count(&fact.fact_id);
            }

            // Record implicit feedback from agentic results
            let temp_results: Vec<RetrievalResult> = agentic_results.iter()
                .map(|(fact, score)| RetrievalResult {
                    fact: fact.clone(),
                    score: *score,
                    confidence: fact.confidence,
                    trust_score: 0.5,
                    channel_scores: HashMap::new(),
                    evidence_chain: vec![],
                })
                .collect();
            self.record_implicit_feedback(query, &temp_results);

            // Convert to RecallResponse format
            let results: Vec<RetrievalResult> = agentic_results
                .into_iter()
                .map(|(fact, score)| RetrievalResult {
                    confidence: fact.confidence,
                    trust_score: 0.5,
                    evidence_chain: vec![],
                    channel_scores: HashMap::new(),
                    score,
                    fact,
                })
                .collect();

            let result_count = results.len();

            // Emit memory.recalled event
            self.emit_event("memory.recalled", serde_json::json!({
                "query": query,
                "result_count": result_count,
                "retrieval_mode": "agentic",
            }), "engine");

            Ok(RecallResult {
                response: RecallResponse {
                    query: query.to_string(),
                    mode: self.config.mode,
                    results,
                    query_type: "agentic".into(),
                    channel_weights: base_weights,
                    total_candidates: 0,
                    retrieval_time_ms: t0.elapsed().as_secs_f64() * 1000.0,
                },
                has_semantic,
                retrieval_mode: "agentic".into(),
                rounds,
            })
        } else {
            // V3.3.9: Use cached adjacency graph for spreading activation
            self.ensure_graph_cache();
            let cache = self.edge_cache.borrow();
            let graph_ref = cache.as_ref().map(|c| &c.graph);

            // Standard 6-channel retrieval
            let mut response = retrieval::engine::recall(
                query,
                &facts,
                &self.config.retrieval,
                &base_weights,
                query_embedding.as_deref(),
                self.config.math.fisher_temperature,
                &self.config.math.fisher_mode,
                None,
                graph_ref,
            );

            // v3.3.19: Heuristic query decomposition for Mode A (no LLM needed).
            // Generates entity+action sub-queries and merges higher-scoring results.
            if self.config.retrieval.agentic_max_rounds > 0 && self.llm.is_none() {
                let sub_queries = AgenticRetriever::heuristic_expand(query);
                if !sub_queries.is_empty() {
                    let mut pool: HashMap<String, RetrievalResult> = response.results
                        .drain(..)
                        .map(|r| (r.fact.fact_id.clone(), r))
                        .collect();

                    for sq in &sub_queries {
                        let sub_resp = retrieval::engine::recall(
                            sq, &facts, &self.config.retrieval, &base_weights,
                            query_embedding.as_deref(),
                            self.config.math.fisher_temperature,
                            &self.config.math.fisher_mode,
                            None, graph_ref,
                        );
                        for r in sub_resp.results {
                            let fid = r.fact.fact_id.clone();
                            if pool.get(&fid).map_or(true, |existing| r.score > existing.score) {
                                pool.insert(fid, r);
                            }
                        }
                    }

                    let mut merged: Vec<RetrievalResult> = pool.into_values().collect();
                    merged.sort_by(|a, b| b.score.partial_cmp(&a.score).unwrap_or(std::cmp::Ordering::Equal));
                    merged.truncate(limit);
                    response.results = merged;
                    response.query_type = "heuristic_agentic".into();
                }
            }

            // Increment access counts + Fisher Bayesian variance update (v3.3.17)
            let q_fisher_var = query_embedding.as_ref().map(|qe| {
                EmbeddingService::compute_fisher_params(qe).variance
            });
            for r in &response.results {
                if let Some(ref q_var) = q_fisher_var {
                    if let Some(ref f_var) = r.fact.fisher_variance {
                        if f_var.len() == q_var.len() && r.fact.access_count >= 3 {
                            let new_var: Vec<f32> = f_var.iter().zip(q_var.iter()).map(|(&fv, &qv)| {
                                let fv = (fv as f64).max(0.05);
                                let qv = (qv as f64).max(0.05);
                                let nv = 1.0 / (1.0 / fv + 1.0 / qv);
                                nv.clamp(0.05, 2.0) as f32
                            }).collect();
                            let _ = self.db.increment_access_and_update_fisher(&r.fact.fact_id, &new_var);
                            continue;
                        }
                    }
                }
                let _ = self.db.increment_access_count(&r.fact.fact_id);
            }
            self.record_implicit_feedback(query, &response.results);

            // Emit memory.recalled event
            self.emit_event("memory.recalled", serde_json::json!({
                "query": query,
                "result_count": response.results.len(),
                "retrieval_mode": "standard",
            }), "engine");

            Ok(RecallResult {
                response,
                has_semantic,
                retrieval_mode: "standard".into(),
                rounds: vec![],
            })
        }
    }

    /// Record implicit learning signals from a recall operation.
    ///
    /// Python source: _cli_record_signals() in cli/commands.py,
    /// and inline signal recording in core/engine.py recall()
    ///
    /// Records:
    ///   - "recall_hit" for the top result
    ///   - "co_retrieval" for pairs of top-5 results (strengthens connections)
    fn record_implicit_feedback(&self, query: &str, results: &[RetrievalResult]) {
        if results.is_empty() {
            return;
        }

        let now = now_iso();
        let pid = &self.profile_id;

        // Record "recall_hit" for top result
        let top = &results[0];
        let _ = self.db.store_feedback_record(&FeedbackRecord {
            feedback_id: new_id(),
            profile_id: pid.clone(),
            query: query.to_string(),
            fact_id: top.fact.fact_id.clone(),
            feedback_type: "recall_hit".into(),
            dwell_time_ms: 0,
            timestamp: now.clone(),
        });

        // Record "co_retrieval" for top-5 pairs
        let top_n = results.len().min(5);
        for i in 0..top_n {
            for j in (i + 1)..top_n {
                let _ = self.db.store_feedback_record(&FeedbackRecord {
                    feedback_id: new_id(),
                    profile_id: pid.clone(),
                    query: query.to_string(),
                    fact_id: format!("{}:{}", results[i].fact.fact_id, results[j].fact.fact_id),
                    feedback_type: "co_retrieval".into(),
                    dwell_time_ms: 0,
                    timestamp: now.clone(),
                });
            }
        }

        // Record winning channel as a behavioral pattern
        if !top.channel_scores.is_empty() {
            if let Some((winning_channel, _score)) = top
                .channel_scores
                .iter()
                .max_by(|a, b| a.1.partial_cmp(b.1).unwrap_or(std::cmp::Ordering::Equal))
            {
                let pattern_type = "winning_channel";
                let pattern_key = winning_channel.clone();

                // Upsert: increment if exists, create if not
                let pattern = match self
                    .db
                    .get_behavioral_pattern_by_key(pid, pattern_type, &pattern_key)
                {
                    Ok(Some(existing)) => BehavioralTracker::increment_pattern(&existing),
                    _ => BehavioralTracker::create_pattern(pid, pattern_type, &pattern_key),
                };
                let _ = self.db.store_behavioral_pattern(&pattern);
            }
        }

        // Learning subsystem: record signals to new learning tables
        let ls = learning::signals::LearningSignals::new(&self.db);

        // Record implicit feedback via FeedbackCollector
        let fc = learning::feedback::FeedbackCollector::new(&self.db);
        let returned_ids: Vec<String> = results.iter().map(|r| r.fact.fact_id.clone()).collect();
        let _ = fc.record_implicit(pid, query, &returned_ids, &[]);

        // Record co-retrieval edges for top-5
        let top_ids: Vec<&str> = results.iter().take(5).map(|r| r.fact.fact_id.as_str()).collect();
        let _ = ls.record_co_retrieval(pid, &top_ids);

        // Credit winning channel via learning signals
        if let Some((winning_channel, _)) = top
            .channel_scores
            .iter()
            .max_by(|a, b| a.1.partial_cmp(b.1).unwrap_or(std::cmp::Ordering::Equal))
        {
            let _ = ls.credit_channel(pid, "general", winning_channel, true);
        }

        // Record engagement event
        let _ = self.db.record_engagement(pid, "recall", 1.0);
    }

    /// Delete a fact by ID. Emits a `memory.deleted` event and logs an audit entry.
    ///
    /// Returns true if the fact was found and deleted, false if not found.
    pub fn delete(&self, fact_id: &str, agent_id: &str) -> Result<bool> {
        let deleted = self.db.delete_fact(fact_id)?;

        if deleted {
            let audit = ComplianceAuditEntry {
                audit_id: new_id(),
                profile_id: self.profile_id.clone(),
                action: "delete".into(),
                target_type: "fact".into(),
                target_id: fact_id.to_string(),
                details: format!("Deleted by {}", agent_id),
                timestamp: now_iso(),
            };
            let _ = self.db.store_audit_entry(&audit);

            self.emit_event("memory.deleted", serde_json::json!({
                "fact_id": fact_id,
            }), agent_id);
        }

        Ok(deleted)
    }

    /// Update a fact's content by ID. Emits a `memory.updated` event and logs an audit entry.
    ///
    /// Returns true if the fact was found and updated, false if not found.
    pub fn update(&self, fact_id: &str, content: &str, agent_id: &str) -> Result<bool> {
        let updated = self.db.update_fact_content(fact_id, content)?;

        if updated {
            let audit = ComplianceAuditEntry {
                audit_id: new_id(),
                profile_id: self.profile_id.clone(),
                action: "update".into(),
                target_type: "fact".into(),
                target_id: fact_id.to_string(),
                details: format!("Updated by {}", agent_id),
                timestamp: now_iso(),
            };
            let _ = self.db.store_audit_entry(&audit);

            self.emit_event("memory.updated", serde_json::json!({
                "fact_id": fact_id,
            }), agent_id);
        }

        Ok(updated)
    }

    /// Full-text search via FTS5. Emits a `search.executed` event.
    pub fn search(&self, query: &str, limit: i64) -> Result<Vec<AtomicFact>> {
        let facts = self.db.search_fts(query, limit)?;

        self.emit_event("search.executed", serde_json::json!({
            "query": query,
            "result_count": facts.len(),
        }), "engine");

        Ok(facts)
    }

    /// Switch the active profile. Emits a `system.profile_switched` event.
    pub fn switch_profile(&mut self, new_profile: &str) -> String {
        let old = std::mem::replace(&mut self.profile_id, new_profile.to_string());
        self.emit_event("system.profile_switched", serde_json::json!({
            "previous_profile": old,
            "current_profile": new_profile,
        }), "engine");
        old
    }

    /// Switch operating mode. Emits a `system.mode_changed` event.
    pub fn switch_mode(&mut self, new_mode: Mode) -> Mode {
        let old = self.config.mode;
        self.config.mode = new_mode;
        self.emit_event("system.mode_changed", serde_json::json!({
            "previous_mode": old.as_str(),
            "current_mode": new_mode.as_str(),
        }), "engine");
        old
    }

    /// Evaluate content for auto-capture worthiness.
    ///
    /// Python source: AutoCapture.evaluate() in hooks/auto_capture.py
    ///
    /// Returns (should_capture, category, confidence).
    pub fn evaluate_content(content: &str) -> (bool, &'static str, f64) {
        let trimmed = content.trim();
        if trimmed.len() < 20 {
            return (false, "none", 0.0);
        }

        let lower = trimmed.to_lowercase();

        // Check for filler
        let filler = ["ok", "sure", "thanks", "hello", "hi ", "hey ", "yes", "no",
                       "got it", "alright", "fine", "cool", "nice"];
        if filler.iter().any(|f| lower.starts_with(f) && lower.len() < 30) {
            return (false, "none", 0.0);
        }

        let decision_markers = ["decided", "chose", "going with", "will use",
                                 "switched to", "migrated to", "settled on", "picked"];
        if decision_markers.iter().any(|m| lower.contains(m)) {
            return (true, "decision", 0.85);
        }

        let bug_markers = ["bug", "fix", "error", "crash", "issue", "broken",
                           "failed", "regression", "workaround"];
        if bug_markers.iter().any(|m| lower.contains(m)) {
            return (true, "bug", 0.8);
        }

        let pref_markers = ["prefer", "like using", "better than", "always use",
                            "my favorite", "recommend", "go-to"];
        if pref_markers.iter().any(|m| lower.contains(m)) {
            return (true, "preference", 0.75);
        }

        let pattern_markers = ["pattern", "convention", "standard", "rule",
                               "guideline", "best practice", "approach"];
        if pattern_markers.iter().any(|m| lower.contains(m)) {
            return (true, "pattern", 0.7);
        }

        // Default: capture as observation with moderate confidence
        (true, "observation", 0.5)
    }

    /// Compute embedding for a single text. Returns None if embedder unavailable.
    pub async fn embed_one(
        &self,
        text: &str,
    ) -> Option<(Vec<f32>, Vec<f32>, Vec<f32>)> {
        if !self.embedder.is_available() {
            return None;
        }
        let texts = vec![text.to_string()];
        match self.embedder.embed(&texts).await {
            Ok(mut vecs) if !vecs.is_empty() && !vecs[0].is_empty() => {
                let emb = vecs.remove(0);
                let fisher = EmbeddingService::compute_fisher_params(&emb);
                Some((emb, fisher.mean, fisher.variance))
            }
            _ => None,
        }
    }
}
