//! Retrieval orchestrator - 6-channel search pipeline.
//!
//! Python source: retrieval/engine.py
//!
//! recall() fn -> class RetrievalEngine.recall() (retrieval/engine.py)
//!
//! Pipeline (matching Python):
//!   1. Query strategy classification (factual/temporal/opinion/multi_hop/aggregation)
//!   2. Run 6 channels: semantic, BM25, entity_graph, temporal, spreading_activation, hopfield
//!   3. Weighted RRF fusion (Reciprocal Rank Fusion)
//!   4. Bridge discovery for multi-hop queries
//!   5. Return RecallResponse with ranked results
//!
//! Python also runs: scene expansion, cross-encoder reranking, adaptive
//! ML-based reranking (Phase 3), agentic multi-round retrieval (Mode C).

use std::collections::HashMap;

use crate::config::RetrievalConfig;
use crate::models::{AtomicFact, Mode, RecallResponse, RetrievalResult};
use crate::math::hopfield::HopfieldConfig;
use crate::retrieval::bm25_channel::Bm25Channel;
use crate::retrieval::bridge_discovery::BridgeDiscovery;
use crate::retrieval::entity_channel::EntityGraphChannel;
use crate::retrieval::fusion::{weighted_rrf, FusionResult};
use crate::retrieval::hopfield_channel::HopfieldChannel;
use crate::retrieval::reranker::Reranker;
use crate::retrieval::semantic_channel::SemanticChannel;
use crate::retrieval::spreading_activation::{
    SpreadingActivationChannel, SpreadingActivationConfig, UnifiedGraph,
};
use crate::retrieval::strategy::{QueryStrategy, QueryStrategyClassifier};
use crate::retrieval::temporal_channel::TemporalChannel;

// ---------------------------------------------------------------------------
// RetrievalEngine
// ---------------------------------------------------------------------------

/// Full retrieval pipeline: strategy -> channels -> RRF -> rerank.
///
/// This is a standalone engine that takes pre-loaded facts and config.
/// It does not hold a database reference - callers load facts before calling.
/// Convenience wrapper returning (fact, score) tuples.
///
/// Python source: RetrievalEngine.recall_facts() in retrieval/engine.py
///
/// Used by AgenticRetriever for round-2 re-retrieval without recursion.
pub fn recall_facts(
    query: &str,
    facts: &[AtomicFact],
    config: &RetrievalConfig,
    base_weights: &HashMap<String, f64>,
    query_embedding: Option<&[f32]>,
    fisher_temperature: f64,
    fisher_mode: &str,
) -> Vec<(AtomicFact, f64)> {
    let response = recall(query, facts, config, base_weights, query_embedding, fisher_temperature, fisher_mode, None, None);
    response.results.into_iter().map(|r| (r.fact, r.score)).collect()
}

pub fn recall(
    query: &str,
    facts: &[AtomicFact],
    config: &RetrievalConfig,
    base_weights: &HashMap<String, f64>,
    query_embedding: Option<&[f32]>,
    fisher_temperature: f64,
    fisher_mode: &str,
    reranker: Option<&dyn Reranker>,
    unified_graph: Option<&UnifiedGraph>,
) -> RecallResponse {
    let t0 = std::time::Instant::now();

    // 1. Classify query, get adaptive weights
    let classifier = QueryStrategyClassifier::new();
    let strat = classifier.classify(query, base_weights);

    let effective_limit = if strat.query_type == "aggregation" { 50 } else { config.top_k };

    // 2. Run 4 channels
    let disabled: std::collections::HashSet<&str> = config
        .disabled_channels
        .iter()
        .map(|s| s.as_str())
        .collect();
    let mut ch_results: HashMap<String, Vec<(String, f64)>> = HashMap::new();

    // Semantic channel
    if !disabled.contains("semantic") {
        if let Some(q_emb) = query_embedding {
            let semantic = SemanticChannel::new(fisher_temperature, fisher_mode);
            let r = semantic.search(q_emb, facts, config.semantic_top_k);
            if !r.is_empty() {
                ch_results.insert("semantic".into(), r);
            }
        }
    }

    // BM25 channel
    if !disabled.contains("bm25") {
        let mut bm25 = Bm25Channel::new();
        bm25.build_from_facts(facts);
        let r = bm25.search(query, config.bm25_top_k);
        if !r.is_empty() {
            ch_results.insert("bm25".into(), r);
        }
    }

    // Entity graph channel
    if !disabled.contains("entity_graph") {
        let entity = EntityGraphChannel::new(
            config.spreading_activation_decay,
            config.spreading_activation_threshold,
            config.entity_graph_max_hops,
        );
        let r = entity.search(query, facts, config.bm25_top_k);
        if !r.is_empty() {
            ch_results.insert("entity_graph".into(), r);
        }
    }

    // Temporal channel
    if !disabled.contains("temporal") {
        let temporal = TemporalChannel::new();
        let r = temporal.search(query, facts, config.bm25_top_k);
        if !r.is_empty() {
            ch_results.insert("temporal".into(), r);
        }
    }

    // V3.2: Spreading activation channel (5th channel)
    // V3.3.9: Uses pre-built UnifiedGraph (adjacency cache) instead of rebuilding per recall.
    if !disabled.contains("spreading_activation") {
        if let Some(graph) = unified_graph {
            if !graph.is_empty() {
                let seeds: Vec<(String, f64)> = ch_results
                    .get("semantic")
                    .cloned()
                    .unwrap_or_default();

                if !seeds.is_empty() {
                    let sa_channel = SpreadingActivationChannel::new(
                        SpreadingActivationConfig::default(),
                    );
                    let r = sa_channel.search(&seeds, graph, config.bm25_top_k);
                    if !r.is_empty() {
                        ch_results.insert("spreading_activation".into(), r);
                    }
                }
            }
        }
    }

    // V3.3: Hopfield channel (6th channel)
    if !disabled.contains("hopfield") {
        if let Some(q_emb) = query_embedding {
            let emb_dim = q_emb.len();
            let hopfield = HopfieldChannel::new(HopfieldConfig {
                dimension: emb_dim,
                ..Default::default()
            });
            let r = hopfield.search(q_emb, facts, config.semantic_top_k);
            if !r.is_empty() {
                ch_results.insert("hopfield".into(), r);
            }
        }
    }

    let total: i32 = ch_results.values().map(|v| v.len() as i32).sum();

    // 3. Single-pass RRF fusion
    let mut fused = weighted_rrf(&ch_results, &strat.weights, config.rrf_k, 1000);

    // Bridge discovery for multi-hop queries
    if strat.query_type == "multi_hop" && fused.len() >= 2 {
        let bridge = BridgeDiscovery::new();
        let seed_ids: Vec<String> = fused.iter().take(10).map(|fr| fr.fact_id.clone()).collect();
        let bridges = bridge.discover(&seed_ids, facts, 10);
        for (fid, score) in bridges {
            if !fused.iter().any(|fr| fr.fact_id == fid) {
                fused.push(FusionResult {
                    fact_id: fid,
                    fused_score: score * 0.8,
                    channel_ranks: HashMap::new(),
                    channel_scores: HashMap::new(),
                });
            }
        }
    }

    // 4. Build fact lookup
    let fact_map: HashMap<&str, &AtomicFact> = facts
        .iter()
        .map(|f| (f.fact_id.as_str(), f))
        .collect();

    // 4b. Cross-encoder reranking (if available and enabled)
    if let Some(re) = reranker {
        if re.is_available() && config.use_cross_encoder {
            let candidates: Vec<(AtomicFact, f64)> = fused.iter()
                .filter_map(|fr| {
                    fact_map.get(fr.fact_id.as_str()).map(|&f| (f.clone(), fr.fused_score))
                })
                .collect();

            let reranked = re.rerank(query, &candidates, effective_limit);

            // Rebuild fused with reranked scores
            fused = reranked.iter().map(|(fact, score)| {
                FusionResult {
                    fact_id: fact.fact_id.clone(),
                    fused_score: *score,
                    channel_ranks: HashMap::new(),
                    channel_scores: HashMap::new(),
                }
            }).collect();
        }
    }

    // 5. Build results (top effective_limit)
    let results = build_results(
        &fused[..fused.len().min(effective_limit)],
        &fact_map,
        &strat,
    );

    let ms = t0.elapsed().as_secs_f64() * 1000.0;

    RecallResponse {
        query: query.to_string(),
        mode: Mode::A,
        results,
        query_type: strat.query_type,
        channel_weights: strat.weights,
        total_candidates: total,
        retrieval_time_ms: ms,
    }
}

// ---------------------------------------------------------------------------
// Result building
// ---------------------------------------------------------------------------

fn build_results(
    fused: &[FusionResult],
    fact_map: &HashMap<&str, &AtomicFact>,
    _strat: &QueryStrategy,
) -> Vec<RetrievalResult> {
    let now = chrono::Utc::now();
    let mut results = Vec::new();

    for fr in fused {
        let fact = match fact_map.get(fr.fact_id.as_str()) {
            Some(f) => *f,
            None => continue,
        };

        // Evidence chain
        let mut evidence: Vec<String> = Vec::new();
        let mut ranked_channels: Vec<(&String, &usize)> = fr.channel_ranks.iter().collect();
        ranked_channels.sort_by_key(|(_, rank)| **rank);
        for (ch, rank) in ranked_channels {
            if *rank < 1000 {
                let score = fr.channel_scores.get(ch).copied().unwrap_or(0.0);
                evidence.push(format!("{}(rank={}, score={:.4})", ch, rank, score));
            }
        }

        // Recency boost: recent facts get up to 1.1x, old facts 0.9x
        let mut age_days = 0.0_f64;
        if !fact.created_at.is_empty() {
            if let Ok(created) = chrono::DateTime::parse_from_rfc3339(&fact.created_at) {
                age_days = (now - created.with_timezone(&chrono::Utc))
                    .num_seconds()
                    .max(0) as f64
                    / 86400.0;
            }
        }
        let recency = (1.0 - age_days / 365.0).max(0.1);
        let recency_boost = 1.0 + 0.2 * (recency - 0.5);

        // Content quality: penalize short/low-info facts
        let content_len = fact.content.trim().len();
        let quality = if content_len < 25 {
            0.1
        } else if content_len < 50 {
            0.5
        } else if content_len < 80 {
            0.8
        } else {
            1.0
        };

        let boosted_score = fr.fused_score * recency_boost * quality;
        let confidence = (boosted_score * 10.0).min(1.0) * fact.confidence;

        results.push(RetrievalResult {
            fact: fact.clone(),
            score: boosted_score,
            channel_scores: fr.channel_scores.clone(),
            confidence,
            evidence_chain: evidence,
            trust_score: 0.5,
        });
    }

    results
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::RetrievalConfig;
    use crate::config::ChannelWeights;

    fn make_fact(id: &str, content: &str) -> AtomicFact {
        AtomicFact {
            fact_id: id.into(),
            content: content.into(),
            profile_id: "default".into(),
            memory_id: String::new(),
            fact_type: crate::models::FactType::Semantic,
            entities: Vec::new(),
            canonical_entities: Vec::new(),
            observation_date: None,
            referenced_date: None,
            interval_start: None,
            interval_end: None,
            confidence: 1.0,
            importance: 0.5,
            evidence_count: 1,
            access_count: 0,
            source_turn_ids: Vec::new(),
            session_id: String::new(),
            embedding: None,
            fisher_mean: None,
            fisher_variance: None,
            lifecycle: crate::models::MemoryLifecycle::Active,
            langevin_position: None,
            emotional_valence: 0.0,
            emotional_arousal: 0.0,
            signal_type: crate::models::SignalType::Factual,
            created_at: crate::models::now_iso(),
        }
    }

    #[test]
    fn test_recall_empty_facts() {
        let config = RetrievalConfig::default();
        let weights = ChannelWeights::default().as_map();
        let response = recall("test query", &[], &config, &weights, None, 15.0, "simplified", None, None);
        assert!(response.results.is_empty());
        assert_eq!(response.total_candidates, 0);
    }

    #[test]
    fn test_recall_with_bm25() {
        let config = RetrievalConfig::default();
        let weights = ChannelWeights::default().as_map();
        let facts = vec![
            make_fact("f1", "Alice loves chocolate cake and baking on weekends"),
            make_fact("f2", "Bob prefers vanilla ice cream for dessert every day"),
            make_fact("f3", "Alice and Bob went to the park together last weekend"),
        ];
        let response = recall("Alice chocolate", &facts, &config, &weights, None, 15.0, "simplified", None, None);
        assert!(!response.results.is_empty());
    }
}
