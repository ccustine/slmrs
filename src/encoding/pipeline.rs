//! Encoding pipeline - the main 11-step pipeline orchestrator.
//!
//! Python source: core/engine.py -> MemoryEngine.store() method
//!
//! The Python version lives in the engine's store() method rather than a
//! separate pipeline module. The Rust port extracts it for clarity.
//!
//! Pipeline steps (matching Python's store flow):
//!  1. Entropy gate       -> EntropyGate.should_pass()
//!  2. Fact extraction    -> FactExtractor.extract_facts()
//!  3-4. Entity resolution -> EntityResolver.resolve()
//!  5. Type routing       -> TypeRouter.classify()
//!  6. Temporal parsing   -> TemporalParser.parse()
//!  7. Emotional tagging  -> emotional.tag_emotion()
//!  8. Signal inference   -> signal_inference.infer_signal()
//!  9. Consolidation      -> MemoryConsolidator.consolidate()
//!  10. Graph building    -> GraphBuilder.build_edges()
//!  11. Importance re-scoring -> emotional.emotional_importance_boost()
//!
//! Python also runs: ObservationBuilder, SceneBuilder, ANN index update,
//! ProvenanceTracker, TrustScorer signal - these are not yet wired here.

use crate::config::EncodingConfig;
use crate::models::{AtomicFact, FactType, GraphEdge, new_id};

use super::consolidator;
use super::emotional;
use super::entropy_gate::EntropyGate;
use super::entity_resolver::EntityResolver;
use super::fact_extractor::FactExtractor;
use super::graph_builder::GraphBuilder;
use super::signal_inference;
use super::temporal_parser::TemporalParser;
use super::type_router;

/// Result of running the encoding pipeline.
#[derive(Debug)]
pub struct EncodingResult {
    /// Extracted and enriched atomic facts.
    pub facts: Vec<AtomicFact>,
    /// Knowledge graph edges between facts.
    pub edges: Vec<GraphEdge>,
    /// Entity resolver with all resolved entities and aliases.
    pub entity_resolver: EntityResolver,
}

/// Run the full encoding pipeline on conversation turns.
///
/// This is the main entry point for encoding raw text into structured
/// memory. Implements Mode A (rule-based, zero LLM) processing.
pub fn encode(
    turns: &[String],
    config: &EncodingConfig,
    session_id: &str,
    session_date: Option<&str>,
    profile_id: &str,
    speaker_a: &str,
    speaker_b: &str,
    existing_facts: &[AtomicFact],
) -> EncodingResult {
    // Step 1: Entropy gate - filter low-information turns
    let gate = EntropyGate::new(config.entropy_threshold);
    let filtered_turns: Vec<String> = turns
        .iter()
        .filter(|t| gate.should_pass(t))
        .cloned()
        .collect();

    if filtered_turns.is_empty() {
        return EncodingResult {
            facts: vec![],
            edges: vec![],
            entity_resolver: EntityResolver::default(),
        };
    }

    // Step 2: Fact extraction (Mode A rule-based)
    let extractor = FactExtractor::new(config.clone());
    let mut facts = extractor.extract_facts(&filtered_turns, session_id, session_date);

    // Step 2b: Verbatim content storage (v3.3.11 + v3.3.21 quality filter)
    // Store raw input as EPISODIC fact alongside extracted facts so BM25/semantic
    // search can always find the original text. Filter: >= 40 chars, >= 8 words.
    let combined = filtered_turns.join(" ");
    let trimmed = combined.trim();
    let word_count = trimmed.split_whitespace().count();
    if trimmed.len() >= 40 && word_count >= 8 {
        let extracted_lower: std::collections::HashSet<String> = facts.iter()
            .map(|f| f.content.trim().to_lowercase())
            .collect();
        if !extracted_lower.contains(&trimmed.to_lowercase()) {
            facts.push(AtomicFact {
                fact_id: new_id(),
                content: trimmed.to_string(),
                fact_type: FactType::Episodic,
                entities: vec![],
                session_id: session_id.to_string(),
                observation_date: Some(session_date.unwrap_or("").to_string()),
                confidence: 0.9,
                importance: 0.5,
                ..AtomicFact::default()
            });
        }
    }

    // Step 3-4: Entity resolution
    let mut resolver = EntityResolver::new(config.entity_similarity_threshold);
    resolver.create_speaker_entities(speaker_a, speaker_b);

    for fact in &mut facts {
        let resolution = resolver.resolve(&fact.entities);
        fact.canonical_entities = fact
            .entities
            .iter()
            .filter_map(|e| resolution.get(e).cloned())
            .collect();
        fact.profile_id = profile_id.to_string();
    }

    // Step 5: Type routing (keyword classification - Mode A only)
    // Note: Mode B/C uses LLM extraction which sets fact_type directly.
    // This keyword reclassification is only appropriate for Mode A rule-based facts.
    // The MemoryEngine.store() path in engine.rs does NOT call this pipeline for
    // Mode B/C, so LLM-assigned types are preserved.
    facts = type_router::route_facts(facts);

    // Step 6: Temporal parsing
    let temporal = TemporalParser::new(session_date);
    for fact in &mut facts {
        temporal.enrich_fact(fact, session_date);
    }

    // Step 7: Emotional tagging
    for fact in &mut facts {
        let tag = emotional::tag_emotion(&fact.content);
        fact.emotional_valence = tag.valence;
        fact.emotional_arousal = tag.arousal;
    }

    // Step 8: Signal inference
    for fact in &mut facts {
        fact.signal_type = signal_inference::infer_signal(&fact.content);
    }

    // Step 9: Consolidation against existing facts
    let mut final_facts = Vec::new();
    for fact in facts {
        let result = consolidator::consolidate(&fact, existing_facts);
        match result.action {
            crate::models::ConsolidationActionType::Add => {
                final_facts.push(fact);
            }
            crate::models::ConsolidationActionType::Update => {
                // In a full implementation, this would update the existing fact in DB.
                // For now, we keep the new fact as it contains updated info.
                final_facts.push(fact);
            }
            crate::models::ConsolidationActionType::Supersede => {
                final_facts.push(fact);
            }
            crate::models::ConsolidationActionType::Noop => {
                // Duplicate - skip
            }
        }
    }

    // Step 10: Graph building
    let graph_builder = GraphBuilder::new(profile_id);
    let edges = graph_builder.build_edges(&final_facts);

    // Step 11: Importance re-scoring with emotional boost
    for fact in &mut final_facts {
        let tag = emotional::EmotionalTag {
            valence: fact.emotional_valence,
            arousal: fact.emotional_arousal,
        };
        let boost = emotional::emotional_importance_boost(&tag);
        fact.importance = (fact.importance + boost).min(1.0);
    }

    // Step 12: Initialize Langevin positions (Strategy A - near origin)
    for fact in &mut final_facts {
        fact.langevin_position = Some(
            crate::math::langevin::LangevinDynamics::init_langevin_position(8)
                .iter().map(|&x| x as f32).collect()
        );
    }

    EncodingResult {
        facts: final_facts,
        edges,
        entity_resolver: resolver,
    }
}
