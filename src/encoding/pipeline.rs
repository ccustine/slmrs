//! Encoding pipeline - the main 11-step pipeline orchestrator.
//!
//! Chains all encoding steps together:
//! 1. Entropy gate (filter low-info content)
//! 2. Fact extraction (rule-based, Mode A)
//! 3. Entity extraction (regex heuristics)
//! 4. Entity resolution (Jaro-Winkler matching)
//! 5. Type routing (keyword classification)
//! 6. Temporal parsing (3-date model)
//! 7. Emotional tagging (VADER sentiment)
//! 8. Signal inference (6 signal types)
//! 9. Consolidation (dedup/update/supersede)
//! 10. Graph building (entity, temporal, causal edges)
//! 11. Importance re-scoring (emotional boost)

use crate::config::EncodingConfig;
use crate::models::{AtomicFact, GraphEdge};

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

    // Step 5: Type routing (keyword classification)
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

    EncodingResult {
        facts: final_facts,
        edges,
        entity_resolver: resolver,
    }
}
