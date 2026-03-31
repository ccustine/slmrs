//! LLM-based fact extraction for Mode B (Ollama) and Mode C (cloud).
//!
//! Python source: encoding/fact_extractor.py -> _extract_llm(), _parse_llm_response(),
//!                _item_to_fact()
//!
//! Uses the LLM backbone to extract structured atomic facts from conversation text.
//! Same prompt and JSON schema for both Mode B and Mode C - they differ only in
//! which LLM provider is used.
//!
//! Falls back to Mode A (rule-based) extraction if the LLM call fails or returns
//! no results.

use regex::Regex;
use std::sync::LazyLock;
use serde::Deserialize;
use tracing::{debug, info, warn};

use crate::llm::LlmBackbone;
use crate::models::{AtomicFact, FactType, MemoryLifecycle, new_id, now_iso};

use super::fact_extractor::{extract_entities, is_filler, signal_from_fact_type};

/// Hard cap on facts per LLM response chunk.
const MAX_FACTS_PER_CHUNK: usize = 10;

/// SYNC: must match _SYSTEM_PROMPT in Python encoding/fact_extractor.py
const SYSTEM_PROMPT: &str = "\
You are a precise fact extraction engine for a memory system.
Given conversation turns, extract 2-5 atomic facts. Rules:
1. Use EXPLICIT NAMES - never pronouns (he/she/they/it). Every fact \
must name the subject explicitly.
2. Each fact must be a COMPLETE, STANDALONE statement understandable \
without the original conversation.
3. Convert ALL relative time to ABSOLUTE dates when possible. \
'Yesterday' with session date 2024-01-15 becomes '2024-01-14'. \
'Next month' becomes the actual month and year.
4. Resolve ALL coreferences. 'He went there' must become \
'[Person name] went to [Place name]'.
5. Extract relationships between people when mentioned.
6. Extract preferences, opinions, and experiences as SEPARATE facts.
7. Skip greetings, filler, social pleasantries, and confirmations.
8. For opinions, include a confidence between 0.0-1.0.

Classify each fact:
- episodic: personal event or experience (visited, attended, did)
- semantic: objective fact about the world (jobs, locations, relations)
- opinion: subjective belief or preference (likes, thinks, prefers)
- temporal: time-bound fact with dates or deadlines

Respond ONLY with a JSON array. Example:
[{\"text\":\"Alice works at Google as a software engineer\",\
\"fact_type\":\"semantic\",\"entities\":[\"Alice\",\"Google\"],\
\"referenced_date\":null,\"importance\":7,\"confidence\":0.95},\
{\"text\":\"Alice prefers Python over Java\",\
\"fact_type\":\"opinion\",\"entities\":[\"Alice\"],\
\"referenced_date\":null,\"importance\":5,\"confidence\":0.8}]";

/// Regex to extract a JSON array from potentially wrapped LLM output.
static JSON_ARRAY_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"(?s)\[.*\]").unwrap()
});

/// Raw JSON item from LLM response.
#[derive(Debug, Deserialize)]
struct LlmFactItem {
    text: Option<String>,
    fact_type: Option<String>,
    #[serde(alias = "type")]
    type_alt: Option<String>,
    entities: Option<serde_json::Value>,
    referenced_date: Option<serde_json::Value>,
    #[serde(alias = "date")]
    date_alt: Option<serde_json::Value>,
    interval_start: Option<String>,
    interval_end: Option<String>,
    importance: Option<serde_json::Value>,
    confidence: Option<serde_json::Value>,
}

/// Extract facts from conversation text using an LLM.
///
/// Returns extracted facts, or empty vec on failure (caller should fall back to Mode A).
pub async fn extract_with_llm(
    llm: &LlmBackbone,
    turns: &[String],
    session_id: &str,
    session_date: Option<&str>,
    speaker_a: &str,
    speaker_b: &str,
) -> Vec<AtomicFact> {
    let conversation_text = turns.join("\n");

    // Build speaker info
    let mut speakers = Vec::new();
    if !speaker_a.is_empty() {
        speakers.push(format!("Speaker A: {}", speaker_a));
    }
    if !speaker_b.is_empty() {
        speakers.push(format!("Speaker B: {}", speaker_b));
    }
    let speaker_info = if speakers.is_empty() {
        "unknown".to_string()
    } else {
        speakers.join(", ")
    };

    let date_str = session_date.unwrap_or("today");

    let prompt = format!(
        "Extract atomic facts from the following conversation.\n\
         Speakers: {speaker_info}\n\
         Conversation date: {date_str}\n\n\
         --- CONVERSATION ---\n{conversation_text}\n--- END ---\n\n\
         Rules:\n\
         - Extract 2-5 comprehensive, self-contained facts.\n\
         - Use explicit names (never pronouns).\n\
         - Each fact must make sense WITHOUT the original conversation.\n\
         - For dates mentioned (\"yesterday\", \"next week\"), resolve to \
         ISO format relative to {date_str}.\n\
         - Skip greetings, filler, and confirmations.\n\
         - importance: 1 (trivial) to 10 (critical)\n\
         - confidence: 0.0 (uncertain) to 1.0 (definite)\n\n\
         Respond with ONLY a JSON array."
    );

    // Call LLM with temperature 0 for deterministic extraction
    let raw = match llm.generate(&prompt, SYSTEM_PROMPT, Some(0.0), Some(1024)).await {
        Ok(text) => text,
        Err(e) => {
            warn!("LLM fact extraction failed: {e}");
            return vec![];
        }
    };

    if raw.trim().is_empty() {
        debug!("LLM returned empty response for fact extraction");
        return vec![];
    }

    parse_llm_response(&raw, session_id, session_date)
}

/// Parse a JSON array from the LLM response text.
///
/// Uses regex to extract `[...]` from potentially wrapped output (markdown fences, etc).
fn parse_llm_response(
    raw: &str,
    session_id: &str,
    session_date: Option<&str>,
) -> Vec<AtomicFact> {
    let json_str = match JSON_ARRAY_RE.find(raw) {
        Some(m) => m.as_str(),
        None => {
            warn!("No JSON array found in LLM fact extraction response");
            return vec![];
        }
    };

    let items: Vec<LlmFactItem> = match serde_json::from_str(json_str) {
        Ok(v) => v,
        Err(e) => {
            warn!("JSON parse error in LLM fact response: {e}");
            return vec![];
        }
    };

    let mut facts = Vec::new();
    for item in items.into_iter().take(MAX_FACTS_PER_CHUNK) {
        if let Some(fact) = item_to_fact(item, session_id, session_date) {
            facts.push(fact);
        }
    }

    info!("LLM extracted {} facts from conversation", facts.len());
    facts
}

/// Convert a single LLM JSON item to an AtomicFact.
///
/// Returns None if the item is malformed, too short, or filler.
fn item_to_fact(
    item: LlmFactItem,
    session_id: &str,
    session_date: Option<&str>,
) -> Option<AtomicFact> {
    let text = item.text.unwrap_or_default().trim().to_string();
    if text.len() < 8 || is_filler(&text) {
        return None;
    }

    // Fact type - supports both "fact_type" and "type" keys, plus synonyms
    let raw_type = item
        .fact_type
        .or(item.type_alt)
        .unwrap_or_else(|| "semantic".into())
        .to_lowercase();

    let fact_type = match raw_type.as_str() {
        "episodic" | "experience" => FactType::Episodic,
        "semantic" | "world" => FactType::Semantic,
        "opinion" => FactType::Opinion,
        "temporal" => FactType::Temporal,
        _ => FactType::Semantic,
    };

    // Entities - supports array, single string, or fallback to regex extraction
    let entities = match item.entities {
        Some(serde_json::Value::Array(arr)) => arr
            .into_iter()
            .filter_map(|v| {
                let s = v.as_str().unwrap_or("").trim().to_string();
                if s.is_empty() { None } else { Some(s) }
            })
            .collect(),
        Some(serde_json::Value::String(s)) => {
            if s.trim().is_empty() {
                extract_entities(&text)
            } else {
                vec![s.trim().to_string()]
            }
        }
        _ => extract_entities(&text),
    };

    // Referenced date
    let ref_date_raw = item.referenced_date.or(item.date_alt);
    let referenced_date = ref_date_raw.and_then(|v| {
        let s = match &v {
            serde_json::Value::String(s) => s.trim().to_string(),
            serde_json::Value::Null => return None,
            other => other.to_string().trim_matches('"').to_string(),
        };
        if s.is_empty() || s.to_lowercase() == "null" {
            None
        } else {
            Some(s)
        }
    });

    // Importance: 1-10 from LLM, normalized to 0.0-1.0
    let importance = item
        .importance
        .and_then(|v| match v {
            serde_json::Value::Number(n) => n.as_f64(),
            serde_json::Value::String(s) => s.parse::<f64>().ok(),
            _ => None,
        })
        .map(|v| (v / 10.0).clamp(0.0, 1.0))
        .unwrap_or(0.5);

    // Confidence: 0.0-1.0
    let confidence = item
        .confidence
        .and_then(|v| match v {
            serde_json::Value::Number(n) => n.as_f64(),
            serde_json::Value::String(s) => s.parse::<f64>().ok(),
            _ => None,
        })
        .map(|v| v.clamp(0.0, 1.0))
        .unwrap_or(0.8);

    Some(AtomicFact {
        fact_id: new_id(),
        memory_id: String::new(),
        profile_id: "default".into(),
        content: text,
        fact_type,
        entities,
        canonical_entities: vec![],
        observation_date: session_date.map(|s| s.to_string()),
        referenced_date,
        interval_start: item.interval_start,
        interval_end: item.interval_end,
        confidence,
        importance,
        evidence_count: 1,
        access_count: 0,
        source_turn_ids: vec![],
        session_id: session_id.to_string(),
        embedding: None,
        fisher_mean: None,
        fisher_variance: None,
        lifecycle: MemoryLifecycle::Active,
        langevin_position: None,
        emotional_valence: 0.0,
        emotional_arousal: 0.0,
        signal_type: signal_from_fact_type(fact_type),
        created_at: now_iso(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_parse_valid_response() {
        let raw = r#"[
            {"text": "Alice works at Google", "fact_type": "semantic", "entities": ["Alice", "Google"], "importance": 7, "confidence": 0.9},
            {"text": "Alice prefers Rust over Python", "fact_type": "opinion", "entities": ["Alice"], "importance": 5, "confidence": 0.8}
        ]"#;

        let facts = parse_llm_response(raw, "sess-1", Some("2026-03-28"));
        assert_eq!(facts.len(), 2);
        assert_eq!(facts[0].content, "Alice works at Google");
        assert_eq!(facts[0].fact_type, FactType::Semantic);
        assert_eq!(facts[0].entities, vec!["Alice", "Google"]);
        assert!((facts[0].importance - 0.7).abs() < 0.01);
        assert!((facts[0].confidence - 0.9).abs() < 0.01);

        assert_eq!(facts[1].fact_type, FactType::Opinion);
    }

    #[test]
    fn test_parse_wrapped_in_markdown() {
        let raw = "Here are the facts:\n```json\n[\n{\"text\": \"Bob lives in NYC\", \"fact_type\": \"semantic\", \"entities\": [\"Bob\", \"NYC\"], \"importance\": 6, \"confidence\": 0.95}\n]\n```";

        let facts = parse_llm_response(raw, "sess-2", None);
        assert_eq!(facts.len(), 1);
        assert_eq!(facts[0].content, "Bob lives in NYC");
    }

    #[test]
    fn test_parse_empty_response() {
        assert!(parse_llm_response("", "s", None).is_empty());
        assert!(parse_llm_response("no json here", "s", None).is_empty());
    }

    #[test]
    fn test_parse_filters_short_and_filler() {
        let raw = r#"[
            {"text": "hi", "fact_type": "semantic"},
            {"text": "hello there", "fact_type": "semantic"},
            {"text": "Alice moved to Berlin in March 2026", "fact_type": "episodic", "entities": ["Alice", "Berlin"], "importance": 8}
        ]"#;

        let facts = parse_llm_response(raw, "s", None);
        // "hi" is too short (< 8 chars), "hello there" is filler
        assert_eq!(facts.len(), 1);
        assert_eq!(facts[0].content, "Alice moved to Berlin in March 2026");
    }

    #[test]
    fn test_parse_type_synonyms() {
        let raw = r#"[
            {"text": "Alice visited the museum", "type": "experience", "entities": ["Alice"]},
            {"text": "The Earth orbits the Sun", "fact_type": "world", "entities": ["Earth", "Sun"]}
        ]"#;

        let facts = parse_llm_response(raw, "s", None);
        assert_eq!(facts[0].fact_type, FactType::Episodic); // "experience" -> Episodic
        assert_eq!(facts[1].fact_type, FactType::Semantic); // "world" -> Semantic
    }

    #[test]
    fn test_parse_importance_normalization() {
        let raw = r#"[{"text": "Important meeting tomorrow", "fact_type": "temporal", "importance": 9, "confidence": 0.95}]"#;

        let facts = parse_llm_response(raw, "s", None);
        assert!((facts[0].importance - 0.9).abs() < 0.01); // 9/10 = 0.9
    }

    #[test]
    fn test_parse_missing_fields_defaults() {
        let raw = r#"[{"text": "Some fact without other fields"}]"#;

        let facts = parse_llm_response(raw, "s", Some("2026-01-01"));
        assert_eq!(facts.len(), 1);
        assert_eq!(facts[0].fact_type, FactType::Semantic); // default
        assert!((facts[0].importance - 0.5).abs() < 0.01); // default
        assert!((facts[0].confidence - 0.8).abs() < 0.01); // default
        assert_eq!(facts[0].observation_date, Some("2026-01-01".to_string()));
    }

    #[test]
    fn test_parse_caps_at_10() {
        let items: Vec<String> = (0..15)
            .map(|i| format!(r#"{{"text": "Fact number {} is quite important", "fact_type": "semantic"}}"#, i))
            .collect();
        let raw = format!("[{}]", items.join(","));

        let facts = parse_llm_response(&raw, "s", None);
        assert_eq!(facts.len(), MAX_FACTS_PER_CHUNK);
    }

    #[test]
    fn test_parse_entities_string_fallback() {
        let raw = r#"[{"text": "Alice works at Google", "entities": "Alice"}]"#;

        let facts = parse_llm_response(raw, "s", None);
        assert_eq!(facts[0].entities, vec!["Alice"]);
    }

    #[test]
    fn test_parse_null_date() {
        let raw = r#"[{"text": "Some fact here today", "referenced_date": null}]"#;

        let facts = parse_llm_response(raw, "s", None);
        assert!(facts[0].referenced_date.is_none());
    }
}
