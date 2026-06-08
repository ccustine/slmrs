//! Rule-based fact extraction from conversation turns.
//!
//! Python source: encoding/fact_extractor.py
//!
//! FactExtractor struct -> class FactExtractor (encoding/fact_extractor.py)
//!
//! This implements Mode A extraction only. Python supports three strategies:
//!   Mode A: Regex entities, date inference, keyword type classification (this file)
//!   Mode B: Local Ollama LLM with JSON output, Mode A fallback (not ported)
//!   Mode C: Cloud LLM narrative extraction, 2-5 facts per chunk (not ported)
//!
//! Key methods:
//!   extract_facts()  -> extract_facts() - main extraction entry point
//!   chunk_turns()    -> chunk_turns() - group turns into overlapping chunks
//!   deduplicate()    -> _deduplicate() - remove near-duplicate facts
//!
//! Regex patterns match Python's:
//!   DATE_RE, ENTITY_RE, QUOTED_RE, OPINION_MARKERS, EXPERIENCE_MARKERS,
//!   TEMPORAL_MARKERS, EMOTIONAL_KEYWORDS, _FILLER_PREFIXES

use std::sync::LazyLock;
use regex::Regex;
use std::collections::{HashMap, HashSet};

use crate::config::EncodingConfig;
use crate::models::{AtomicFact, FactType, MemoryLifecycle, SignalType, new_id, now_iso};

// Regex patterns for date extraction.

static DATE_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(concat!(
        r"(?i)",
        r"\b(\d{4}-\d{2}-\d{2})",
        r"|\b(\d{1,2}/\d{1,2}/\d{2,4})",
        r"|\b((?:January|February|March|April|May|June|July",
        r"|August|September|October|November|December)",
        r"\s+\d{1,2}(?:,?\s+\d{4})?)",
        r"|\b(yesterday|today|tomorrow|last\s+\w+|next\s+\w+)\b"
    )).unwrap()
});

// Entity extraction patterns.

static ENTITY_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"\b([A-Z][a-z]+(?:\s[A-Z][a-z]+){0,3})\b").unwrap()
});

static QUOTED_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r#""([^"]+)""#).unwrap()
});

// Classification markers.

static OPINION_MARKERS: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(
        r"(?i)\b(?:I think|I believe|I feel|in my opinion|I prefer|I like|I love|I hate|I want|I need|I wish|personally|my favorite|probably|seems like|might be|could be|I guess|thinks?|believes?|prefers?|preferred|likes?|liked|loves?|loved|hates?|hated|overrated|underrated|best|worst|favorite|should|shouldn't|ought to|better|rather)\b"
    ).unwrap()
});

static EXPERIENCE_MARKERS: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(
        r"(?i)\b(?:I went|I visited|I saw|I met|I did|I made|I had|I was|we went|we visited|we had|I've been|I've done|I used to|I remember|I once|last time I|when I was|my experience)\b"
    ).unwrap()
});

static TEMPORAL_MARKERS: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(
        r"(?i)\b(?:deadline|due date|expires?|scheduled|appointment|meeting|on \w+day|at \d{1,2}:\d{2}|by \w+|until|before|after|in \d+ (?:days?|weeks?|months?|years?)|next week|next month|this weekend|tomorrow|yesterday)\b"
    ).unwrap()
});

static EMOTIONAL_KEYWORDS: LazyLock<HashSet<&'static str>> = LazyLock::new(|| {
    [
        "love", "hate", "amazing", "terrible", "wonderful", "awful", "excited",
        "angry", "happy", "sad", "scared", "thrilled", "devastated", "furious",
        "anxious", "grateful", "disappointed", "proud", "embarrassed", "jealous",
        "best", "worst", "incredible", "horrible", "fantastic", "miserable",
    ].into_iter().collect()
});

const FILLER_PREFIXES: &[&str] = &[
    "good to see", "nice to", "hello", "hi ", "hey ", "how are you",
    "thanks", "thank you", "bye", "goodbye", "see you", "take care",
    "sure thing", "no problem", "okay",
];

// Stop words for entity filtering.

static ENTITY_STOP_WORDS: LazyLock<HashSet<&'static str>> = LazyLock::new(|| {
    [
        "the", "this", "that", "these", "those", "what", "when", "where",
        "which", "how", "who", "why", "also", "then", "just", "very",
        "really", "actually", "maybe", "well", "still", "even",
        "she", "he", "they", "them", "her", "him", "his", "its",
        "but", "and", "not", "yes", "yeah", "sure", "okay", "ok",
        "here", "there", "now", "today", "some", "all", "any",
        "been", "being", "have", "has", "had", "was", "were",
        "for", "with", "from", "about", "into", "over",
        "wow", "did", "so", "gonna", "got", "by", "thanks", "thank",
        "hey", "hi", "hello", "bye", "good", "great", "nice", "cool",
        "right", "like", "know", "think", "feel", "want", "need",
        "make", "take", "give", "tell", "said", "told", "get",
        "let", "can", "will", "would", "could", "should", "might",
        "much", "many", "more", "most", "lot", "way", "thing",
        "something", "anything", "everything", "nothing", "someone",
        "it", "my", "your", "our", "their", "me", "you", "we", "us",
        "do", "does", "if", "or", "no", "to", "at", "on", "in",
        "up", "out", "off", "too", "go", "come", "see", "look",
        "say", "ask", "try", "keep", "put", "run", "set", "move",
        "call", "end", "start", "find", "show", "hear", "play",
        "work", "read", "talk", "turn", "help", "miss", "hope",
        "love", "hate", "wish", "seem", "mean", "mind", "care",
    ].into_iter().collect()
});

/// Split text into sentences using punctuation boundaries.
pub fn split_sentences(text: &str) -> Vec<String> {
    static SENT_RE: LazyLock<Regex> = LazyLock::new(|| {
        Regex::new(r"[.!?]\s+").unwrap()
    });
    let trimmed = text.trim();
    let mut sentences = Vec::new();
    let mut last = 0;
    for m in SENT_RE.find_iter(trimmed) {
        let end = m.start() + 1; // include the punctuation mark
        let s = trimmed[last..end].trim();
        if s.len() >= 8 {
            sentences.push(s.to_string());
        }
        last = m.end();
    }
    if last < trimmed.len() {
        let s = trimmed[last..].trim();
        if s.len() >= 8 {
            sentences.push(s.to_string());
        }
    }
    sentences
}

/// Extract candidate entity names from text using regex heuristics.
pub fn extract_entities(text: &str) -> Vec<String> {
    let mut entities: HashSet<String> = HashSet::new();

    // Capitalized word sequences (proper nouns)
    for caps in ENTITY_RE.captures_iter(text) {
        let candidate = caps.get(1).unwrap().as_str().trim().to_string();
        let first_word = candidate
            .split_whitespace()
            .next()
            .unwrap_or("")
            .to_lowercase();
        if !ENTITY_STOP_WORDS.contains(first_word.as_str()) {
            entities.insert(candidate);
        }
    }

    // Quoted strings
    for caps in QUOTED_RE.captures_iter(text) {
        let quoted = caps.get(1).unwrap().as_str().trim().to_string();
        if quoted.len() >= 2 {
            entities.insert(quoted);
        }
    }

    let mut sorted: Vec<String> = entities.into_iter().collect();
    sorted.sort();
    sorted
}

/// Classify a sentence into a FactType using keyword markers.
pub fn classify_sentence(sentence: &str) -> FactType {
    if TEMPORAL_MARKERS.is_match(sentence) {
        return FactType::Temporal;
    }
    if OPINION_MARKERS.is_match(sentence) {
        return FactType::Opinion;
    }
    if EXPERIENCE_MARKERS.is_match(sentence) {
        return FactType::Episodic;
    }
    FactType::Semantic
}

/// Score importance 0.0-1.0 based on entity frequency, emotion, temporality.
pub fn score_importance(
    text: &str,
    entities: &[String],
    entity_frequency: &HashMap<String, usize>,
    has_date: bool,
) -> f64 {
    let mut score = 0.3;

    // Emotional boost
    let lower = text.to_lowercase();
    let has_emotional = lower
        .split_whitespace()
        .any(|w| EMOTIONAL_KEYWORDS.contains(w));
    if has_emotional {
        score += 0.2;
    }

    // Temporal boost
    if has_date {
        score += 0.2;
    }

    // Entity prominence boost
    if !entities.is_empty() && !entity_frequency.is_empty() {
        let total: usize = entity_frequency.values().sum();
        if total > 0 {
            let max_freq = entities
                .iter()
                .map(|e| entity_frequency.get(e).copied().unwrap_or(0))
                .max()
                .unwrap_or(0);
            score += 0.3 * (max_freq as f64 / total as f64);
        }
    }

    (score.min(1.0) * 1000.0).round() / 1000.0
}

/// Map FactType to SignalType.
pub fn signal_from_fact_type(ft: FactType) -> SignalType {
    match ft {
        FactType::Episodic => SignalType::Factual,
        FactType::Semantic => SignalType::Factual,
        FactType::Opinion => SignalType::Opinion,
        FactType::Temporal => SignalType::Temporal,
    }
}

/// Return true if text is a greeting, filler, or social pleasantry.
pub fn is_filler(text: &str) -> bool {
    let low = text.trim().to_lowercase();
    FILLER_PREFIXES.iter().any(|p| low.starts_with(p))
}

/// Extract the first recognizable date string from text.
pub fn extract_date_string(text: &str) -> Option<String> {
    let caps = DATE_RE.captures(text)?;
    for i in 1..=4 {
        if let Some(m) = caps.get(i) {
            return Some(m.as_str().trim().to_string());
        }
    }
    None
}

/// Group conversation turns into overlapping chunks.
pub fn chunk_turns(turns: &[String], chunk_size: usize, overlap: usize) -> Vec<Vec<String>> {
    if turns.is_empty() {
        return vec![];
    }
    if turns.len() <= chunk_size {
        return vec![turns.to_vec()];
    }

    let mut chunks = Vec::new();
    let step = chunk_size.saturating_sub(overlap).max(1);
    let mut start = 0;

    while start < turns.len() {
        let mut end = (start + chunk_size).min(turns.len());
        let remaining = turns.len() - end;
        // Merge tiny trailing fragment into current chunk
        if remaining > 0 && remaining < overlap + 1 {
            end = turns.len();
        }
        chunks.push(turns[start..end].to_vec());
        if end >= turns.len() {
            break;
        }
        start += step;
    }

    chunks
}

/// Mode A rule-based fact extractor.
pub struct FactExtractor {
    config: EncodingConfig,
}

impl FactExtractor {
    pub fn new(config: EncodingConfig) -> Self {
        Self { config }
    }

    /// Extract structured atomic facts from conversation turns.
    pub fn extract_facts(
        &self,
        turns: &[String],
        session_id: &str,
        session_date: Option<&str>,
    ) -> Vec<AtomicFact> {
        if turns.is_empty() {
            return vec![];
        }

        let chunks = chunk_turns(turns, self.config.chunk_size, 2);
        let mut all_facts = Vec::new();

        for chunk in &chunks {
            let chunk_facts = self.extract_chunk(chunk, session_id, session_date);
            all_facts.extend(chunk_facts);
        }

        deduplicate(all_facts)
    }

    fn extract_chunk(
        &self,
        turns: &[String],
        session_id: &str,
        session_date: Option<&str>,
    ) -> Vec<AtomicFact> {
        let combined = turns.join("\n");
        let mut sentences = split_sentences(&combined);
        if sentences.is_empty() {
            sentences = turns
                .iter()
                .map(|t| t.trim().to_string())
                .filter(|t| t.len() >= 8)
                .collect();
        }

        // Build entity frequency map
        let mut entity_freq: HashMap<String, usize> = HashMap::new();
        for sent in &sentences {
            for ent in extract_entities(sent) {
                *entity_freq.entry(ent).or_insert(0) += 1;
            }
        }

        let mut facts = Vec::new();
        let mut seen_texts: HashSet<String> = HashSet::new();

        for sent in &sentences {
            if is_filler(sent) {
                continue;
            }
            let normalized = sent.trim().to_string();
            if normalized.len() < 10 || seen_texts.contains(&normalized) {
                continue;
            }
            seen_texts.insert(normalized.clone());

            let entities = extract_entities(&normalized);
            let fact_type = classify_sentence(&normalized);

            let raw_date = extract_date_string(&normalized);
            let has_date = raw_date.is_some();
            let importance = score_importance(&normalized, &entities, &entity_freq, has_date);

            if importance < self.config.min_fact_confidence {
                continue;
            }

            let confidence = if fact_type == FactType::Semantic { 0.7 } else { 0.6 };

            facts.push(AtomicFact {
                fact_id: new_id(),
                memory_id: String::new(),
                profile_id: "default".into(),
                content: normalized,
                fact_type,
                entities,
                canonical_entities: vec![],
                observation_date: session_date.map(|s| s.to_string()),
                referenced_date: None,
                interval_start: None,
                interval_end: None,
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
            });
        }

        // Cap at max_facts_per_chunk, keeping highest importance
        facts.sort_by(|a, b| b.importance.partial_cmp(&a.importance).unwrap_or(std::cmp::Ordering::Equal));
        facts.truncate(self.config.max_facts_per_chunk);
        facts
    }
}

/// Remove near-duplicate facts by content normalization.
fn deduplicate(facts: Vec<AtomicFact>) -> Vec<AtomicFact> {
    let mut seen: HashMap<String, AtomicFact> = HashMap::new();
    for fact in facts {
        let key: String = fact.content.to_lowercase().split_whitespace().collect::<Vec<_>>().join(" ");
        let should_insert = match seen.get(&key) {
            None => true,
            Some(existing) => fact.importance > existing.importance,
        };
        if should_insert {
            seen.insert(key, fact);
        }
    }
    seen.into_values().collect()
}
