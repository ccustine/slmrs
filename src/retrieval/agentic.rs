//! Agentic multi-round retrieval with LLM-guided query refinement.
//!
//! Python source: retrieval/agentic.py
//!
//! AgenticRetriever struct -> class AgenticRetriever (retrieval/agentic.py)
//!
//! 2-round sufficiency verification (EverMemOS pattern):
//!   Round 1: Retrieve -> check sufficiency via heuristic + LLM
//!   Round 2: If insufficient, LLM refines queries -> re-retrieve -> merge
//!
//! Key methods:
//!   retrieve()           -> retrieve() - main 2-round loop
//!   check_sufficiency()  -> _check_sufficiency() - heuristic fast paths + LLM eval
//!   llm_refine()         -> _llm_refine() - generate 2-3 alternative queries
//!   heuristic_expand()   -> _heuristic_expand() - Mode A alias expansion fallback
//!
//! Constants:
//!   MAX_ROUNDS = 2       -> _MAX_ROUNDS in Python
//!   SUFFICIENCY_THRESHOLD = 0.6 -> _SUFFICIENCY_SCORE_THRESHOLD in Python

use std::collections::{HashMap, HashSet};
use std::sync::LazyLock;
use regex::Regex;
use tracing::{debug, info, warn};

use crate::config::RetrievalConfig;
use crate::llm::LlmBackbone;
use crate::models::AtomicFact;
use crate::retrieval::engine;

/// SYNC: must match _MAX_ROUNDS in Python retrieval/agentic.py
#[allow(dead_code)]
const MAX_ROUNDS: usize = 2;

/// SYNC: must match _SUFFICIENCY_SCORE_THRESHOLD in Python retrieval/agentic.py
const SUFFICIENCY_THRESHOLD: f64 = 0.6;

/// SYNC: must match _SUFFICIENCY_SYSTEM in Python retrieval/agentic.py
const SUFFICIENCY_SYSTEM: &str =
    "You evaluate whether retrieved context is sufficient to answer a query. \
     Respond ONLY with JSON: {\"is_sufficient\": true/false, \"missing_information\": \"...\"}";

/// SYNC: must match _REWRITE_SYSTEM in Python retrieval/agentic.py
const REWRITE_SYSTEM: &str =
    "You rewrite queries for a memory retrieval system. \
     Respond ONLY with a JSON array of 1-3 rewritten queries: \
     [\"query1\", \"query2\"]";

static JSON_OBJ_RE: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"(?s)\{.*\}").unwrap());
static JSON_ARR_RE: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"(?s)\[.*\]").unwrap());

/// Metadata for one retrieval round.
#[derive(Debug, Clone)]
pub struct RetrievalRound {
    pub round_num: usize,
    pub query: String,
    pub result_count: usize,
    pub avg_score: f64,
    pub is_sufficient: bool,
}

/// Agentic retriever with 2-round sufficiency verification.
pub struct AgenticRetriever {
    threshold: f64,
}

impl AgenticRetriever {
    pub fn new(threshold: f64) -> Self {
        Self { threshold }
    }

    pub fn default_threshold() -> Self {
        Self::new(SUFFICIENCY_THRESHOLD)
    }

    /// 2-round retrieval with sufficiency check and query refinement.
    ///
    /// Python source: AgenticRetriever.retrieve() in retrieval/agentic.py
    ///
    /// Returns (results, rounds metadata).
    pub async fn retrieve(
        &self,
        query: &str,
        facts: &[AtomicFact],
        config: &RetrievalConfig,
        base_weights: &HashMap<String, f64>,
        query_embedding: Option<&[f32]>,
        fisher_temperature: f64,
        fisher_mode: &str,
        llm: &LlmBackbone,
        top_k: usize,
    ) -> (Vec<(AtomicFact, f64)>, Vec<RetrievalRound>) {
        let mut rounds = Vec::new();

        // ROUND 1: standard retrieval
        let r1 = engine::recall_facts(
            query, facts, config, base_weights,
            query_embedding, fisher_temperature, fisher_mode,
        );

        let r1_avg = avg_score(&r1);
        let max_score = r1.iter().map(|(_, s)| *s).fold(0.0_f64, f64::max);

        // Check sufficiency
        let is_sufficient = self.check_sufficiency(query, &r1, llm).await;
        rounds.push(RetrievalRound {
            round_num: 1,
            query: query.to_string(),
            result_count: r1.len(),
            avg_score: r1_avg,
            is_sufficient,
        });

        if is_sufficient {
            let results: Vec<(AtomicFact, f64)> = r1.into_iter().take(top_k).collect();
            return (results, rounds);
        }

        // Round 2 trigger: max_score < threshold OR few results
        let needs_round2 = max_score < self.threshold || r1.len() < 3;

        if !needs_round2 {
            let results: Vec<(AtomicFact, f64)> = r1.into_iter().take(top_k).collect();
            return (results, rounds);
        }

        info!("Agentic round 2: max_score={:.3}, results={}", max_score, r1.len());

        // ROUND 2: LLM query refinement + merge
        let mut pool: HashMap<String, (AtomicFact, f64)> = r1
            .into_iter()
            .map(|(f, s)| (f.fact_id.clone(), (f, s)))
            .collect();

        let mut refined = self.llm_refine(query, &pool, llm).await;

        // Fallback: if LLM refinement returned nothing, use heuristic expansion
        if refined.is_empty() {
            refined = Self::heuristic_expand(query);
        }

        for rq in &refined {
            let rn = engine::recall_facts(
                rq, facts, config, base_weights,
                query_embedding, fisher_temperature, fisher_mode,
            );

            let rn_avg = avg_score(&rn);
            rounds.push(RetrievalRound {
                round_num: 2,
                query: rq.clone(),
                result_count: rn.len(),
                avg_score: rn_avg,
                is_sufficient: true,
            });

            for (fact, score) in rn {
                let fid = fact.fact_id.clone();
                let existing = pool.get(&fid);
                if existing.is_none() || score > existing.unwrap().1 {
                    pool.insert(fid, (fact, score));
                }
            }
        }

        // Sort merged results by score
        let mut merged: Vec<(AtomicFact, f64)> = pool.into_values().collect();
        merged.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
        merged.truncate(top_k);

        (merged, rounds)
    }

    /// Three-way sufficiency check: heuristic fast paths + LLM evaluation.
    ///
    /// Python source: _check_sufficiency() in retrieval/agentic.py
    async fn check_sufficiency(
        &self,
        query: &str,
        results: &[(AtomicFact, f64)],
        llm: &LlmBackbone,
    ) -> bool {
        let max_score = results.iter().map(|(_, s)| *s).fold(0.0_f64, f64::max);

        // Heuristic fast path: clearly sufficient
        if max_score >= 0.8 && results.len() >= 5 {
            debug!("Sufficiency: clearly sufficient (max={:.3}, count={})", max_score, results.len());
            return true;
        }

        // Heuristic fast path: clearly insufficient
        if max_score < 0.3 || results.len() < 2 {
            debug!("Sufficiency: clearly insufficient (max={:.3}, count={})", max_score, results.len());
            return false;
        }

        // Ambiguous zone: ask LLM
        let top5_context: String = results.iter()
            .take(5)
            .map(|(f, _)| format!("- {}", f.content))
            .collect::<Vec<_>>()
            .join("\n");

        let prompt = format!(
            "Query: {query}\n\n\
             Retrieved context:\n{top5_context}\n\n\
             Is this context sufficient to answer the query?"
        );

        match llm.generate(&prompt, SUFFICIENCY_SYSTEM, Some(0.0), Some(256)).await {
            Ok(raw) => parse_sufficiency(&raw),
            Err(e) => {
                warn!("LLM sufficiency check failed: {e}");
                // Fallback: use score threshold
                max_score >= self.threshold
            }
        }
    }

    /// LLM generates 2-3 refined queries from insufficient results.
    ///
    /// Python source: _llm_refine() in retrieval/agentic.py
    async fn llm_refine(
        &self,
        query: &str,
        pool: &HashMap<String, (AtomicFact, f64)>,
        llm: &LlmBackbone,
    ) -> Vec<String> {
        let current_context: String = pool.values()
            .take(3)
            .map(|(f, _)| f.content.chars().take(80).collect::<String>())
            .collect::<Vec<_>>()
            .join(", ");

        let prompt = format!(
            "Original query: {query}\n\
             Insufficient results.\n\
             Current results: [{current_context}]\n\
             Generate 2-3 refined search queries to find missing information."
        );

        match llm.generate(&prompt, REWRITE_SYSTEM, Some(0.0), Some(256)).await {
            Ok(raw) => parse_refined_queries(&raw),
            Err(e) => {
                warn!("LLM query refinement failed: {e}");
                vec![]
            }
        }
    }

    /// Rule-based query decomposition for Mode A (no LLM).
    ///
    /// Python source: _heuristic_expand() in retrieval/agentic.py (v3.3.19 rewrite)
    ///
    /// Generates targeted sub-queries by:
    ///  1. Extracting proper nouns (real names, not question starters)
    ///  2. Extracting action/event keywords (non-stopwords minus entities)
    ///  3. Combining entity + action for focused retrieval
    ///  4. Entity-only and action-only lookups for broader context
    ///
    /// Returns up to 3 deduplicated sub-queries.
    pub fn heuristic_expand(query: &str) -> Vec<String> {
        static STARTERS: LazyLock<HashSet<&'static str>> = LazyLock::new(|| {
            ["What", "Where", "Who", "Which", "How", "When", "Does", "Did",
             "Can", "Could", "Would", "Should", "Are", "Is", "Was", "Were",
             "Has", "Have", "The", "Tell", "Do"].into_iter().collect()
        });

        static STOP: LazyLock<HashSet<&'static str>> = LazyLock::new(|| {
            ["when", "did", "does", "do", "what", "where", "who", "which",
             "how", "is", "was", "were", "are", "has", "have", "had",
             "the", "a", "an", "to", "for", "of", "in", "on", "at",
             "and", "or", "but", "with", "from", "about", "that", "this",
             "it", "they", "she", "he", "her", "his", "their", "its",
             "been", "being", "would", "could", "should", "will", "can",
             "may", "might", "not", "no", "so", "if", "by", "up",
             "go", "going", "went", "get", "got", "ago",
             "many", "much", "some", "any", "ever"].into_iter().collect()
        });

        static PROPER_RE: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"\b[A-Z][a-z]{2,}\b").unwrap());
        static ABBREV_RE: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"\b[A-Z]{2,}\b").unwrap());

        let mut entities: Vec<String> = PROPER_RE.find_iter(query)
            .map(|m| m.as_str().to_string())
            .filter(|m| !STARTERS.contains(m.as_str()))
            .collect();
        for m in ABBREV_RE.find_iter(query) {
            entities.push(m.as_str().to_string());
        }

        let entity_lower: HashSet<String> = entities.iter().map(|e| e.to_lowercase()).collect();
        let cleaned = query.chars().filter(|c| c.is_alphanumeric() || c.is_whitespace()).collect::<String>();
        let action_words: Vec<&str> = cleaned.split_whitespace()
            .filter(|w| {
                let lo = w.to_lowercase();
                !STOP.contains(lo.as_str()) && !entity_lower.contains(&lo) && lo.len() > 2
            })
            .collect();

        let mut sub_queries: Vec<String> = Vec::new();

        // Strategy 1: Entity + action keywords
        if !entities.is_empty() && !action_words.is_empty() {
            let action_phrase = action_words.join(" ");
            for ent in entities.iter().take(2) {
                sub_queries.push(format!("{} {}", ent, action_phrase));
            }
        }

        // Strategy 2: Action keywords only
        if !action_words.is_empty() {
            sub_queries.push(action_words.join(" "));
        }

        // Strategy 3: Entity-only lookup
        for ent in entities.iter().take(2) {
            sub_queries.push(ent.clone());
        }

        // Deduplicate, filter self-matches, limit to 3
        let query_lower = query.to_lowercase();
        let mut seen: HashSet<String> = HashSet::new();
        let mut unique: Vec<String> = Vec::new();
        for sq in sub_queries {
            let sq = sq.trim().to_string();
            let lo = sq.to_lowercase();
            if !lo.is_empty() && lo != query_lower && seen.insert(lo) {
                unique.push(sq);
                if unique.len() >= 3 {
                    break;
                }
            }
        }
        unique
    }
}

/// Parse sufficiency check JSON response.
fn parse_sufficiency(raw: &str) -> bool {
    if let Some(m) = JSON_OBJ_RE.find(raw) {
        if let Ok(v) = serde_json::from_str::<serde_json::Value>(m.as_str()) {
            return v.get("is_sufficient")
                .and_then(|v| v.as_bool())
                .unwrap_or(false);
        }
    }
    false
}

/// Parse refined query JSON array response.
fn parse_refined_queries(raw: &str) -> Vec<String> {
    if let Some(m) = JSON_ARR_RE.find(raw) {
        if let Ok(arr) = serde_json::from_str::<Vec<String>>(m.as_str()) {
            return arr.into_iter()
                .filter(|q| !q.trim().is_empty())
                .take(3)
                .collect();
        }
    }
    vec![]
}

fn avg_score(results: &[(AtomicFact, f64)]) -> f64 {
    if results.is_empty() {
        return 0.0;
    }
    let sum: f64 = results.iter().map(|(_, s)| s).sum();
    sum / results.len() as f64
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_parse_sufficiency_true() {
        let raw = r#"{"is_sufficient": true, "missing_information": ""}"#;
        assert!(parse_sufficiency(raw));
    }

    #[test]
    fn test_parse_sufficiency_false() {
        let raw = r#"{"is_sufficient": false, "missing_information": "Need date info"}"#;
        assert!(!parse_sufficiency(raw));
    }

    #[test]
    fn test_parse_sufficiency_wrapped() {
        let raw = "Here's my analysis:\n```json\n{\"is_sufficient\": true}\n```";
        assert!(parse_sufficiency(raw));
    }

    #[test]
    fn test_parse_sufficiency_invalid() {
        assert!(!parse_sufficiency(""));
        assert!(!parse_sufficiency("no json here"));
    }

    #[test]
    fn test_parse_refined_queries() {
        let raw = r#"["what is Alice's job", "where does Alice work", "Alice employment"]"#;
        let queries = parse_refined_queries(raw);
        assert_eq!(queries.len(), 3);
        assert_eq!(queries[0], "what is Alice's job");
    }

    #[test]
    fn test_parse_refined_queries_wrapped() {
        let raw = "Here are refined queries:\n```json\n[\"query one\", \"query two\"]\n```";
        let queries = parse_refined_queries(raw);
        assert_eq!(queries.len(), 2);
    }

    #[test]
    fn test_parse_refined_queries_empty() {
        assert!(parse_refined_queries("").is_empty());
        assert!(parse_refined_queries("no json").is_empty());
    }

    #[test]
    fn test_parse_refined_queries_caps_at_3() {
        let raw = r#"["q1", "q2", "q3", "q4", "q5"]"#;
        let queries = parse_refined_queries(raw);
        assert_eq!(queries.len(), 3);
    }

    #[test]
    fn test_avg_score() {
        assert_eq!(avg_score(&[]), 0.0);

        let facts: Vec<(AtomicFact, f64)> = vec![
            (AtomicFact::default(), 0.8),
            (AtomicFact::default(), 0.6),
        ];
        let avg = avg_score(&facts);
        assert!((avg - 0.7).abs() < 0.01);
    }

    #[test]
    fn test_heuristic_expand_with_entities() {
        let queries = AgenticRetriever::heuristic_expand("What does Alice Smith do at Google");
        assert!(!queries.is_empty());
        assert!(queries.len() <= 3);
        // Should generate entity+action sub-queries
        assert!(queries.iter().any(|q| q.contains("Alice")));
    }

    #[test]
    fn test_heuristic_expand_entity_plus_action() {
        let queries = AgenticRetriever::heuristic_expand("When did Caroline join the LGBTQ support group");
        assert!(!queries.is_empty());
        // Should have entity+action combo and entity-only
        assert!(queries.iter().any(|q| q.contains("Caroline")));
        assert!(queries.iter().any(|q| q.contains("LGBTQ") || q.contains("support") || q.contains("join")));
    }

    #[test]
    fn test_heuristic_expand_no_entities() {
        let queries = AgenticRetriever::heuristic_expand("how do i fix this");
        // With no title-case entities, should return empty or action-only
        assert!(queries.len() <= 3);
    }

    #[test]
    fn test_heuristic_expand_caps_at_3() {
        let queries = AgenticRetriever::heuristic_expand("Alice Bob Charlie Dave Eve work together");
        assert!(queries.len() <= 3);
    }

    #[test]
    fn test_heuristic_expand_excludes_original_query() {
        let q = "Alice Smith";
        let queries = AgenticRetriever::heuristic_expand(q);
        // Should not return the original query as-is
        assert!(queries.iter().all(|sq| sq.to_lowercase() != q.to_lowercase()));
    }
}
