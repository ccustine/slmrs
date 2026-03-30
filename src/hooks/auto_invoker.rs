//! Auto-Invoke Engine -- multi-signal memory retrieval.
//!
//! Python source: hooks/auto_invoker.py
//!
//! AutoInvoker              -> class AutoInvoker (hooks/auto_invoker.py)
//! invoke()                 -> AutoInvoker.invoke()
//! get_session_context()    -> AutoInvoker.get_session_context()
//! get_query_context()      -> AutoInvoker.get_query_context()
//! get_candidates()         -> AutoInvoker._get_candidates()
//! compute_signals()        -> AutoInvoker._compute_signals()
//! compute_recency()        -> AutoInvoker._compute_recency()
//! compute_frequency()      -> AutoInvoker._compute_frequency()
//! compute_trust()          -> AutoInvoker._compute_trust()
//! combine_signals()        -> AutoInvoker._combine_signals()
//! enrich_result()          -> AutoInvoker._enrich_result()
//! format_for_injection()   -> AutoInvoker.format_for_injection()
//!
//! SYNC constants (via AutoInvokeConfig in core/config.py):
//!   4-signal weights:  similarity=0.40, recency=0.25, frequency=0.20, trust=0.15
//!   Mode A weights:    similarity=0.00, recency=0.40, frequency=0.35, trust=0.25
//!   ACT-R weights:     similarity=0.40, base_level=0.35, trust=0.25
//!   FOK threshold:     0.12 (SYNAPSE tau_gate)
//!   Recency formula:   exp(-0.01 * seconds_since_last_access)
//!   Recency cold start: 0.1
//!   Frequency formula: log1p(count) / log1p(max_count)
//!
//! Drop-in replacement for AutoRecall. Surfaces memories automatically
//! when context triggers them, using 4-signal (or 3-signal ACT-R) scoring.
//!
//! NEVER imports engine.rs (Rule 06).
//! Components received via constructor.

use tracing::debug;

use crate::config::AutoInvokeConfig;
use crate::models::*;
use crate::storage::database::DatabaseManager;

/// Scored result from auto-invocation.
#[derive(Debug, Clone, serde::Serialize)]
pub struct InvokeResult {
    pub fact_id: String,
    pub content: String,
    pub fact_type: String,
    pub score: f64,
    pub signals: Signals,
    pub contextual_description: String,
}

/// Signal values for a scored fact.
#[derive(Debug, Clone, serde::Serialize)]
pub struct Signals {
    pub similarity: f64,
    pub recency: f64,
    pub frequency: f64,
    pub trust: f64,
}

/// Multi-signal memory auto-invocation.
///
/// Replaces AutoRecall with richer scoring.
pub struct AutoInvoker<'a> {
    db: &'a DatabaseManager,
    config: AutoInvokeConfig,
}

impl<'a> AutoInvoker<'a> {
    pub fn new(db: &'a DatabaseManager, config: AutoInvokeConfig) -> Self {
        Self { db, config }
    }

    /// Get relevant context for a session or query.
    ///
    /// Python source: AutoInvoker.get_session_context()
    ///
    /// Returns a formatted string of relevant memories suitable
    /// for injection into an AI's system prompt.
    pub fn get_session_context(&self, query: &str, profile_id: &str) -> String {
        if !self.config.enabled {
            return String::new();
        }

        let results = self.invoke(query, profile_id, self.config.max_memories_injected);
        if results.is_empty() {
            return String::new();
        }

        self.format_for_injection(&results)
    }

    /// Get relevant memories for a specific query as structured data.
    ///
    /// Python source: AutoInvoker.get_query_context()
    pub fn get_query_context(&self, query: &str, profile_id: &str) -> Vec<InvokeResult> {
        if !self.config.enabled {
            return vec![];
        }

        self.invoke(query, profile_id, self.config.max_memories_injected)
    }

    /// Run multi-signal scoring to find relevant memories.
    ///
    /// Python source: AutoInvoker.invoke()
    ///
    /// Algorithm:
    /// 1. Get candidate facts (by text search, since no VectorStore in Rust).
    /// 2. For each candidate, compute multi-signal score.
    /// 3. Apply FOK gating (reject scores < threshold).
    /// 4. Return top-K ranked results with contextual descriptions.
    pub fn invoke(
        &self,
        query: &str,
        profile_id: &str,
        limit: usize,
    ) -> Vec<InvokeResult> {
        // Step 1: Get candidates via text search (Mode A degradation path)
        let candidates = self.get_candidates(query, profile_id, limit * self.config.candidate_multiplier);
        if candidates.is_empty() {
            return vec![];
        }

        // Step 2: Score each candidate
        let mut scored: Vec<(String, f64, Signals)> = candidates.iter()
            .map(|(fact_id, similarity)| {
                let signals = self.compute_signals(fact_id, profile_id, *similarity);
                let score = self.combine_signals(&signals);
                (fact_id.clone(), score, signals)
            })
            .collect();

        // Step 3: Sort by combined score descending
        scored.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));

        // Step 4: FOK gating
        let gated: Vec<_> = scored.into_iter()
            .filter(|(_, score, _)| *score >= self.config.fok_threshold)
            .take(limit)
            .collect();

        // Step 5: Enrich with fact content and contextual description
        let mut results = Vec::new();
        for (fact_id, score, signals) in gated {
            if let Some(result) = self.enrich_result(&fact_id, score, &signals, profile_id) {
                results.push(result);
            }
        }

        results
    }

    /// Get candidate facts via text search (Mode A degradation).
    ///
    /// Python source: AutoInvoker._get_candidates()
    fn get_candidates(
        &self,
        query: &str,
        profile_id: &str,
        top_k: usize,
    ) -> Vec<(String, f64)> {
        // Use FTS search as the primary candidate source
        let search_query = query.split_whitespace()
            .take(10)
            .collect::<Vec<_>>()
            .join(" OR ");

        match self.db.search_fts(&search_query, top_k as i64) {
            Ok(facts) => facts.into_iter()
                .filter(|f| f.profile_id == profile_id)
                .map(|f| (f.fact_id, 0.0)) // similarity=0 for text fallback
                .collect(),
            Err(_) => {
                // Fallback: get recent facts
                match self.db.get_facts_by_profile(profile_id, top_k as i64) {
                    Ok(facts) => facts.into_iter()
                        .map(|f| (f.fact_id, 0.0))
                        .collect(),
                    Err(_) => vec![],
                }
            }
        }
    }

    /// Compute all signals for a single fact.
    ///
    /// Python source: AutoInvoker._compute_signals()
    fn compute_signals(
        &self,
        fact_id: &str,
        profile_id: &str,
        similarity: f64,
    ) -> Signals {
        Signals {
            similarity,
            recency: self.compute_recency(fact_id),
            frequency: self.compute_frequency(fact_id, profile_id),
            trust: self.compute_trust(fact_id, profile_id),
        }
    }

    /// Recency from fact_access_log.MAX(accessed_at).
    ///
    /// Python source: AutoInvoker._compute_recency()
    /// SYNC: formula exp(-0.01 * seconds) and cold start default 0.1 must match Python
    fn compute_recency(&self, fact_id: &str) -> f64 {
        match self.db.get_latest_access_time(fact_id) {
            Ok(Some(accessed_at)) => {
                if let Ok(last_dt) = chrono::DateTime::parse_from_rfc3339(&accessed_at) {
                    let now = chrono::Utc::now();
                    let seconds_since = (now.signed_duration_since(last_dt)).num_seconds().max(0) as f64;
                    (-0.01_f64 * seconds_since).exp().max(0.01)
                } else {
                    0.1 // Parse failure
                }
            }
            _ => 0.1, // Cold start default
        }
    }

    /// Frequency from access_count, normalized via log1p.
    ///
    /// Python source: AutoInvoker._compute_frequency()
    fn compute_frequency(&self, fact_id: &str, profile_id: &str) -> f64 {
        let count = match self.db.get_fact_by_id(fact_id) {
            Ok(Some(f)) => f.access_count as f64,
            _ => return 0.0,
        };

        // Get max access count in profile for normalization
        let facts = match self.db.get_facts_by_profile(profile_id, 10000) {
            Ok(f) => f,
            Err(_) => return 0.0,
        };

        let max_count = facts.iter()
            .map(|f| f.access_count as f64)
            .fold(1.0_f64, f64::max);

        (count + 1.0).ln() / (max_count + 1.0).ln()
    }

    /// Trust score (default 0.5, uniform prior).
    ///
    /// Python source: AutoInvoker._compute_trust()
    fn compute_trust(&self, fact_id: &str, profile_id: &str) -> f64 {
        match self.db.get_trust_score(profile_id, fact_id) {
            Ok(Some(score)) => score,
            _ => 0.5, // Default trust
        }
    }

    /// Combine signals into a single score using configured weights.
    ///
    /// Python source: AutoInvoker._combine_signals()
    ///
    /// 4-signal mode (default):
    ///   score = 0.40*sim + 0.25*rec + 0.20*freq + 0.15*trust
    ///
    /// Mode A degradation (no embeddings, similarity=0):
    ///   score = 0.00*sim + 0.40*rec + 0.35*freq + 0.25*trust
    fn combine_signals(&self, signals: &Signals) -> f64 {
        let weights = if signals.similarity == 0.0 {
            // Mode A degradation
            &self.config.mode_a_weights
        } else {
            &self.config.weights
        };

        let sim_w = weights.get("similarity").copied().unwrap_or(0.40);
        let rec_w = weights.get("recency").copied().unwrap_or(0.25);
        let freq_w = weights.get("frequency").copied().unwrap_or(0.20);
        let trust_w = weights.get("trust").copied().unwrap_or(0.15);

        sim_w * signals.similarity
            + rec_w * signals.recency
            + freq_w * signals.frequency
            + trust_w * signals.trust
    }

    /// Load full fact + contextual description for a scored result.
    ///
    /// Python source: AutoInvoker._enrich_result()
    fn enrich_result(
        &self,
        fact_id: &str,
        score: f64,
        signals: &Signals,
        _profile_id: &str,
    ) -> Option<InvokeResult> {
        let fact = self.db.get_fact_by_id(fact_id).ok()??;

        // Skip archived facts unless config allows
        if fact.lifecycle == MemoryLifecycle::Archived && !self.config.include_archived {
            return None;
        }

        let ctx_desc = self.db.get_fact_context(fact_id)
            .ok()
            .flatten()
            .map(|c| c.contextual_description)
            .unwrap_or_default();

        Some(InvokeResult {
            fact_id: fact_id.into(),
            content: fact.content,
            fact_type: fact.fact_type.as_str().into(),
            score,
            signals: signals.clone(),
            contextual_description: ctx_desc,
        })
    }

    /// Format results for system prompt injection.
    ///
    /// Python source: AutoInvoker.format_for_injection()
    fn format_for_injection(&self, results: &[InvokeResult]) -> String {
        if results.is_empty() {
            return String::new();
        }

        let mut lines = vec!["# Relevant Memory Context".to_string(), String::new()];

        for r in results {
            let preview = if r.content.len() > 200 {
                &r.content[..200]
            } else {
                &r.content
            };
            let mut line = format!("- [{}] {}", r.fact_type, preview);
            if !r.contextual_description.is_empty() {
                line.push_str(&format!("\n  > Context: {}", r.contextual_description));
            }
            lines.push(line);
        }

        lines.push(String::new());
        lines.push(format!(
            "_Auto-invoked {} memories (FOK >= {})_",
            results.len(),
            self.config.fok_threshold
        ));

        lines.join("\n")
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn test_db() -> DatabaseManager {
        let dir = std::env::temp_dir().join(format!("slmrs_ai_{}", new_id()));
        DatabaseManager::new(&dir.join("test.db")).unwrap()
    }

    #[test]
    fn test_disabled_returns_empty() {
        let db = test_db();
        let config = AutoInvokeConfig {
            enabled: false,
            ..Default::default()
        };
        let invoker = AutoInvoker::new(&db, config);

        let ctx = invoker.get_session_context("test query", "default");
        assert!(ctx.is_empty());
    }

    #[test]
    fn test_invoke_empty_profile() {
        let db = test_db();
        let config = AutoInvokeConfig::default();
        let invoker = AutoInvoker::new(&db, config);

        let results = invoker.invoke("test query", "default", 10);
        assert!(results.is_empty());
    }

    #[test]
    fn test_combine_signals_default_weights() {
        let db = test_db();
        let config = AutoInvokeConfig::default();
        let invoker = AutoInvoker::new(&db, config);

        let signals = Signals {
            similarity: 0.8,
            recency: 0.5,
            frequency: 0.3,
            trust: 0.7,
        };

        let score = invoker.combine_signals(&signals);
        // 0.40*0.8 + 0.25*0.5 + 0.20*0.3 + 0.15*0.7
        // = 0.32 + 0.125 + 0.06 + 0.105 = 0.61
        assert!((score - 0.61).abs() < 0.01, "expected ~0.61, got {score}");
    }

    #[test]
    fn test_combine_signals_mode_a_degradation() {
        let db = test_db();
        let config = AutoInvokeConfig::default();
        let invoker = AutoInvoker::new(&db, config);

        let signals = Signals {
            similarity: 0.0, // No embeddings
            recency: 0.5,
            frequency: 0.3,
            trust: 0.7,
        };

        let score = invoker.combine_signals(&signals);
        // Mode A weights: 0.00*0 + 0.40*0.5 + 0.35*0.3 + 0.25*0.7
        // = 0 + 0.20 + 0.105 + 0.175 = 0.48
        assert!((score - 0.48).abs() < 0.01, "expected ~0.48, got {score}");
    }

    #[test]
    fn test_format_for_injection() {
        let db = test_db();
        let config = AutoInvokeConfig::default();
        let invoker = AutoInvoker::new(&db, config);

        let results = vec![InvokeResult {
            fact_id: "test1".into(),
            content: "Chris prefers Rust".into(),
            fact_type: "semantic".into(),
            score: 0.8,
            signals: Signals {
                similarity: 0.9,
                recency: 0.5,
                frequency: 0.3,
                trust: 0.7,
            },
            contextual_description: "Language preference".into(),
        }];

        let output = invoker.format_for_injection(&results);
        assert!(output.contains("Relevant Memory Context"));
        assert!(output.contains("Chris prefers Rust"));
        assert!(output.contains("Language preference"));
        assert!(output.contains("Auto-invoked 1 memories"));
    }
}
