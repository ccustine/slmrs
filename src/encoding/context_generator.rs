//! Generate contextual descriptions for facts (A-MEM pattern).
//!
//! Python source: encoding/context_generator.py
//!
//! WHY a memory matters, not just WHAT it says. Enriches retrieval by
//! providing a secondary searchable signal and helps consolidation
//! understand memory relationships.
//!
//! ContextGenerator  -> class ContextGenerator (encoding/context_generator.py)
//! ContextResult     -> @dataclass ContextResult (encoding/context_generator.py)
//! generate()        -> ContextGenerator.generate()
//! rules_based()     -> ContextGenerator._rules_based()
//! llm_based()       -> ContextGenerator._llm_based()
//!
//! SYNC constants:
//!   type_labels map      -> _rules_based() type_labels dict
//!   signal_labels map    -> _rules_based() signal_labels dict
//!   STOP_WORDS           -> _rules_based() stop set
//!   LLM prompt template  -> _llm_based() prompt string
//!
//! NEVER imports engine.rs (Rule 06).
//! Receives LLM backbone via constructor, not engine.

use tracing::debug;

use crate::llm::LlmBackbone;
use crate::models::{AtomicFact, FactType, SignalType};

/// Immutable result of context generation.
#[derive(Debug, Clone)]
pub struct ContextResult {
    pub description: String,
    pub keywords: Vec<String>,
    /// "rules" | "ollama" | "cloud"
    pub generated_by: String,
}

/// Generates WHY a memory matters, not just WHAT it says.
///
/// Mode A: deterministic template-based (zero LLM).
/// Mode B: Ollama LLM one-sentence generation.
/// Mode C: Cloud LLM high-quality generation.
pub struct ContextGenerator<'a> {
    llm: Option<&'a LlmBackbone>,
}

impl<'a> ContextGenerator<'a> {
    pub fn new(llm: Option<&'a LlmBackbone>) -> Self {
        Self { llm }
    }

    /// Generate contextual description for a fact.
    ///
    /// Python source: ContextGenerator.generate()
    pub async fn generate(&self, fact: &AtomicFact, mode: &str) -> ContextResult {
        if mode == "a" || self.llm.is_none() {
            return self.rules_based(fact);
        }

        match self.llm_based(fact, mode).await {
            Some(result) => result,
            None => {
                debug!("Context generation LLM failed, falling back to rules");
                self.rules_based(fact)
            }
        }
    }

    /// Deterministic template for Mode A (zero LLM).
    ///
    /// Python source: ContextGenerator._rules_based()
    ///
    /// Template:
    /// 'This {fact_type} about {entities} records {signal_type}
    /// observed on {observation_date} regarding {topic}.'
    pub fn rules_based(&self, fact: &AtomicFact) -> ContextResult {
        let entities_str = if fact.canonical_entities.is_empty() {
            "general knowledge".to_string()
        } else {
            fact.canonical_entities.iter().take(5).cloned().collect::<Vec<_>>().join(", ")
        };

        let date_str = fact.observation_date.as_deref()
            .unwrap_or_else(|| {
                // Safe char-boundary truncation for date prefix
                let end = fact.created_at.char_indices()
                    .nth(10)
                    .map(|(i, _)| i)
                    .unwrap_or(fact.created_at.len());
                &fact.created_at[..end]
            });

        let topic = {
            // Safe char-boundary truncation at ~60 chars
            let end = fact.content.char_indices()
                .nth(60)
                .map(|(i, _)| i)
                .unwrap_or(fact.content.len());
            fact.content[..end].trim_end_matches('.').to_string()
        };

        // SYNC: Python type_labels dict in _rules_based()
        let type_label = match fact.fact_type {
            FactType::Episodic => "episodic event",
            FactType::Semantic => "semantic knowledge",
            FactType::Opinion => "opinion or preference",
            FactType::Temporal => "time-bounded event",
        };

        // SYNC: Python signal_labels dict in _rules_based()
        let signal_label = match fact.signal_type {
            SignalType::Factual => "factual information",
            SignalType::Emotional => "emotional context",
            SignalType::Temporal => "temporal relationship",
            SignalType::Opinion => "subjective judgment",
            SignalType::Request => "a request or action item",
            SignalType::Social => "social interaction",
        };

        let description = format!(
            "This {type_label} about {entities_str} records {signal_label} \
             observed on {date_str} regarding {topic}."
        );

        // Extract keywords from entities + content significant words
        let mut keywords: Vec<String> = fact.canonical_entities.iter()
            .take(5)
            .cloned()
            .collect();

        /// SYNC: must match stop set in Python _rules_based()
        const STOP_WORDS: &[&str] = &[
            "this", "that", "with", "from", "about",
            "which", "their", "there", "would", "could", "should",
        ];

        let content_words: Vec<String> = fact.content.split_whitespace()
            .filter(|w| w.len() > 4)
            .take(10)
            .map(|w| w.to_lowercase().trim_matches(|c: char| c.is_ascii_punctuation()).to_string())
            .filter(|w| !w.is_empty() && !STOP_WORDS.contains(&w.as_str()))
            .collect();

        for w in content_words {
            if !keywords.iter().any(|k| k.to_lowercase() == w) {
                keywords.push(w);
            }
            if keywords.len() >= 10 {
                break;
            }
        }

        ContextResult {
            description,
            keywords,
            generated_by: "rules".into(),
        }
    }

    /// LLM-generated contextual description for Mode B/C.
    ///
    /// Python source: ContextGenerator._llm_based()
    async fn llm_based(&self, fact: &AtomicFact, mode: &str) -> Option<ContextResult> {
        let llm = self.llm?;
        if !llm.is_available() {
            return None;
        }

        let entities_str = fact.canonical_entities.iter()
            .take(5)
            .cloned()
            .collect::<Vec<_>>()
            .join(", ");

        let prompt = format!(
            "You are a memory analyst. Given a memory fact, write ONE sentence \
             explaining WHY this memory would be useful to recall in the future. \
             Focus on what it reveals about the person, project, or decision - \
             not what it literally says.\n\n\
             Memory: {}\n\
             Type: {}\n\
             Entities: {}\n\n\
             Also extract 3-5 keywords that would help find this memory later.\n\n\
             Respond in this exact JSON format:\n\
             {{\"description\": \"...\", \"keywords\": [\"...\", \"...\"]}}",
            fact.content, fact.fact_type.as_str(), entities_str
        );

        let system = "You are a precise memory analyst. Respond ONLY with valid JSON.";

        let response = llm.generate(&prompt, system, None, None).await.ok()?;

        #[derive(serde::Deserialize)]
        struct LlmResponse {
            description: Option<String>,
            keywords: Option<Vec<String>>,
        }

        match serde_json::from_str::<LlmResponse>(&response) {
            Ok(parsed) => {
                let desc = parsed.description.unwrap_or_default();
                let desc = {
                    let end = desc.char_indices().nth(500).map(|(i, _)| i).unwrap_or(desc.len());
                    if end < desc.len() { desc[..end].to_string() } else { desc }
                };
                let kw = parsed.keywords.unwrap_or_default().into_iter().take(10).collect();
                let generated_by = if mode == "b" { "ollama" } else { "cloud" };

                Some(ContextResult {
                    description: desc,
                    keywords: kw,
                    generated_by: generated_by.into(),
                })
            }
            Err(_) => {
                debug!("LLM context response unparseable, falling back to rules");
                None
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::models::*;

    fn test_fact() -> AtomicFact {
        AtomicFact {
            fact_id: "test123".into(),
            content: "Chris prefers to use Rust for system-level programming projects".into(),
            fact_type: FactType::Semantic,
            signal_type: SignalType::Factual,
            canonical_entities: vec!["Chris".into(), "Rust".into()],
            observation_date: Some("2026-03-30".into()),
            created_at: "2026-03-30T12:00:00Z".into(),
            ..Default::default()
        }
    }

    #[test]
    fn test_rules_based_generates_description() {
        let ctx_gen = ContextGenerator::new(None);
        let fact = test_fact();
        let result = ctx_gen.rules_based(&fact);

        assert!(result.description.contains("semantic knowledge"));
        assert!(result.description.contains("Chris, Rust"));
        assert!(result.description.contains("factual information"));
        assert!(result.description.contains("2026-03-30"));
        assert_eq!(result.generated_by, "rules");
    }

    #[test]
    fn test_rules_based_keywords_include_entities() {
        let ctx_gen = ContextGenerator::new(None);
        let fact = test_fact();
        let result = ctx_gen.rules_based(&fact);

        assert!(result.keywords.contains(&"Chris".to_string()));
        assert!(result.keywords.contains(&"Rust".to_string()));
    }

    #[test]
    fn test_rules_based_keywords_include_content_words() {
        let ctx_gen = ContextGenerator::new(None);
        let fact = test_fact();
        let result = ctx_gen.rules_based(&fact);

        // "prefers", "system-level", "programming", "projects" are > 4 chars
        assert!(result.keywords.iter().any(|k| k == "prefers" || k == "programming"));
    }

    #[test]
    fn test_rules_based_no_entities() {
        let ctx_gen = ContextGenerator::new(None);
        let fact = AtomicFact {
            content: "The weather was nice today".into(),
            canonical_entities: vec![],
            ..Default::default()
        };
        let result = ctx_gen.rules_based(&fact);

        assert!(result.description.contains("general knowledge"));
    }

    #[test]
    fn test_rules_based_all_fact_types() {
        let ctx_gen = ContextGenerator::new(None);

        for (ft, expected) in [
            (FactType::Episodic, "episodic event"),
            (FactType::Semantic, "semantic knowledge"),
            (FactType::Opinion, "opinion or preference"),
            (FactType::Temporal, "time-bounded event"),
        ] {
            let fact = AtomicFact {
                content: "Test content here for checking".into(),
                fact_type: ft,
                ..Default::default()
            };
            let result = ctx_gen.rules_based(&fact);
            assert!(result.description.contains(expected), "expected '{expected}' in description for {ft:?}");
        }
    }

    #[tokio::test]
    async fn test_generate_mode_a_uses_rules() {
        let ctx_gen = ContextGenerator::new(None);
        let fact = test_fact();
        let result = ctx_gen.generate(&fact, "a").await;

        assert_eq!(result.generated_by, "rules");
        assert!(!result.description.is_empty());
    }
}
