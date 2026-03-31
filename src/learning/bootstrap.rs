//! Synthetic training data generation for cold-start ML.
//!
//! Python source: learning/bootstrap.py
//!
//! SyntheticBootstrap -> class SyntheticBootstrap
//! generate()         -> SyntheticBootstrap.generate()
//!
//! 4 strategies:
//!   1. Access-based: facts with >=5 accesses -> positive for keywords
//!   2. Importance-based: high importance (>=8) -> positive for entities
//!   3. Recency-based: recent facts -> positive (0.8 label)
//!   4. Pattern-based: inferred from behavioral patterns

use std::collections::HashMap;

use crate::learning::features::{FeatureVector, FEATURE_DIM, FEATURE_NAMES};
use crate::models::{AtomicFact, BehavioralPattern};
use crate::storage::database::DatabaseManager;

/// SYNC: must match Python bootstrap.py access threshold (>= 5)
const ACCESS_THRESHOLD: i32 = 5;

/// SYNC: must match Python bootstrap.py importance threshold (>= 8)
const IMPORTANCE_THRESHOLD: f64 = 8.0;

/// SYNC: must match Python bootstrap.py recency window (30 days)
const RECENCY_DAYS: i64 = 30;

/// SYNC: must match Python bootstrap.py default count (200)
const DEFAULT_COUNT: usize = 200;

/// Common stopwords to filter from keyword extraction.
///
/// Python source: _STOPWORDS frozenset
const STOPWORDS: &[&str] = &[
    "the", "a", "an", "is", "are", "was", "were", "be", "been",
    "being", "have", "has", "had", "do", "does", "did", "will",
    "would", "could", "should", "may", "might", "can", "shall",
    "to", "of", "in", "for", "on", "with", "at", "by", "from",
    "as", "into", "through", "during", "before", "after", "above",
    "below", "between", "and", "but", "or", "not", "no", "if",
    "then", "than", "that", "this", "it", "its", "i", "we", "you",
    "he", "she", "they", "me", "us", "him", "her", "them",
];

/// Generate synthetic training data from existing facts.
///
/// Python source: class SyntheticBootstrap
pub struct SyntheticBootstrap<'a> {
    db: &'a DatabaseManager,
}

impl<'a> SyntheticBootstrap<'a> {
    pub fn new(db: &'a DatabaseManager) -> Self {
        Self { db }
    }

    /// Generate synthetic training data from existing facts.
    /// Returns up to `count` FeatureVectors (default 200).
    ///
    /// Python source: SyntheticBootstrap.generate()
    pub fn generate(
        &self,
        profile_id: &str,
        count: Option<usize>,
    ) -> anyhow::Result<Vec<FeatureVector>> {
        let max_count = count.unwrap_or(DEFAULT_COUNT);
        let facts = self.db.get_facts_by_profile(profile_id, 500)?;
        if facts.is_empty() {
            return Ok(vec![]);
        }

        let mut training_data = Vec::new();

        // Strategy 1: Access-based
        self.generate_access_based(&facts, &mut training_data);

        // Strategy 2: Importance-based
        self.generate_importance_based(&facts, &mut training_data);

        // Strategy 3: Recency-based
        self.generate_recency_based(&facts, &mut training_data);

        // Strategy 4: Pattern-based
        if let Ok(patterns) = self.db.get_behavioral_patterns(profile_id, 100) {
            self.generate_pattern_based(&facts, &patterns, &mut training_data);
        }

        // Truncate to count - Python uses _diverse_sample but we keep it simple
        training_data.truncate(max_count);
        Ok(training_data)
    }

    /// Strategy 1: Facts accessed >= 5 times are positive for their keywords.
    ///
    /// Python source: SyntheticBootstrap._access_based()
    fn generate_access_based(
        &self,
        facts: &[AtomicFact],
        out: &mut Vec<FeatureVector>,
    ) {
        let high_access: Vec<&AtomicFact> = facts
            .iter()
            .filter(|f| f.access_count >= ACCESS_THRESHOLD)
            .collect();

        for fact in &high_access {
            let keywords = extract_keywords(&fact.content, 3);
            if keywords.is_empty() {
                continue;
            }
            let query = keywords.join(" ");

            // Positive example for the accessed fact
            out.push(FeatureVector {
                fact_id: fact.fact_id.clone(),
                query_id: query.clone(),
                features: synthetic_features(&[
                    ("semantic_score", 0.85),
                    ("bm25_score", 0.6),
                    ("fact_trust_score", fact.confidence),
                    ("access_count", fact.access_count as f64),
                ]),
                label: Some(1.0),
            });

            // Negative examples: facts with different entities
            for neg in find_negatives(facts, fact, 2) {
                out.push(FeatureVector {
                    fact_id: neg.fact_id.clone(),
                    query_id: query.clone(),
                    features: synthetic_features(&[
                        ("semantic_score", 0.2),
                        ("bm25_score", 0.1),
                        ("fact_trust_score", neg.confidence),
                        ("access_count", neg.access_count as f64),
                    ]),
                    label: Some(0.0),
                });
            }
        }
    }

    /// Strategy 2: High-importance facts (>= 8) are positive for their entities.
    ///
    /// Python source: SyntheticBootstrap._importance_based()
    fn generate_importance_based(
        &self,
        facts: &[AtomicFact],
        out: &mut Vec<FeatureVector>,
    ) {
        let important: Vec<&AtomicFact> = facts
            .iter()
            .filter(|f| f.importance >= IMPORTANCE_THRESHOLD)
            .collect();

        for fact in &important {
            // Use entities as query, fall back to keywords from content
            let query = if !fact.entities.is_empty() {
                fact.entities.iter().take(5).cloned().collect::<Vec<_>>().join(" ")
            } else {
                let keywords = extract_keywords(&fact.content, 3);
                if keywords.is_empty() {
                    continue;
                }
                keywords.join(" ")
            };

            // Positive example
            out.push(FeatureVector {
                fact_id: fact.fact_id.clone(),
                query_id: query.clone(),
                features: synthetic_features(&[
                    ("semantic_score", 0.8),
                    ("entity_score", 0.7),
                    ("fact_trust_score", fact.confidence),
                    ("fact_confidence", fact.confidence),
                    ("access_count", fact.access_count as f64),
                ]),
                label: Some(1.0),
            });

            // Negative examples
            for neg in find_negatives(facts, fact, 2) {
                out.push(FeatureVector {
                    fact_id: neg.fact_id.clone(),
                    query_id: query.clone(),
                    features: synthetic_features(&[
                        ("semantic_score", 0.2),
                        ("entity_score", 0.1),
                        ("fact_trust_score", neg.confidence),
                        ("fact_confidence", neg.confidence),
                        ("access_count", neg.access_count as f64),
                    ]),
                    label: Some(0.0),
                });
            }
        }
    }

    /// Strategy 3: Recent facts get moderate positive labels.
    ///
    /// Python source: SyntheticBootstrap._recency_based()
    fn generate_recency_based(
        &self,
        facts: &[AtomicFact],
        out: &mut Vec<FeatureVector>,
    ) {
        let cutoff = chrono::Utc::now() - chrono::Duration::days(RECENCY_DAYS);
        let cutoff_str = cutoff.to_rfc3339_opts(chrono::SecondsFormat::Secs, true);

        // Facts are already sorted by created_at DESC from the query
        let recent: Vec<&AtomicFact> = facts
            .iter()
            .take(30)
            .filter(|f| f.created_at >= cutoff_str)
            .collect();

        if recent.len() < 4 {
            return;
        }

        let mut seen_queries = std::collections::HashSet::new();
        for fact in recent.iter().take(15) {
            let keywords = extract_keywords(&fact.content, 3);
            if keywords.is_empty() {
                continue;
            }
            let query = keywords.join(" ");
            if seen_queries.contains(&query) {
                continue;
            }
            seen_queries.insert(query.clone());

            // Positive: recent fact
            out.push(FeatureVector {
                fact_id: fact.fact_id.clone(),
                query_id: query.clone(),
                features: synthetic_features(&[
                    ("semantic_score", 0.6),
                    ("bm25_score", 0.5),
                    ("temporal_score", 0.9),
                    ("fact_age_days", 5.0),
                    ("fact_trust_score", fact.confidence),
                    ("access_count", fact.access_count as f64),
                ]),
                label: Some(0.8),
            });

            // Weak negative: older fact about same topic
            for older in facts.iter().skip(30) {
                let content_lower = older.content.to_lowercase();
                if keywords.iter().any(|kw| content_lower.contains(kw)) {
                    out.push(FeatureVector {
                        fact_id: older.fact_id.clone(),
                        query_id: query.clone(),
                        features: synthetic_features(&[
                            ("semantic_score", 0.4),
                            ("bm25_score", 0.3),
                            ("temporal_score", 0.2),
                            ("fact_age_days", 90.0),
                            ("fact_trust_score", older.confidence),
                            ("access_count", older.access_count as f64),
                        ]),
                        label: Some(0.3),
                    });
                    break;
                }
            }
        }
    }

    /// Strategy 4: Use behavioral patterns to generate pattern-matched examples.
    ///
    /// Not in Python upstream (Rust extension). Creates positives from patterns
    /// whose pattern_key matches fact entities, and negatives from unmatched facts.
    fn generate_pattern_based(
        &self,
        facts: &[AtomicFact],
        patterns: &[BehavioralPattern],
        out: &mut Vec<FeatureVector>,
    ) {
        if patterns.is_empty() {
            return;
        }

        for pattern in patterns.iter().take(10) {
            let query = format!("{} {}", pattern.pattern_type, pattern.pattern_key);

            // Positive: facts whose entities match the pattern key
            for fact in facts.iter().take(50) {
                let content_lower = fact.content.to_lowercase();
                let key_lower = pattern.pattern_key.to_lowercase();
                if content_lower.contains(&key_lower)
                    || fact.entities.iter().any(|e| e.to_lowercase().contains(&key_lower))
                {
                    out.push(FeatureVector {
                        fact_id: fact.fact_id.clone(),
                        query_id: query.clone(),
                        features: synthetic_features(&[
                            ("semantic_score", 0.75),
                            ("entity_score", 0.65),
                            ("topic_affinity", pattern.confidence),
                            ("fact_trust_score", fact.confidence),
                            ("access_count", fact.access_count as f64),
                        ]),
                        label: Some(1.0),
                    });
                    break;
                }
            }

            // Negative: first fact that does NOT match the pattern
            for fact in facts.iter().rev().take(10) {
                let content_lower = fact.content.to_lowercase();
                let key_lower = pattern.pattern_key.to_lowercase();
                if !content_lower.contains(&key_lower)
                    && !fact.entities.iter().any(|e| e.to_lowercase().contains(&key_lower))
                {
                    out.push(FeatureVector {
                        fact_id: fact.fact_id.clone(),
                        query_id: query.clone(),
                        features: synthetic_features(&[
                            ("semantic_score", 0.15),
                            ("entity_score", 0.05),
                            ("topic_affinity", 0.0),
                            ("fact_trust_score", fact.confidence),
                            ("access_count", fact.access_count as f64),
                        ]),
                        label: Some(0.0),
                    });
                    break;
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Module-level helpers (stateless)
// ---------------------------------------------------------------------------

/// Create a feature map initialized to 0.0 for all FEATURE_NAMES, then apply overrides.
///
/// Python source: _build_record() (builds a dict, but Rust version builds a full FeatureVector)
fn synthetic_features(overrides: &[(&str, f64)]) -> HashMap<String, f64> {
    let mut features = HashMap::with_capacity(FEATURE_DIM);
    for name in FEATURE_NAMES.iter() {
        features.insert(name.to_string(), 0.0);
    }
    for (name, val) in overrides {
        features.insert(name.to_string(), *val);
    }
    features
}

/// Extract top-N keywords from text by frequency, filtering stopwords.
///
/// Python source: _extract_keywords()
fn extract_keywords(content: &str, max: usize) -> Vec<String> {
    if content.is_empty() {
        return vec![];
    }

    // Count word frequencies (matching Python's Counter approach)
    let mut counts: HashMap<String, usize> = HashMap::new();
    for word in content.split(|c: char| !c.is_alphanumeric() && c != '_') {
        let lower = word.to_lowercase();
        if lower.len() > 2 && !STOPWORDS.contains(&lower.as_str()) {
            *counts.entry(lower).or_insert(0) += 1;
        }
    }

    // Sort by frequency descending, take top N
    let mut sorted: Vec<(String, usize)> = counts.into_iter().collect();
    sorted.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    sorted.into_iter().take(max).map(|(w, _)| w).collect()
}

/// Find facts dissimilar to the anchor (different entities).
///
/// Python source: SyntheticBootstrap._find_negatives()
fn find_negatives<'a>(
    facts: &'a [AtomicFact],
    anchor: &AtomicFact,
    limit: usize,
) -> Vec<&'a AtomicFact> {
    let anchor_entities: std::collections::HashSet<String> = anchor
        .entities
        .iter()
        .map(|e| e.to_lowercase())
        .collect();

    let mut negatives = Vec::new();
    for fact in facts {
        if fact.fact_id == anchor.fact_id {
            continue;
        }
        let fact_entities: std::collections::HashSet<String> = fact
            .entities
            .iter()
            .map(|e| e.to_lowercase())
            .collect();
        // No overlap in entities means it's a good negative
        if anchor_entities.is_disjoint(&fact_entities) {
            negatives.push(fact);
            if negatives.len() >= limit {
                break;
            }
        }
    }
    negatives
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::models::{new_id, now_iso, MemoryRecord};

    /// Create a DatabaseManager with a temp-file DB for testing.
    fn test_db() -> DatabaseManager {
        let dir = std::env::temp_dir().join(format!("slmrs_bootstrap_test_{}", new_id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("test.db");
        DatabaseManager::new(&path).unwrap()
    }

    /// Insert a fact into the DB, creating a parent memory record to satisfy FK.
    /// Uses profile_id "default" which is auto-created by the schema.
    fn insert_fact(
        db: &DatabaseManager,
        content: &str,
        importance: f64,
        access_count: i32,
        entities: Vec<String>,
    ) -> AtomicFact {
        let mem_id = new_id();
        let mem = MemoryRecord {
            memory_id: mem_id.clone(),
            profile_id: "default".into(),
            content: content.into(),
            ..Default::default()
        };
        db.store_memory(&mem).unwrap();

        let fact = AtomicFact {
            fact_id: new_id(),
            memory_id: mem_id,
            profile_id: "default".into(),
            content: content.into(),
            importance,
            access_count,
            entities,
            confidence: 0.9,
            created_at: now_iso(),
            ..Default::default()
        };
        db.store_fact(&fact).unwrap();
        fact
    }

    #[test]
    fn test_generate_empty_db() {
        let db = test_db();
        let bootstrap = SyntheticBootstrap::new(&db);
        let result = bootstrap.generate("nonexistent", None).unwrap();
        assert!(result.is_empty());
    }

    #[test]
    fn test_generate_access_based() {
        let db = test_db();
        insert_fact(
            &db,
            "Rust programming language memory safety concurrency",
            5.0,
            10, // above ACCESS_THRESHOLD
            vec!["rust".into(), "programming".into()],
        );

        // Add a dissimilar fact for negative examples
        insert_fact(
            &db,
            "cooking Italian pasta recipes kitchen",
            5.0,
            1,
            vec!["cooking".into(), "italian".into()],
        );

        let bootstrap = SyntheticBootstrap::new(&db);
        let results = bootstrap.generate("default", None).unwrap();

        assert!(!results.is_empty());
        // Should have at least one positive (label=1.0)
        let positives: Vec<_> = results.iter().filter(|r| r.label == Some(1.0)).collect();
        assert!(!positives.is_empty());
        // Positive should have high semantic_score
        let pos = &positives[0];
        assert!(pos.features["semantic_score"] > 0.8);
        assert!(pos.features["bm25_score"] > 0.5);
    }

    #[test]
    fn test_generate_importance_based() {
        let db = test_db();
        insert_fact(
            &db,
            "critical security vulnerability discovered",
            9.0, // above IMPORTANCE_THRESHOLD
            2,
            vec!["security".into(), "vulnerability".into()],
        );

        // Add a dissimilar fact for negatives
        insert_fact(
            &db,
            "holiday vacation planning beach resort",
            3.0,
            0,
            vec!["vacation".into(), "travel".into()],
        );

        let bootstrap = SyntheticBootstrap::new(&db);
        let results = bootstrap.generate("default", None).unwrap();

        let positives: Vec<_> = results.iter().filter(|r| r.label == Some(1.0)).collect();
        assert!(!positives.is_empty());
        // Importance-based positive should have high entity_score
        let has_entity_score = positives.iter().any(|p| p.features["entity_score"] >= 0.7);
        assert!(has_entity_score);
    }

    #[test]
    fn test_generate_recency_based() {
        let db = test_db();

        // Insert enough recent facts (need >= 4 for recency strategy)
        for i in 0..6 {
            insert_fact(
                &db,
                &format!("recent memory about project alpha version {}", i),
                5.0,
                1,
                vec!["project".into()],
            );
        }

        let bootstrap = SyntheticBootstrap::new(&db);
        let results = bootstrap.generate("default", None).unwrap();

        // Should have some recency-based results with label 0.8
        let recency: Vec<_> = results.iter().filter(|r| r.label == Some(0.8)).collect();
        assert!(!recency.is_empty());
        // Should have moderate temporal_score
        let rec = &recency[0];
        assert!(rec.features["temporal_score"] > 0.5);
        assert!(rec.features["fact_age_days"] < 30.0);
    }

    #[test]
    fn test_count_limit() {
        let db = test_db();

        // Insert many high-access facts to generate lots of training data
        for i in 0..50 {
            insert_fact(
                &db,
                &format!("frequently accessed fact number {} about topic {}", i, i * 7),
                5.0,
                10,
                vec![format!("entity_{}", i)],
            );
        }

        let bootstrap = SyntheticBootstrap::new(&db);
        let results = bootstrap.generate("default", Some(5)).unwrap();
        assert!(results.len() <= 5);
    }

    #[test]
    fn test_extract_keywords() {
        let keywords = extract_keywords("The quick brown fox jumps over the lazy dog", 3);
        // "the", "over" are stopwords; remaining: quick, brown, fox, jumps, lazy, dog
        assert!(keywords.len() <= 3);
        assert!(!keywords.contains(&"the".to_string()));
        assert!(!keywords.contains(&"over".to_string()));

        // Short words (<= 2 chars) should be filtered
        let keywords2 = extract_keywords("I am a go to it", 5);
        assert!(keywords2.is_empty());

        // Max limit is respected
        let keywords3 = extract_keywords(
            "programming language compiler runtime interpreter debugger profiler",
            2,
        );
        assert!(keywords3.len() <= 2);

        // Empty string returns empty
        let keywords4 = extract_keywords("", 3);
        assert!(keywords4.is_empty());
    }

    #[test]
    fn test_synthetic_features() {
        let features = synthetic_features(&[
            ("semantic_score", 0.85),
            ("bm25_score", 0.6),
        ]);
        // Should have all FEATURE_DIM keys
        assert_eq!(features.len(), FEATURE_DIM);
        // Overrides should be applied
        assert!((features["semantic_score"] - 0.85).abs() < 1e-6);
        assert!((features["bm25_score"] - 0.6).abs() < 1e-6);
        // Non-overridden should be 0.0
        assert!(features["entity_score"].abs() < 1e-6);
        assert!(features["temporal_score"].abs() < 1e-6);
    }
}
