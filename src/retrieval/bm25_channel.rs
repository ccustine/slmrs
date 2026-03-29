//! BM25Plus keyword search channel.
//!
//! Python source: retrieval/bm25_channel.py
//!
//! Bm25Channel struct -> class BM25Channel (retrieval/bm25_channel.py)
//!
//! Key methods:
//!   build_from_facts() -> ensure_loaded() - build index from fact corpus
//!   search()           -> search() - BM25+ scoring with tokenized query
//!   tokenize()         -> tokenize() - lowercase, split, stopword removal
//!
//! Self-contained BM25+ implementation (Python uses rank_bm25 library).
//! Python version persists the index; Rust rebuilds from facts on each use.

use std::collections::{HashMap, HashSet};
use regex::Regex;

use crate::models::AtomicFact;

// ---------------------------------------------------------------------------
// Stopwords
// ---------------------------------------------------------------------------

/// SYNC: stopword list must match Python retrieval/bm25_channel.py tokenize()
fn stopwords() -> HashSet<&'static str> {
    [
        "a", "an", "the", "is", "are", "was", "were", "be", "been", "being",
        "have", "has", "had", "do", "does", "did", "will", "would", "shall",
        "should", "may", "might", "must", "can", "could", "of", "in", "to",
        "for", "with", "on", "at", "from", "by", "as", "into", "through",
        "and", "but", "or", "nor", "not", "so", "yet", "if", "then", "than",
        "that", "this", "it", "its", "i", "me", "my", "we", "our", "you",
        "your", "he", "him", "his", "she", "her", "they", "them", "their",
    ].into_iter().collect()
}

// ---------------------------------------------------------------------------
// Tokenizer
// ---------------------------------------------------------------------------

/// Tokenize text: lowercase, split on regex, remove stopwords.
pub fn tokenize(text: &str) -> Vec<String> {
    let re = Regex::new(r"[a-zA-Z0-9][\w'-]*[a-zA-Z0-9]|[a-zA-Z0-9]").unwrap();
    let stops = stopwords();
    re.find_iter(&text.to_lowercase())
        .map(|m| m.as_str().to_string())
        .filter(|t| !stops.contains(t.as_str()))
        .collect()
}

// ---------------------------------------------------------------------------
// BM25Plus
// ---------------------------------------------------------------------------

/// Self-contained BM25+ scoring engine.
///
/// BM25+ adds a small delta (default 1.0) to prevent zero scores for
/// long documents containing query terms.
struct Bm25Plus {
    /// Term -> document frequency
    df: HashMap<String, usize>,
    /// Document lengths (in tokens)
    doc_lens: Vec<usize>,
    /// Average document length
    avgdl: f64,
    /// Number of documents
    n: usize,
    /// Per-document term frequencies: doc_idx -> term -> count
    tf: Vec<HashMap<String, usize>>,
    // Parameters
    k1: f64,
    b: f64,
    delta: f64,
}

impl Bm25Plus {
    fn new(corpus: &[Vec<String>], k1: f64, b: f64) -> Self {
        let n = corpus.len();
        let mut df: HashMap<String, usize> = HashMap::new();
        let mut doc_lens = Vec::with_capacity(n);
        let mut tf_all = Vec::with_capacity(n);

        for doc in corpus {
            doc_lens.push(doc.len());
            let mut tf: HashMap<String, usize> = HashMap::new();
            let mut seen: HashSet<&str> = HashSet::new();
            for token in doc {
                *tf.entry(token.clone()).or_insert(0) += 1;
                if seen.insert(token.as_str()) {
                    *df.entry(token.clone()).or_insert(0) += 1;
                }
            }
            tf_all.push(tf);
        }

        let total_len: usize = doc_lens.iter().sum();
        let avgdl = if n > 0 { total_len as f64 / n as f64 } else { 1.0 };

        Self {
            df,
            doc_lens,
            avgdl,
            n,
            tf: tf_all,
            k1,
            b,
            delta: 1.0,
        }
    }

    fn score(&self, query_tokens: &[String]) -> Vec<f64> {
        let mut scores = vec![0.0_f64; self.n];

        for term in query_tokens {
            let doc_freq = match self.df.get(term) {
                Some(&d) => d,
                None => continue,
            };

            // IDF: log((N - df + 0.5) / (df + 0.5) + 1)
            let idf = ((self.n as f64 - doc_freq as f64 + 0.5)
                / (doc_freq as f64 + 0.5)
                + 1.0)
                .ln();

            for (i, doc_tf) in self.tf.iter().enumerate() {
                let raw_tf = doc_tf.get(term).copied().unwrap_or(0) as f64;
                if raw_tf == 0.0 {
                    continue;
                }

                let dl = self.doc_lens[i] as f64;
                let norm = 1.0 - self.b + self.b * (dl / self.avgdl);

                // BM25+ formula: tf_component + delta
                let tf_component = (raw_tf * (self.k1 + 1.0))
                    / (raw_tf + self.k1 * norm);
                scores[i] += idf * (tf_component + self.delta);
            }
        }

        scores
    }
}

// ---------------------------------------------------------------------------
// BM25Channel
// ---------------------------------------------------------------------------

pub struct Bm25Channel {
    corpus: Vec<Vec<String>>,
    fact_ids: Vec<String>,
    fact_id_set: HashSet<String>,
}

impl Bm25Channel {
    pub fn new() -> Self {
        Self {
            corpus: Vec::new(),
            fact_ids: Vec::new(),
            fact_id_set: HashSet::new(),
        }
    }

    /// Build the index from a slice of AtomicFacts.
    pub fn build_from_facts(&mut self, facts: &[AtomicFact]) {
        for fact in facts {
            if self.fact_id_set.contains(&fact.fact_id) {
                continue;
            }
            let tokens = tokenize(&fact.content);
            if tokens.is_empty() {
                continue;
            }
            self.corpus.push(tokens);
            self.fact_ids.push(fact.fact_id.clone());
            self.fact_id_set.insert(fact.fact_id.clone());
        }
    }

    /// Add a single fact to the index.
    pub fn add(&mut self, fact_id: &str, content: &str) {
        if self.fact_id_set.contains(fact_id) {
            return;
        }
        let tokens = tokenize(content);
        if tokens.is_empty() {
            return;
        }
        self.corpus.push(tokens);
        self.fact_ids.push(fact_id.to_string());
        self.fact_id_set.insert(fact_id.to_string());
    }

    /// Search the BM25 index.
    ///
    /// Returns (fact_id, bm25_score) sorted by score descending.
    pub fn search(&self, query: &str, top_k: usize) -> Vec<(String, f64)> {
        if self.corpus.is_empty() {
            return Vec::new();
        }

        let query_tokens = tokenize(query);
        if query_tokens.is_empty() {
            return Vec::new();
        }

        let bm25 = Bm25Plus::new(&self.corpus, 1.2, 0.75);
        let scores = bm25.score(&query_tokens);

        let mut scored: Vec<(String, f64)> = Vec::new();
        for (i, &score) in scores.iter().enumerate() {
            if score > 0.0 {
                scored.push((self.fact_ids[i].clone(), score));
            }
        }

        scored.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
        scored.truncate(top_k);
        scored
    }

    pub fn document_count(&self) -> usize {
        self.corpus.len()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_tokenize_basic() {
        let tokens = tokenize("Alice went to the store");
        assert!(tokens.contains(&"alice".to_string()));
        assert!(tokens.contains(&"went".to_string()));
        assert!(tokens.contains(&"store".to_string()));
        // "the" and "to" should be removed as stopwords
        assert!(!tokens.contains(&"the".to_string()));
        assert!(!tokens.contains(&"to".to_string()));
    }

    #[test]
    fn test_bm25_search() {
        let mut ch = Bm25Channel::new();
        ch.add("f1", "Alice loves chocolate cake");
        ch.add("f2", "Bob prefers vanilla ice cream");
        ch.add("f3", "Alice and Bob went to the park");

        let results = ch.search("Alice chocolate", 10);
        assert!(!results.is_empty());
        assert_eq!(results[0].0, "f1");
    }

    #[test]
    fn test_empty_corpus() {
        let ch = Bm25Channel::new();
        let results = ch.search("test query", 10);
        assert!(results.is_empty());
    }
}
