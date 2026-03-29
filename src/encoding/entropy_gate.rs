//! Entropy gate - filters low-information content before encoding.
//!
//! Python source: encoding/entropy_gate.py
//!
//! EntropyGate struct -> class EntropyGate (encoding/entropy_gate.py)
//!
//! Key methods:
//!   should_pass()  -> should_pass() - returns true if content has enough information
//!   char_entropy() -> _char_entropy() - Shannon entropy in bits per character
//!
//! Rejects very short, formulaic, or low-entropy content.
//! Mode A: character-level entropy + pattern matching (no embeddings).
//! Python also has embedding-based similarity dedup for Mode B/C (TODO).

use std::collections::HashMap;

/// Minimum content length to pass the gate.
const MIN_CONTENT_LENGTH: usize = 10;

/// Words/phrases that indicate low-information content.
/// SYNC: must match low-info patterns in Python encoding/entropy_gate.py
const LOW_INFO_PATTERNS: &[&str] = &[
    "ok", "okay", "yes", "no", "yeah", "sure", "thanks",
    "thank you", "got it", "right", "hmm", "hm", "ah",
    "i see", "alright", "fine", "cool", "nice", "great",
];

/// Entropy gate for filtering low-information content.
pub struct EntropyGate {
    // TODO: Used for embedding-based similarity dedup in Mode B/C
    _similarity_threshold: f64,
}

impl EntropyGate {
    pub fn new(similarity_threshold: f64) -> Self {
        Self { _similarity_threshold: similarity_threshold }
    }

    /// Return `true` if content has enough information to store.
    pub fn should_pass(&self, content: &str) -> bool {
        let stripped = content.trim();
        if stripped.len() < MIN_CONTENT_LENGTH {
            return false;
        }

        let normalized = stripped.to_lowercase();
        let normalized = normalized.trim_matches(|c: char| matches!(c, '.' | ',' | '!' | '?' | ';' | ':'));
        if LOW_INFO_PATTERNS.contains(&normalized) {
            return false;
        }

        // Character-level Shannon entropy check
        let entropy = char_entropy(stripped);
        if entropy < 2.0 {
            // Very low entropy (e.g., "aaaaaa") - reject
            return false;
        }

        true
    }
}

impl Default for EntropyGate {
    fn default() -> Self {
        Self::new(0.95)
    }
}

/// Compute character-level Shannon entropy of a string.
///
/// Returns bits per character. English text typically has 3.5-4.5 bits.
/// Very low entropy (< 2.0) indicates repetitive or trivial content.
pub fn char_entropy(text: &str) -> f64 {
    if text.is_empty() {
        return 0.0;
    }

    let mut freq: HashMap<char, usize> = HashMap::new();
    let mut total: usize = 0;
    for c in text.chars() {
        *freq.entry(c).or_insert(0) += 1;
        total += 1;
    }

    let total_f = total as f64;
    let mut entropy = 0.0_f64;
    for &count in freq.values() {
        let p = count as f64 / total_f;
        if p > 0.0 {
            entropy -= p * p.log2();
        }
    }
    entropy
}
