//! Emotional tagging - VADER-based sentiment analysis.
//!
//! Python source: encoding/emotional.py
//!
//! Functions:
//!   tag_emotion()              -> tag_emotion() - VADER compound/pos/neg scoring
//!   keyword_fallback()         -> keyword_fallback() - lightweight word-set scoring
//!   is_emotionally_significant() -> is_emotionally_significant() - arousal threshold
//!   emotional_importance_boost() -> emotional_importance_boost() - 0.0-0.3 boost
//!
//! EmotionalTag struct -> EmotionalTag namedtuple in encoding/emotional.py
//!   valence: -1.0 (negative) to +1.0 (positive) - VADER compound score
//!   arousal: 0.0 (calm) to 1.0 (intense) - derived from |compound| + max(pos, neg)
//!
//! Emotionally charged memories are stored more strongly (amygdala tagging pattern).
//! Uses vader_sentiment crate (Rust port of Python's vaderSentiment).

use std::sync::LazyLock;
use std::collections::HashSet;
use vader_sentiment::SentimentIntensityAnalyzer;

/// Emotional metadata for a memory or fact.
#[derive(Debug, Clone, Copy)]
pub struct EmotionalTag {
    /// -1.0 (negative) to +1.0 (positive)
    pub valence: f64,
    /// 0.0 (calm) to 1.0 (intense)
    pub arousal: f64,
}

static POSITIVE_WORDS: LazyLock<HashSet<&'static str>> = LazyLock::new(|| {
    [
        "love", "amazing", "wonderful", "great", "happy", "fantastic",
        "excellent", "beautiful", "awesome", "brilliant", "incredible",
        "joy", "thrilled", "grateful", "delighted", "superb",
    ].into_iter().collect()
});

static NEGATIVE_WORDS: LazyLock<HashSet<&'static str>> = LazyLock::new(|| {
    [
        "hate", "terrible", "horrible", "awful", "bad", "worst",
        "angry", "frustrated", "disappointed", "sad", "miserable",
        "disgusting", "dreadful", "pathetic", "furious", "outraged",
    ].into_iter().collect()
});

/// Extract emotional valence and arousal from text using VADER.
///
/// Valence: VADER compound score [-1, +1].
/// Arousal: absolute compound + max(pos, neg).
pub fn tag_emotion(text: &str) -> EmotionalTag {
    let analyzer = SentimentIntensityAnalyzer::new();
    let scores = analyzer.polarity_scores(text);

    let compound = scores["compound"];
    let pos = scores["pos"];
    let neg = scores["neg"];

    let valence = compound;
    let arousal = (compound.abs() * 0.6 + pos.max(neg) * 0.4).min(1.0);

    EmotionalTag {
        valence: round4(valence),
        arousal: round4(arousal),
    }
}

/// Lightweight keyword-based fallback when VADER is unavailable.
pub fn keyword_fallback(text: &str) -> EmotionalTag {
    if text.trim().is_empty() {
        return EmotionalTag { valence: 0.0, arousal: 0.0 };
    }

    let words: HashSet<&str> = text.to_lowercase().leak().split_whitespace().collect();
    // Safety: we leak the lowercase string for the lifetime of this call.
    // This is a fallback path only, so the small allocation is acceptable.

    let pos_count = words.iter().filter(|w| POSITIVE_WORDS.contains(*w)).count();
    let neg_count = words.iter().filter(|w| NEGATIVE_WORDS.contains(*w)).count();
    let total = pos_count + neg_count;

    if total == 0 {
        return EmotionalTag { valence: 0.0, arousal: 0.0 };
    }

    let raw_valence = (pos_count as f64 - neg_count as f64) / total as f64;
    let valence = raw_valence.clamp(-1.0, 1.0);

    let word_count = words.len().max(1);
    let arousal = (total as f64 / word_count as f64 * 2.0).min(1.0);

    EmotionalTag {
        valence: round4(valence),
        arousal: round4(arousal),
    }
}

/// Check if the emotional signal is strong enough to boost importance.
pub fn is_emotionally_significant(tag: &EmotionalTag, threshold: f64) -> bool {
    tag.arousal >= threshold
}

/// Compute importance boost from emotional signal (0.0-0.3).
pub fn emotional_importance_boost(tag: &EmotionalTag) -> f64 {
    if tag.arousal <= 0.2 {
        return 0.0;
    }
    (tag.arousal * 0.3).min(0.3)
}

fn round4(v: f64) -> f64 {
    (v * 10000.0).round() / 10000.0
}
