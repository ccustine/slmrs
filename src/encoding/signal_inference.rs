//! Signal type inference from text content.
//!
//! Python source: encoding/signal_inference.py
//!
//! Functions:
//!   infer_signal()       -> infer_signal() - returns primary SignalType
//!   infer_signal_scores() -> infer_signal_scores() - per-type score map
//!
//! Detects 6 signal types via keyword regex:
//!   Factual (default), Emotional, Temporal, Opinion, Request, Social
//!
//! Regex patterns and priority order match Python's signal_inference.py.
//! Used to adjust retrieval channel weights based on content type.

use std::sync::LazyLock;
use regex::Regex;
use std::collections::HashMap;

use crate::models::SignalType;

// Compiled patterns for each signal type.

static EMOTIONAL_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(
        r"(?i)\b(happy|sad|angry|frustrated|excited|worried|anxious|love|hate|afraid|grateful|disappointed|thrilled|upset|feeling|emotion|mood)\b"
    ).unwrap()
});

static TEMPORAL_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(
        r"(?i)\b(when|date|time|schedule|deadline|tomorrow|yesterday|last week|next month|ago|soon|later|earlier|january|february|march|april|may|june|july|august|september|october|november|december|monday|tuesday|wednesday|thursday|friday|saturday|sunday)\b"
    ).unwrap()
});

static OPINION_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(
        r"(?i)\b(think|believe|prefer|opinion|recommend|suggest|should|better|worse|best|worst|favorite|in my view|personally|i feel|i guess)\b"
    ).unwrap()
});

static REQUEST_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(
        r"(?i)\b(please|could you|would you|can you|help|need|want|looking for|searching|find|tell me|show me|remind me|remember)\b"
    ).unwrap()
});

static SOCIAL_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(
        r"(?i)\b(friend|family|colleague|partner|boss|team|relationship|together|married|dating|met with|call|message|email|chat)\b"
    ).unwrap()
});

/// Priority order: more specific types checked first.
const PRIORITY: &[SignalType] = &[
    SignalType::Request,
    SignalType::Social,
    SignalType::Temporal,
    SignalType::Emotional,
    SignalType::Opinion,
];

fn pattern_for(signal_type: SignalType) -> &'static Regex {
    match signal_type {
        SignalType::Emotional => &EMOTIONAL_RE,
        SignalType::Temporal => &TEMPORAL_RE,
        SignalType::Opinion => &OPINION_RE,
        SignalType::Request => &REQUEST_RE,
        SignalType::Social => &SOCIAL_RE,
        SignalType::Factual => unreachable!(),
    }
}

/// Infer the primary signal type of a text.
///
/// Returns the most specific matching type, or `Factual` as default.
pub fn infer_signal(text: &str) -> SignalType {
    for &stype in PRIORITY {
        if pattern_for(stype).is_match(text) {
            return stype;
        }
    }
    SignalType::Factual
}

/// Compute a signal score for each type (0.0-1.0).
///
/// Score = number of pattern matches / 5 (capped at 1.0).
pub fn infer_signal_scores(text: &str) -> HashMap<SignalType, f64> {
    let mut scores = HashMap::new();
    let mut max_score: f64 = 0.0;

    for &stype in PRIORITY {
        let count = pattern_for(stype).find_iter(text).count();
        let score = (count as f64 / 5.0).min(1.0);
        scores.insert(stype, score);
        if score > max_score {
            max_score = score;
        }
    }
    scores.insert(SignalType::Factual, 1.0 - max_score);
    scores
}
