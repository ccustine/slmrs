//! Event bus subscription for behavioral pattern mining.
//!
//! Python source: learning/behavioral_listener.py
//!
//! BehavioralListener -> class BehavioralListener
//! on_event()         -> BehavioralListener.on_event()
//! mine_patterns()    -> BehavioralListener.mine_patterns()
//!
//! SYNC constants:
//!   MAX_EVENT_BUFFER = 500
//!   Pattern types: refinement, interest, archival

use std::collections::{HashMap, HashSet, VecDeque};

/// SYNC: must match Python behavioral_listener.py MAX_EVENT_BUFFER
const MAX_EVENT_BUFFER: usize = 500;

/// Minimum recalls to detect an "interest" pattern.
const INTEREST_THRESHOLD: usize = 3;

/// An event observed by the listener.
#[derive(Debug, Clone)]
pub struct ListenerEvent {
    pub event_type: String, // "store", "recall", "delete"
    pub fact_id: Option<String>,
    pub topic: Option<String>,
    pub timestamp: chrono::DateTime<chrono::Utc>,
}

/// A pattern to upsert into behavioral_patterns.
#[derive(Debug, Clone)]
pub struct PatternUpsert {
    pub pattern_type: String,
    pub pattern_key: String,
    pub pattern_value: String,
    pub confidence: f64,
}

/// Buffers events from the event bus and mines behavioral patterns.
///
/// This is a self-contained event buffer - it does NOT depend on DatabaseManager.
/// It receives events, buffers them, and mines patterns from the buffer.
/// The caller is responsible for persisting any discovered patterns.
pub struct BehavioralListener {
    events: VecDeque<ListenerEvent>,
    max_buffer: usize,
}

impl BehavioralListener {
    pub fn new(max_buffer: Option<usize>) -> Self {
        Self {
            events: VecDeque::new(),
            max_buffer: max_buffer.unwrap_or(MAX_EVENT_BUFFER),
        }
    }

    /// Push an event into the buffer, trimming if over max.
    pub fn on_event(&mut self, event: ListenerEvent) {
        self.events.push_back(event);
        while self.events.len() > self.max_buffer {
            self.events.pop_front();
        }
    }

    /// Get recent events (most recent first).
    pub fn get_recent_events(&self, limit: usize) -> Vec<&ListenerEvent> {
        self.events.iter().rev().take(limit).collect()
    }

    /// Mine behavioral patterns from the event buffer.
    ///
    /// Detects 3 pattern types:
    ///   - Refinement: store -> recall -> store sequence (same topic/fact)
    ///   - Interest: same topic recalled 3+ times
    ///   - Archival: stored but never recalled
    pub fn mine_patterns(&self) -> Vec<PatternUpsert> {
        let mut patterns = Vec::new();

        self.detect_refinement(&mut patterns);
        self.detect_interest(&mut patterns);
        self.detect_archival(&mut patterns);

        patterns
    }

    /// Detect refinement pattern: store -> recall -> store sequence.
    fn detect_refinement(&self, patterns: &mut Vec<PatternUpsert>) {
        let events: Vec<&ListenerEvent> = self.events.iter().collect();
        for window in events.windows(3) {
            if window[0].event_type == "store"
                && window[1].event_type == "recall"
                && window[2].event_type == "store"
            {
                // Check if related (same topic or fact)
                let related = window[0].topic == window[2].topic
                    || (window[0].fact_id.is_some() && window[0].fact_id == window[1].fact_id);
                if related {
                    let topic = window[0]
                        .topic
                        .clone()
                        .unwrap_or_else(|| "unknown".to_string());
                    patterns.push(PatternUpsert {
                        pattern_type: "refinement".to_string(),
                        pattern_key: topic,
                        pattern_value: "store-recall-store cycle detected".to_string(),
                        confidence: 0.8,
                    });
                }
            }
        }
    }

    /// Detect interest pattern: same topic recalled 3+ times.
    fn detect_interest(&self, patterns: &mut Vec<PatternUpsert>) {
        let mut topic_recall_counts: HashMap<String, usize> = HashMap::new();
        for event in &self.events {
            if event.event_type == "recall" {
                if let Some(ref topic) = event.topic {
                    *topic_recall_counts.entry(topic.clone()).or_insert(0) += 1;
                }
            }
        }
        for (topic, count) in &topic_recall_counts {
            if *count >= INTEREST_THRESHOLD {
                patterns.push(PatternUpsert {
                    pattern_type: "interest".to_string(),
                    pattern_key: topic.clone(),
                    pattern_value: format!("recalled {} times", count),
                    confidence: (*count as f64 / 10.0).min(1.0),
                });
            }
        }
    }

    /// Detect archival pattern: stored but never recalled.
    fn detect_archival(&self, patterns: &mut Vec<PatternUpsert>) {
        let mut stored_facts: HashMap<String, &ListenerEvent> = HashMap::new();
        let mut recalled_facts: HashSet<String> = HashSet::new();

        for event in &self.events {
            if let Some(ref fact_id) = event.fact_id {
                match event.event_type.as_str() {
                    "store" => {
                        stored_facts.insert(fact_id.clone(), event);
                    }
                    "recall" => {
                        recalled_facts.insert(fact_id.clone());
                    }
                    _ => {}
                }
            }
        }

        for (fact_id, event) in &stored_facts {
            if !recalled_facts.contains(fact_id) {
                let topic = event
                    .topic
                    .clone()
                    .unwrap_or_else(|| fact_id.clone());
                patterns.push(PatternUpsert {
                    pattern_type: "archival".to_string(),
                    pattern_key: topic,
                    pattern_value: format!("fact {} stored but never recalled", fact_id),
                    confidence: 0.5,
                });
            }
        }
    }

    /// Get the current buffer size.
    pub fn buffer_size(&self) -> usize {
        self.events.len()
    }

    /// Clear all events.
    pub fn clear(&mut self) {
        self.events.clear();
    }
}

impl Default for BehavioralListener {
    fn default() -> Self {
        Self::new(None)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use chrono::Utc;

    fn make_event(event_type: &str, fact_id: Option<&str>, topic: Option<&str>) -> ListenerEvent {
        ListenerEvent {
            event_type: event_type.to_string(),
            fact_id: fact_id.map(|s| s.to_string()),
            topic: topic.map(|s| s.to_string()),
            timestamp: Utc::now(),
        }
    }

    #[test]
    fn test_buffer_size_limit() {
        let mut listener = BehavioralListener::new(None);
        for i in 0..600 {
            listener.on_event(make_event("store", Some(&format!("f{}", i)), None));
        }
        assert_eq!(listener.buffer_size(), MAX_EVENT_BUFFER);
        // First event should be f100 (f0..f99 were evicted)
        let first = listener.events.front().unwrap();
        assert_eq!(first.fact_id.as_deref(), Some("f100"));
    }

    #[test]
    fn test_refinement_detection() {
        let mut listener = BehavioralListener::new(None);
        listener.on_event(make_event("store", Some("f1"), Some("rust")));
        listener.on_event(make_event("recall", Some("f1"), Some("rust")));
        listener.on_event(make_event("store", Some("f2"), Some("rust")));

        let patterns = listener.mine_patterns();
        let refinements: Vec<_> = patterns
            .iter()
            .filter(|p| p.pattern_type == "refinement")
            .collect();
        assert_eq!(refinements.len(), 1);
        assert_eq!(refinements[0].pattern_key, "rust");
        assert!((refinements[0].confidence - 0.8).abs() < f64::EPSILON);
    }

    #[test]
    fn test_interest_detection() {
        let mut listener = BehavioralListener::new(None);
        for _ in 0..4 {
            listener.on_event(make_event("recall", None, Some("kubernetes")));
        }

        let patterns = listener.mine_patterns();
        let interests: Vec<_> = patterns
            .iter()
            .filter(|p| p.pattern_type == "interest")
            .collect();
        assert_eq!(interests.len(), 1);
        assert_eq!(interests[0].pattern_key, "kubernetes");
        assert!((interests[0].confidence - 0.4).abs() < f64::EPSILON);
    }

    #[test]
    fn test_archival_detection() {
        let mut listener = BehavioralListener::new(None);
        listener.on_event(make_event("store", Some("f1"), Some("old-notes")));
        listener.on_event(make_event("store", Some("f2"), Some("active")));
        listener.on_event(make_event("recall", Some("f2"), Some("active")));

        let patterns = listener.mine_patterns();
        let archival: Vec<_> = patterns
            .iter()
            .filter(|p| p.pattern_type == "archival")
            .collect();
        assert_eq!(archival.len(), 1);
        assert_eq!(archival[0].pattern_key, "old-notes");
        assert!((archival[0].confidence - 0.5).abs() < f64::EPSILON);
    }

    #[test]
    fn test_no_patterns_empty() {
        let listener = BehavioralListener::new(None);
        let patterns = listener.mine_patterns();
        assert!(patterns.is_empty());
    }

    #[test]
    fn test_get_recent_events() {
        let mut listener = BehavioralListener::new(None);
        listener.on_event(make_event("store", Some("f1"), None));
        listener.on_event(make_event("recall", Some("f2"), None));
        listener.on_event(make_event("store", Some("f3"), None));

        let recent = listener.get_recent_events(2);
        assert_eq!(recent.len(), 2);
        // Most recent first
        assert_eq!(recent[0].fact_id.as_deref(), Some("f3"));
        assert_eq!(recent[1].fact_id.as_deref(), Some("f2"));
    }

    #[test]
    fn test_custom_buffer_size() {
        let mut listener = BehavioralListener::new(Some(10));
        for i in 0..20 {
            listener.on_event(make_event("store", Some(&format!("f{}", i)), None));
        }
        assert_eq!(listener.buffer_size(), 10);
        // First event should be f10
        let first = listener.events.front().unwrap();
        assert_eq!(first.fact_id.as_deref(), Some("f10"));
    }

    #[test]
    fn test_clear() {
        let mut listener = BehavioralListener::new(None);
        listener.on_event(make_event("store", Some("f1"), None));
        listener.on_event(make_event("recall", Some("f2"), None));
        assert_eq!(listener.buffer_size(), 2);

        listener.clear();
        assert_eq!(listener.buffer_size(), 0);
        assert!(listener.mine_patterns().is_empty());
    }
}
