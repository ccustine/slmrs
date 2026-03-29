//! Temporal retrieval channel - date-aware proximity search.
//!
//! Python source: retrieval/temporal_channel.py
//!
//! TemporalChannel struct -> class TemporalChannel (retrieval/temporal_channel.py)
//!
//! search() -> search() - score facts by temporal proximity to query dates
//!
//! Checks referenced_date, observation_date, and interval overlap.
//! Returns empty when query has no temporal signal.
//! Proximity scoring uses Gaussian decay around target date.

use chrono::{NaiveDateTime, NaiveDate, DateTime, Utc};
use regex::Regex;

use crate::models::AtomicFact;

const MAX_PROXIMITY_DAYS: f64 = 365.0;

// ---------------------------------------------------------------------------
// Date parsing
// ---------------------------------------------------------------------------

fn parse_iso(s: &str) -> Option<DateTime<Utc>> {
    if s.is_empty() {
        return None;
    }
    // Try RFC 3339 first
    if let Ok(dt) = DateTime::parse_from_rfc3339(s) {
        return Some(dt.with_timezone(&Utc));
    }
    // Try ISO 8601 without timezone
    if let Ok(ndt) = NaiveDateTime::parse_from_str(s, "%Y-%m-%dT%H:%M:%S") {
        return Some(ndt.and_utc());
    }
    // Try date only
    if let Ok(nd) = NaiveDate::parse_from_str(s, "%Y-%m-%d") {
        return nd.and_hms_opt(0, 0, 0).map(|ndt| ndt.and_utc());
    }
    None
}

/// Try to extract a date from query text.
/// Only attempts on short strings (<60 chars) containing digits.
fn try_parse_query_date(text: &str) -> Option<DateTime<Utc>> {
    if text.len() > 60 || !text.chars().any(|c| c.is_ascii_digit()) {
        return None;
    }

    // Try common date patterns
    let date_re = Regex::new(r"\b(\d{4}[-/]\d{1,2}[-/]\d{1,2})\b").unwrap();
    if let Some(cap) = date_re.captures(text) {
        let date_str = cap.get(1).unwrap().as_str().replace('/', "-");
        if let Ok(nd) = NaiveDate::parse_from_str(&date_str, "%Y-%m-%d") {
            return nd.and_hms_opt(0, 0, 0).map(|ndt| ndt.and_utc());
        }
    }

    None
}

// ---------------------------------------------------------------------------
// Proximity scoring
// ---------------------------------------------------------------------------

/// Gaussian proximity: same day=1.0, 30d=0.61, 90d=0.11.
fn proximity_score(q: DateTime<Utc>, e: DateTime<Utc>) -> f64 {
    let dist = (q - e).num_seconds().unsigned_abs() as f64 / 86400.0;
    if dist > MAX_PROXIMITY_DAYS {
        return 0.0;
    }
    (-dist * dist / (2.0 * 30.0 * 30.0)).exp()
}

// ---------------------------------------------------------------------------
// TemporalChannel
// ---------------------------------------------------------------------------

pub struct TemporalChannel;

impl TemporalChannel {
    pub fn new() -> Self {
        Self
    }

    /// Search for temporally relevant facts.
    ///
    /// Scores events by date closeness to query date. Also detects
    /// interval overlaps. Returns empty when query has no temporal signal.
    pub fn search(
        &self,
        query: &str,
        facts: &[AtomicFact],
        top_k: usize,
    ) -> Vec<(String, f64)> {
        let query_dt = try_parse_query_date(query);

        // If no date found, return empty
        if query_dt.is_none() {
            return Vec::new();
        }
        let query_dt = query_dt.unwrap();

        let mut scored: Vec<(String, f64)> = Vec::new();

        for fact in facts {
            let mut best = 0.0_f64;

            // Check referenced_date
            if let Some(ref rd) = fact.referenced_date {
                if let Some(dt) = parse_iso(rd) {
                    best = best.max(proximity_score(query_dt, dt));
                }
            }

            // Check observation_date (weighted 0.8)
            if let Some(ref od) = fact.observation_date {
                if let Some(dt) = parse_iso(od) {
                    best = best.max(proximity_score(query_dt, dt) * 0.8);
                }
            }

            // Check interval overlap
            let i_start = fact.interval_start.as_deref().and_then(parse_iso);
            let i_end = fact.interval_end.as_deref().and_then(parse_iso);
            if let (Some(start), Some(end)) = (i_start, i_end) {
                if start <= query_dt && query_dt <= end {
                    best = best.max(1.0);
                } else {
                    let start_prox = proximity_score(query_dt, start);
                    let end_prox = proximity_score(query_dt, end);
                    best = best.max(start_prox.max(end_prox) * 0.9);
                }
            }

            if best > 0.0 {
                scored.push((fact.fact_id.clone(), best));
            }
        }

        scored.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
        scored.truncate(top_k);
        scored
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_parse_iso_rfc3339() {
        let dt = parse_iso("2024-01-15T10:30:00Z");
        assert!(dt.is_some());
    }

    #[test]
    fn test_parse_iso_date_only() {
        let dt = parse_iso("2024-01-15");
        assert!(dt.is_some());
    }

    #[test]
    fn test_proximity_same_day() {
        let dt = Utc::now();
        let score = proximity_score(dt, dt);
        assert!((score - 1.0).abs() < 1e-5);
    }

    #[test]
    fn test_no_temporal_signal() {
        let ch = TemporalChannel::new();
        let results = ch.search("What is Alice doing?", &[], 10);
        assert!(results.is_empty());
    }
}
