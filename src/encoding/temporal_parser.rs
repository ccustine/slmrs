//! Temporal parser - 3-date model for memory enrichment.
//!
//! Python source: encoding/temporal_parser.py
//!
//! TemporalParser struct -> class TemporalParser (encoding/temporal_parser.py)
//!
//! Key methods:
//!   parse_session_date()     -> parse_session_date() - normalize date strings
//!   extract_dates_from_text() -> extract_dates_from_text() - 8-pass date extraction
//!   enrich_fact()            -> called inline in engine.store()
//!
//! Recognized patterns (same as Python):
//!   ISO dates, US dates, written dates, month-year, relative ("last Tuesday"),
//!   ago ("3 days ago"), future ("in 2 weeks"), duration ("from X to Y"),
//!   vague terms ("yesterday", "recently", "soon").
//!
//! Extracts observation_date, referenced_date, and temporal intervals
//! from session dates and fact content.

use chrono::{Datelike, Duration, NaiveDate, Utc, Weekday};
use std::sync::LazyLock;
use regex::Regex;

use crate::models::AtomicFact;

// Compiled regex patterns.

static ISO_DATE_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"\b(\d{4})-(\d{2})-(\d{2})\b").unwrap()
});

static US_DATE_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"\b(\d{1,2})/(\d{1,2})/(\d{2,4})\b").unwrap()
});

static WRITTEN_DATE_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(
        r"(?i)\b(Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|Jun(?:e)?|Jul(?:y)?|Aug(?:ust)?|Sep(?:tember)?|Oct(?:ober)?|Nov(?:ember)?|Dec(?:ember)?)\s+(\d{1,2}),?\s*(\d{4})\b"
    ).unwrap()
});

static AGO_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"(?i)\b(\d+)\s+(days?|weeks?|months?|years?)\s+ago\b").unwrap()
});

static IN_FUTURE_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"(?i)\bin\s+(\d+)\s+(days?|weeks?|months?|years?)\b").unwrap()
});

static RELATIVE_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"(?i)\b(last|next|this)\s+(monday|tuesday|wednesday|thursday|friday|saturday|sunday|week|month|year)\b").unwrap()
});

static DURATION_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"(?i)\bfrom\s+(.+?)\s+to\s+(.+?)(?:\.|,|;|$)").unwrap()
});

/// Vague terms mapped to day offsets from reference date.
const VAGUE_TERMS: &[(&str, i64)] = &[
    ("yesterday", -1),
    ("today", 0),
    ("tomorrow", 1),
    ("recently", -7),
    ("a while ago", -30),
    ("soon", 7),
    ("the other day", -3),
    ("last night", -1),
];

/// 3-date temporal parser for memory enrichment.
pub struct TemporalParser {
    reference: NaiveDate,
}

/// Result of extracting dates from text.
#[derive(Debug, Clone, Default)]
pub struct ExtractedDates {
    pub referenced_date: Option<String>,
    pub interval_start: Option<String>,
    pub interval_end: Option<String>,
}

impl TemporalParser {
    pub fn new(reference_date: Option<&str>) -> Self {
        let reference = reference_date
            .and_then(parse_iso_date)
            .unwrap_or_else(|| Utc::now().date_naive());
        Self { reference }
    }

    /// Parse a session date string into ISO-8601 (YYYY-MM-DD).
    pub fn parse_session_date(&self, raw: &str) -> Option<String> {
        let trimmed = raw.trim();
        if trimmed.is_empty() {
            return None;
        }
        if let Some(d) = parse_iso_date(trimmed) {
            return Some(d.format("%Y-%m-%d").to_string());
        }
        if let Some(caps) = WRITTEN_DATE_RE.captures(trimmed) {
            let month = parse_month_name(caps.get(1)?.as_str())?;
            let day: u32 = caps.get(2)?.as_str().parse().ok()?;
            let year: i32 = caps.get(3)?.as_str().parse().ok()?;
            let d = NaiveDate::from_ymd_opt(year, month, day)?;
            return Some(d.format("%Y-%m-%d").to_string());
        }
        if let Some(d) = parse_us_date(trimmed) {
            return Some(d.format("%Y-%m-%d").to_string());
        }
        None
    }

    /// Extract dates mentioned in fact content.
    pub fn extract_dates_from_text(&self, text: &str) -> ExtractedDates {
        if text.is_empty() {
            return ExtractedDates::default();
        }

        let mut dates_found: Vec<NaiveDate> = Vec::new();
        let mut interval_start: Option<NaiveDate> = None;
        let mut interval_end: Option<NaiveDate> = None;

        // Pass 1: Duration expressions ("from X to Y")
        if let Some(caps) = DURATION_RE.captures(text) {
            let start_raw = caps.get(1).map(|m| m.as_str().trim()).unwrap_or("");
            let end_raw = caps.get(2).map(|m| m.as_str().trim()).unwrap_or("");
            let s = self.try_parse_date_text(start_raw);
            let e = self.try_parse_date_text(end_raw);
            if let (Some(s), Some(e)) = (s, e) {
                interval_start = Some(s);
                interval_end = Some(e);
            }
        }

        // Pass 2: ISO dates
        for caps in ISO_DATE_RE.captures_iter(text) {
            if let Some(d) = parse_iso_date(caps.get(0).unwrap().as_str()) {
                dates_found.push(d);
            }
        }

        // Pass 3: Written dates
        for caps in WRITTEN_DATE_RE.captures_iter(text) {
            if let (Some(month_m), Some(day_m), Some(year_m)) =
                (caps.get(1), caps.get(2), caps.get(3))
            {
                if let Some(month) = parse_month_name(month_m.as_str()) {
                    if let (Ok(day), Ok(year)) = (day_m.as_str().parse::<u32>(), year_m.as_str().parse::<i32>()) {
                        if let Some(d) = NaiveDate::from_ymd_opt(year, month, day) {
                            dates_found.push(d);
                        }
                    }
                }
            }
        }

        // Pass 4: US dates
        for caps in US_DATE_RE.captures_iter(text) {
            if let Some(d) = parse_us_date(caps.get(0).unwrap().as_str()) {
                dates_found.push(d);
            }
        }

        // Pass 5: Relative expressions ("last Monday", "next week")
        for caps in RELATIVE_RE.captures_iter(text) {
            let modifier = caps.get(1).unwrap().as_str().to_lowercase();
            let target = caps.get(2).unwrap().as_str().to_lowercase();
            if let Some(d) = self.resolve_relative(&modifier, &target) {
                dates_found.push(d);
            }
        }

        // Pass 6: "N units ago"
        for caps in AGO_RE.captures_iter(text) {
            let count: i64 = caps.get(1).unwrap().as_str().parse().unwrap_or(0);
            let unit = caps.get(2).unwrap().as_str();
            let d = offset_date(self.reference, -count, unit);
            dates_found.push(d);
        }

        // Pass 7: "in N units"
        for caps in IN_FUTURE_RE.captures_iter(text) {
            let count: i64 = caps.get(1).unwrap().as_str().parse().unwrap_or(0);
            let unit = caps.get(2).unwrap().as_str();
            let d = offset_date(self.reference, count, unit);
            dates_found.push(d);
        }

        // Pass 8: Vague terms
        let text_lower = text.to_lowercase();
        for &(term, offset_days) in VAGUE_TERMS {
            if text_lower.contains(term) {
                dates_found.push(self.reference + Duration::days(offset_days));
                break;
            }
        }

        // Assemble result
        let referenced_date = dates_found.first().map(|d| d.format("%Y-%m-%d").to_string());

        if dates_found.len() >= 2 && interval_start.is_none() {
            let mut sorted = dates_found[..2].to_vec();
            sorted.sort();
            interval_start = Some(sorted[0]);
            interval_end = Some(sorted[1]);
        }

        ExtractedDates {
            referenced_date,
            interval_start: interval_start.map(|d| d.format("%Y-%m-%d").to_string()),
            interval_end: interval_end.map(|d| d.format("%Y-%m-%d").to_string()),
        }
    }

    /// Enrich an AtomicFact with temporal information.
    pub fn enrich_fact(&self, fact: &mut AtomicFact, session_date: Option<&str>) {
        if fact.observation_date.is_none() {
            fact.observation_date = session_date.map(|s| s.to_string());
        }

        let dates = self.extract_dates_from_text(&fact.content);
        if fact.referenced_date.is_none() {
            fact.referenced_date = dates.referenced_date;
        }
        if fact.interval_start.is_none() {
            fact.interval_start = dates.interval_start;
        }
        if fact.interval_end.is_none() {
            fact.interval_end = dates.interval_end;
        }
    }

    fn try_parse_date_text(&self, text: &str) -> Option<NaiveDate> {
        if let Some(d) = parse_iso_date(text) {
            return Some(d);
        }
        if let Some(caps) = WRITTEN_DATE_RE.captures(text) {
            let month = parse_month_name(caps.get(1)?.as_str())?;
            let day: u32 = caps.get(2)?.as_str().parse().ok()?;
            let year: i32 = caps.get(3)?.as_str().parse().ok()?;
            return NaiveDate::from_ymd_opt(year, month, day);
        }
        if let Some(d) = parse_us_date(text) {
            return Some(d);
        }
        let lower = text.to_lowercase();
        for &(term, offset) in VAGUE_TERMS {
            if lower.contains(term) {
                return Some(self.reference + Duration::days(offset));
            }
        }
        None
    }

    fn resolve_relative(&self, modifier: &str, target: &str) -> Option<NaiveDate> {
        let weekday = match target {
            "monday" => Some(Weekday::Mon),
            "tuesday" => Some(Weekday::Tue),
            "wednesday" => Some(Weekday::Wed),
            "thursday" => Some(Weekday::Thu),
            "friday" => Some(Weekday::Fri),
            "saturday" => Some(Weekday::Sat),
            "sunday" => Some(Weekday::Sun),
            _ => None,
        };

        if let Some(wd) = weekday {
            let current_wd = self.reference.weekday();
            let target_num = wd.num_days_from_monday() as i64;
            let current_num = current_wd.num_days_from_monday() as i64;

            return match modifier {
                "last" => {
                    let diff = (current_num - target_num).rem_euclid(7);
                    let diff = if diff == 0 { 7 } else { diff };
                    Some(self.reference - Duration::days(diff))
                }
                "next" => {
                    let diff = (target_num - current_num).rem_euclid(7);
                    let diff = if diff == 0 { 7 } else { diff };
                    Some(self.reference + Duration::days(diff))
                }
                "this" => {
                    let diff = (target_num - current_num).rem_euclid(7);
                    Some(self.reference + Duration::days(diff))
                }
                _ => None,
            };
        }

        match target {
            "week" => match modifier {
                "last" => Some(self.reference - Duration::weeks(1)),
                "next" => Some(self.reference + Duration::weeks(1)),
                "this" => Some(self.reference),
                _ => None,
            },
            "month" => {
                let months = match modifier {
                    "last" => -1,
                    "next" => 1,
                    "this" => 0,
                    _ => return None,
                };
                offset_months(self.reference, months)
            }
            "year" => {
                let years = match modifier {
                    "last" => -1,
                    "next" => 1,
                    "this" => 0,
                    _ => return None,
                };
                NaiveDate::from_ymd_opt(
                    self.reference.year() + years,
                    self.reference.month(),
                    self.reference.day(),
                )
            }
            _ => None,
        }
    }
}

fn parse_iso_date(s: &str) -> Option<NaiveDate> {
    NaiveDate::parse_from_str(s.trim(), "%Y-%m-%d").ok()
}

fn parse_us_date(s: &str) -> Option<NaiveDate> {
    let caps = US_DATE_RE.captures(s)?;
    let month: u32 = caps.get(1)?.as_str().parse().ok()?;
    let day: u32 = caps.get(2)?.as_str().parse().ok()?;
    let mut year: i32 = caps.get(3)?.as_str().parse().ok()?;
    if year < 100 {
        year += 2000;
    }
    NaiveDate::from_ymd_opt(year, month, day)
}

fn parse_month_name(name: &str) -> Option<u32> {
    let lower = name.to_lowercase();
    if lower.starts_with("jan") { Some(1) }
    else if lower.starts_with("feb") { Some(2) }
    else if lower.starts_with("mar") { Some(3) }
    else if lower.starts_with("apr") { Some(4) }
    else if lower.starts_with("may") { Some(5) }
    else if lower.starts_with("jun") { Some(6) }
    else if lower.starts_with("jul") { Some(7) }
    else if lower.starts_with("aug") { Some(8) }
    else if lower.starts_with("sep") { Some(9) }
    else if lower.starts_with("oct") { Some(10) }
    else if lower.starts_with("nov") { Some(11) }
    else if lower.starts_with("dec") { Some(12) }
    else { None }
}

fn offset_date(base: NaiveDate, count: i64, unit: &str) -> NaiveDate {
    let unit_lower = unit.to_lowercase();
    if unit_lower.starts_with("day") {
        base + Duration::days(count)
    } else if unit_lower.starts_with("week") {
        base + Duration::weeks(count)
    } else if unit_lower.starts_with("month") {
        offset_months(base, count as i32).unwrap_or(base)
    } else if unit_lower.starts_with("year") {
        NaiveDate::from_ymd_opt(
            base.year() + count as i32,
            base.month(),
            base.day(),
        ).unwrap_or(base)
    } else {
        base + Duration::days(count)
    }
}

fn offset_months(base: NaiveDate, months: i32) -> Option<NaiveDate> {
    let total_months = base.year() * 12 + base.month() as i32 - 1 + months;
    let new_year = total_months / 12;
    let new_month = (total_months % 12 + 1) as u32;
    let max_day = days_in_month(new_year, new_month);
    let day = base.day().min(max_day);
    NaiveDate::from_ymd_opt(new_year, new_month, day)
}

fn days_in_month(year: i32, month: u32) -> u32 {
    match month {
        1 | 3 | 5 | 7 | 8 | 10 | 12 => 31,
        4 | 6 | 9 | 11 => 30,
        2 => {
            if (year % 4 == 0 && year % 100 != 0) || year % 400 == 0 { 29 } else { 28 }
        }
        _ => 30,
    }
}
