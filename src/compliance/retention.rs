//! Retention policy engine - named retention rules for automated cleanup.
//!
//! Python source: compliance/retention.py
//!
//! RetentionEngine struct -> retention policy logic in compliance/retention.py
//!
//! Key methods:
//!   create_rule()       -> create_rule() - define named retention policy
//!   find_expired()      -> find_expired() - find facts past retention window
//!   min_retention_days() -> min_retention_days() - shortest applicable policy
//!   plan_enforcement()  -> plan_enforcement() - dry-run or actual enforcement
//!
//! Supports named rules (e.g., "GDPR-30", "HIPAA-180", custom).
//! min_retention_days() ensures most restrictive policy wins.

use crate::models::now_iso;

/// A named retention rule.
#[derive(Debug, Clone)]
pub struct RetentionRule {
    pub profile_id: String,
    pub rule_name: String,
    pub days: u32,
    pub description: String,
    pub created_at: String,
}

/// Result of retention enforcement.
#[derive(Debug, Clone)]
pub struct EnforcementResult {
    pub profile_id: String,
    pub expired_fact_ids: Vec<String>,
    pub rule_applied: String,
    pub retention_days: u32,
    pub dry_run: bool,
}

/// Retention policy engine.
///
/// Pure logic - evaluates rules against fact ages and returns
/// structured results. The caller handles persistence.
pub struct RetentionEngine;

impl RetentionEngine {
    pub fn new() -> Self {
        Self
    }

    /// Create a new retention rule.
    pub fn create_rule(
        profile_id: &str,
        rule_name: &str,
        days: u32,
        description: &str,
    ) -> RetentionRule {
        RetentionRule {
            profile_id: profile_id.to_string(),
            rule_name: rule_name.to_string(),
            days,
            description: description.to_string(),
            created_at: now_iso(),
        }
    }

    /// Find the most restrictive (shortest) retention period from a set of rules.
    pub fn min_retention_days(rules: &[RetentionRule]) -> Option<u32> {
        rules.iter().map(|r| r.days).min()
    }

    /// Identify expired fact IDs given rules and fact ages.
    ///
    /// `facts_with_age` is a slice of (fact_id, age_in_days) tuples.
    /// Uses the shortest retention period from the rules.
    pub fn find_expired(
        rules: &[RetentionRule],
        facts_with_age: &[(String, f64)],
    ) -> Vec<String> {
        let min_days = match Self::min_retention_days(rules) {
            Some(d) => d as f64,
            None => return Vec::new(),
        };

        facts_with_age
            .iter()
            .filter(|(_, age)| *age > min_days)
            .map(|(id, _)| id.clone())
            .collect()
    }

    /// Plan enforcement - identify what would be deleted.
    ///
    /// If `dry_run` is true, only identifies expired facts without
    /// instructing deletion.
    pub fn plan_enforcement(
        profile_id: &str,
        rules: &[RetentionRule],
        facts_with_age: &[(String, f64)],
        dry_run: bool,
    ) -> EnforcementResult {
        let expired_fact_ids = Self::find_expired(rules, facts_with_age);
        let min_days = Self::min_retention_days(rules).unwrap_or(0);

        let rule_applied = rules
            .iter()
            .find(|r| r.days == min_days)
            .map(|r| r.rule_name.clone())
            .unwrap_or_default();

        EnforcementResult {
            profile_id: profile_id.to_string(),
            expired_fact_ids,
            rule_applied,
            retention_days: min_days,
            dry_run,
        }
    }

    /// Compute age in days from an ISO timestamp to now.
    pub fn age_in_days(iso_date: &str) -> f64 {
        if iso_date.is_empty() {
            return 0.0;
        }
        match chrono::DateTime::parse_from_rfc3339(iso_date) {
            Ok(dt) => {
                let now = chrono::Utc::now();
                let duration = now.signed_duration_since(dt);
                let days = duration.num_seconds() as f64 / 86400.0;
                days.max(0.0)
            }
            Err(_) => {
                match chrono::NaiveDateTime::parse_from_str(iso_date, "%Y-%m-%dT%H:%M:%S") {
                    Ok(dt) => {
                        let now = chrono::Utc::now().naive_utc();
                        let duration = now.signed_duration_since(dt);
                        let days = duration.num_seconds() as f64 / 86400.0;
                        days.max(0.0)
                    }
                    Err(_) => 0.0,
                }
            }
        }
    }
}

impl Default for RetentionEngine {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn make_rule(name: &str, days: u32) -> RetentionRule {
        RetentionEngine::create_rule("test_profile", name, days, "test rule")
    }

    #[test]
    fn test_create_rule() {
        let rule = RetentionEngine::create_rule("p1", "GDPR-30d", 30, "GDPR 30 day retention");
        assert_eq!(rule.profile_id, "p1");
        assert_eq!(rule.rule_name, "GDPR-30d");
        assert_eq!(rule.days, 30);
    }

    #[test]
    fn test_min_retention_days() {
        let rules = vec![
            make_rule("rule1", 90),
            make_rule("rule2", 30),
            make_rule("rule3", 60),
        ];
        assert_eq!(RetentionEngine::min_retention_days(&rules), Some(30));
    }

    #[test]
    fn test_min_retention_days_empty() {
        let rules: Vec<RetentionRule> = Vec::new();
        assert_eq!(RetentionEngine::min_retention_days(&rules), None);
    }

    #[test]
    fn test_find_expired() {
        let rules = vec![make_rule("30d", 30)];
        let facts = vec![
            ("f1".into(), 10.0),  // not expired
            ("f2".into(), 31.0),  // expired
            ("f3".into(), 29.9),  // not expired
            ("f4".into(), 100.0), // expired
        ];

        let expired = RetentionEngine::find_expired(&rules, &facts);
        assert_eq!(expired.len(), 2);
        assert!(expired.contains(&"f2".to_string()));
        assert!(expired.contains(&"f4".to_string()));
    }

    #[test]
    fn test_find_expired_no_rules() {
        let facts = vec![("f1".into(), 100.0)];
        let expired = RetentionEngine::find_expired(&[], &facts);
        assert!(expired.is_empty());
    }

    #[test]
    fn test_find_expired_multiple_rules() {
        // Most restrictive rule (30d) should apply
        let rules = vec![make_rule("30d", 30), make_rule("90d", 90)];
        let facts = vec![
            ("f1".into(), 25.0),  // not expired
            ("f2".into(), 35.0),  // expired (>30)
            ("f3".into(), 95.0),  // expired (>30)
        ];

        let expired = RetentionEngine::find_expired(&rules, &facts);
        assert_eq!(expired.len(), 2);
    }

    #[test]
    fn test_plan_enforcement_dry_run() {
        let rules = vec![make_rule("GDPR-30d", 30)];
        let facts = vec![("f1".into(), 31.0), ("f2".into(), 10.0)];

        let result = RetentionEngine::plan_enforcement("p1", &rules, &facts, true);
        assert!(result.dry_run);
        assert_eq!(result.expired_fact_ids.len(), 1);
        assert_eq!(result.rule_applied, "GDPR-30d");
        assert_eq!(result.retention_days, 30);
    }

    #[test]
    fn test_plan_enforcement_actual() {
        let rules = vec![make_rule("GDPR-30d", 30)];
        let facts = vec![("f1".into(), 31.0)];

        let result = RetentionEngine::plan_enforcement("p1", &rules, &facts, false);
        assert!(!result.dry_run);
        assert_eq!(result.expired_fact_ids.len(), 1);
    }

    #[test]
    fn test_age_in_days_empty() {
        assert!((RetentionEngine::age_in_days("") - 0.0).abs() < f64::EPSILON);
    }

    #[test]
    fn test_age_in_days_invalid() {
        assert!((RetentionEngine::age_in_days("not-a-date") - 0.0).abs() < f64::EPSILON);
    }
}
