//! GDPR compliance - Right to Access, Erasure, and Portability.
//!
//! Python source: compliance/gdpr.py
//!
//! Functions:
//!   prepare_export()     -> export_profile_data() - Right to Access (Art. 15)
//!   prepare_erasure()    -> delete_profile_data() - Right to Erasure (Art. 17)
//!   prepare_entity_erasure() -> entity-level erasure
//!   create_audit_entry() -> audit trail for compliance actions
//!
//! EXPORT_TABLES and ERASURE_TABLES constants define which tables are included
//! in each operation. Erasure order respects foreign key constraints.

use crate::models::{new_id, now_iso, ComplianceAuditEntry};

/// Tables that should be included in a GDPR data export.
pub const EXPORT_TABLES: &[&str] = &[
    "memories",
    "atomic_facts",
    "canonical_entities",
    "graph_edges",
    "trust_scores",
    "feedback_records",
    "entity_profiles",
    "memory_scenes",
    "temporal_events",
    "consolidation_log",
    "behavioral_patterns",
    "action_outcomes",
    "compliance_audit",
    "provenance",
    "entity_aliases",
    "profiles",
];

/// Tables to delete from during GDPR erasure (order matters for FK constraints).
pub const ERASURE_TABLES: &[&str] = &[
    "compliance_audit",
    "action_outcomes",
    "behavioral_patterns",
    "feedback_records",
    "trust_scores",
    "provenance",
    "consolidation_log",
    "graph_edges",
    "temporal_events",
    "memory_scenes",
    "entity_profiles",
    "bm25_tokens",
    "atomic_facts",
    "memories",
    "canonical_entities",
];

/// Result of a GDPR data export operation.
#[derive(Debug, Clone)]
pub struct ExportResult {
    pub profile_id: String,
    pub exported_at: String,
    pub tables: Vec<String>,
    pub total_items: usize,
    pub audit_entry: ComplianceAuditEntry,
}

/// Result of a GDPR erasure operation.
#[derive(Debug, Clone)]
pub struct ErasureResult {
    pub profile_id: String,
    /// Tables to delete from, in order.
    pub tables_to_delete: Vec<String>,
    /// Also delete entity_aliases via JOIN on canonical_entities.
    pub delete_entity_aliases: bool,
    /// Also delete from profiles table.
    pub delete_profile: bool,
    /// Audit entry to record before deletion.
    pub audit_entry: ComplianceAuditEntry,
}

/// Result of a targeted entity erasure.
#[derive(Debug, Clone)]
pub struct EntityErasureResult {
    pub entity_name: String,
    pub profile_id: String,
    pub audit_entry: ComplianceAuditEntry,
}

/// GDPR compliance operations.
///
/// Pure logic - returns structured results describing what operations
/// to perform. The caller handles actual database operations.
pub struct GDPRCompliance;

impl GDPRCompliance {
    pub fn new() -> Self {
        Self
    }

    /// Prepare a GDPR data export (Art. 15 - Right to Access).
    ///
    /// Returns the list of tables to query and an audit entry to record.
    pub fn prepare_export(&self, profile_id: &str) -> ExportResult {
        let audit_entry = Self::create_audit_entry(
            profile_id,
            "export",
            "profile",
            profile_id,
            "Full data export (GDPR Art. 15)",
        );

        ExportResult {
            profile_id: profile_id.to_string(),
            exported_at: now_iso(),
            tables: EXPORT_TABLES.iter().map(|s| s.to_string()).collect(),
            total_items: 0, // Caller fills this in after querying
            audit_entry,
        }
    }

    /// Prepare a GDPR erasure (Art. 17 - Right to be Forgotten).
    ///
    /// Returns the deletion plan. The caller executes it.
    /// Refuses to erase the "default" profile.
    pub fn prepare_erasure(&self, profile_id: &str) -> Result<ErasureResult, String> {
        if profile_id == "default" {
            return Err(
                "Cannot delete the default profile via GDPR erasure. \
                 Use profile deletion instead."
                    .into(),
            );
        }

        let audit_entry = Self::create_audit_entry(
            profile_id,
            "delete",
            "profile",
            profile_id,
            "GDPR erasure request (Art. 17)",
        );

        Ok(ErasureResult {
            profile_id: profile_id.to_string(),
            tables_to_delete: ERASURE_TABLES.iter().map(|s| s.to_string()).collect(),
            delete_entity_aliases: true,
            delete_profile: true,
            audit_entry,
        })
    }

    /// Prepare a targeted entity erasure.
    ///
    /// Returns an audit entry. The caller handles:
    /// - Finding facts mentioning the entity
    /// - Deleting temporal events, entity profiles, aliases, and the entity itself
    pub fn prepare_entity_erasure(
        &self,
        entity_name: &str,
        profile_id: &str,
    ) -> EntityErasureResult {
        let audit_entry = Self::create_audit_entry(
            profile_id,
            "delete",
            "entity",
            entity_name,
            &format!("GDPR entity erasure in profile {profile_id}"),
        );

        EntityErasureResult {
            entity_name: entity_name.to_string(),
            profile_id: profile_id.to_string(),
            audit_entry,
        }
    }

    /// Create a compliance audit entry.
    pub fn create_audit_entry(
        profile_id: &str,
        action: &str,
        target_type: &str,
        target_id: &str,
        details: &str,
    ) -> ComplianceAuditEntry {
        ComplianceAuditEntry {
            audit_id: new_id(),
            profile_id: profile_id.to_string(),
            action: action.to_string(),
            target_type: target_type.to_string(),
            target_id: target_id.to_string(),
            details: details.to_string(),
            timestamp: now_iso(),
        }
    }
}

impl Default for GDPRCompliance {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_prepare_export() {
        let gdpr = GDPRCompliance::new();
        let result = gdpr.prepare_export("user1");
        assert_eq!(result.profile_id, "user1");
        assert!(!result.tables.is_empty());
        assert_eq!(result.audit_entry.action, "export");
        assert_eq!(result.audit_entry.target_type, "profile");
    }

    #[test]
    fn test_prepare_erasure() {
        let gdpr = GDPRCompliance::new();
        let result = gdpr.prepare_erasure("user1").unwrap();
        assert_eq!(result.profile_id, "user1");
        assert!(result.delete_entity_aliases);
        assert!(result.delete_profile);
        assert!(!result.tables_to_delete.is_empty());
        assert_eq!(result.audit_entry.action, "delete");
    }

    #[test]
    fn test_prepare_erasure_default_rejected() {
        let gdpr = GDPRCompliance::new();
        let result = gdpr.prepare_erasure("default");
        assert!(result.is_err());
    }

    #[test]
    fn test_prepare_entity_erasure() {
        let gdpr = GDPRCompliance::new();
        let result = gdpr.prepare_entity_erasure("Alice", "user1");
        assert_eq!(result.entity_name, "Alice");
        assert_eq!(result.profile_id, "user1");
        assert_eq!(result.audit_entry.action, "delete");
        assert_eq!(result.audit_entry.target_type, "entity");
    }

    #[test]
    fn test_create_audit_entry() {
        let entry = GDPRCompliance::create_audit_entry(
            "p1", "export", "profile", "p1", "test",
        );
        assert!(!entry.audit_id.is_empty());
        assert_eq!(entry.profile_id, "p1");
        assert_eq!(entry.action, "export");
    }

    #[test]
    fn test_erasure_table_order() {
        // compliance_audit should come first (leaf table)
        assert_eq!(ERASURE_TABLES[0], "compliance_audit");
        // canonical_entities should come last (root table)
        assert_eq!(ERASURE_TABLES[ERASURE_TABLES.len() - 1], "canonical_entities");
    }
}
