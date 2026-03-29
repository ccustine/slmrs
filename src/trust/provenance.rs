//! Provenance tracking - records who/what created each memory.
//!
//! Python source: trust/provenance.py
//!
//! ProvenanceTracker struct -> class ProvenanceTracker (trust/provenance.py)
//!
//! Key methods:
//!   create_record()    -> create_record() - build ProvenanceRecord
//!   compute_hash()     -> compute_hash() - SHA-256 chain linking
//!   verify_integrity() -> verify_integrity() - validate hash chain
//!
//! Implements data lineage tracking for EU AI Act Article 10 compliance.
//! Python version also has trust/gate.py (trust gates) and trust/signals.py
//! (signal recording, burst detection) which are not yet ported.

use sha2::{Digest, Sha256};

use crate::models::{new_id, now_iso, ProvenanceRecord};

/// Track provenance of all stored facts.
///
/// Every fact gets a provenance record at creation time.
/// Provenance feeds into trust scoring, compliance audit, and debugging.
pub struct ProvenanceTracker;

impl ProvenanceTracker {
    pub fn new() -> Self {
        Self
    }

    /// Create a new provenance record for a fact.
    pub fn create_record(
        fact_id: &str,
        source_type: &str,
        source_id: &str,
        created_by: &str,
        profile_id: &str,
    ) -> ProvenanceRecord {
        ProvenanceRecord {
            provenance_id: new_id(),
            profile_id: profile_id.to_string(),
            fact_id: fact_id.to_string(),
            source_type: source_type.to_string(),
            source_id: source_id.to_string(),
            created_by: created_by.to_string(),
            timestamp: now_iso(),
        }
    }

    /// Compute SHA-256 hash of a provenance record chained to a previous hash.
    ///
    /// The hash covers all record fields concatenated with the previous hash,
    /// forming a tamper-proof chain.
    pub fn compute_hash(record: &ProvenanceRecord, previous_hash: &str) -> String {
        let mut hasher = Sha256::new();
        hasher.update(record.provenance_id.as_bytes());
        hasher.update(record.profile_id.as_bytes());
        hasher.update(record.fact_id.as_bytes());
        hasher.update(record.source_type.as_bytes());
        hasher.update(record.source_id.as_bytes());
        hasher.update(record.created_by.as_bytes());
        hasher.update(record.timestamp.as_bytes());
        hasher.update(previous_hash.as_bytes());
        format!("{:x}", hasher.finalize())
    }

    /// Verify integrity of a provenance hash chain.
    ///
    /// Each hash must equal SHA-256(record fields + previous hash).
    /// The first record chains from an empty string.
    pub fn verify_chain(records: &[ProvenanceRecord], hashes: &[String]) -> bool {
        if records.len() != hashes.len() {
            return false;
        }
        let mut previous_hash = String::new();
        for (record, expected_hash) in records.iter().zip(hashes.iter()) {
            let computed = Self::compute_hash(record, &previous_hash);
            if &computed != expected_hash {
                return false;
            }
            previous_hash = computed;
        }
        true
    }
}

impl Default for ProvenanceTracker {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_create_record() {
        let r = ProvenanceTracker::create_record(
            "fact1", "conversation", "session1", "agent1", "default",
        );
        assert_eq!(r.fact_id, "fact1");
        assert_eq!(r.source_type, "conversation");
        assert_eq!(r.source_id, "session1");
        assert_eq!(r.created_by, "agent1");
        assert_eq!(r.profile_id, "default");
        assert!(!r.provenance_id.is_empty());
        assert!(!r.timestamp.is_empty());
    }

    #[test]
    fn test_compute_hash_deterministic() {
        let r = ProvenanceRecord {
            provenance_id: "pid1".into(),
            profile_id: "default".into(),
            fact_id: "f1".into(),
            source_type: "conversation".into(),
            source_id: "s1".into(),
            created_by: "agent1".into(),
            timestamp: "2026-01-01T00:00:00Z".into(),
        };
        let h1 = ProvenanceTracker::compute_hash(&r, "");
        let h2 = ProvenanceTracker::compute_hash(&r, "");
        assert_eq!(h1, h2);
        assert_eq!(h1.len(), 64); // SHA-256 hex = 64 chars
    }

    #[test]
    fn test_compute_hash_changes_with_previous() {
        let r = ProvenanceRecord {
            provenance_id: "pid1".into(),
            profile_id: "default".into(),
            fact_id: "f1".into(),
            source_type: "conversation".into(),
            source_id: "s1".into(),
            created_by: "agent1".into(),
            timestamp: "2026-01-01T00:00:00Z".into(),
        };
        let h1 = ProvenanceTracker::compute_hash(&r, "");
        let h2 = ProvenanceTracker::compute_hash(&r, "abc123");
        assert_ne!(h1, h2);
    }

    #[test]
    fn test_verify_chain_valid() {
        let r1 = ProvenanceRecord {
            provenance_id: "p1".into(),
            profile_id: "default".into(),
            fact_id: "f1".into(),
            source_type: "conversation".into(),
            source_id: "s1".into(),
            created_by: "a1".into(),
            timestamp: "2026-01-01T00:00:00Z".into(),
        };
        let r2 = ProvenanceRecord {
            provenance_id: "p2".into(),
            profile_id: "default".into(),
            fact_id: "f2".into(),
            source_type: "import".into(),
            source_id: "s2".into(),
            created_by: "a2".into(),
            timestamp: "2026-01-02T00:00:00Z".into(),
        };

        let h1 = ProvenanceTracker::compute_hash(&r1, "");
        let h2 = ProvenanceTracker::compute_hash(&r2, &h1);

        assert!(ProvenanceTracker::verify_chain(&[r1, r2], &[h1, h2]));
    }

    #[test]
    fn test_verify_chain_tampered() {
        let r1 = ProvenanceRecord {
            provenance_id: "p1".into(),
            profile_id: "default".into(),
            fact_id: "f1".into(),
            source_type: "conversation".into(),
            source_id: "s1".into(),
            created_by: "a1".into(),
            timestamp: "2026-01-01T00:00:00Z".into(),
        };

        let h1 = ProvenanceTracker::compute_hash(&r1, "");
        let bad_hash = "0000000000000000000000000000000000000000000000000000000000000000".to_string();

        assert!(!ProvenanceTracker::verify_chain(&[r1], &[bad_hash]));
        // Correct chain still works
        let r1_again = ProvenanceRecord {
            provenance_id: "p1".into(),
            profile_id: "default".into(),
            fact_id: "f1".into(),
            source_type: "conversation".into(),
            source_id: "s1".into(),
            created_by: "a1".into(),
            timestamp: "2026-01-01T00:00:00Z".into(),
        };
        assert!(ProvenanceTracker::verify_chain(&[r1_again], &[h1]));
    }

    #[test]
    fn test_verify_chain_length_mismatch() {
        let r1 = ProvenanceRecord {
            provenance_id: "p1".into(),
            profile_id: "default".into(),
            fact_id: "f1".into(),
            source_type: "conversation".into(),
            source_id: "s1".into(),
            created_by: "a1".into(),
            timestamp: "2026-01-01T00:00:00Z".into(),
        };
        let h1 = ProvenanceTracker::compute_hash(&r1, "");
        assert!(!ProvenanceTracker::verify_chain(&[r1], &[h1.clone(), h1]));
    }
}
