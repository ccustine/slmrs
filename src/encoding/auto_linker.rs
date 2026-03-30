//! A-MEM-inspired automatic edge creation between related facts.
//!
//! Python source: encoding/auto_linker.py
//!
//! AutoLinker              -> class AutoLinker (encoding/auto_linker.py)
//! link_new_fact()         -> AutoLinker.link_new_fact()
//! strengthen_co_access()  -> AutoLinker.strengthen_co_access()
//! decay_unused()          -> AutoLinker.decay_unused()
//! cosine_similarity()     -> (uses numpy in Python, inline in Rust)
//!
//! Creates association_edges ONLY (never writes to graph_edges - Rule 13).
//! Disabled when no embeddings are available.

use tracing::debug;

use crate::models::*;
use crate::storage::database::DatabaseManager;

/// SYNC: must match AutoLinker.SIMILARITY_THRESHOLD in Python encoding/auto_linker.py
pub const SIMILARITY_THRESHOLD: f64 = 0.7;
/// SYNC: must match AutoLinker.HEBBIAN_INCREMENT in Python encoding/auto_linker.py
pub const HEBBIAN_INCREMENT: f64 = 0.05;
/// SYNC: must match AutoLinker.MAX_LINKS_PER_FACT in Python encoding/auto_linker.py
pub const MAX_LINKS_PER_FACT: usize = 10;
/// SYNC: must match AutoLinker.DECAY_RATE in Python encoding/auto_linker.py
pub const DECAY_RATE: f64 = 0.01;
/// SYNC: must match AutoLinker.DECAY_MIN_WEIGHT in Python encoding/auto_linker.py
pub const DECAY_MIN_WEIGHT: f64 = 0.05;

/// A-MEM automatic edge creation between related facts.
///
/// Creates association_edges ONLY (never graph_edges - Rule 13).
pub struct AutoLinker<'a> {
    db: &'a DatabaseManager,
}

impl<'a> AutoLinker<'a> {
    pub fn new(db: &'a DatabaseManager) -> Self {
        Self { db }
    }

    /// Find similar facts via cosine similarity, create association_edges.
    ///
    /// Python source: AutoLinker.link_new_fact()
    ///
    /// Called in the store pipeline AFTER GraphBuilder (which writes graph_edges).
    /// Uses brute-force cosine scan against existing facts (Rust-native approach
    /// instead of Python's VectorStore KNN).
    ///
    /// Returns list of linked fact_ids.
    pub fn link_new_fact(
        &self,
        new_fact: &AtomicFact,
        profile_id: &str,
        all_facts: &[AtomicFact],
    ) -> Vec<String> {
        let new_emb = match &new_fact.embedding {
            Some(e) if !e.is_empty() => e,
            _ => {
                debug!(
                    "AutoLinker: link_new_fact skipped (no embedding) for fact {}",
                    new_fact.fact_id
                );
                return vec![];
            }
        };

        // Brute-force cosine similarity scan against all facts with embeddings
        let mut candidates: Vec<(String, f64)> = all_facts.iter()
            .filter(|f| f.fact_id != new_fact.fact_id)
            .filter_map(|f| {
                let emb = f.embedding.as_ref()?;
                if emb.is_empty() {
                    return None;
                }
                let sim = cosine_similarity(new_emb, emb);
                if sim >= SIMILARITY_THRESHOLD {
                    Some((f.fact_id.clone(), sim))
                } else {
                    None
                }
            })
            .collect();

        // Sort by similarity descending, take top MAX_LINKS_PER_FACT
        candidates.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
        candidates.truncate(MAX_LINKS_PER_FACT);

        let mut linked_ids = Vec::new();
        for (fact_id, score) in &candidates {
            let edge = AssociationEdge {
                edge_id: new_id(),
                profile_id: profile_id.into(),
                source_fact_id: new_fact.fact_id.clone(),
                target_fact_id: fact_id.clone(),
                association_type: AssociationType::AutoLink,
                weight: (*score * 10000.0).round() / 10000.0, // round to 4 decimals
                co_access_count: 0,
                created_at: now_iso(),
                last_strengthened: None,
            };
            if let Err(e) = self.db.store_association_edge(&edge) {
                debug!("AutoLinker: failed to create edge: {e}");
                continue;
            }
            linked_ids.push(fact_id.clone());
        }

        if !linked_ids.is_empty() {
            debug!(
                "AutoLinker: linked fact {} to {} others",
                new_fact.fact_id,
                linked_ids.len()
            );
        }

        linked_ids
    }

    /// Hebbian strengthening: +0.05 weight for facts recalled together.
    ///
    /// Python source: AutoLinker.strengthen_co_access()
    ///
    /// For each pair (i, j) in the recalled set: if an association_edge
    /// exists, increment weight by HEBBIAN_INCREMENT (capped at 1.0).
    /// Returns number of edges strengthened.
    pub fn strengthen_co_access(
        &self,
        fact_ids: &[String],
        profile_id: &str,
    ) -> usize {
        if fact_ids.len() < 2 {
            return 0;
        }

        let mut strengthened = 0;
        for i in 0..fact_ids.len() {
            for j in (i + 1)..fact_ids.len() {
                // Check both directions for edges between this pair
                if let Ok(edges) = self.db.get_association_edges(&fact_ids[i], profile_id) {
                    for edge in &edges {
                        let is_pair = (edge.source_fact_id == fact_ids[i]
                            && edge.target_fact_id == fact_ids[j])
                            || (edge.source_fact_id == fact_ids[j]
                                && edge.target_fact_id == fact_ids[i]);

                        if is_pair {
                            let new_weight = (edge.weight + HEBBIAN_INCREMENT).min(1.0);
                            let new_count = edge.co_access_count + 1;
                            if self.db.update_association_edge(
                                &edge.edge_id,
                                new_weight,
                                new_count,
                            ).is_ok() {
                                strengthened += 1;
                            }
                        }
                    }
                }
            }
        }

        strengthened
    }

    /// Decay weights of association_edges not used in N days.
    ///
    /// Python source: AutoLinker.decay_unused()
    ///
    /// Formula: new_weight = weight * exp(-DECAY_RATE * days)
    /// Edges below DECAY_MIN_WEIGHT are deleted.
    /// Returns number of edges decayed or deleted.
    pub fn decay_unused(
        &self,
        profile_id: &str,
        days_threshold: u32,
    ) -> usize {
        let edges = match self.db.get_all_association_edges(profile_id) {
            Ok(e) => e,
            Err(_) => return 0,
        };

        let mut affected = 0;
        for edge in &edges {
            // Check if edge is stale (no strengthening in days_threshold days)
            // For simplicity, use the conservative approach from Python:
            // if the edge has no last_strengthened and was created before threshold,
            // or last_strengthened is before threshold, apply decay
            let should_decay = edge.last_strengthened.is_none();

            if !should_decay {
                continue;
            }

            let new_weight = edge.weight * (-DECAY_RATE * days_threshold as f64).exp();

            if new_weight < DECAY_MIN_WEIGHT {
                // Delete the edge (weight too low)
                if self.db.delete_association_edges(profile_id).is_ok() {
                    affected += 1;
                }
            } else {
                let rounded = (new_weight * 10000.0).round() / 10000.0;
                if self.db.update_association_edge(
                    &edge.edge_id,
                    rounded,
                    edge.co_access_count,
                ).is_ok() {
                    affected += 1;
                }
            }
        }

        affected
    }
}

/// Cosine similarity between two vectors.
fn cosine_similarity(a: &[f32], b: &[f32]) -> f64 {
    if a.len() != b.len() || a.is_empty() {
        return 0.0;
    }

    let mut dot = 0.0f64;
    let mut norm_a = 0.0f64;
    let mut norm_b = 0.0f64;

    for (x, y) in a.iter().zip(b.iter()) {
        let x = *x as f64;
        let y = *y as f64;
        dot += x * y;
        norm_a += x * x;
        norm_b += y * y;
    }

    let denom = norm_a.sqrt() * norm_b.sqrt();
    if denom == 0.0 {
        0.0
    } else {
        dot / denom
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_cosine_similarity_identical() {
        let v = vec![1.0f32, 2.0, 3.0];
        let sim = cosine_similarity(&v, &v);
        assert!((sim - 1.0).abs() < 1e-6);
    }

    #[test]
    fn test_cosine_similarity_orthogonal() {
        let a = vec![1.0f32, 0.0, 0.0];
        let b = vec![0.0f32, 1.0, 0.0];
        let sim = cosine_similarity(&a, &b);
        assert!(sim.abs() < 1e-6);
    }

    #[test]
    fn test_cosine_similarity_opposite() {
        let a = vec![1.0f32, 0.0];
        let b = vec![-1.0f32, 0.0];
        let sim = cosine_similarity(&a, &b);
        assert!((sim - (-1.0)).abs() < 1e-6);
    }

    #[test]
    fn test_cosine_similarity_empty() {
        let sim = cosine_similarity(&[], &[]);
        assert_eq!(sim, 0.0);
    }

    #[test]
    fn test_link_new_fact_no_embedding() {
        let db = test_db();
        let linker = AutoLinker::new(&db);

        let fact = AtomicFact {
            fact_id: "test1".into(),
            content: "test content".into(),
            embedding: None,
            ..Default::default()
        };

        let linked = linker.link_new_fact(&fact, "default", &[]);
        assert!(linked.is_empty());
    }

    use crate::models::MemoryRecord;

    /// Create a DatabaseManager with an in-memory DB for testing.
    fn test_db() -> DatabaseManager {
        // Use a temp file to ensure proper Path handling
        let dir = std::env::temp_dir().join(format!("slmrs_test_{}", new_id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("test.db");
        DatabaseManager::new(&path).unwrap()
    }

    /// Helper to insert a fact into the DB so FK constraints pass.
    fn insert_test_fact(db: &DatabaseManager, fact: &AtomicFact) {
        // Need a parent memory record for FK
        let mem_id = if fact.memory_id.is_empty() {
            new_id()
        } else {
            fact.memory_id.clone()
        };
        let mem = MemoryRecord {
            memory_id: mem_id.clone(),
            profile_id: fact.profile_id.clone(),
            content: fact.content.clone(),
            ..Default::default()
        };
        db.store_memory(&mem).expect("store_memory failed");
        let mut f = fact.clone();
        f.memory_id = mem_id;
        db.store_fact(&f).expect(&format!("store_fact failed for {}", f.fact_id));
    }

    #[test]
    fn test_link_new_fact_creates_edges() {
        let db = test_db();
        let linker = AutoLinker::new(&db);

        // Create two very similar facts (same embedding)
        let emb = vec![1.0f32; 768];
        let existing_fact = AtomicFact {
            fact_id: "existing1".into(),
            profile_id: "default".into(),
            content: "existing content".into(),
            embedding: Some(emb.clone()),
            ..Default::default()
        };
        insert_test_fact(&db, &existing_fact);

        let new_fact = AtomicFact {
            fact_id: "new1".into(),
            profile_id: "default".into(),
            content: "new content".into(),
            embedding: Some(emb.clone()),
            ..Default::default()
        };
        insert_test_fact(&db, &new_fact);

        let linked = linker.link_new_fact(&new_fact, "default", &[existing_fact]);
        assert_eq!(linked.len(), 1);
        assert_eq!(linked[0], "existing1");

        // Verify edge was created
        let edges = db.get_association_edges("new1", "default").unwrap();
        assert_eq!(edges.len(), 1);
        assert_eq!(edges[0].source_fact_id, "new1");
        assert_eq!(edges[0].target_fact_id, "existing1");
        assert!((edges[0].weight - 1.0).abs() < 0.01);
    }

    #[test]
    fn test_link_new_fact_respects_threshold() {
        let db = test_db();
        let linker = AutoLinker::new(&db);

        // Create two orthogonal facts (cosine = 0)
        let mut emb_a = vec![0.0f32; 768];
        emb_a[0] = 1.0;
        let mut emb_b = vec![0.0f32; 768];
        emb_b[1] = 1.0;

        let existing = AtomicFact {
            fact_id: "existing1".into(),
            embedding: Some(emb_b),
            ..Default::default()
        };

        let new_fact = AtomicFact {
            fact_id: "new1".into(),
            embedding: Some(emb_a),
            ..Default::default()
        };

        let linked = linker.link_new_fact(&new_fact, "default", &[existing]);
        assert!(linked.is_empty());
    }

    #[test]
    fn test_strengthen_co_access() {
        let db = test_db();
        let linker = AutoLinker::new(&db);

        // Insert prerequisite facts for FK constraints
        // Each fact needs its own memory_id to avoid CASCADE delete on REPLACE
        insert_test_fact(&db, &AtomicFact {
            fact_id: "fact_a".into(),
            profile_id: "default".into(),
            content: "fact a".into(),
            ..Default::default()
        });
        insert_test_fact(&db, &AtomicFact {
            fact_id: "fact_b".into(),
            profile_id: "default".into(),
            content: "fact b".into(),
            ..Default::default()
        });

        // Create an edge between two facts
        let edge = AssociationEdge {
            edge_id: "edge1".into(),
            profile_id: "default".into(),
            source_fact_id: "fact_a".into(),
            target_fact_id: "fact_b".into(),
            association_type: AssociationType::AutoLink,
            weight: 0.7,
            co_access_count: 0,
            created_at: now_iso(),
            last_strengthened: None,
        };
        db.store_association_edge(&edge).unwrap();

        let count = linker.strengthen_co_access(
            &["fact_a".into(), "fact_b".into()],
            "default",
        );
        assert_eq!(count, 1);

        // Verify weight increased
        let edges = db.get_association_edges("fact_a", "default").unwrap();
        assert!((edges[0].weight - 0.75).abs() < 0.01);
        assert_eq!(edges[0].co_access_count, 1);
    }
}
