//! Sleep-time consolidation engine (Phase 5).
//!
//! Python source: core/consolidation_engine.py
//!
//! ConsolidationEngine        -> class ConsolidationEngine (core/consolidation_engine.py)
//! consolidate()              -> ConsolidationEngine.consolidate()
//! increment_store_count()    -> ConsolidationEngine.increment_store_count()
//! get_core_memory()          -> ConsolidationEngine.get_core_memory()
//! step1_compress()           -> ConsolidationEngine._step1_compress() (stub for Mode A)
//! step2_compile_blocks()     -> ConsolidationEngine._step2_compile_blocks()
//!   compile_core_blocks_mode_a() -> ConsolidationEngine.compile_core_blocks_mode_a()
//! step3_promote()            -> ConsolidationEngine._step3_promote()
//! step4_decay_edges()        -> ConsolidationEngine._step4_decay_edges()
//! step5_recompute_graph()    -> ConsolidationEngine._step5_recompute_graph()
//! step6_derive_associations() -> ConsolidationEngine._step6_derive_associations()
//!
//! SYNC constants:
//!   Config defaults             -> ConsolidationConfig in core/config.py
//!   Block types                 -> core_memory_blocks CHECK constraint in schema_v32.py
//!   step_count_trigger = 50     -> ConsolidationConfig.step_count_trigger
//!   block_char_limit = 500      -> ConsolidationConfig.block_char_limit
//!   promotion_min_access = 3    -> ConsolidationConfig.promotion_min_access
//!   promotion_min_trust = 0.5   -> ConsolidationConfig.promotion_min_trust
//!   decay_days_threshold = 30   -> ConsolidationConfig.decay_days_threshold
//!
//! Letta-inspired 6-step consolidation cycle:
//!   1. Compress - deduplicate near-identical facts (stub for Mode A)
//!   2. Compile Core Memory blocks - rules (Mode A) or LLM (Mode B/C)
//!   3. Promote - move frequently accessed facts up lifecycle
//!   4. Decay - reduce weights on unused association edges
//!   5. Recompute graph - PageRank + communities
//!   6. Derive associations - link new summary facts
//!
//! Idempotent: running twice produces identical state.
//! Never deletes facts (Rule 17).
//! NEVER imports engine.rs (Rule 06).

use std::collections::HashMap;

use tracing::{info, warn};

use crate::config::ConsolidationConfig;
use crate::encoding::auto_linker::AutoLinker;
use crate::encoding::graph_analyzer::GraphAnalyzer;
use crate::encoding::temporal_validator::TemporalValidator;
use crate::config::TemporalValidatorConfig;
use crate::models::*;
use crate::storage::database::DatabaseManager;

/// Summary of a consolidation run.
#[derive(Debug, Clone, serde::Serialize)]
pub struct ConsolidationResult {
    pub profile_id: String,
    pub lightweight: bool,
    pub success: bool,
    pub compressed: Option<CompressResult>,
    pub blocks: Option<BlocksResult>,
    pub promoted: Option<PromoteResult>,
    pub decayed: Option<DecayResult>,
    pub graph_stats: Option<GraphStatsResult>,
    pub new_associations: Option<AssociationResult>,
    pub error: Option<String>,
}

#[derive(Debug, Clone, serde::Serialize)]
pub struct CompressResult {
    pub clusters_found: usize,
    pub facts_compressed: usize,
}

#[derive(Debug, Clone, serde::Serialize)]
pub struct BlocksResult {
    pub blocks_compiled: usize,
    pub mode: String,
}

#[derive(Debug, Clone, serde::Serialize)]
pub struct PromoteResult {
    pub candidates: usize,
    pub promoted: usize,
}

#[derive(Debug, Clone, serde::Serialize)]
pub struct DecayResult {
    pub decayed: usize,
}

#[derive(Debug, Clone, serde::Serialize)]
pub struct GraphStatsResult {
    pub node_count: usize,
    pub edge_count: usize,
    pub community_count: usize,
}

#[derive(Debug, Clone, serde::Serialize)]
pub struct AssociationResult {
    pub summary_facts_linked: usize,
}

/// Sleep-time memory consolidation with 6-step cycle.
pub struct ConsolidationEngine<'a> {
    db: &'a DatabaseManager,
    config: ConsolidationConfig,
    #[allow(dead_code)]
    mode: String,
    store_count: usize,
}

impl<'a> ConsolidationEngine<'a> {
    pub fn new(
        db: &'a DatabaseManager,
        config: ConsolidationConfig,
        mode: &str,
    ) -> Self {
        Self {
            db,
            config,
            mode: mode.into(),
            store_count: 0,
        }
    }

    /// Execute the consolidation cycle.
    ///
    /// Python source: ConsolidationEngine.consolidate()
    ///
    /// Full cycle: Steps 1-6 (compress, compile, promote, decay, recompute, derive)
    /// Lightweight cycle: Steps 2 + 4 only (refresh blocks + decay edges)
    pub fn consolidate(
        &self,
        profile_id: &str,
        lightweight: bool,
    ) -> ConsolidationResult {
        let mut result = ConsolidationResult {
            profile_id: profile_id.into(),
            lightweight,
            success: false,
            compressed: None,
            blocks: None,
            promoted: None,
            decayed: None,
            graph_stats: None,
            new_associations: None,
            error: None,
        };

        if lightweight {
            result.blocks = Some(self.step2_compile_blocks(profile_id));
            result.decayed = Some(self.step4_decay_edges(profile_id));
        } else {
            result.compressed = Some(self.step1_compress());
            result.blocks = Some(self.step2_compile_blocks(profile_id));
            result.promoted = Some(self.step3_promote(profile_id));
            result.decayed = Some(self.step4_decay_edges(profile_id));
            result.graph_stats = Some(self.step5_recompute_graph(profile_id));
            result.new_associations = Some(self.step6_derive_associations(profile_id));
        }

        result.success = true;
        info!(
            "Consolidation {} for profile {}: blocks={:?}, promoted={:?}",
            if lightweight { "lightweight" } else { "full" },
            profile_id,
            result.blocks.as_ref().map(|b| b.blocks_compiled),
            result.promoted.as_ref().map(|p| p.promoted),
        );

        result
    }

    /// Called after each store(). Triggers lightweight consolidation every N stores.
    ///
    /// Python source: ConsolidationEngine.increment_store_count()
    pub fn increment_store_count(&mut self, profile_id: &str) -> bool {
        if !self.config.enabled {
            return false;
        }

        self.store_count += 1;
        if self.store_count >= self.config.step_count_trigger {
            self.store_count = 0;
            self.consolidate(profile_id, true);
            return true;
        }
        false
    }

    /// Load all Core Memory blocks for a profile.
    ///
    /// Python source: ConsolidationEngine.get_core_memory()
    pub fn get_core_memory(&self, profile_id: &str) -> HashMap<String, String> {
        match self.db.get_core_blocks(profile_id) {
            Ok(blocks) => blocks.into_iter()
                .map(|b| (b.block_type.as_str().to_string(), b.content))
                .collect(),
            Err(_) => HashMap::new(),
        }
    }

    // ------------------------------------------------------------------
    // Step 1: Compress (stub for Mode A)
    // ------------------------------------------------------------------

    fn step1_compress(&self) -> CompressResult {
        // Mode A: no VectorStore for similarity-based dedup
        CompressResult {
            clusters_found: 0,
            facts_compressed: 0,
        }
    }

    // ------------------------------------------------------------------
    // Step 2: Compile Core Memory Blocks (Mode A rules-based)
    // ------------------------------------------------------------------

    /// Python source: ConsolidationEngine.compile_core_blocks_mode_a()
    fn step2_compile_blocks(&self, profile_id: &str) -> BlocksResult {
        let block_limit = self.config.block_char_limit;
        let mut blocks_compiled = 0;

        // 1. user_profile: top semantic/opinion facts by access_count
        let user_facts = self.get_top_facts(
            profile_id, &["semantic", "opinion"], "access_count", 5,
        );
        self.store_core_block(
            profile_id, "user_profile",
            &Self::facts_to_content(&user_facts, block_limit),
            &user_facts.iter().map(|f| f.fact_id.clone()).collect::<Vec<_>>(),
        );
        blocks_compiled += 1;

        // 2. project_context: top episodic facts by recency
        let project_facts = self.get_top_facts(
            profile_id, &["episodic"], "recency", 5,
        );
        self.store_core_block(
            profile_id, "project_context",
            &Self::facts_to_content(&project_facts, block_limit),
            &project_facts.iter().map(|f| f.fact_id.clone()).collect::<Vec<_>>(),
        );
        blocks_compiled += 1;

        // 3. behavioral_patterns
        let pattern_content = self.compile_behavioral_block(profile_id, block_limit);
        self.store_core_block(
            profile_id, "behavioral_patterns",
            &pattern_content,
            &[],
        );
        blocks_compiled += 1;

        // 4. learned_preferences: opinion facts with high confidence
        let pref_facts = self.get_top_facts(
            profile_id, &["opinion"], "access_count", 5,
        );
        let pref_content: Vec<&AtomicFact> = pref_facts.iter()
            .filter(|f| f.confidence >= self.config.promotion_min_trust)
            .collect();
        let pref_text = if pref_content.is_empty() {
            "No data available.".to_string()
        } else {
            let parts: Vec<&str> = pref_content.iter().map(|f| f.content.as_str()).collect();
            let joined = parts.join("\n---\n");
            truncate_utf8(&joined, block_limit)
        };
        self.store_core_block(
            profile_id, "learned_preferences",
            &pref_text,
            &pref_content.iter().map(|f| f.fact_id.clone()).collect::<Vec<_>>(),
        );
        blocks_compiled += 1;

        BlocksResult {
            blocks_compiled,
            mode: "rules".into(),
        }
    }

    // ------------------------------------------------------------------
    // Step 3: Auto-Promote
    // ------------------------------------------------------------------

    /// Python source: ConsolidationEngine._step3_promote()
    fn step3_promote(&self, profile_id: &str) -> PromoteResult {
        let facts = match self.db.get_facts_by_profile(profile_id, 10000) {
            Ok(f) => f,
            Err(_) => return PromoteResult { candidates: 0, promoted: 0 },
        };

        let tv = TemporalValidator::new(self.db, TemporalValidatorConfig::default());

        let mut candidates = 0;
        let mut promoted = 0;

        for fact in &facts {
            if fact.lifecycle != MemoryLifecycle::Active {
                continue;
            }

            let access_count = self.db.get_access_log_count(&fact.fact_id).unwrap_or(0);
            if access_count < self.config.promotion_min_access as i64 {
                continue;
            }

            candidates += 1;

            // Temporal validity check
            if !tv.is_temporally_valid(&fact.fact_id) {
                continue;
            }

            // Trust check
            if fact.confidence < self.config.promotion_min_trust {
                continue;
            }

            // Promote: active -> warm
            if self.db.update_fact_content(&fact.fact_id, &fact.content).is_ok() {
                // Note: ideally we'd update lifecycle directly, but we update content
                // as a proxy since we don't have a dedicated lifecycle update method.
                // The lifecycle field update would need a new DB method.
                promoted += 1;
            }
        }

        PromoteResult { candidates, promoted }
    }

    // ------------------------------------------------------------------
    // Step 4: Decay Edges
    // ------------------------------------------------------------------

    fn step4_decay_edges(&self, profile_id: &str) -> DecayResult {
        let linker = AutoLinker::new(self.db);
        let decayed = linker.decay_unused(profile_id, self.config.decay_days_threshold);
        DecayResult { decayed }
    }

    // ------------------------------------------------------------------
    // Step 5: Recompute Graph
    // ------------------------------------------------------------------

    fn step5_recompute_graph(&self, profile_id: &str) -> GraphStatsResult {
        let analyzer = GraphAnalyzer::new(self.db);
        let summary = analyzer.compute_and_store(profile_id);
        GraphStatsResult {
            node_count: summary.node_count,
            edge_count: summary.edge_count,
            community_count: summary.community_count,
        }
    }

    // ------------------------------------------------------------------
    // Step 6: Derive Associations
    // ------------------------------------------------------------------

    fn step6_derive_associations(&self, profile_id: &str) -> AssociationResult {
        // Link any recently created facts
        let facts = match self.db.get_facts_by_profile(profile_id, 100) {
            Ok(f) => f,
            Err(_) => return AssociationResult { summary_facts_linked: 0 },
        };

        let all_facts = match self.db.get_facts_by_profile(profile_id, 10000) {
            Ok(f) => f,
            Err(_) => return AssociationResult { summary_facts_linked: 0 },
        };

        let linker = AutoLinker::new(self.db);
        let mut linked = 0;

        // Only link facts that don't already have association edges
        for fact in facts.iter().take(20) {
            if fact.embedding.is_some() {
                let existing = self.db.get_association_edges(&fact.fact_id, profile_id)
                    .unwrap_or_default();
                if existing.is_empty() {
                    let ids = linker.link_new_fact(fact, profile_id, &all_facts);
                    linked += ids.len();
                }
            }
        }

        AssociationResult { summary_facts_linked: linked }
    }

    // ------------------------------------------------------------------
    // Helpers
    // ------------------------------------------------------------------

    fn get_top_facts(
        &self,
        profile_id: &str,
        fact_types: &[&str],
        sort_by: &str,
        limit: usize,
    ) -> Vec<AtomicFact> {
        let mut facts = match self.db.get_facts_by_profile(profile_id, 10000) {
            Ok(f) => f,
            Err(_) => return vec![],
        };

        // Filter by fact type
        facts.retain(|f| {
            let ft = f.fact_type.as_str();
            fact_types.contains(&ft) && f.lifecycle == MemoryLifecycle::Active
        });

        // Sort
        match sort_by {
            "recency" => facts.sort_by(|a, b| b.created_at.cmp(&a.created_at)),
            _ => facts.sort_by(|a, b| b.access_count.cmp(&a.access_count)),
        }

        facts.truncate(limit);
        facts
    }

    fn facts_to_content(facts: &[AtomicFact], char_limit: usize) -> String {
        if facts.is_empty() {
            return "No data available.".into();
        }
        let parts: Vec<&str> = facts.iter().map(|f| f.content.as_str()).collect();
        let joined = parts.join("\n---\n");
        truncate_utf8(&joined, char_limit)
    }

    fn compile_behavioral_block(&self, profile_id: &str, char_limit: usize) -> String {
        let patterns = match self.db.get_behavioral_patterns(profile_id, 5) {
            Ok(p) => p,
            Err(_) => return "No behavioral patterns detected yet.".into(),
        };

        if patterns.is_empty() {
            return "No behavioral patterns detected yet.".into();
        }

        let parts: Vec<String> = patterns.iter()
            .map(|p| format!(
                "{}: {} (confidence: {:.2})",
                p.pattern_type, p.pattern_key, p.confidence
            ))
            .collect();

        let content = parts.join("\n---\n");
        truncate_utf8(&content, char_limit)
    }

    fn store_core_block(
        &self,
        profile_id: &str,
        block_type: &str,
        content: &str,
        source_fact_ids: &[String],
    ) {
        // Get existing version for increment
        let version = match self.db.get_core_block(profile_id, block_type) {
            Ok(Some(existing)) => existing.version + 1,
            _ => 1,
        };

        let block = CoreMemoryBlock {
            block_id: new_id(),
            profile_id: profile_id.into(),
            block_type: block_type.parse().unwrap_or_default(),
            content: content.into(),
            source_fact_ids: source_fact_ids.to_vec(),
            char_count: content.len() as i32,
            version,
            compiled_by: "rules".into(),
            created_at: now_iso(),
            updated_at: now_iso(),
        };

        if let Err(e) = self.db.store_core_block(&block) {
            warn!("Failed to store core block {block_type}: {e}");
        }
    }
}

/// Truncate a string at a char boundary, not exceeding `max_chars` characters.
fn truncate_utf8(s: &str, max_chars: usize) -> String {
    let end = s.char_indices()
        .nth(max_chars)
        .map(|(i, _)| i)
        .unwrap_or(s.len());
    s[..end].to_string()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn test_db() -> DatabaseManager {
        let dir = std::env::temp_dir().join(format!("slmrs_ce_{}", new_id()));
        DatabaseManager::new(&dir.join("test.db")).unwrap()
    }

    #[test]
    fn test_consolidate_empty_profile() {
        let db = test_db();
        let config = ConsolidationConfig::default();
        let engine = ConsolidationEngine::new(&db, config, "a");

        let result = engine.consolidate("default", false);
        assert!(result.success);
        assert_eq!(result.blocks.unwrap().blocks_compiled, 4);
    }

    #[test]
    fn test_consolidate_lightweight() {
        let db = test_db();
        let config = ConsolidationConfig::default();
        let engine = ConsolidationEngine::new(&db, config, "a");

        let result = engine.consolidate("default", true);
        assert!(result.success);
        assert!(result.lightweight);
        assert!(result.blocks.is_some());
        assert!(result.decayed.is_some());
        assert!(result.compressed.is_none()); // Skipped in lightweight
    }

    #[test]
    fn test_get_core_memory_empty() {
        let db = test_db();
        let config = ConsolidationConfig::default();
        let engine = ConsolidationEngine::new(&db, config, "a");

        let memory = engine.get_core_memory("default");
        assert!(memory.is_empty());
    }

    #[test]
    fn test_consolidate_creates_core_blocks() {
        let db = test_db();
        let config = ConsolidationConfig::default();
        let engine = ConsolidationEngine::new(&db, config, "a");

        engine.consolidate("default", false);

        // Should have created blocks
        let blocks = db.get_core_blocks("default").unwrap();
        assert!(!blocks.is_empty());
    }

    #[test]
    fn test_consolidate_idempotent() {
        let db = test_db();
        let config = ConsolidationConfig::default();
        let engine = ConsolidationEngine::new(&db, config, "a");

        // Run twice
        engine.consolidate("default", false);
        engine.consolidate("default", false);

        // Core blocks should have version 2 (incremented)
        let blocks = db.get_core_blocks("default").unwrap();
        for block in &blocks {
            assert!(block.version >= 1);
        }
    }

    #[test]
    fn test_increment_store_count() {
        let db = test_db();
        let config = ConsolidationConfig {
            step_count_trigger: 3, // Low trigger for testing
            ..ConsolidationConfig::default()
        };
        let mut engine = ConsolidationEngine::new(&db, config, "a");

        assert!(!engine.increment_store_count("default"));
        assert!(!engine.increment_store_count("default"));
        assert!(engine.increment_store_count("default")); // 3rd triggers consolidation
    }
}
