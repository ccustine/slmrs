//! Unified configuration with Mode A/B/C capability matrix.
//!
//! Python source: core/config.py + core/modes.py
//!
//! Structs:
//!   EmbeddingConfig     -> class EmbeddingConfig (core/config.py)
//!   LLMConfig           -> class LLMConfig (core/config.py)
//!   ChannelWeights      -> class ChannelWeights (core/config.py)
//!   EncodingConfig      -> class EncodingConfig (core/config.py)
//!   RetrievalConfig     -> class RetrievalConfig (core/config.py)
//!   MathConfig          -> class MathConfig (core/config.py)
//!   SLMConfig           -> class SLMConfig (core/config.py) - master config
//!   ModeCapabilities    -> class ModeCapabilities (core/modes.py) - frozen dataclass
//!
//! Functions:
//!   SLMConfig::load()         -> SLMConfig.load() (core/config.py)
//!   SLMConfig::save()         -> SLMConfig.save() (core/config.py)
//!   SLMConfig::for_mode()     -> SLMConfig.for_mode() (core/config.py)
//!   SLMConfig::provider_presets() -> SLMConfig.provider_presets() (core/config.py)
//!   get_capabilities()        -> get_capabilities() (core/modes.py)
//!   validate_mode_config()    -> validate_mode_config() (core/modes.py)
//!
//! Statics MODE_A, MODE_B, MODE_C -> module-level MODE_A/B/C in core/modes.py.
//! Default base dir: ~/.slmrs (Python uses ~/.superlocalmemory).

use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::path::{Path, PathBuf};

use crate::models::Mode;

// ---------------------------------------------------------------------------
// Default Paths
// ---------------------------------------------------------------------------

pub const DEFAULT_DB_NAME: &str = "memory.db";
pub const DEFAULT_PROFILES_FILE: &str = "profiles.json";

/// Returns `~/.slmrs` using the user's home directory.
pub fn default_base_dir() -> PathBuf {
    dirs::home_dir()
        .unwrap_or_else(|| PathBuf::from("."))
        .join(".slmrs")
}

// ---------------------------------------------------------------------------
// Embedding Config
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EmbeddingConfig {
    #[serde(default = "default_embedding_model_name")]
    pub model_name: String,
    #[serde(default = "default_embedding_dimension")]
    pub dimension: usize,
    /// Provider: "" = auto-detect, "sentence-transformers", "ollama", "cloud"
    #[serde(default)]
    pub provider: String,
    #[serde(default = "default_ollama_model")]
    pub ollama_model: String,
    #[serde(default = "default_ollama_base_url")]
    pub ollama_base_url: String,
    /// Azure / cloud settings (Mode C only)
    #[serde(default)]
    pub api_endpoint: String,
    #[serde(default)]
    pub api_key: String,
    #[serde(default = "default_api_version")]
    pub api_version: String,
    #[serde(default)]
    pub deployment_name: String,
}

fn default_embedding_model_name() -> String {
    "nomic-ai/nomic-embed-text-v1.5".into()
}

fn default_embedding_dimension() -> usize {
    768
}

/// SYNC: must match default in Python core/config.py SLMConfig.for_mode() Mode B branch
fn default_ollama_model() -> String {
    "nomic-embed-text".into()
}

fn default_ollama_base_url() -> String {
    "http://localhost:11434".into()
}

fn default_api_version() -> String {
    "2024-02-01".into()
}

impl Default for EmbeddingConfig {
    fn default() -> Self {
        Self {
            model_name: default_embedding_model_name(),
            dimension: default_embedding_dimension(),
            provider: String::new(),
            ollama_model: default_ollama_model(),
            ollama_base_url: default_ollama_base_url(),
            api_endpoint: String::new(),
            api_key: String::new(),
            api_version: default_api_version(),
            deployment_name: String::new(),
        }
    }
}

impl EmbeddingConfig {
    pub fn is_cloud(&self) -> bool {
        !self.api_endpoint.is_empty() || self.provider == "cloud"
    }

    pub fn is_ollama(&self) -> bool {
        self.provider == "ollama"
    }

    pub fn is_gemini(&self) -> bool {
        self.provider == "gemini"
    }
}

// ---------------------------------------------------------------------------
// LLM Config
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LLMConfig {
    /// "" = no LLM, "ollama", "azure", "openai", "anthropic"
    #[serde(default)]
    pub provider: String,
    #[serde(default)]
    pub model: String,
    #[serde(default)]
    pub api_key: String,
    #[serde(default)]
    pub api_base: String,
    #[serde(default)]
    pub temperature: f64,
    #[serde(default = "default_max_tokens")]
    pub max_tokens: usize,
    #[serde(default = "default_timeout_seconds")]
    pub timeout_seconds: f64,
}

fn default_max_tokens() -> usize {
    4096
}

fn default_timeout_seconds() -> f64 {
    60.0
}

impl Default for LLMConfig {
    fn default() -> Self {
        Self {
            provider: String::new(),
            model: String::new(),
            api_key: String::new(),
            api_base: String::new(),
            temperature: 0.0,
            max_tokens: default_max_tokens(),
            timeout_seconds: default_timeout_seconds(),
        }
    }
}

impl LLMConfig {
    pub fn is_available(&self) -> bool {
        !self.provider.is_empty()
    }
}

// ---------------------------------------------------------------------------
// Channel Weights
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ChannelWeights {
    #[serde(default = "default_semantic_weight")]
    pub semantic: f64,
    #[serde(default = "default_bm25_weight")]
    pub bm25: f64,
    #[serde(default = "default_entity_graph_weight")]
    pub entity_graph: f64,
    #[serde(default = "default_temporal_weight")]
    pub temporal: f64,
    /// SYNC: Phase 3 5th channel (Python BC-08: default 1.0)
    #[serde(default = "default_spreading_activation_weight")]
    pub spreading_activation: f64,
    /// SYNC: v3.3 6th channel (Python HopfieldConfig: default 1.0)
    #[serde(default = "default_hopfield_weight")]
    pub hopfield: f64,
}

fn default_semantic_weight() -> f64 {
    1.2
}
fn default_bm25_weight() -> f64 {
    1.0
}
fn default_entity_graph_weight() -> f64 {
    1.3
}
fn default_temporal_weight() -> f64 {
    1.0
}
fn default_spreading_activation_weight() -> f64 {
    1.0
}
fn default_hopfield_weight() -> f64 {
    1.0
}

impl Default for ChannelWeights {
    fn default() -> Self {
        Self {
            semantic: default_semantic_weight(),
            bm25: default_bm25_weight(),
            entity_graph: default_entity_graph_weight(),
            temporal: default_temporal_weight(),
            spreading_activation: default_spreading_activation_weight(),
            hopfield: default_hopfield_weight(),
        }
    }
}

impl ChannelWeights {
    pub fn as_map(&self) -> HashMap<String, f64> {
        let mut m = HashMap::new();
        m.insert("semantic".into(), self.semantic);
        m.insert("bm25".into(), self.bm25);
        m.insert("entity_graph".into(), self.entity_graph);
        m.insert("temporal".into(), self.temporal);
        m.insert("spreading_activation".into(), self.spreading_activation);
        m.insert("hopfield".into(), self.hopfield);
        m
    }
}

// ---------------------------------------------------------------------------
// Encoding Config
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EncodingConfig {
    #[serde(default = "default_chunk_size")]
    pub chunk_size: usize,
    #[serde(default = "default_max_facts_per_chunk")]
    pub max_facts_per_chunk: usize,
    #[serde(default = "default_min_fact_confidence")]
    pub min_fact_confidence: f64,
    #[serde(default = "default_entity_similarity_threshold")]
    pub entity_similarity_threshold: f64,
    #[serde(default = "default_max_entity_candidates")]
    pub max_entity_candidates: usize,
    #[serde(default = "default_semantic_edge_top_k")]
    pub semantic_edge_top_k: usize,
    #[serde(default = "default_temporal_edge_window_hours")]
    pub temporal_edge_window_hours: usize,
    #[serde(default = "default_consolidation_similarity_threshold")]
    pub consolidation_similarity_threshold: f64,
    #[serde(default = "default_max_consolidation_candidates")]
    pub max_consolidation_candidates: usize,
    #[serde(default = "default_entropy_threshold")]
    pub entropy_threshold: f64,
}

fn default_chunk_size() -> usize {
    10
}
fn default_max_facts_per_chunk() -> usize {
    5
}
fn default_min_fact_confidence() -> f64 {
    0.3
}
fn default_entity_similarity_threshold() -> f64 {
    0.85
}
fn default_max_entity_candidates() -> usize {
    10
}
fn default_semantic_edge_top_k() -> usize {
    5
}
fn default_temporal_edge_window_hours() -> usize {
    168
}
fn default_consolidation_similarity_threshold() -> f64 {
    0.85
}
fn default_max_consolidation_candidates() -> usize {
    5
}
fn default_entropy_threshold() -> f64 {
    0.95
}

impl Default for EncodingConfig {
    fn default() -> Self {
        Self {
            chunk_size: default_chunk_size(),
            max_facts_per_chunk: default_max_facts_per_chunk(),
            min_fact_confidence: default_min_fact_confidence(),
            entity_similarity_threshold: default_entity_similarity_threshold(),
            max_entity_candidates: default_max_entity_candidates(),
            semantic_edge_top_k: default_semantic_edge_top_k(),
            temporal_edge_window_hours: default_temporal_edge_window_hours(),
            consolidation_similarity_threshold: default_consolidation_similarity_threshold(),
            max_consolidation_candidates: default_max_consolidation_candidates(),
            entropy_threshold: default_entropy_threshold(),
        }
    }
}

// ---------------------------------------------------------------------------
// Retrieval Config
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RetrievalConfig {
    #[serde(default = "default_rrf_k")]
    pub rrf_k: usize,
    #[serde(default = "default_top_k")]
    pub top_k: usize,
    #[serde(default = "default_semantic_top_k")]
    pub semantic_top_k: usize,
    #[serde(default = "default_bm25_top_k")]
    pub bm25_top_k: usize,
    #[serde(default = "default_entity_graph_max_hops")]
    pub entity_graph_max_hops: usize,
    #[serde(default = "default_temporal_proximity_days")]
    pub temporal_proximity_days: usize,
    #[serde(default = "default_use_cross_encoder")]
    pub use_cross_encoder: bool,
    #[serde(default = "default_cross_encoder_model")]
    pub cross_encoder_model: String,
    #[serde(default = "default_agentic_max_rounds")]
    pub agentic_max_rounds: usize,
    #[serde(default = "default_agentic_confidence_threshold")]
    pub agentic_confidence_threshold: f64,
    #[serde(default = "default_spreading_activation_decay")]
    pub spreading_activation_decay: f64,
    #[serde(default = "default_spreading_activation_threshold")]
    pub spreading_activation_threshold: f64,
    #[serde(default = "default_use_trust_weighting")]
    pub use_trust_weighting: bool,
    #[serde(default)]
    pub disabled_channels: Vec<String>,
}

fn default_rrf_k() -> usize {
    60
}
fn default_top_k() -> usize {
    20
}
fn default_semantic_top_k() -> usize {
    50
}
fn default_bm25_top_k() -> usize {
    50
}
fn default_entity_graph_max_hops() -> usize {
    3
}
fn default_temporal_proximity_days() -> usize {
    30
}
fn default_use_cross_encoder() -> bool {
    true
}
fn default_cross_encoder_model() -> String {
    "BAAI/bge-reranker-v2-m3".into()
}
fn default_agentic_max_rounds() -> usize {
    3
}
fn default_agentic_confidence_threshold() -> f64 {
    0.3
}
fn default_spreading_activation_decay() -> f64 {
    0.7
}
fn default_spreading_activation_threshold() -> f64 {
    0.1
}
fn default_use_trust_weighting() -> bool {
    true
}

impl Default for RetrievalConfig {
    fn default() -> Self {
        Self {
            rrf_k: default_rrf_k(),
            top_k: default_top_k(),
            semantic_top_k: default_semantic_top_k(),
            bm25_top_k: default_bm25_top_k(),
            entity_graph_max_hops: default_entity_graph_max_hops(),
            temporal_proximity_days: default_temporal_proximity_days(),
            use_cross_encoder: default_use_cross_encoder(),
            cross_encoder_model: default_cross_encoder_model(),
            agentic_max_rounds: default_agentic_max_rounds(),
            agentic_confidence_threshold: default_agentic_confidence_threshold(),
            spreading_activation_decay: default_spreading_activation_decay(),
            spreading_activation_threshold: default_spreading_activation_threshold(),
            use_trust_weighting: default_use_trust_weighting(),
            disabled_channels: Vec::new(),
        }
    }
}

// ---------------------------------------------------------------------------
// Math Config
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MathConfig {
    #[serde(default = "default_fisher_temperature")]
    pub fisher_temperature: f64,
    #[serde(default = "default_fisher_bayesian_update")]
    pub fisher_bayesian_update: bool,
    /// "simplified" = local Mahalanobis-like (fast)
    /// "full" = Atkinson-Mitchell geodesic from FisherRaoMetric class
    #[serde(default = "default_fisher_mode")]
    pub fisher_mode: String,
    #[serde(default = "default_langevin_dt")]
    pub langevin_dt: f64,
    #[serde(default = "default_langevin_temperature")]
    pub langevin_temperature: f64,
    #[serde(default = "default_langevin_persist_positions")]
    pub langevin_persist_positions: bool,
    #[serde(default = "default_langevin_weight_range")]
    pub langevin_weight_range: (f64, f64),
    #[serde(default = "default_sheaf_at_encoding")]
    pub sheaf_at_encoding: bool,
    #[serde(default = "default_sheaf_contradiction_threshold")]
    pub sheaf_contradiction_threshold: f64,
    #[serde(default = "default_sheaf_max_edges_per_check")]
    pub sheaf_max_edges_per_check: usize,
}

fn default_fisher_temperature() -> f64 {
    15.0
}
fn default_fisher_bayesian_update() -> bool {
    true
}
fn default_fisher_mode() -> String {
    "simplified".into()
}
fn default_langevin_dt() -> f64 {
    0.005
}
fn default_langevin_temperature() -> f64 {
    0.3
}
fn default_langevin_persist_positions() -> bool {
    true
}
fn default_langevin_weight_range() -> (f64, f64) {
    (0.0, 1.0)
}
fn default_sheaf_at_encoding() -> bool {
    true
}
fn default_sheaf_contradiction_threshold() -> f64 {
    0.45
}
fn default_sheaf_max_edges_per_check() -> usize {
    200
}

impl Default for MathConfig {
    fn default() -> Self {
        Self {
            fisher_temperature: default_fisher_temperature(),
            fisher_bayesian_update: default_fisher_bayesian_update(),
            fisher_mode: default_fisher_mode(),
            langevin_dt: default_langevin_dt(),
            langevin_temperature: default_langevin_temperature(),
            langevin_persist_positions: default_langevin_persist_positions(),
            langevin_weight_range: default_langevin_weight_range(),
            sheaf_at_encoding: default_sheaf_at_encoding(),
            sheaf_contradiction_threshold: default_sheaf_contradiction_threshold(),
            sheaf_max_edges_per_check: default_sheaf_max_edges_per_check(),
        }
    }
}

// ---------------------------------------------------------------------------
// V3.2 Config Extensions
// ---------------------------------------------------------------------------

/// Configuration for sleep-time consolidation (Phase 5).
///
/// SYNC: Python core/config.py ConsolidationConfig
/// Ships enabled by default. Users can disable via slm config.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ConsolidationConfig {
    #[serde(default = "default_true")]
    pub enabled: bool,
    /// Lightweight consolidation every N stores
    #[serde(default = "default_step_count_trigger")]
    pub step_count_trigger: usize,
    /// Run on session end
    #[serde(default = "default_true")]
    pub session_trigger: bool,
    /// Idle timeout in seconds (5 min)
    #[serde(default = "default_idle_timeout_seconds")]
    pub idle_timeout_seconds: u64,
    /// Full consolidation every N sessions
    #[serde(default = "default_scheduled_sessions")]
    pub scheduled_sessions: usize,
    /// Total chars across all core memory blocks
    #[serde(default = "default_core_memory_char_limit")]
    pub core_memory_char_limit: usize,
    /// Per-block character limit
    #[serde(default = "default_block_char_limit")]
    pub block_char_limit: usize,
    /// Dedup threshold for compression
    #[serde(default = "default_compression_similarity")]
    pub compression_similarity: f64,
    /// Min access count for promotion
    #[serde(default = "default_promotion_min_access")]
    pub promotion_min_access: usize,
    /// Min trust for promotion
    #[serde(default = "default_promotion_min_trust")]
    pub promotion_min_trust: f64,
    /// Edge decay after N days
    #[serde(default = "default_decay_days_threshold")]
    pub decay_days_threshold: u32,
}

fn default_true() -> bool {
    true
}
fn default_step_count_trigger() -> usize {
    50
}
fn default_idle_timeout_seconds() -> u64 {
    300
}
fn default_scheduled_sessions() -> usize {
    5
}
fn default_core_memory_char_limit() -> usize {
    2000
}
fn default_block_char_limit() -> usize {
    500
}
fn default_compression_similarity() -> f64 {
    0.85
}
fn default_promotion_min_access() -> usize {
    3
}
fn default_promotion_min_trust() -> f64 {
    0.5
}
fn default_decay_days_threshold() -> u32 {
    30
}

impl Default for ConsolidationConfig {
    fn default() -> Self {
        Self {
            enabled: true,
            step_count_trigger: default_step_count_trigger(),
            session_trigger: true,
            idle_timeout_seconds: default_idle_timeout_seconds(),
            scheduled_sessions: default_scheduled_sessions(),
            core_memory_char_limit: default_core_memory_char_limit(),
            block_char_limit: default_block_char_limit(),
            compression_similarity: default_compression_similarity(),
            promotion_min_access: default_promotion_min_access(),
            promotion_min_trust: default_promotion_min_trust(),
            decay_days_threshold: default_decay_days_threshold(),
        }
    }
}

/// Configuration for temporal intelligence (Phase 4).
///
/// SYNC: Python core/config.py TemporalValidatorConfig
/// Ships enabled by default. Users can disable via slm config.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TemporalValidatorConfig {
    #[serde(default = "default_true")]
    pub enabled: bool,
    /// "a" (sheaf), "b"/"c" (LLM)
    #[serde(default = "default_temporal_mode")]
    pub mode: String,
    /// Mode A threshold (768d)
    #[serde(default = "default_tv_contradiction_threshold")]
    pub contradiction_threshold: f64,
    /// LLM pre-filter threshold (lower to catch more candidates)
    #[serde(default = "default_llm_prefilter_threshold")]
    pub llm_prefilter_threshold: f64,
    /// Max LLM checks per new fact (cost control)
    #[serde(default = "default_max_llm_checks")]
    pub max_llm_checks: usize,
    /// Trust penalty for expired facts
    #[serde(default = "default_expiration_trust_penalty")]
    pub expiration_trust_penalty: f64,
    /// Include expired facts in historical queries
    #[serde(default = "default_true")]
    pub include_expired_in_history: bool,
}

fn default_temporal_mode() -> String {
    "a".into()
}
fn default_tv_contradiction_threshold() -> f64 {
    0.45
}
fn default_llm_prefilter_threshold() -> f64 {
    0.30
}
fn default_max_llm_checks() -> usize {
    5
}
fn default_expiration_trust_penalty() -> f64 {
    -0.2
}

impl Default for TemporalValidatorConfig {
    fn default() -> Self {
        Self {
            enabled: true,
            mode: default_temporal_mode(),
            contradiction_threshold: default_tv_contradiction_threshold(),
            llm_prefilter_threshold: default_llm_prefilter_threshold(),
            max_llm_checks: default_max_llm_checks(),
            expiration_trust_penalty: default_expiration_trust_penalty(),
            include_expired_in_history: true,
        }
    }
}

/// Configuration for the Auto-Invoke Engine (Phase 2).
///
/// SYNC: Python core/config.py AutoInvokeConfig
/// Ships enabled by default. Users can disable via slm config.
///
/// References:
///   - SYNAPSE: FOK gating (fok_threshold = 0.12)
///   - ACT-R: base-level activation (act_r_decay = 0.5)
///   - Zep/Hindsight: multi-signal ranking consensus
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AutoInvokeConfig {
    #[serde(default = "default_true")]
    pub enabled: bool,
    #[serde(default = "default_active_profile")]
    pub profile_id: String,

    /// Scoring weights (4-signal default) - must sum to 1.0
    #[serde(default = "default_auto_invoke_weights")]
    pub weights: HashMap<String, f64>,

    /// ACT-R mode (3-signal alternative) - must sum to 1.0
    #[serde(default)]
    pub use_act_r: bool,
    #[serde(default = "default_act_r_weights")]
    pub act_r_weights: HashMap<String, f64>,
    /// Power-law decay exponent
    #[serde(default = "default_act_r_decay")]
    pub act_r_decay: f64,

    /// FOK gating (Feeling-of-Knowing)
    /// SYNC: SYNAPSE minimum score gate
    #[serde(default = "default_fok_threshold")]
    pub fok_threshold: f64,

    /// Retrieval limits
    #[serde(default = "default_max_memories_injected")]
    pub max_memories_injected: usize,
    /// candidates = limit * multiplier
    #[serde(default = "default_candidate_multiplier")]
    pub candidate_multiplier: usize,

    /// Mode A degradation weights - must sum to 1.0
    #[serde(default = "default_mode_a_weights")]
    pub mode_a_weights: HashMap<String, f64>,

    #[serde(default)]
    pub include_archived: bool,
    /// Legacy compat with AutoRecall
    #[serde(default = "default_relevance_threshold")]
    pub relevance_threshold: f64,
}

fn default_auto_invoke_weights() -> HashMap<String, f64> {
    let mut m = HashMap::new();
    m.insert("similarity".into(), 0.40);
    m.insert("recency".into(), 0.25);
    m.insert("frequency".into(), 0.20);
    m.insert("trust".into(), 0.15);
    m
}
fn default_act_r_weights() -> HashMap<String, f64> {
    let mut m = HashMap::new();
    m.insert("similarity".into(), 0.40);
    m.insert("base_level".into(), 0.35);
    m.insert("trust".into(), 0.25);
    m
}
fn default_act_r_decay() -> f64 {
    0.5
}
fn default_fok_threshold() -> f64 {
    0.12
}
fn default_max_memories_injected() -> usize {
    10
}
fn default_candidate_multiplier() -> usize {
    3
}
fn default_mode_a_weights() -> HashMap<String, f64> {
    let mut m = HashMap::new();
    m.insert("similarity".into(), 0.00);
    m.insert("recency".into(), 0.40);
    m.insert("frequency".into(), 0.35);
    m.insert("trust".into(), 0.25);
    m
}
fn default_relevance_threshold() -> f64 {
    0.3
}

impl Default for AutoInvokeConfig {
    fn default() -> Self {
        Self {
            enabled: true,
            profile_id: "default".into(),
            weights: default_auto_invoke_weights(),
            use_act_r: false,
            act_r_weights: default_act_r_weights(),
            act_r_decay: default_act_r_decay(),
            fok_threshold: default_fok_threshold(),
            max_memories_injected: default_max_memories_injected(),
            candidate_multiplier: default_candidate_multiplier(),
            mode_a_weights: default_mode_a_weights(),
            include_archived: false,
            relevance_threshold: default_relevance_threshold(),
        }
    }
}

// ---------------------------------------------------------------------------
// Master Config
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SLMConfig {
    #[serde(default)]
    pub mode: Mode,
    #[serde(default = "default_base_dir")]
    pub base_dir: PathBuf,
    #[serde(default)]
    pub db_path: Option<PathBuf>,
    #[serde(default = "default_active_profile")]
    pub active_profile: String,
    #[serde(default)]
    pub embedding: EmbeddingConfig,
    #[serde(default)]
    pub llm: LLMConfig,
    #[serde(default)]
    pub channel_weights: ChannelWeights,
    #[serde(default)]
    pub encoding: EncodingConfig,
    #[serde(default)]
    pub retrieval: RetrievalConfig,
    #[serde(default)]
    pub math: MathConfig,
    /// V3.2: Temporal contradiction detection config
    #[serde(default)]
    pub temporal_validator: TemporalValidatorConfig,
    /// V3.2: Auto-invoke engine config
    #[serde(default)]
    pub auto_invoke: AutoInvokeConfig,
    /// V3.2: Sleep-time consolidation config
    #[serde(default)]
    pub consolidation: ConsolidationConfig,
    #[serde(default)]
    pub cold_after_days: Option<u32>,
    #[serde(default)]
    pub archive_after_days: Option<u32>,
}

fn default_active_profile() -> String {
    "default".into()
}

impl Default for SLMConfig {
    fn default() -> Self {
        Self::for_mode(Mode::A, None, ForModeOpts::default())
    }
}

/// Optional overrides for `SLMConfig::for_mode`.
#[derive(Debug, Clone, Default)]
pub struct ForModeOpts {
    pub llm_provider: String,
    pub llm_model: String,
    pub llm_api_key: String,
    pub llm_api_base: String,
    pub embedding_provider: String,
    pub embedding_endpoint: String,
    pub embedding_key: String,
    pub embedding_deployment: String,
}

impl SLMConfig {
    /// Resolve `db_path` - uses explicit value or computes from `base_dir`.
    pub fn resolved_db_path(&self) -> PathBuf {
        self.db_path
            .clone()
            .unwrap_or_else(|| self.base_dir.join(DEFAULT_DB_NAME))
    }

    /// Load config from a JSON file. Returns default Mode A if file doesn't exist.
    pub fn load(config_path: Option<&Path>) -> anyhow::Result<Self> {
        let path = config_path
            .map(PathBuf::from)
            .unwrap_or_else(|| default_base_dir().join("config.json"));

        if !path.exists() {
            return Ok(Self::for_mode(Mode::A, None, ForModeOpts::default()));
        }

        let data = std::fs::read_to_string(&path)?;
        let json: serde_json::Value = serde_json::from_str(&data)?;

        let mode_str = json
            .get("mode")
            .and_then(|v| v.as_str())
            .unwrap_or("a");
        let mode: Mode = mode_str.parse().unwrap_or(Mode::A);

        let llm_data = json.get("llm");
        let emb_data = json.get("embedding");

        let opts = ForModeOpts {
            llm_provider: json_str(llm_data, "provider"),
            llm_model: json_str(llm_data, "model"),
            llm_api_key: json_str(llm_data, "api_key"),
            llm_api_base: json_str(llm_data, "base_url"),
            embedding_provider: json_str(emb_data, "provider"),
            embedding_endpoint: json_str(emb_data, "api_endpoint"),
            embedding_key: json_str(emb_data, "api_key"),
            embedding_deployment: json_str(emb_data, "deployment_name"),
        };

        let mut config = Self::for_mode(mode, None, opts);
        config.active_profile = json
            .get("active_profile")
            .and_then(|v| v.as_str())
            .unwrap_or("default")
            .to_string();

        Ok(config)
    }

    /// Save config to a JSON file.
    pub fn save(&self, config_path: Option<&Path>) -> anyhow::Result<()> {
        let path = config_path
            .map(PathBuf::from)
            .unwrap_or_else(|| self.base_dir.join("config.json"));

        if let Some(parent) = path.parent() {
            std::fs::create_dir_all(parent)?;
        }

        let data = serde_json::json!({
            "mode": self.mode,
            "active_profile": self.active_profile,
            "llm": {
                "provider": self.llm.provider,
                "model": self.llm.model,
                "api_key": self.llm.api_key,
                "base_url": self.llm.api_base,
            },
            "embedding": {
                "model_name": self.embedding.model_name,
                "dimension": self.embedding.dimension,
                "provider": self.embedding.provider,
                "api_endpoint": self.embedding.api_endpoint,
                "api_key": self.embedding.api_key,
                "deployment_name": self.embedding.deployment_name,
            },
        });

        let json_str = serde_json::to_string_pretty(&data)?;
        std::fs::write(&path, json_str)?;
        Ok(())
    }

    /// Provider presets for setup wizard.
    pub fn provider_presets() -> HashMap<String, HashMap<String, String>> {
        let mut presets = HashMap::new();

        let mut openai = HashMap::new();
        openai.insert("base_url".into(), "https://api.openai.com/v1".into());
        openai.insert("model".into(), "gpt-4.1-mini".into());
        openai.insert("embedding_model".into(), "text-embedding-3-large".into());
        openai.insert("env_key".into(), "OPENAI_API_KEY".into());
        presets.insert("openai".into(), openai);

        let mut anthropic = HashMap::new();
        anthropic.insert("base_url".into(), "https://api.anthropic.com".into());
        anthropic.insert("model".into(), "claude-sonnet-4-6".into());
        anthropic.insert("embedding_model".into(), String::new());
        anthropic.insert("env_key".into(), "ANTHROPIC_API_KEY".into());
        presets.insert("anthropic".into(), anthropic);

        let mut ollama = HashMap::new();
        ollama.insert("base_url".into(), "http://localhost:11434".into());
        ollama.insert("model".into(), "llama3.2".into());
        ollama.insert("embedding_model".into(), "nomic-embed-text".into());
        ollama.insert("env_key".into(), String::new());
        presets.insert("ollama".into(), ollama);

        let mut openrouter = HashMap::new();
        openrouter.insert("base_url".into(), "https://openrouter.ai/api/v1".into());
        openrouter.insert("model".into(), "openai/gpt-4.1-mini".into());
        openrouter.insert("embedding_model".into(), String::new());
        openrouter.insert("env_key".into(), "OPENROUTER_API_KEY".into());
        presets.insert("openrouter".into(), openrouter);

        presets
    }

    /// Create config with mode-appropriate defaults.
    pub fn for_mode(mode: Mode, base_dir: Option<&Path>, opts: ForModeOpts) -> Self {
        let base = base_dir
            .map(PathBuf::from)
            .unwrap_or_else(default_base_dir);

        match mode {
            Mode::A => Self {
                mode,
                base_dir: base.clone(),
                db_path: None,
                active_profile: default_active_profile(),
                embedding: EmbeddingConfig {
                    model_name: "nomic-ai/nomic-embed-text-v1.5".into(),
                    dimension: 768,
                    provider: opts.embedding_provider,
                    ..EmbeddingConfig::default()
                },
                llm: LLMConfig::default(), // No LLM
                channel_weights: ChannelWeights::default(),
                encoding: EncodingConfig::default(),
                retrieval: RetrievalConfig {
                    use_cross_encoder: true,
                    agentic_max_rounds: 1, // v3.3.19: 1 round of heuristic decomposition
                    ..RetrievalConfig::default()
                },
                math: MathConfig {
                    sheaf_contradiction_threshold: 0.45, // 768d threshold
                    ..MathConfig::default()
                },
                temporal_validator: TemporalValidatorConfig::default(),
                auto_invoke: AutoInvokeConfig::default(),
                consolidation: ConsolidationConfig::default(),
                cold_after_days: None,
                archive_after_days: None,
            },
            Mode::B => Self {
                mode,
                base_dir: base.clone(),
                db_path: None,
                active_profile: default_active_profile(),
                embedding: EmbeddingConfig {
                    model_name: "nomic-ai/nomic-embed-text-v1.5".into(),
                    dimension: 768,
                    provider: opts.embedding_provider,
                    ..EmbeddingConfig::default()
                },
                llm: LLMConfig {
                    provider: if opts.llm_provider.is_empty() {
                        "ollama".into()
                    } else {
                        opts.llm_provider
                    },
                    model: if opts.llm_model.is_empty() {
                        "llama3.2".into()
                    } else {
                        opts.llm_model
                    },
                    api_base: if opts.llm_api_base.is_empty() {
                        "http://localhost:11434".into()
                    } else {
                        opts.llm_api_base
                    },
                    api_key: opts.llm_api_key,
                    ..LLMConfig::default()
                },
                channel_weights: ChannelWeights::default(),
                encoding: EncodingConfig::default(),
                retrieval: RetrievalConfig {
                    use_cross_encoder: true,
                    ..RetrievalConfig::default()
                },
                math: MathConfig::default(),
                temporal_validator: TemporalValidatorConfig::default(),
                auto_invoke: AutoInvokeConfig::default(),
                consolidation: ConsolidationConfig::default(),
                cold_after_days: None,
                archive_after_days: None,
            },
            Mode::C => Self {
                mode,
                base_dir: base.clone(),
                db_path: None,
                active_profile: default_active_profile(),
                embedding: EmbeddingConfig {
                    model_name: "text-embedding-3-large".into(),
                    dimension: 3072,
                    provider: if opts.embedding_provider.is_empty() {
                        "cloud".into()
                    } else {
                        opts.embedding_provider
                    },
                    api_endpoint: opts.embedding_endpoint,
                    api_key: opts.embedding_key,
                    deployment_name: opts.embedding_deployment,
                    ..EmbeddingConfig::default()
                },
                llm: LLMConfig {
                    provider: if opts.llm_provider.is_empty() {
                        "azure".into()
                    } else {
                        opts.llm_provider
                    },
                    model: if opts.llm_model.is_empty() {
                        "gpt-4.1-mini".into()
                    } else {
                        opts.llm_model
                    },
                    api_key: opts.llm_api_key,
                    api_base: opts.llm_api_base,
                    ..LLMConfig::default()
                },
                channel_weights: ChannelWeights {
                    semantic: 1.5,
                    bm25: 1.2,
                    entity_graph: 1.3,
                    temporal: 1.0,
                    spreading_activation: 1.2,
                    hopfield: 1.0,
                },
                encoding: EncodingConfig::default(),
                retrieval: RetrievalConfig {
                    use_cross_encoder: true,
                    semantic_top_k: 80,
                    agentic_max_rounds: 2, // EverMemOS 2-round
                    ..RetrievalConfig::default()
                },
                math: MathConfig {
                    sheaf_contradiction_threshold: 0.65, // Higher for 3072d embeddings
                    ..MathConfig::default()
                },
                temporal_validator: TemporalValidatorConfig::default(),
                auto_invoke: AutoInvokeConfig::default(),
                consolidation: ConsolidationConfig::default(),
                cold_after_days: None,
                archive_after_days: None,
            },
        }
    }
}

/// Helper to extract a string from a nested JSON value.
fn json_str(parent: Option<&serde_json::Value>, key: &str) -> String {
    parent
        .and_then(|v| v.get(key))
        .and_then(|v| v.as_str())
        .unwrap_or("")
        .to_string()
}

// ---------------------------------------------------------------------------
// Mode Capabilities
// ---------------------------------------------------------------------------

#[derive(Debug, Clone)]
pub struct ModeCapabilities {
    pub mode: Mode,

    // Encoding capabilities
    pub llm_fact_extraction: bool,
    pub llm_entity_resolution: bool,
    pub llm_type_classification: bool,
    pub llm_importance_scoring: bool,

    // Retrieval capabilities
    pub agentic_retrieval: bool,
    pub llm_answer_generation: bool,
    pub cloud_reranker: bool,

    // Embedding capabilities
    pub cloud_embeddings: bool,
    pub embedding_dimension: usize,

    // Compliance
    pub eu_ai_act_compliant: bool,
    pub data_stays_local: bool,

    // Description
    pub description: &'static str,
}

pub static MODE_A: ModeCapabilities = ModeCapabilities {
    mode: Mode::A,
    llm_fact_extraction: false,
    llm_entity_resolution: false,
    llm_type_classification: false,
    llm_importance_scoring: false,
    agentic_retrieval: false,
    llm_answer_generation: false,
    cloud_reranker: false,
    cloud_embeddings: false,
    embedding_dimension: 768,
    eu_ai_act_compliant: true,
    data_stays_local: true,
    description: "Local Guardian - Zero LLM, zero cloud. \
        Uses nomic-embed-text-v1.5 encoder (768d, 8K context) for embeddings. \
        spaCy + rules for extraction. Cross-encoder for reranking. \
        Full EU AI Act compliance. Target: 65%+",
};

pub static MODE_B: ModeCapabilities = ModeCapabilities {
    mode: Mode::B,
    llm_fact_extraction: true,
    llm_entity_resolution: true,
    llm_type_classification: true,
    llm_importance_scoring: true,
    agentic_retrieval: false,
    llm_answer_generation: true,
    cloud_reranker: false,
    cloud_embeddings: false,
    embedding_dimension: 768,
    eu_ai_act_compliant: true,
    data_stays_local: true,
    description: "Smart Local - Local Ollama LLM (Phi-3, Llama 3.2). \
        LLM-quality extraction and classification, fully local. \
        No cloud, no data export. EU AI Act compliant. Target: 75-80%",
};

pub static MODE_C: ModeCapabilities = ModeCapabilities {
    mode: Mode::C,
    llm_fact_extraction: true,
    llm_entity_resolution: true,
    llm_type_classification: true,
    llm_importance_scoring: true,
    agentic_retrieval: true,
    llm_answer_generation: true,
    cloud_reranker: true,
    cloud_embeddings: true,
    embedding_dimension: 3072,
    eu_ai_act_compliant: false,
    data_stays_local: false,
    description: "FULL POWER - UNRESTRICTED. Best embeddings (text-embedding-3-large, 3072-dim). \
        Best LLMs (GPT-5.2, Claude Opus). Agentic multi-round retrieval. \
        Cohere reranker option. No EU restriction. Target: 90%+",
};

/// Get capability matrix for a mode.
pub fn get_capabilities(mode: Mode) -> &'static ModeCapabilities {
    match mode {
        Mode::A => &MODE_A,
        Mode::B => &MODE_B,
        Mode::C => &MODE_C,
    }
}

/// Validate that required services are available for the chosen mode.
/// Returns a list of warnings/errors. Empty list means all good.
pub fn validate_mode_config(
    mode: Mode,
    has_ollama: bool,
    has_cloud_llm: bool,
) -> Vec<String> {
    let mut issues = Vec::new();
    let caps = get_capabilities(mode);

    if caps.llm_fact_extraction && mode == Mode::B && !has_ollama {
        issues.push(
            "Mode B requires Ollama but it is not available. Falling back to Mode A extraction."
                .into(),
        );
    }

    if caps.cloud_embeddings && !has_cloud_llm {
        issues.push(
            "Mode C cloud embeddings configured but no API endpoint provided.".into(),
        );
    }

    if caps.agentic_retrieval && !has_cloud_llm {
        issues.push(
            "Mode C agentic retrieval requires cloud LLM but none configured.".into(),
        );
    }

    issues
}
