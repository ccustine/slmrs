//! Data models - all core types for the memory system.
//!
//! Python source: storage/models.py
//!
//! Enums:
//!   FactType, EdgeType, ConsolidationActionType, MemoryLifecycle, SignalType, Mode
//!   -> Python Enum classes at storage/models.py lines 20-80
//!
//! Structs:
//!   Profile            -> class Profile (storage/models.py)
//!   MemoryRecord       -> class MemoryRecord (storage/models.py)
//!   AtomicFact         -> class AtomicFact (storage/models.py) - primary retrieval unit
//!   CanonicalEntity    -> class CanonicalEntity (storage/models.py)
//!   EntityAlias        -> class EntityAlias (storage/models.py)
//!   EntityProfile      -> class EntityProfile (storage/models.py)
//!   MemoryScene        -> class MemoryScene (storage/models.py) - EverMemOS MemScene pattern
//!   TemporalEvent      -> class TemporalEvent (storage/models.py)
//!   GraphEdge          -> class GraphEdge (storage/models.py)
//!   ConsolidationAction -> class ConsolidationAction (storage/models.py)
//!   TrustScore         -> class TrustScore (storage/models.py)
//!   ProvenanceRecord   -> class ProvenanceRecord (storage/models.py)
//!   FeedbackRecord     -> class FeedbackRecord (storage/models.py)
//!   BehavioralPattern  -> class BehavioralPattern (storage/models.py)
//!   ActionOutcome      -> class ActionOutcome (storage/models.py)
//!   ComplianceAuditEntry -> class ComplianceAuditEntry (storage/models.py)
//!   RetrievalResult    -> class RetrievalResult (storage/models.py) - runtime only
//!   RecallResponse     -> class RecallResponse (storage/models.py) - runtime only
//!
//! Helpers:
//!   new_id()  -> _new_id() in storage/models.py (UUID hex[:16])
//!   now_iso() -> _now() in storage/models.py (ISO-8601 UTC)
//!
//! Every model that persists to DB includes profile_id for multi-user isolation.

use serde::{Deserialize, Serialize};
use std::collections::HashMap;

// ---------------------------------------------------------------------------
// ID Generation
// ---------------------------------------------------------------------------

/// Generate a 16-char hex ID (matches Python uuid4().hex[:16]).
pub fn new_id() -> String {
    let id = uuid::Uuid::new_v4();
    id.simple().to_string()[..16].to_string()
}

/// ISO-8601 UTC timestamp.
pub fn now_iso() -> String {
    chrono::Utc::now().to_rfc3339_opts(chrono::SecondsFormat::Secs, true)
}

// ---------------------------------------------------------------------------
// Enums
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum FactType {
    Episodic,
    Semantic,
    Opinion,
    Temporal,
}

impl FactType {
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::Episodic => "episodic",
            Self::Semantic => "semantic",
            Self::Opinion => "opinion",
            Self::Temporal => "temporal",
        }
    }
}

impl std::fmt::Display for FactType {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.as_str())
    }
}

impl std::str::FromStr for FactType {
    type Err = String;
    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s.to_lowercase().as_str() {
            "episodic" => Ok(Self::Episodic),
            "semantic" => Ok(Self::Semantic),
            "opinion" => Ok(Self::Opinion),
            "temporal" => Ok(Self::Temporal),
            other => Err(format!("unknown fact type: {other}")),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum EdgeType {
    Entity,
    Temporal,
    Semantic,
    Causal,
    Contradiction,
    Supersedes,
}

impl EdgeType {
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::Entity => "entity",
            Self::Temporal => "temporal",
            Self::Semantic => "semantic",
            Self::Causal => "causal",
            Self::Contradiction => "contradiction",
            Self::Supersedes => "supersedes",
        }
    }
}

impl std::fmt::Display for EdgeType {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.as_str())
    }
}

impl std::str::FromStr for EdgeType {
    type Err = String;
    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s.to_lowercase().as_str() {
            "entity" => Ok(Self::Entity),
            "temporal" => Ok(Self::Temporal),
            "semantic" => Ok(Self::Semantic),
            "causal" => Ok(Self::Causal),
            "contradiction" => Ok(Self::Contradiction),
            "supersedes" => Ok(Self::Supersedes),
            other => Err(format!("unknown edge type: {other}")),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum ConsolidationActionType {
    Add,
    Update,
    Supersede,
    Noop,
}

impl ConsolidationActionType {
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::Add => "add",
            Self::Update => "update",
            Self::Supersede => "supersede",
            Self::Noop => "noop",
        }
    }
}

impl std::fmt::Display for ConsolidationActionType {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.as_str())
    }
}

impl std::str::FromStr for ConsolidationActionType {
    type Err = String;
    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s.to_lowercase().as_str() {
            "add" => Ok(Self::Add),
            "update" => Ok(Self::Update),
            "supersede" => Ok(Self::Supersede),
            "noop" => Ok(Self::Noop),
            other => Err(format!("unknown consolidation action: {other}")),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum MemoryLifecycle {
    Active,
    Warm,
    Cold,
    Archived,
}

impl MemoryLifecycle {
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::Active => "active",
            Self::Warm => "warm",
            Self::Cold => "cold",
            Self::Archived => "archived",
        }
    }
}

impl std::fmt::Display for MemoryLifecycle {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.as_str())
    }
}

impl std::str::FromStr for MemoryLifecycle {
    type Err = String;
    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s.to_lowercase().as_str() {
            "active" => Ok(Self::Active),
            "warm" => Ok(Self::Warm),
            "cold" => Ok(Self::Cold),
            "archived" => Ok(Self::Archived),
            other => Err(format!("unknown lifecycle: {other}")),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum SignalType {
    Factual,
    Emotional,
    Temporal,
    Opinion,
    Request,
    Social,
}

impl SignalType {
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::Factual => "factual",
            Self::Emotional => "emotional",
            Self::Temporal => "temporal",
            Self::Opinion => "opinion",
            Self::Request => "request",
            Self::Social => "social",
        }
    }
}

impl std::fmt::Display for SignalType {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.as_str())
    }
}

impl std::str::FromStr for SignalType {
    type Err = String;
    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s.to_lowercase().as_str() {
            "factual" => Ok(Self::Factual),
            "emotional" => Ok(Self::Emotional),
            "temporal" => Ok(Self::Temporal),
            "opinion" => Ok(Self::Opinion),
            "request" => Ok(Self::Request),
            "social" => Ok(Self::Social),
            other => Err(format!("unknown signal type: {other}")),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Mode {
    A,
    B,
    C,
}

impl Mode {
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::A => "a",
            Self::B => "b",
            Self::C => "c",
        }
    }
}

impl std::fmt::Display for Mode {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.as_str())
    }
}

impl std::str::FromStr for Mode {
    type Err = String;
    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s.to_lowercase().as_str() {
            "a" => Ok(Self::A),
            "b" => Ok(Self::B),
            "c" => Ok(Self::C),
            other => Err(format!("unknown mode: {other}")),
        }
    }
}

// ---------------------------------------------------------------------------
// Core Models
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Profile {
    pub profile_id: String,
    pub name: String,
    #[serde(default)]
    pub description: String,
    #[serde(default)]
    pub personality: String,
    #[serde(default)]
    pub mode: Mode,
    #[serde(default = "now_iso")]
    pub created_at: String,
    pub last_used: Option<String>,
    #[serde(default)]
    pub config: HashMap<String, serde_json::Value>,
}

impl Default for Profile {
    fn default() -> Self {
        Self {
            profile_id: "default".into(),
            name: "Default Profile".into(),
            description: String::new(),
            personality: String::new(),
            mode: Mode::A,
            created_at: now_iso(),
            last_used: None,
            config: HashMap::new(),
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MemoryRecord {
    #[serde(default = "new_id")]
    pub memory_id: String,
    #[serde(default = "default_profile")]
    pub profile_id: String,
    #[serde(default)]
    pub content: String,
    #[serde(default)]
    pub session_id: String,
    #[serde(default)]
    pub speaker: String,
    #[serde(default)]
    pub role: String,
    pub session_date: Option<String>,
    #[serde(default = "now_iso")]
    pub created_at: String,
    #[serde(default)]
    pub metadata: HashMap<String, serde_json::Value>,
}

impl Default for MemoryRecord {
    fn default() -> Self {
        Self {
            memory_id: new_id(),
            profile_id: "default".into(),
            content: String::new(),
            session_id: String::new(),
            speaker: String::new(),
            role: String::new(),
            session_date: None,
            created_at: now_iso(),
            metadata: HashMap::new(),
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AtomicFact {
    #[serde(default = "new_id")]
    pub fact_id: String,
    #[serde(default)]
    pub memory_id: String,
    #[serde(default = "default_profile")]
    pub profile_id: String,
    #[serde(default)]
    pub content: String,
    #[serde(default)]
    pub fact_type: FactType,
    #[serde(default)]
    pub entities: Vec<String>,
    #[serde(default)]
    pub canonical_entities: Vec<String>,
    pub observation_date: Option<String>,
    pub referenced_date: Option<String>,
    pub interval_start: Option<String>,
    pub interval_end: Option<String>,
    #[serde(default = "default_confidence")]
    pub confidence: f64,
    #[serde(default = "default_importance")]
    pub importance: f64,
    #[serde(default = "default_one_i32")]
    pub evidence_count: i32,
    #[serde(default)]
    pub access_count: i32,
    #[serde(default)]
    pub source_turn_ids: Vec<String>,
    #[serde(default)]
    pub session_id: String,
    pub embedding: Option<Vec<f32>>,
    pub fisher_mean: Option<Vec<f32>>,
    pub fisher_variance: Option<Vec<f32>>,
    #[serde(default)]
    pub lifecycle: MemoryLifecycle,
    pub langevin_position: Option<Vec<f32>>,
    #[serde(default)]
    pub emotional_valence: f64,
    #[serde(default)]
    pub emotional_arousal: f64,
    #[serde(default)]
    pub signal_type: SignalType,
    #[serde(default = "now_iso")]
    pub created_at: String,
}

impl Default for AtomicFact {
    fn default() -> Self {
        Self {
            fact_id: new_id(),
            memory_id: String::new(),
            profile_id: "default".into(),
            content: String::new(),
            fact_type: FactType::default(),
            entities: Vec::new(),
            canonical_entities: Vec::new(),
            observation_date: None,
            referenced_date: None,
            interval_start: None,
            interval_end: None,
            confidence: 1.0,
            importance: 0.5,
            evidence_count: 1,
            access_count: 0,
            source_turn_ids: Vec::new(),
            session_id: String::new(),
            embedding: None,
            fisher_mean: None,
            fisher_variance: None,
            lifecycle: MemoryLifecycle::default(),
            langevin_position: None,
            emotional_valence: 0.0,
            emotional_arousal: 0.0,
            signal_type: SignalType::default(),
            created_at: now_iso(),
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CanonicalEntity {
    #[serde(default = "new_id")]
    pub entity_id: String,
    #[serde(default = "default_profile")]
    pub profile_id: String,
    #[serde(default)]
    pub canonical_name: String,
    #[serde(default)]
    pub entity_type: String,
    #[serde(default = "now_iso")]
    pub first_seen: String,
    #[serde(default = "now_iso")]
    pub last_seen: String,
    #[serde(default)]
    pub fact_count: i32,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EntityAlias {
    #[serde(default = "new_id")]
    pub alias_id: String,
    #[serde(default)]
    pub entity_id: String,
    #[serde(default)]
    pub alias: String,
    #[serde(default = "default_confidence")]
    pub confidence: f64,
    #[serde(default)]
    pub source: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EntityProfile {
    #[serde(default = "new_id")]
    pub profile_entry_id: String,
    #[serde(default)]
    pub entity_id: String,
    #[serde(default = "default_profile")]
    pub profile_id: String,
    #[serde(default)]
    pub knowledge_summary: String,
    #[serde(default)]
    pub fact_ids: Vec<String>,
    #[serde(default = "now_iso")]
    pub last_updated: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MemoryScene {
    #[serde(default = "new_id")]
    pub scene_id: String,
    #[serde(default = "default_profile")]
    pub profile_id: String,
    #[serde(default)]
    pub theme: String,
    #[serde(default)]
    pub fact_ids: Vec<String>,
    #[serde(default)]
    pub entity_ids: Vec<String>,
    #[serde(default = "now_iso")]
    pub created_at: String,
    #[serde(default = "now_iso")]
    pub last_updated: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TemporalEvent {
    #[serde(default = "new_id")]
    pub event_id: String,
    #[serde(default = "default_profile")]
    pub profile_id: String,
    #[serde(default)]
    pub entity_id: String,
    #[serde(default)]
    pub fact_id: String,
    pub observation_date: Option<String>,
    pub referenced_date: Option<String>,
    pub interval_start: Option<String>,
    pub interval_end: Option<String>,
    #[serde(default)]
    pub description: String,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct GraphEdge {
    #[serde(default = "new_id")]
    pub edge_id: String,
    #[serde(default = "default_profile")]
    pub profile_id: String,
    #[serde(default)]
    pub source_id: String,
    #[serde(default)]
    pub target_id: String,
    #[serde(default)]
    pub edge_type: EdgeType,
    #[serde(default = "default_weight")]
    pub weight: f64,
    #[serde(default = "now_iso")]
    pub created_at: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ConsolidationAction {
    #[serde(default = "new_id")]
    pub action_id: String,
    #[serde(default = "default_profile")]
    pub profile_id: String,
    #[serde(default)]
    pub action_type: ConsolidationActionType,
    #[serde(default)]
    pub new_fact_id: String,
    #[serde(default)]
    pub existing_fact_id: String,
    #[serde(default)]
    pub reason: String,
    #[serde(default = "now_iso")]
    pub timestamp: String,
}

// ---------------------------------------------------------------------------
// Trust & Provenance
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TrustScore {
    #[serde(default = "new_id")]
    pub trust_id: String,
    #[serde(default = "default_profile")]
    pub profile_id: String,
    #[serde(default)]
    pub target_type: String,
    #[serde(default)]
    pub target_id: String,
    #[serde(default = "default_trust")]
    pub trust_score: f64,
    #[serde(default)]
    pub evidence_count: i32,
    #[serde(default = "now_iso")]
    pub last_updated: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ProvenanceRecord {
    #[serde(default = "new_id")]
    pub provenance_id: String,
    #[serde(default = "default_profile")]
    pub profile_id: String,
    #[serde(default)]
    pub fact_id: String,
    #[serde(default)]
    pub source_type: String,
    #[serde(default)]
    pub source_id: String,
    #[serde(default)]
    pub created_by: String,
    #[serde(default = "now_iso")]
    pub timestamp: String,
}

// ---------------------------------------------------------------------------
// Learning & Behavioral
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FeedbackRecord {
    #[serde(default = "new_id")]
    pub feedback_id: String,
    #[serde(default = "default_profile")]
    pub profile_id: String,
    #[serde(default)]
    pub query: String,
    #[serde(default)]
    pub fact_id: String,
    #[serde(default)]
    pub feedback_type: String,
    #[serde(default)]
    pub dwell_time_ms: i32,
    #[serde(default = "now_iso")]
    pub timestamp: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BehavioralPattern {
    #[serde(default = "new_id")]
    pub pattern_id: String,
    #[serde(default = "default_profile")]
    pub profile_id: String,
    #[serde(default)]
    pub pattern_type: String,
    #[serde(default)]
    pub pattern_key: String,
    #[serde(default)]
    pub pattern_value: String,
    #[serde(default)]
    pub confidence: f64,
    #[serde(default)]
    pub observation_count: i32,
    #[serde(default = "now_iso")]
    pub last_updated: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ActionOutcome {
    #[serde(default = "new_id")]
    pub outcome_id: String,
    #[serde(default = "default_profile")]
    pub profile_id: String,
    #[serde(default)]
    pub query: String,
    #[serde(default)]
    pub fact_ids: Vec<String>,
    #[serde(default)]
    pub outcome: String,
    #[serde(default)]
    pub context: HashMap<String, serde_json::Value>,
    #[serde(default = "now_iso")]
    pub timestamp: String,
}

// ---------------------------------------------------------------------------
// Learning Subsystem Models
// ---------------------------------------------------------------------------

/// Learning signal for ranker phase detection.
/// Python source: learning/database.py
#[derive(Debug, Clone, Serialize)]
pub struct LearningSignal {
    pub id: i64,
    pub profile_id: String,
    pub query: String,
    pub fact_id: String,
    pub signal_type: String,
    pub value: f64,
    pub created_at: String,
}

/// Feature vector for ML training.
/// Python source: learning/database.py
#[derive(Debug, Clone, Serialize)]
pub struct LearningFeature {
    pub id: i64,
    pub profile_id: String,
    pub query_id: String,
    pub fact_id: String,
    pub features_json: String,
    pub label: Option<f64>,
    pub created_at: String,
}

/// Engagement event metric.
/// Python source: learning/engagement.py
#[derive(Debug, Clone, Serialize)]
pub struct EngagementMetric {
    pub id: i64,
    pub profile_id: String,
    pub metric_type: String,
    pub value: f64,
    pub updated_at: String,
}

/// Channel credit for hit/miss tracking.
/// Python source: learning/signals.py
#[derive(Debug, Clone, Serialize)]
pub struct ChannelCredit {
    pub profile_id: String,
    pub query_type: String,
    pub channel: String,
    pub hits: i64,
    pub total: i64,
    pub updated_at: String,
}

/// Co-retrieval edge between facts.
/// Python source: learning/signals.py
#[derive(Debug, Clone, Serialize)]
pub struct CoRetrievalEdge {
    pub profile_id: String,
    pub fact_id_a: String,
    pub fact_id_b: String,
    pub co_count: i64,
    pub updated_at: String,
}

/// Workflow action event.
/// Python source: learning/workflows.py
#[derive(Debug, Clone, Serialize)]
pub struct WorkflowAction {
    pub id: i64,
    pub profile_id: String,
    pub action: String,
    pub metadata: String,
    pub created_at: String,
}

/// Mined workflow pattern.
/// Python source: learning/workflows.py
#[derive(Debug, Clone, Serialize)]
pub struct WorkflowPattern {
    pub id: i64,
    pub profile_id: String,
    pub pattern_type: String,
    pub pattern_key: String,
    pub pattern_value: String,
    pub confidence: f64,
    pub evidence_count: i64,
    pub created_at: String,
}

/// Source quality entry (beta-binomial).
/// Python source: learning/source_quality.py
#[derive(Debug, Clone, Serialize)]
pub struct SourceQuality {
    pub profile_id: String,
    pub source_id: String,
    pub alpha: f64,
    pub beta: f64,
    pub updated_at: String,
}

/// Transferable pattern for cross-profile transfer.
/// Python source: learning/cross_project.py
#[derive(Debug, Clone, Serialize)]
pub struct TransferablePattern {
    pub id: i64,
    pub profile_id: String,
    pub pattern_type: String,
    pub pattern_key: String,
    pub pattern_value: String,
    pub confidence: f64,
    pub decay_factor: f64,
    pub evidence_count: i64,
    pub contradictions: i64,
    pub created_at: String,
}

// ---------------------------------------------------------------------------
// Compliance
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ComplianceAuditEntry {
    #[serde(default = "new_id")]
    pub audit_id: String,
    #[serde(default = "default_profile")]
    pub profile_id: String,
    #[serde(default)]
    pub action: String,
    #[serde(default)]
    pub target_type: String,
    #[serde(default)]
    pub target_id: String,
    #[serde(default)]
    pub details: String,
    #[serde(default = "now_iso")]
    pub timestamp: String,
}

// ---------------------------------------------------------------------------
// V3.2 Models (Associative Memory)
// ---------------------------------------------------------------------------

/// Type of association edge between facts.
/// SYNC: Python schema_v32.py CHECK constraint on association_edges.association_type
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AssociationType {
    AutoLink,
    Hebbian,
    Consolidation,
    UserDefined,
}

impl AssociationType {
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::AutoLink => "auto_link",
            Self::Hebbian => "hebbian",
            Self::Consolidation => "consolidation",
            Self::UserDefined => "user_defined",
        }
    }
}

impl std::fmt::Display for AssociationType {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.as_str())
    }
}

impl std::str::FromStr for AssociationType {
    type Err = String;
    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s {
            "auto_link" => Ok(Self::AutoLink),
            "hebbian" => Ok(Self::Hebbian),
            "consolidation" => Ok(Self::Consolidation),
            "user_defined" => Ok(Self::UserDefined),
            other => Err(format!("unknown association type: {other}")),
        }
    }
}

impl Default for AssociationType {
    fn default() -> Self {
        Self::AutoLink
    }
}

/// Type of core memory block.
/// SYNC: Python schema_v32.py CHECK constraint on core_memory_blocks.block_type
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum BlockType {
    UserProfile,
    ProjectContext,
    BehavioralPatterns,
    ActiveDecisions,
    LearnedPreferences,
    Custom,
}

impl BlockType {
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::UserProfile => "user_profile",
            Self::ProjectContext => "project_context",
            Self::BehavioralPatterns => "behavioral_patterns",
            Self::ActiveDecisions => "active_decisions",
            Self::LearnedPreferences => "learned_preferences",
            Self::Custom => "custom",
        }
    }
}

impl std::fmt::Display for BlockType {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.as_str())
    }
}

impl std::str::FromStr for BlockType {
    type Err = String;
    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s {
            "user_profile" => Ok(Self::UserProfile),
            "project_context" => Ok(Self::ProjectContext),
            "behavioral_patterns" => Ok(Self::BehavioralPatterns),
            "active_decisions" => Ok(Self::ActiveDecisions),
            "learned_preferences" => Ok(Self::LearnedPreferences),
            "custom" => Ok(Self::Custom),
            other => Err(format!("unknown block type: {other}")),
        }
    }
}

impl Default for BlockType {
    fn default() -> Self {
        Self::Custom
    }
}

/// Access type for fact_access_log.
/// SYNC: Python schema_v32.py CHECK constraint on fact_access_log.access_type
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AccessType {
    Recall,
    AutoInvoke,
    Search,
    Consolidation,
}

impl AccessType {
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::Recall => "recall",
            Self::AutoInvoke => "auto_invoke",
            Self::Search => "search",
            Self::Consolidation => "consolidation",
        }
    }
}

impl std::fmt::Display for AccessType {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.as_str())
    }
}

impl std::str::FromStr for AccessType {
    type Err = String;
    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s {
            "recall" => Ok(Self::Recall),
            "auto_invoke" => Ok(Self::AutoInvoke),
            "search" => Ok(Self::Search),
            "consolidation" => Ok(Self::Consolidation),
            other => Err(format!("unknown access type: {other}")),
        }
    }
}

impl Default for AccessType {
    fn default() -> Self {
        Self::Recall
    }
}

/// Fact access log entry (Phase 1).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FactAccessLogEntry {
    #[serde(default = "new_id")]
    pub log_id: String,
    #[serde(default)]
    pub fact_id: String,
    #[serde(default = "default_profile")]
    pub profile_id: String,
    #[serde(default = "now_iso")]
    pub accessed_at: String,
    #[serde(default)]
    pub access_type: AccessType,
    #[serde(default)]
    pub session_id: String,
}

/// Embedding metadata (Phase 1).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EmbeddingMetadata {
    #[serde(default)]
    pub vec_rowid: i64,
    #[serde(default)]
    pub fact_id: String,
    #[serde(default = "default_profile")]
    pub profile_id: String,
    #[serde(default)]
    pub model_name: String,
    #[serde(default = "default_dimension")]
    pub dimension: i32,
    #[serde(default = "now_iso")]
    pub created_at: String,
}

fn default_dimension() -> i32 {
    768
}

/// Contextual description for a fact (Phase 2).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FactContext {
    #[serde(default)]
    pub fact_id: String,
    #[serde(default = "default_profile")]
    pub profile_id: String,
    #[serde(default)]
    pub contextual_description: String,
    pub keywords: Option<String>,
    #[serde(default = "default_generated_by")]
    pub generated_by: String,
    #[serde(default = "now_iso")]
    pub created_at: String,
}

fn default_generated_by() -> String {
    "rules".into()
}

/// Association edge between two facts (Phase 3).
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct AssociationEdge {
    #[serde(default = "new_id")]
    pub edge_id: String,
    #[serde(default = "default_profile")]
    pub profile_id: String,
    #[serde(default)]
    pub source_fact_id: String,
    #[serde(default)]
    pub target_fact_id: String,
    #[serde(default)]
    pub association_type: AssociationType,
    #[serde(default = "default_half_weight")]
    pub weight: f64,
    #[serde(default)]
    pub co_access_count: i32,
    #[serde(default = "now_iso")]
    pub created_at: String,
    pub last_strengthened: Option<String>,
}

fn default_half_weight() -> f64 {
    0.5
}

/// Spreading activation cache entry (Phase 3).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ActivationCacheEntry {
    #[serde(default = "new_id")]
    pub cache_id: String,
    #[serde(default = "default_profile")]
    pub profile_id: String,
    #[serde(default)]
    pub query_hash: String,
    #[serde(default)]
    pub node_id: String,
    #[serde(default)]
    pub activation_value: f64,
    #[serde(default)]
    pub iteration: i32,
    #[serde(default = "now_iso")]
    pub created_at: String,
    #[serde(default = "now_iso")]
    pub expires_at: String,
}

/// Graph importance scores for a fact (Phase 3).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FactImportance {
    #[serde(default)]
    pub fact_id: String,
    #[serde(default = "default_profile")]
    pub profile_id: String,
    #[serde(default)]
    pub pagerank_score: f64,
    pub community_id: Option<i32>,
    #[serde(default)]
    pub degree_centrality: f64,
    #[serde(default = "now_iso")]
    pub computed_at: String,
}

/// Bi-temporal validity for a fact (Phase 4).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FactTemporalValidity {
    #[serde(default)]
    pub fact_id: String,
    #[serde(default = "default_profile")]
    pub profile_id: String,
    /// When was this fact true in the real world?
    pub valid_from: Option<String>,
    pub valid_until: Option<String>,
    /// When did the system learn this fact?
    #[serde(default = "now_iso")]
    pub system_created_at: String,
    /// When was this fact invalidated in the system?
    pub system_expired_at: Option<String>,
    /// Fact ID that caused invalidation
    pub invalidated_by: Option<String>,
    pub invalidation_reason: Option<String>,
}

/// Core memory block (Phase 5, sleep-time consolidation).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CoreMemoryBlock {
    #[serde(default = "new_id")]
    pub block_id: String,
    #[serde(default = "default_profile")]
    pub profile_id: String,
    #[serde(default)]
    pub block_type: BlockType,
    #[serde(default)]
    pub content: String,
    #[serde(default)]
    pub source_fact_ids: Vec<String>,
    #[serde(default)]
    pub char_count: i32,
    #[serde(default = "default_one_i32")]
    pub version: i32,
    #[serde(default = "default_generated_by")]
    pub compiled_by: String,
    #[serde(default = "now_iso")]
    pub created_at: String,
    #[serde(default = "now_iso")]
    pub updated_at: String,
}

// ---------------------------------------------------------------------------
// Retrieval Results (runtime only, not persisted)
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RetrievalResult {
    pub fact: AtomicFact,
    #[serde(default)]
    pub score: f64,
    #[serde(default)]
    pub channel_scores: HashMap<String, f64>,
    #[serde(default)]
    pub confidence: f64,
    #[serde(default)]
    pub evidence_chain: Vec<String>,
    #[serde(default = "default_trust")]
    pub trust_score: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RecallResponse {
    #[serde(default)]
    pub query: String,
    #[serde(default)]
    pub mode: Mode,
    #[serde(default)]
    pub results: Vec<RetrievalResult>,
    #[serde(default)]
    pub query_type: String,
    #[serde(default)]
    pub channel_weights: HashMap<String, f64>,
    #[serde(default)]
    pub total_candidates: i32,
    #[serde(default)]
    pub retrieval_time_ms: f64,
}

// ---------------------------------------------------------------------------
// Default value helpers
// ---------------------------------------------------------------------------

fn default_profile() -> String {
    "default".into()
}

fn default_confidence() -> f64 {
    1.0
}

fn default_importance() -> f64 {
    0.5
}

fn default_trust() -> f64 {
    0.5
}

fn default_weight() -> f64 {
    1.0
}

fn default_one_i32() -> i32 {
    1
}

// Default enum impls

impl Default for FactType {
    fn default() -> Self {
        Self::Semantic
    }
}

impl Default for EdgeType {
    fn default() -> Self {
        Self::Entity
    }
}

impl Default for ConsolidationActionType {
    fn default() -> Self {
        Self::Add
    }
}

impl Default for MemoryLifecycle {
    fn default() -> Self {
        Self::Active
    }
}

impl Default for SignalType {
    fn default() -> Self {
        Self::Factual
    }
}

impl Default for Mode {
    fn default() -> Self {
        Self::A
    }
}
