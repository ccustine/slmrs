//! MCP tool parameter types - input structs for each tool.
//!
//! Python source: mcp/tools_core.py, mcp/tools_v28.py, mcp/tools_v3.py,
//!                mcp/tools_active.py
//!
//! Each struct corresponds to a tool's input parameters. Python defines
//! these inline as function arguments in the @tool-decorated handlers.
//! Rust extracts them as named structs deriving Deserialize + JsonSchema
//! for the rmcp framework's #[tool] macro.

use rmcp::schemars;

// ---------------------------------------------------------------------------
// Core tool params
// ---------------------------------------------------------------------------

#[derive(Debug, serde::Deserialize, schemars::JsonSchema)]
pub struct RememberParams {
    /// The content to store in memory
    pub content: String,
    /// Comma-separated tags for categorization
    #[serde(default)]
    pub tags: String,
    /// Project name or path for scoping
    #[serde(default)]
    pub project: String,
    /// Importance level from 1-10 (default 5)
    #[serde(default = "default_importance")]
    pub importance: i32,
    /// Session identifier
    #[serde(default)]
    pub session_id: String,
    /// Identifier of the calling agent
    #[serde(default = "default_agent_id")]
    pub agent_id: String,
}

#[derive(Debug, serde::Deserialize, schemars::JsonSchema)]
pub struct RecallParams {
    /// Natural-language search query
    pub query: String,
    /// Maximum results to return (default 10)
    #[serde(default = "default_limit_10")]
    pub limit: i64,
    /// Identifier of the calling agent
    #[serde(default = "default_agent_id")]
    pub agent_id: String,
}

#[derive(Debug, serde::Deserialize, schemars::JsonSchema)]
pub struct SearchParams {
    /// Full-text search query
    pub query: String,
    /// Maximum results (default 10)
    #[serde(default = "default_limit_10")]
    pub limit: i64,
    /// Profile to search in (empty = active profile)
    #[serde(default)]
    pub profile_id: String,
}

#[derive(Debug, serde::Deserialize, schemars::JsonSchema)]
pub struct FetchParams {
    /// Comma-separated list of fact IDs to fetch
    pub fact_ids: String,
}

#[derive(Debug, serde::Deserialize, schemars::JsonSchema)]
pub struct ListRecentParams {
    /// Maximum results (default 20)
    #[serde(default = "default_limit_20")]
    pub limit: i64,
    /// Profile to list from (empty = active profile)
    #[serde(default)]
    pub profile_id: String,
}

#[derive(Debug, serde::Deserialize, schemars::JsonSchema)]
pub struct DeleteMemoryParams {
    /// Exact fact ID to delete
    pub fact_id: String,
    /// Identifier of the calling agent (logged for audit)
    #[serde(default = "default_agent_id")]
    pub agent_id: String,
}

#[derive(Debug, serde::Deserialize, schemars::JsonSchema)]
pub struct UpdateMemoryParams {
    /// Exact fact ID to update
    pub fact_id: String,
    /// New content for the memory (cannot be empty)
    pub content: String,
    /// Identifier of the calling agent (logged for audit)
    #[serde(default = "default_agent_id")]
    pub agent_id: String,
}

#[derive(Debug, serde::Deserialize, schemars::JsonSchema)]
pub struct SwitchProfileParams {
    /// Profile ID to switch to
    pub profile_id: String,
}

#[derive(Debug, serde::Deserialize, schemars::JsonSchema)]
pub struct BuildGraphParams {
    /// Profile to rebuild graph for (empty = active profile)
    #[serde(default)]
    pub profile_id: String,
}

// ---------------------------------------------------------------------------
// V3 tool params
// ---------------------------------------------------------------------------

#[derive(Debug, serde::Deserialize, schemars::JsonSchema)]
pub struct SetModeParams {
    /// Target mode: 'a', 'b', or 'c'
    pub mode: String,
}

#[derive(Debug, serde::Deserialize, schemars::JsonSchema)]
pub struct ConsistencyCheckParams {
    /// Maximum facts to check (default 100)
    #[serde(default = "default_limit_100")]
    pub limit: i64,
}

#[derive(Debug, serde::Deserialize, schemars::JsonSchema)]
pub struct RecallTraceParams {
    /// Natural-language search query
    pub query: String,
    /// Maximum results (default 10)
    #[serde(default = "default_limit_10")]
    pub limit: i64,
}

// ---------------------------------------------------------------------------
// V2.8 tool params
// ---------------------------------------------------------------------------

#[derive(Debug, serde::Deserialize, schemars::JsonSchema)]
pub struct ReportOutcomeParams {
    /// Comma-separated list of fact/memory IDs
    pub memory_ids: String,
    /// One of 'success', 'failure', 'partial'
    pub outcome: String,
    /// Optional freetext context about the outcome
    #[serde(default)]
    pub context: String,
}

#[derive(Debug, serde::Deserialize, schemars::JsonSchema)]
pub struct GetLifecycleStatusParams {
    /// Maximum facts to inspect (default 50)
    #[serde(default = "default_limit_50")]
    pub limit: i64,
}

#[derive(Debug, serde::Deserialize, schemars::JsonSchema)]
pub struct SetRetentionPolicyParams {
    /// Days of inactivity before cold state (default 30)
    #[serde(default = "default_cold_days")]
    pub cold_after_days: i32,
    /// Days before archival (default 90)
    #[serde(default = "default_archive_days")]
    pub archive_after_days: i32,
}

#[derive(Debug, serde::Deserialize, schemars::JsonSchema)]
pub struct CompactMemoriesParams {
    /// If true, only preview without making changes (default true)
    #[serde(default = "default_true")]
    pub dry_run: bool,
}

#[derive(Debug, serde::Deserialize, schemars::JsonSchema)]
pub struct GetBehavioralPatternsParams {
    /// Maximum patterns to return (default 20)
    #[serde(default = "default_limit_20")]
    pub limit: i64,
}

#[derive(Debug, serde::Deserialize, schemars::JsonSchema)]
pub struct AuditTrailParams {
    /// Maximum audit entries to return (default 50)
    #[serde(default = "default_limit_50")]
    pub limit: i64,
}

// ---------------------------------------------------------------------------
// Active Memory tool params
// ---------------------------------------------------------------------------

#[derive(Debug, serde::Deserialize, schemars::JsonSchema)]
pub struct SessionInitParams {
    /// Project path for context scoping
    #[serde(default)]
    pub project_path: String,
    /// Optional query for relevant memories
    #[serde(default)]
    pub query: String,
    /// Maximum results to return (default 10)
    #[serde(default = "default_limit_10")]
    pub max_results: i64,
}

#[derive(Debug, serde::Deserialize, schemars::JsonSchema)]
pub struct ObserveParams {
    /// Conversation content to observe for automatic memory capture
    pub content: String,
    /// Identifier of the calling agent
    #[serde(default = "default_agent_id")]
    pub agent_id: String,
}

#[derive(Debug, serde::Deserialize, schemars::JsonSchema)]
pub struct ReportFeedbackParams {
    /// Fact ID to report feedback on
    pub fact_id: String,
    /// Feedback type: 'relevant', 'irrelevant', or 'partial'
    #[serde(default = "default_feedback")]
    pub feedback: String,
    /// The query that returned this fact
    #[serde(default)]
    pub query: String,
}

// ---------------------------------------------------------------------------
// Learning tool params
// ---------------------------------------------------------------------------

#[derive(Debug, serde::Deserialize, schemars::JsonSchema)]
pub struct GetLearnedPatternsParams {
    /// Filter by pattern type (empty = all)
    #[serde(default)]
    pub pattern_type: String,
    /// Maximum patterns to return (default 20)
    #[serde(default = "default_limit_20")]
    pub limit: i64,
}

#[derive(Debug, serde::Deserialize, schemars::JsonSchema)]
pub struct CorrectPatternParams {
    /// Pattern ID to correct
    pub pattern_id: String,
    /// Correction text
    pub correction: String,
}

// ---------------------------------------------------------------------------
// Default value helpers
// ---------------------------------------------------------------------------

fn default_importance() -> i32 { 5 }
fn default_agent_id() -> String { "mcp_client".into() }
fn default_feedback() -> String { "relevant".into() }
fn default_limit_10() -> i64 { 10 }
fn default_limit_20() -> i64 { 20 }
fn default_limit_50() -> i64 { 50 }
fn default_limit_100() -> i64 { 100 }
fn default_cold_days() -> i32 { 30 }
fn default_archive_days() -> i32 { 90 }
fn default_true() -> bool { true }
