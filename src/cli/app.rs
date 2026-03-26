//! Clap CLI definition for slmrs.
//!
//! All subcommands and global flags are defined here.

use clap::{Parser, Subcommand};

#[derive(Debug, Parser)]
#[command(
    name = "slm",
    about = "SuperLocalMemory V3 - AI agent memory with mathematical foundations",
    version,
    after_help = HELP_EPILOG,
)]
pub struct SlmCli {
    /// Output structured JSON (agent-native)
    #[arg(long, global = true)]
    pub json: bool,

    /// Override the active profile
    #[arg(long, global = true)]
    pub profile: Option<String>,

    #[command(subcommand)]
    pub command: Command,
}

#[derive(Debug, Subcommand)]
pub enum Command {
    /// Store a memory (extracts facts, builds graph)
    Remember {
        /// Content to remember
        content: String,

        /// Comma-separated tags
        #[arg(long, default_value = "")]
        tags: String,

        /// Importance score (0.0 to 1.0)
        #[arg(long)]
        importance: Option<f64>,

        /// Session ID to associate with
        #[arg(long)]
        session_id: Option<String>,
    },

    /// Semantic search with 4-channel retrieval
    Recall {
        /// Search query
        query: String,

        /// Max results
        #[arg(long, default_value = "10")]
        limit: i64,
    },

    /// Full-text search across memories
    Search {
        /// Search query
        query: String,

        /// Max results
        #[arg(long, default_value = "10")]
        limit: i64,
    },

    /// System status (mode, profile, DB size)
    Status,

    /// Get or set operating mode (a/b/c)
    Mode {
        /// Mode action: "get" or "set"
        action: Option<String>,

        /// Mode to set (a, b, or c)
        value: Option<String>,
    },

    /// Profile management (list/switch/create)
    Profile {
        /// Action: get, set, or list
        action: String,

        /// Profile name (for set/create)
        name: Option<String>,
    },

    /// Math layer health check
    Health,

    /// Version info
    Version,

    /// GDPR Article 15 data export
    Export,

    /// Memory compaction
    Compact {
        /// Show what would be compacted without doing it
        #[arg(long)]
        dry_run: bool,
    },

    /// Start MCP server (stdio transport for IDE integration)
    Mcp,

    /// List recent memories chronologically
    List {
        /// Number of entries
        #[arg(long, short = 'n', default_value = "20")]
        limit: i64,
    },

    /// Delete a specific memory by ID
    Delete {
        /// Exact fact ID to delete
        fact_id: String,

        /// Skip confirmation
        #[arg(long, short = 'y')]
        yes: bool,
    },

    /// Recall with per-channel score breakdown
    Trace {
        /// Search query
        query: String,
    },
}

const HELP_EPILOG: &str = "\
operating modes:
  Mode A  Local Guardian - Zero cloud, zero LLM. All processing stays on
          your machine. Full EU AI Act compliance.

  Mode B  Smart Local - Uses a local Ollama LLM for summarization and
          enrichment. Data never leaves your network.

  Mode C  Full Power - Uses a cloud LLM for maximum accuracy. Best
          retrieval quality, agentic multi-hop.

quick start:
  slm remember \"some fact\"    Store a memory
  slm recall \"search query\"   Semantic search across memories
  slm list -n 20              Show 20 most recent memories
  slm status                  Show system status

examples:
  slm remember \"Project X uses PostgreSQL 16\" --tags \"project-x,db\"
  slm recall \"which database does project X use\"
  slm mode set a              Switch to zero-LLM mode
  slm health                  Check math layer status
  slm recall \"query\" --json   Agent-native JSON output
";
