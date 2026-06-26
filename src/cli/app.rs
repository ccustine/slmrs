//! Clap CLI definition - all subcommands and global flags.
//!
//! Python source: cli/main.py
//!
//! SlmCli struct -> argparse.ArgumentParser in cli/main.py
//! Command enum  -> subparsers in cli/main.py
//!
//! Subcommands match Python's CLI:
//!   remember, recall, search, status, mode, profile, health, version,
//!   export, compact, list, delete, trace, mcp, warmup, connect, doctor,
//!   forget, update, observe, session-context, hooks, rebuild-fts, backup,
//!   import-sessions, dashboard, daemon, re-embed, consolidate, migrate
//!
//! Python also has: setup, audit
//! which are not yet ported.

use clap::{Parser, Subcommand};
use std::sync::LazyLock;

static VERSION: LazyLock<String> = LazyLock::new(crate::build_version);

#[derive(Debug, Parser)]
#[command(
    name = "slm",
    about = "SuperLocalMemory V3 - AI agent memory with mathematical foundations",
    version = VERSION.as_str(),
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
    pub command: Option<Command>,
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
        /// Action: get, set, list, delete, or rename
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

    /// Download ONNX models for local embedding and reranking
    Warmup,

    /// Auto-configure IDE integrations for MCP
    Connect {
        /// Specific IDE to configure (omit for all)
        ide: Option<String>,
        /// List available IDEs and their status
        #[arg(long)]
        list: bool,
    },

    /// Run memory consolidation (compile core blocks, decay edges, recompute graph)
    Consolidate {
        /// Run lightweight consolidation (blocks + decay only)
        #[arg(long)]
        lightweight: bool,
    },

    /// Backfill v3.2 data for existing facts (context, associations, graph)
    Migrate,

    /// Pre-flight health checks
    Doctor,

    /// Rebuild FTS5 search indexes (fixes Python sqlite compatibility)
    RebuildFts,

    /// Delete memories matching a query
    Forget {
        /// Search query to match
        query: String,
        /// Skip confirmation
        #[arg(long, short = 'y')]
        yes: bool,
    },

    /// Edit the content of a memory by ID
    Update {
        /// Fact ID to update
        fact_id: String,
        /// New content
        content: String,
    },

    /// Auto-capture content for memory
    Observe {
        /// Content to observe (reads stdin if omitted)
        content: Option<String>,

        /// Run in background: read stdin, filter, then re-spawn detached
        #[arg(long = "async")]
        async_mode: bool,
    },

    /// Prune graph edges to reduce explosion (cap node degree, remove duplicates/self-loops)
    PruneGraph {
        /// Max edges per node (default: 100, keeps highest-weight)
        #[arg(long, default_value = "100")]
        max_degree: usize,

        /// Show what would be pruned without doing it
        #[arg(long)]
        dry_run: bool,
    },

    /// Create a backup of the memory database
    Backup,

    /// Print session context for hook scripts
    SessionContext {
        /// Optional query (default: recent context)
        query: Option<String>,
    },

    /// Import Claude Code session transcripts as memories
    ImportSessions {
        /// Override transcript directory (default: scan all Claude Code config dirs)
        #[arg(long)]
        dir: Option<String>,

        /// Only import sessions after this date (YYYY-MM-DD)
        #[arg(long)]
        since: Option<String>,

        /// Show what would be imported without storing
        #[arg(long)]
        dry_run: bool,

        /// Skip LLM fact extraction (metadata + user requests only)
        #[arg(long)]
        skip_llm: bool,
    },

    /// Start the web dashboard
    ///
    /// Python source: server/api.py
    Dashboard {
        /// Port to listen on
        #[arg(long, default_value = "8765")]
        port: u16,
    },

    /// Persistent daemon management
    Daemon {
        /// Action: start, stop, status, install, uninstall, logs
        #[arg(default_value = "status")]
        action: String,

        /// Web dashboard port (for 'start' action)
        #[arg(long, default_value = "8765")]
        port: u16,
    },

    /// Re-embed facts with wrong-dimension or missing embeddings
    ReEmbed {
        /// Only re-embed facts with this embedding dimension (byte length)
        #[arg(long)]
        dimension: Option<usize>,

        /// Also re-embed facts with no embedding
        #[arg(long)]
        include_missing: bool,

        /// Show what would be re-embedded without doing it
        #[arg(long)]
        dry_run: bool,
    },

    /// Manage Claude Code hooks for invisible memory injection
    ///
    /// Python source: hooks/claude_code_hooks.py -> install_hooks, remove_hooks, check_status
    Hooks {
        /// Action: install, remove, or status (default: status)
        #[arg(default_value = "status")]
        action: String,

        /// Claude Code config directory (default: $CLAUDE_CONFIG_DIR or ~/.claude)
        #[arg(long)]
        config_dir: Option<String>,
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
  slm                         Launch the TUI (interactive terminal)
  slm warmup                  Download ONNX embedding model (~137MB)
  slm doctor                  Verify everything is configured correctly
  slm remember \"some fact\"    Store a memory
  slm recall \"search query\"   Semantic search across memories
  slm list -n 20              Show 20 most recent memories
  slm status                  Show system status
  slm dashboard               Start the web dashboard on port 8765

daemon:
  slm daemon start             Start the persistent daemon
  slm daemon stop              Stop the running daemon
  slm daemon status            Check daemon status
  slm daemon install           Install as system service (launchd/systemd)
  slm daemon uninstall         Remove system service

examples:
  slm remember \"Project X uses PostgreSQL 16\" --tags \"project-x,db\"
  slm recall \"which database does project X use\"
  slm trace \"query\"           Per-channel score breakdown
  slm forget \"old topic\" -y   Delete matching memories
  slm update <fact_id> \"new content\"
  slm observe \"decision: use Postgres for the backend\"
  slm backup                   Create a database backup
  slm session-context          Print context for hook scripts
  slm hooks                    Check hook installation status
  slm hooks install            Install hooks into Claude Code settings
  slm hooks remove             Remove hooks from Claude Code settings
  slm connect --list           Show IDE integration status
  slm connect cursor           Configure Cursor for MCP
  slm dashboard --port 9000    Start dashboard on custom port
  slm daemon start             Start daemon in foreground
  slm mode set a               Switch to zero-LLM mode
  slm profile list             List memory profiles
  slm profile rename old new   Rename a profile
  slm export                   GDPR Article 15 data export
  slm recall \"query\" --json   Agent-native JSON output
";
