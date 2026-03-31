# slmrs - SuperLocalMemory Rust

> **This is a Rust port of [SuperLocalMemory](https://superlocalmemory.com) ([GitHub](https://github.com/qualixar/superlocalmemory)) by Varun Pratap Bhardwaj (Qualixar).** Visit the upstream project for the original Python implementation, documentation, and design philosophy.

---

slmrs is an academic exercise in using [Claude Code](https://docs.anthropic.com/en/docs/claude-code) to port a complex Python application to Rust. The goal is to explore how an AI-assisted workflow handles a faithful language port -- preserving architecture, algorithms, and schema compatibility while adapting to Rust's type system and performance characteristics.

The port targets SuperLocalMemory V3 (base commit `cd70c89`, v3.2.3) and aims to stay schema-compatible so both implementations can read the same SQLite database.

## What is SuperLocalMemory?

SuperLocalMemory is a privacy-first, local-only memory system for AI assistants. It stores, retrieves, and learns from conversation history using multi-channel semantic search, mathematical scoring (Fisher-Rao geometry, sheaf cohomology, Langevin dynamics), and adaptive ML ranking. Everything runs on your machine - no cloud required.

See the [SuperLocalMemory website](https://superlocalmemory.com) for the full story.

## Why a Rust Port?

- **Single binary** - No Python, pip, virtualenv, or torch dependency chain
- **Instant startup** - Sub-second cold start vs multi-second Python import chain
- **Memory efficiency** - Lower baseline memory usage for long-running daemon mode
- **Academic interest** - Exploring AI-assisted cross-language porting at scale

## Feature Overview

### Storage
- SQLite with WAL mode and FTS5 full-text search
- Schema-compatible with the Python implementation
- Atomic facts, entity graphs, embeddings, provenance chains

### Retrieval
- 5-channel search with Reciprocal Rank Fusion (RRF)
  - Semantic (cosine similarity via ONNX embeddings)
  - BM25 (full-text via FTS5)
  - Entity graph (relationship traversal)
  - Temporal (time-aware scoring)
  - Spreading activation (associative recall)
- Agentic multi-hop retrieval (Mode C)

### Math Layer
- Fisher-Rao information geometry for confidence scoring
- Sheaf cohomology for consistency validation
- Langevin dynamics for stochastic exploration

### Learning Subsystem
- 3-phase adaptive ranking (baseline, heuristic, ML via LightGBM)
- 20-dimensional feature extraction for ML training
- Multi-signal feedback collection with privacy-preserving query hashing
- Zero-cost learning signals (entropy gap, co-retrieval, channel credit, confidence lifecycle)
- Beta-binomial Bayesian source quality scoring
- N-gram workflow pattern mining
- Cross-profile preference transfer with exponential decay
- Filesystem-based project context detection
- Background consolidation (confidence decay, deduplication, pattern generation)
- Behavioral event listener for pattern mining

### Trust & Compliance
- Bayesian trust scoring with SHA-256 provenance chains
- EU AI Act compliance tracking
- GDPR-aware lifecycle management and retention policies

### Operating Modes

| Mode | Description | LLM | Embeddings | EU AI Act |
|------|-------------|-----|------------|-----------|
| A | Local Guardian | None (rule-based) | Local ONNX | Compliant |
| B | Smart Local | Ollama | Local ONNX | Compliant |
| C | Full Power | Cloud (OpenAI/Anthropic/Azure) | Cloud | Not compliant |

### Interfaces
- **CLI** - 29 subcommands covering store, recall, search, profiles, diagnostics, and administration
- **TUI** - Ratatui-based terminal UI with 18 views, command palette, and help overlay
- **MCP Server** - 32 tools via rmcp for integration with Claude Code and other MCP clients
- **Web Dashboard** - Axum-based REST API + WebSocket with embedded React frontend
- **Daemon** - Persistent background process with Unix socket, MCP shim relay, and system service support (launchd/systemd)

## Building

```bash
cargo build              # Dev build
cargo build --release    # Release build
cargo test               # Run tests (414 as of v0.2.0)
cargo install --path .   # Install to ~/.cargo/bin/slmrs
```

### Optional ML Feature

LightGBM-based Phase 3 ranking is behind an optional feature flag:

```bash
cargo build --features ml    # Requires cmake + libomp
```

This is currently non-functional on macOS due to upstream crate compatibility issues. Phase 1 and Phase 2 ranking work without it.

## Usage

```bash
slmrs                    # Launch TUI (interactive terminal)
slmrs remember "fact"    # Store a memory
slmrs recall "query"     # Semantic search
slmrs search "keyword"   # Full-text search
slmrs status             # System status
slmrs mcp                # Start MCP server (stdio transport)
slmrs daemon start       # Start persistent daemon
slmrs dashboard          # Launch web dashboard
slmrs --help             # Full command list
```

## Project Structure

The Rust module structure mirrors the Python package layout. Every `.rs` file has doc comments mapping it to its Python source, including function-level mappings. Constants that must stay in sync are marked with `/// SYNC:` comments.

```
src/
  models.rs          # Data types (mirrors storage/models.py)
  config.rs          # Configuration and mode capabilities
  engine.rs          # Unified store/recall orchestrator
  storage/           # SQLite with WAL, FTS5, schema, CRUD
  encoding/          # 11-step encoding pipeline
  retrieval/         # 5-channel search + RRF fusion
  math/              # Fisher-Rao, sheaf cohomology, Langevin
  learning/          # 15 modules: adaptive ranking, ML features, signals, engagement, etc.
  trust/             # Bayesian trust, provenance
  compliance/        # EU AI Act, GDPR, lifecycle
  llm/               # Multi-provider LLM client, embedding service
  hooks/             # Auto-invoke engine
  mcp/               # MCP server (32 tools via rmcp)
  cli/               # CLI (29 subcommands)
  tui/               # Ratatui TUI (18 views)
  server/            # Axum web dashboard, REST API, WebSocket
  daemon/            # Persistent daemon, socket, MCP shim
```

## Acknowledgments

All credit for the design, architecture, and algorithms goes to [Varun Pratap Bhardwaj](https://github.com/qualixar) and the [SuperLocalMemory](https://github.com/qualixar/superlocalmemory) project. This Rust port is a derivative work for learning purposes.

## License

MIT
