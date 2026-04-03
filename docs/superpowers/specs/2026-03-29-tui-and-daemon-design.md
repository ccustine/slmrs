# slmrs TUI and Persistent Daemon Design

## Overview

Add a ratatui-based terminal UI to slmrs and restructure the runtime into a persistent daemon architecture. The TUI becomes the default interface when `slmrs` is run with no arguments in an interactive terminal. A persistent daemon centralizes MCP server handling (replacing the current N-separate-process model) and provides a shared event bus for real-time updates across all clients.

## Architecture

### Runtime Components

**Daemon** (`slmrs daemon start`)
- Single persistent background process managed by launchd (macOS) or systemd (Linux)
- Owns the primary `MemoryEngine` instance with SQLite (WAL mode)
- Runs the `EventBus` for real-time event broadcasting
- Listens on Unix domain socket (`~/.slmrs/daemon.sock`) for MCP shim connections and TUI event subscriptions
- Listens on TCP (default `:8765`) for web dashboard (Axum + embedded React) and browser WebSocket connections
- Handles all MCP operations on behalf of thin shims

**MCP Shims** (`slmrs mcp`)
- Thin stdio proxy processes spawned by Claude Code / IDE integrations
- No engine, no database access - forward MCP JSON-RPC requests to the daemon over Unix domain socket
- Auto-start daemon if not running on connection attempt
- Stay alive as long as the IDE keeps the stdio pipe open

**TUI** (`slmrs` with no args, interactive terminal)
- Full `MemoryEngine` with direct SQLite read/write access via WAL mode
- Connects to daemon via Unix domain socket for real-time events only
- Publishes its own events to the daemon so other clients see TUI activity
- Falls back to read/write-only mode (no live events) if daemon is unavailable

**Web Dashboard** (served by daemon on TCP)
- Existing React dashboard, served by the daemon's Axum HTTP server
- Connects via HTTP for API calls and WebSocket for live event streaming
- No changes to dashboard frontend required

### Communication

| Client | Transport | Purpose |
|--------|-----------|---------|
| MCP Shim -> Daemon | Unix domain socket | Full MCP request/response proxying |
| TUI -> Daemon | Unix domain socket | Event subscription + event publishing |
| TUI -> SQLite | Direct file access (WAL) | All memory reads and writes |
| Browser -> Daemon | TCP HTTP + WebSocket | REST API + live event streaming |

### Auto-Start Behavior

1. Any client (TUI, MCP shim, `slmrs dashboard`) checks for `~/.slmrs/daemon.sock` on startup
2. If socket doesn't exist or connection is refused, spawn `slmrs daemon start` as a background process
3. Wait up to 2 seconds for socket to become available, then connect
4. If launchd/systemd service is installed, the OS handles restart-on-crash automatically

## Daemon CLI Commands

```
slmrs daemon start       # Start daemon in foreground (for debugging)
slmrs daemon stop        # Gracefully stop running daemon
slmrs daemon status      # PID, uptime, connected clients, socket/port info
slmrs daemon install     # Install launchd plist (macOS) or systemd unit (Linux)
slmrs daemon uninstall   # Remove the service
slmrs daemon logs        # Tail daemon log output
```

### Service Files

- macOS: `~/Library/LaunchAgents/com.slmrs.daemon.plist` - runs on load, restarts on crash, logs to `~/.slmrs/daemon.log`
- Linux: `~/.config/systemd/user/slmrs-daemon.service` - same behavior via systemd user units

### Socket Protocol

- MCP shims: full MCP JSON-RPC forwarded over the socket. Daemon deserializes, routes to engine, returns response.
- TUI event subscription: connect, send subscribe message, receive stream of event JSON. TUI also publishes its own events so other clients see them.
- Both use 4-byte big-endian length-prefixed JSON frames for clean message boundaries.

## TUI Design

### Launch Behavior

- `slmrs` with no arguments in an interactive terminal: launch TUI
- `slmrs` with no arguments in a non-interactive terminal: print help (current behavior)
- All existing subcommands (`recall`, `remember`, `search`, etc.) continue working as standalone CLI commands with their own engine, no daemon required

### Layout

Three-zone layout:

- **Left sidebar** (~25 columns) - Collapsible tree with sections. `j/k` to move, `Enter` to expand/collapse or select, `h/l` to collapse/expand.
- **Main panel** - Content for the selected view. Splits vertically where appropriate (e.g., result list on top, detail pane on bottom).
- **Status bar** (bottom) - Mode, profile, fact count, daemon connection indicator, pending event count, keybinding hints.

### Sidebar Tree Sections

| Section | Views |
|---------|-------|
| Memories | Recent, Recall, Search, Triage, Remember |
| Knowledge | Graph, Entities |
| System | Status, Health, Math Health, Profiles, Mode, Settings |
| Learning | Patterns, Outcomes |
| Compliance | Audit Trail, Lifecycle, Export |

### Navigation

- **Sidebar tree**: Primary navigation. Keyboard only (no mouse). `j/k` movement, `Enter` to select, `h/l` to collapse/expand sections, `1-5` to jump to section by number.
- **Command palette**: Press `/` to open. Fuzzy-match any view name, command, or action. Supports pre-filled parameters (e.g., `recall rust embed` jumps to Recall with query). Acts as a shortcut to anything reachable via the sidebar.
- **Global keys**: `?` help overlay, `/` command palette, `Tab` toggle sidebar/main focus, `q` quit or back, `R` force refresh, `e` toggle live event overlay.

### Visual Style

GitHub Dark theme:
- Background: `#0d1117`
- Foreground: `#c9d1d9`
- Borders: `#30363d`
- Accent (blue): `#58a6ff`
- Success (green): `#3fb950`
- Warning (orange): `#f0883e`
- Error (red): `#f85149`
- Purple: `#bc8cff`
- Muted: `#8b949e`
- Surface: `#161b22`
- Selection: `#1f6feb`

### Recall View (Primary)

- Query input field at top (`i` to focus, `Esc` to unfocus)
- Results list with inline per-channel scores (semantic, bm25, graph, temporal)
- Detail pane below showing selected result:
  - Full content text (scrollable)
  - Metadata: fact type, lifecycle, importance, confidence, trust score
  - Entities as tags
  - Timestamps: created, observed, referenced
  - Fact ID and session ID
- Actions on selected result: `e` edit, `d` delete, `f` feedback (relevant/irrelevant/partial), `o` report outcome, `y` yank (copy to clipboard)
- `t` toggles trace mode - shows rank positions and fusion weights per channel

### Search View

- Same layout as Recall but uses FTS5/BM25 instead of 4-channel retrieval
- Simpler score display (BM25 rank only)
- Same detail pane and actions

### Triage View

- Sequential one-at-a-time review workflow
- Memory content displayed prominently in center
- Metadata below
- Progress bar showing position (e.g., 4/12)
- Actions: `r` relevant, `i` irrelevant, `p` partial, `e` edit, `d` delete, `s` skip, `q` quit triage
- After marking, automatically advances to next memory
- Triage candidates: configurable - recent unreviewed, low-confidence, or memories matching a query
- Feedback recorded via `report_feedback` mechanism, feeding adaptive learning

### Recent View

- Chronological list, newest first
- Same detail pane and actions as Recall
- Live updates: new memories from other sessions appear at top in real-time via daemon event bus

### Remember View

- Full-screen text input for manually storing a memory
- Optional fields: tags (comma-separated), importance (0.0-1.0)
- `Ctrl+S` to submit, `Esc` to cancel
- Shows confirmation with extracted facts after storage

### Graph View

- Braille-dot scatter plot using Langevin positions as 2D coordinates
- Nodes colored by fact type: semantic=blue, episodic=green, opinion=purple, temporal=orange
- Keybindings: `+`/`-` zoom, arrow keys pan, `Enter` on nearest node to inspect, `f` filter by entity type
- Edge lines drawn between connected nodes where possible

### Entities View

- Scrollable list of canonical entities grouped by type (person, tool, concept, etc.)
- Select one to see aliases, related facts, and graph neighbors

### System Views

- **Status**: Mode, profile, DB size, fact/entity/edge counts, daemon uptime, connected clients
- **Health**: Component health matrix (database, embedder, LLM, Fisher-Rao, Langevin, sheaf) with green/yellow/red indicators
- **Math Health**: Fisher-Rao indexing coverage, Langevin positioning stats, sheaf consistency score, contradiction count
- **Profiles**: List, switch (`Enter`), create (`n`), delete (`d`), rename (`r`)
- **Mode**: Current mode with capability matrix. Switch with `a`/`b`/`c`
- **Settings**: View/edit retention policy thresholds, embedding provider, LLM provider

### Learning Views

- **Patterns**: Behavioral patterns table (type, key, value, confidence, observation count). `c` to correct a pattern.
- **Outcomes**: Recent outcome reports (success/failure/partial) and effect on adaptive weights

### Compliance Views

- **Audit Trail**: Scrollable log of compliance events with timestamp, action, target. Filterable by action type.
- **Lifecycle**: Distribution bar chart (block characters) showing active/warm/cold/archived counts. Sample memories from each state. `c` to trigger compaction (with confirmation).
- **Export**: GDPR Article 15 export. Press `Enter` to generate, shows output path.

### Events Overlay

- Press `e` globally to toggle a slide-in panel showing the live event stream from the daemon
- Events appear in real-time: fact.inserted, trust.scored, pattern.learned, etc.
- Stays visible alongside the current view (bottom or right split)

## Rust Module Structure

### New Dependencies

- `ratatui` - TUI framework (widgets, layout, rendering)
- `crossterm` - Terminal backend (input events, raw mode)
- `tui-textarea` - Text input widget for query fields and Remember view
- `tokio` (already used) - async runtime for event bus subscription

### New Modules

```
src/
├── tui/
│   ├── mod.rs              # TUI app entry point, event loop, state machine
│   ├── app.rs              # App struct: holds state, daemon connection, engine
│   ├── theme.rs            # GitHub Dark color palette constants
│   ├── input.rs            # Keyboard event handling, keybinding dispatch
│   ├── command_palette.rs  # Fuzzy-match command palette overlay
│   ├── sidebar.rs          # Tree widget with collapsible sections
│   ├── status_bar.rs       # Bottom bar: mode, profile, facts, daemon status
│   ├── views/
│   │   ├── mod.rs
│   │   ├── recall.rs       # Query input + results + detail pane
│   │   ├── search.rs       # FTS5 search view
│   │   ├── triage.rs       # Sequential review workflow
│   │   ├── recent.rs       # Chronological memory list
│   │   ├── remember.rs     # Text input for new memories
│   │   ├── graph.rs        # Braille-dot knowledge graph
│   │   ├── entities.rs     # Entity list + detail
│   │   ├── status.rs       # System overview
│   │   ├── health.rs       # Component health matrix
│   │   ├── math_health.rs  # Fisher/Langevin/Sheaf stats
│   │   ├── profiles.rs     # Profile management
│   │   ├── mode.rs         # Mode switching
│   │   ├── settings.rs     # Config editing
│   │   ├── patterns.rs     # Behavioral patterns
│   │   ├── outcomes.rs     # Outcome reports
│   │   ├── audit.rs        # Compliance audit trail
│   │   ├── lifecycle.rs    # Lifecycle distribution
│   │   └── events.rs       # Live event stream overlay
│   └── widgets/
│       ├── mod.rs
│       ├── detail_pane.rs  # Reusable memory detail display
│       ├── score_bar.rs    # Visual score indicator
│       └── braille.rs      # Braille-dot rendering utilities
├── daemon/
│   ├── mod.rs              # Daemon entry point
│   ├── service.rs          # launchd/systemd install/uninstall
│   ├── socket.rs           # Unix domain socket listener + protocol
│   ├── mcp_proxy.rs        # MCP JSON-RPC routing for shims
│   └── client.rs           # Client for connecting TO daemon (used by TUI + shims)
```

### Existing Modules Affected

- `cli/mod.rs` - Add `daemon` subcommand group, make TUI the default for interactive terminals, modify `mcp` to use shim mode
- `server/` - Web dashboard moves under the daemon (daemon starts Axum, not a standalone command)
- `mcp/` - Add shim mode alongside current full-engine mode (for backward compatibility during transition)

### View Trait

```rust
trait View {
    fn handle_input(&mut self, key: KeyEvent) -> Action;
    fn update(&mut self, event: &Event);  // live events from daemon
    fn render(&self, frame: &mut Frame, area: Rect);
}
```

Each view implements this trait. The app event loop dispatches input to the active view, routes daemon events to all views for live updates, and renders the active view each frame.

## Changes to Existing Commands

| Command | Current | After |
|---------|---------|-------|
| `slmrs` (no args) | Print help | Launch TUI (interactive) or print help (non-interactive) |
| `slmrs mcp` | Full engine, direct DB | Thin shim, forwards to daemon via Unix socket |
| `slmrs dashboard` | Standalone Axum server | Starts daemon if needed, daemon serves web dashboard |
| `slmrs recall`, `remember`, etc. | Standalone, own engine | No change - still standalone one-shot commands |
