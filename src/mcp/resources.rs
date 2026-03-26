//! MCP Resources
//!
//! Resources are read-only data endpoints that MCP clients can access.
//! These will be wired up when rmcp supports resource registration
//! (currently tools-only in the #[tool_router] pattern).
//!
//! Planned resources:
//!   slm://context - Active session context
//!   slm://recent  - Recent memories
//!   slm://stats   - System statistics

// Resource implementations are not yet supported by rmcp's #[tool_router]
// macro pattern. They will be added when rmcp exposes a resource registration
// API compatible with the ServerHandler trait.
//
// For now, equivalent functionality is available through the tools:
//   - session_init  -> slm://context
//   - list_recent   -> slm://recent
//   - get_status    -> slm://stats
