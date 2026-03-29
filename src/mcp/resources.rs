//! MCP resources - read-only data endpoints (stub).
//!
//! Python source: mcp/resources.py
//!
//! Python defines resources via FastMCP's @resource decorator for exposing
//! read-only data (profiles, status, etc.) as MCP resources.
//! Not yet supported by rmcp's #[tool_router] macro; planned for future.

// Resource implementations are not yet supported by rmcp's #[tool_router]
// macro pattern. They will be added when rmcp exposes a resource registration
// API compatible with the ServerHandler trait.
//
// For now, equivalent functionality is available through the tools:
//   - session_init  -> slm://context
//   - list_recent   -> slm://recent
//   - get_status    -> slm://stats
