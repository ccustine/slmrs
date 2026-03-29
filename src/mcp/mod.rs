//! MCP (Model Context Protocol) server for IDE integration.
//!
//! Python source: mcp/server.py + mcp/tools_core.py + mcp/tools_v28.py +
//!                mcp/tools_v3.py + mcp/tools_active.py + mcp/resources.py
//!
//! Submodules:
//!   server    -> mcp/server.py (FastMCP server, tool registration, engine init)
//!   tools     -> mcp/tools_core.py (tool parameter types)
//!   resources -> mcp/resources.py (read-only data endpoints, stub)

pub mod server;
pub mod tools;
pub mod resources;
