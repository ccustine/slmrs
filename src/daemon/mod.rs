//! Persistent daemon for centralized MCP handling and event broadcasting.
//!
//! The daemon owns a single MemoryEngine and EventBus. MCP shims connect
//! via Unix domain socket to forward requests. The TUI connects for event
//! streaming only. The web dashboard is served over TCP/HTTP.

pub mod client;
pub mod protocol;
pub mod server;
pub mod service;
pub mod socket;
