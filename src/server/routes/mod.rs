//! REST API route handlers for the slmrs dashboard.
//!
//! Each submodule exports standalone async handler functions using Axum
//! extractors. The server skeleton (mod.rs) wires these into the router.

pub mod backup;
pub mod graph;
pub mod memories;
pub mod profiles;
pub mod stats;
pub mod system;

// Route handlers use `super::AppState` from the server module.
