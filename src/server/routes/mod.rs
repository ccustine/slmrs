//! REST API route handlers for the slmrs dashboard.
//!
//! Each submodule exports standalone async handler functions using Axum
//! extractors. The server skeleton (mod.rs) wires these into the router.

pub mod backup;
pub mod compliance;
pub mod graph;
pub mod learning;
pub mod lifecycle;
pub mod memories;
pub mod profiles;
pub mod stats;
pub mod system;
pub mod trust;
pub mod v3_api;

// Route handlers use `super::AppState` from the server module.
