//! SuperLocalMemory V3 - Encoding Pipeline
//!
//! Converts raw conversation turns into structured AtomicFacts.
//! Implements Mode A (rule-based, zero-LLM) extraction.

pub mod fact_extractor;
pub mod entity_resolver;
pub mod type_router;
pub mod temporal_parser;
pub mod entropy_gate;
pub mod emotional;
pub mod consolidator;
pub mod graph_builder;
pub mod signal_inference;
pub mod pipeline;
