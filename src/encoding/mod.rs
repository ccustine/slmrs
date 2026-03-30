//! Encoding pipeline - converts raw conversation turns into structured AtomicFacts.
//!
//! Python source: encoding/*.py (10 submodules)
//!
//! Submodules:
//!   pipeline         -> core/engine.py store() method (11-step orchestrator)
//!   fact_extractor   -> encoding/fact_extractor.py (Mode A rule-based extraction)
//!   entity_resolver  -> encoding/entity_resolver.py (Jaro-Winkler 4-tier matching)
//!   type_router      -> encoding/type_router.py (keyword classification)
//!   temporal_parser  -> encoding/temporal_parser.py (3-date model)
//!   entropy_gate     -> encoding/entropy_gate.py (low-info content filter)
//!   emotional        -> encoding/emotional.py (VADER sentiment)
//!   consolidator     -> encoding/consolidator.py (ADD/UPDATE/SUPERSEDE/NOOP)
//!   graph_builder    -> encoding/graph_builder.py (entity, temporal, causal edges)
//!   signal_inference -> encoding/signal_inference.py (6 signal types)
//!
//! Not yet ported from Python:
//!   encoding/observation_builder.py (entity observation profiles)
//!   encoding/scene_builder.py (EverMemOS MemScene clustering)
//!   encoding/foresight.py (time-bounded prediction extraction)
//!
//! Implements Mode A (rule-based, zero-LLM) extraction.
//! Mode B/C use LLM-based extraction via llm_extractor with Mode A fallback.

pub mod fact_extractor;
pub mod llm_extractor;
pub mod entity_resolver;
pub mod type_router;
pub mod temporal_parser;
pub mod entropy_gate;
pub mod emotional;
pub mod consolidator;
pub mod graph_builder;
pub mod signal_inference;
pub mod pipeline;
pub mod context_generator;
pub mod auto_linker;
pub mod graph_analyzer;
pub mod temporal_validator;
pub mod consolidation_engine;
