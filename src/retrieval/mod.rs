//! Retrieval system - 6-channel search with Reciprocal Rank Fusion.
//!
//! Python source: retrieval/*.py
//!
//! Submodules:
//!   engine           -> retrieval/engine.py (6-channel orchestrator)
//!   strategy         -> retrieval/strategy.py (query-adaptive classification)
//!   semantic_channel -> retrieval/semantic_channel.py (Fisher-aware ANN search)
//!   bm25_channel     -> retrieval/bm25_channel.py (BM25Plus keyword search)
//!   entity_channel   -> retrieval/entity_channel.py (spreading activation SA-RAG)
//!   temporal_channel -> retrieval/temporal_channel.py (date-aware proximity)
//!   hopfield_channel -> retrieval/hopfield_channel.py (Hopfield associative memory)
//!   fusion           -> retrieval/fusion.py (weighted RRF)
//!   bridge_discovery -> retrieval/bridge_discovery.py (multi-hop reasoning)
//!   reranker         -> retrieval/reranker.py (cross-encoder reranking, ONNX)
//!   agentic          -> retrieval/agentic.py (multi-round LLM-guided retrieval)
//!
//! Not yet ported from Python:
//!   retrieval/ann_index.py (ANN index for fast nearest-neighbor)
//!   retrieval/profile_channel.py (profile-scoped shortcuts)

pub mod strategy;
pub mod semantic_channel;
pub mod bm25_channel;
pub mod entity_channel;
pub mod temporal_channel;
pub mod hopfield_channel;
pub mod fusion;
pub mod bridge_discovery;
pub mod reranker;
pub mod agentic;
pub mod spreading_activation;
pub mod engine;
