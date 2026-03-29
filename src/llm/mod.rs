//! LLM integration - backbone API client and embedding service.
//!
//! Python source: llm/backbone.py + core/embeddings.py
//!
//! Submodules:
//!   backbone   -> llm/backbone.py (unified multi-provider LLM client)
//!   embeddings -> core/embeddings.py (embedding service, stub in Rust)

pub mod backbone;
pub mod embeddings;

pub use backbone::{ChatMessage, LlmBackbone};
pub use embeddings::{EmbeddingService, FisherParams};
