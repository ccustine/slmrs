//! Embedding service - stub for ONNX integration.
//!
//! TODO: Integrate ONNX runtime for local embeddings (validated in spike).
//! This will support nomic-embed-text-v1.5 (768d) for Mode A/B and
//! cloud embeddings (text-embedding-3-large, 3072d) for Mode C.

use anyhow::Result;

use crate::config::EmbeddingConfig;

/// Embedding service for generating vector representations of text.
pub struct EmbeddingService {
    _config: EmbeddingConfig,
}

impl EmbeddingService {
    pub fn new(config: &EmbeddingConfig) -> Self {
        Self {
            _config: config.clone(),
        }
    }

    /// Generate embeddings for the given texts.
    ///
    /// TODO: Implement via ONNX runtime (already validated in spike).
    /// For now returns empty vectors as a stub.
    pub async fn embed(&self, _texts: &[String]) -> Result<Vec<Vec<f32>>> {
        // Stub: return empty vec for each input text
        Ok(vec![Vec::new(); _texts.len()])
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn test_embed_stub_returns_correct_count() {
        let config = EmbeddingConfig::default();
        let service = EmbeddingService::new(&config);

        let texts = vec!["hello".into(), "world".into(), "test".into()];
        let result = service.embed(&texts).await.unwrap();

        assert_eq!(result.len(), 3);
        assert!(result[0].is_empty());
    }

    #[tokio::test]
    async fn test_embed_stub_empty_input() {
        let config = EmbeddingConfig::default();
        let service = EmbeddingService::new(&config);

        let texts: Vec<String> = vec![];
        let result = service.embed(&texts).await.unwrap();

        assert!(result.is_empty());
    }
}
