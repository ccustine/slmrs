//! Embedding service - vector embeddings for semantic search.
//!
//! Python source: core/embeddings.py + core/ollama_embedder.py
//!
//! EmbeddingService struct -> class EmbeddingService (core/embeddings.py)
//!
//! Supports three embedding backends:
//!   - Cloud (Azure OpenAI): text-embedding-3-large (3072d) for Mode C
//!   - Ollama: nomic-embed-text (768d) for Mode B
//!   - Local ONNX: nomic-embed-text-v1.5 (768d) for Mode A (not yet wired)
//!
//! Also computes Fisher-Rao parameters (mean + variance) from raw embeddings
//! for use by the semantic retrieval channel.
//!
//! Python's local embeddings use a subprocess worker (embedding_worker.py).
//! Rust will use in-process ONNX via the ort crate (validated in spikes/onnx_inference.rs).

use std::collections::HashMap;
use std::env;
use std::sync::{Mutex, OnceLock};

use anyhow::{Context, Result};
use ndarray::Array2;
use ort::value::TensorRef;
use serde::Deserialize;
use tracing::{debug, info, warn};

use crate::config::EmbeddingConfig;

/// SYNC: must match _FISHER_VAR_MIN in Python core/embeddings.py
const FISHER_VAR_MIN: f32 = 0.05;
/// SYNC: must match _FISHER_VAR_MAX in Python core/embeddings.py
const FISHER_VAR_MAX: f32 = 2.0;
const FISHER_VAR_RANGE: f32 = FISHER_VAR_MAX - FISHER_VAR_MIN;

/// Max retry attempts for cloud API calls.
const MAX_RETRIES: usize = 3;
/// HTTP request timeout in seconds.
const REQUEST_TIMEOUT_SECS: u64 = 30;
/// Maximum number of cached embeddings before the cache is cleared.
const EMBEDDING_CACHE_MAX: usize = 1000;

/// ONNX session + tokenizer for local embedding inference.
struct OnnxEmbedder {
    session: std::sync::Mutex<ort::session::Session>,
    tokenizer: std::sync::Mutex<tokenizers::Tokenizer>,
}

/// Embedding service for generating vector representations of text.
///
/// Routes to cloud (Azure OpenAI / OpenAI), Ollama, or local ONNX
/// based on EmbeddingConfig.
pub struct EmbeddingService {
    config: EmbeddingConfig,
    client: reqwest::Client,
    onnx: OnceLock<Option<OnnxEmbedder>>,
    /// Simple embedding cache: text -> embedding vector.
    /// Avoids re-embedding identical text. Cleared when it reaches
    /// EMBEDDING_CACHE_MAX entries.
    cache: Mutex<HashMap<String, Vec<f32>>>,
}

/// Azure OpenAI embedding response format.
#[derive(Debug, Deserialize)]
struct AzureEmbeddingResponse {
    data: Vec<AzureEmbeddingItem>,
}

#[derive(Debug, Deserialize)]
struct AzureEmbeddingItem {
    index: usize,
    embedding: Vec<f32>,
}

/// Ollama embedding response format.
#[derive(Debug, Deserialize)]
struct OllamaEmbeddingResponse {
    embeddings: Vec<Vec<f32>>,
}

/// Fisher-Rao parameters derived from an embedding vector.
#[derive(Debug, Clone)]
pub struct FisherParams {
    pub mean: Vec<f32>,
    pub variance: Vec<f32>,
}

impl EmbeddingService {
    pub fn new(config: &EmbeddingConfig) -> Self {
        let client = reqwest::Client::builder()
            .timeout(std::time::Duration::from_secs(REQUEST_TIMEOUT_SECS))
            .connect_timeout(std::time::Duration::from_secs(10))
            .build()
            .unwrap_or_default();
        Self {
            config: config.clone(),
            client,
            onnx: OnceLock::new(),
            cache: Mutex::new(HashMap::new()),
        }
    }

    /// Resolve cloud embedding credentials, falling back to env vars.
    /// Matches the pattern used by LlmBackbone::resolve_credentials().
    fn resolve_cloud_credentials(&self) -> (String, String) {
        // Explicit config takes priority
        if !self.config.api_endpoint.is_empty() && !self.config.api_key.is_empty() {
            return (self.config.api_endpoint.clone(), self.config.api_key.clone());
        }

        // Azure deployment
        if !self.config.deployment_name.is_empty() {
            let endpoint = if !self.config.api_endpoint.is_empty() {
                self.config.api_endpoint.clone()
            } else {
                env::var("AZURE_OPENAI_ENDPOINT").unwrap_or_default()
            };
            let key = if !self.config.api_key.is_empty() {
                self.config.api_key.clone()
            } else {
                env::var("AZURE_OPENAI_API_KEY").unwrap_or_default()
            };
            return (endpoint, key);
        }

        // Fall back to OpenAI
        let endpoint = env::var("OPENAI_API_BASE")
            .or_else(|_| env::var("OPENAI_BASE_URL"))
            .unwrap_or_else(|_| "https://api.openai.com/v1".into());
        let key = env::var("OPENAI_API_KEY").unwrap_or_default();
        (endpoint, key)
    }

    /// Resolve Gemini API key from config or env var.
    fn resolve_gemini_key(&self) -> String {
        if !self.config.api_key.is_empty() {
            self.config.api_key.clone()
        } else {
            env::var("GEMINI_API_KEY")
                .or_else(|_| env::var("GOOGLE_API_KEY"))
                .unwrap_or_default()
        }
    }

    /// Whether this service can produce embeddings.
    pub fn is_available(&self) -> bool {
        if self.config.is_gemini() {
            !self.resolve_gemini_key().is_empty()
        } else if self.config.is_cloud() {
            let (endpoint, key) = self.resolve_cloud_credentials();
            !endpoint.is_empty() && !key.is_empty()
        } else if self.config.is_ollama() {
            !self.config.ollama_base_url.is_empty()
        } else {
            // Local ONNX - check if model files exist
            self.ensure_onnx().is_some()
        }
    }

    /// Generate an embedding for a single text.
    pub async fn embed_one(&self, text: &str) -> Result<Vec<f32>> {
        let results = self.embed(&[text.to_string()]).await?;
        results
            .into_iter()
            .next()
            .context("embed returned no results")
    }

    /// Generate embeddings for the given texts.
    ///
    /// Routes to cloud, Ollama, or local based on config.
    /// Results are cached by text content. Texts already in the cache are
    /// returned directly without calling the embedding provider.
    pub async fn embed(&self, texts: &[String]) -> Result<Vec<Vec<f32>>> {
        if texts.is_empty() {
            return Ok(vec![]);
        }

        // Check cache for each text, collect indices of misses
        let mut results: Vec<Option<Vec<f32>>> = Vec::with_capacity(texts.len());
        let mut miss_indices: Vec<usize> = Vec::new();
        let mut miss_texts: Vec<String> = Vec::new();

        {
            let cache = self.cache.lock()
                .map_err(|e| anyhow::anyhow!("embedding cache lock: {e}"))?;
            for (i, text) in texts.iter().enumerate() {
                if let Some(cached) = cache.get(text) {
                    results.push(Some(cached.clone()));
                } else {
                    results.push(None);
                    miss_indices.push(i);
                    miss_texts.push(text.clone());
                }
            }
        }

        // If everything was cached, return immediately
        if miss_texts.is_empty() {
            debug!("Embedding cache: all {} texts were cached", texts.len());
            return Ok(results.into_iter().map(|o| o.unwrap()).collect());
        }

        // Compute embeddings for cache misses
        let computed = if self.config.is_gemini() {
            self.gemini_embed(&miss_texts).await?
        } else if self.config.is_cloud() {
            self.cloud_embed(&miss_texts).await?
        } else if self.config.is_ollama() {
            self.ollama_embed(&miss_texts).await?
        } else {
            self.onnx_embed(&miss_texts)?
        };

        // Store computed embeddings in cache and fill results
        {
            let mut cache = self.cache.lock()
                .map_err(|e| anyhow::anyhow!("embedding cache lock: {e}"))?;

            // Clear cache if it would exceed the maximum size
            if cache.len() + computed.len() > EMBEDDING_CACHE_MAX {
                debug!("Embedding cache full ({} entries), clearing", cache.len());
                cache.clear();
            }

            for (j, idx) in miss_indices.iter().enumerate() {
                if j < computed.len() {
                    cache.insert(miss_texts[j].clone(), computed[j].clone());
                    results[*idx] = Some(computed[j].clone());
                }
            }
        }

        Ok(results.into_iter().map(|o| o.unwrap_or_default()).collect())
    }

    /// Compute Fisher-Rao parameters (mean + variance) from a raw embedding.
    ///
    /// Python source: EmbeddingService.compute_fisher_params() in core/embeddings.py
    ///
    /// Algorithm:
    ///   1. L2-normalize the embedding
    ///   2. Compute absolute values as signal strength
    ///   3. Variance = VAR_MAX - VAR_RANGE * (abs_val / max_abs_val)
    ///   4. Clamp variance to [VAR_MIN, VAR_MAX]
    pub fn compute_fisher_params(embedding: &[f32]) -> FisherParams {
        let norm: f32 = embedding.iter().map(|x| x * x).sum::<f32>().sqrt();

        if norm < 1e-12 {
            return FisherParams {
                mean: vec![0.0; embedding.len()],
                variance: vec![FISHER_VAR_MAX; embedding.len()],
            };
        }

        // L2 normalize
        let mean: Vec<f32> = embedding.iter().map(|x| x / norm).collect();

        // Signal strength from absolute values
        let abs_vals: Vec<f32> = mean.iter().map(|x| x.abs()).collect();
        let max_abs = abs_vals
            .iter()
            .cloned()
            .fold(f32::NEG_INFINITY, f32::max)
            .max(1e-12);

        let variance: Vec<f32> = abs_vals
            .iter()
            .map(|&a| {
                let signal_strength = a / max_abs;
                (FISHER_VAR_MAX - FISHER_VAR_RANGE * signal_strength).clamp(FISHER_VAR_MIN, FISHER_VAR_MAX)
            })
            .collect();

        FisherParams { mean, variance }
    }

    // -----------------------------------------------------------------------
    // Local ONNX embeddings
    // -----------------------------------------------------------------------

    /// Lazily load the ONNX model + tokenizer from ~/.slmrs/models/.
    ///
    /// Uses the model name from config to find the directory.
    /// Returns None if model files don't exist (run `slmrs warmup` first).
    fn ensure_onnx(&self) -> &Option<OnnxEmbedder> {
        self.onnx.get_or_init(|| {
            // Resolve model directory: strip org prefix for dir name
            let dir_name = self.config.model_name.split('/').last()
                .unwrap_or(&self.config.model_name);
            let model_dir = crate::config::default_base_dir()
                .join("models")
                .join(dir_name);

            let model_path = model_dir.join("model.onnx");
            let tokenizer_path = model_dir.join("tokenizer.json");

            if !model_path.exists() || !tokenizer_path.exists() {
                debug!("Local ONNX model not found at {}. Run `slmrs warmup` to download.", model_dir.display());
                return None;
            }

            // Load ONNX session
            let session = match (|| -> Result<ort::session::Session, Box<dyn std::error::Error>> {
                Ok(ort::session::Session::builder()?
                    .with_optimization_level(ort::session::builder::GraphOptimizationLevel::Level3)?
                    .with_intra_threads(1)?
                    .commit_from_file(&model_path)?)
            })() {
                Ok(s) => s,
                Err(e) => {
                    warn!("Failed to load ONNX embedding model: {e}");
                    return None;
                }
            };

            // Load tokenizer
            let mut tokenizer = match tokenizers::Tokenizer::from_file(&tokenizer_path) {
                Ok(t) => t,
                Err(e) => {
                    warn!("Failed to load embedding tokenizer: {e}");
                    return None;
                }
            };
            tokenizer.with_padding(None);
            tokenizer.with_truncation(None).ok();

            info!("Local ONNX embedding model loaded: {} ({}d)", self.config.model_name, self.config.dimension);

            Some(OnnxEmbedder {
                session: std::sync::Mutex::new(session),
                tokenizer: std::sync::Mutex::new(tokenizer),
            })
        })
    }

    /// Generate embeddings using local ONNX model.
    ///
    /// Implements the same pipeline as spikes/onnx_inference.rs:
    ///   tokenize -> ONNX inference -> mean pooling -> L2 normalize
    fn onnx_embed(&self, texts: &[String]) -> Result<Vec<Vec<f32>>> {
        let onnx = self.ensure_onnx().as_ref()
            .context("Local ONNX model not available. Run `slmrs warmup` to download.")?;

        let tokenizer = onnx.tokenizer.lock()
            .map_err(|e| anyhow::anyhow!("tokenizer lock: {e}"))?;
        let mut session = onnx.session.lock()
            .map_err(|e| anyhow::anyhow!("session lock: {e}"))?;

        let mut results = Vec::with_capacity(texts.len());

        for text in texts {
            // Nomic embed requires "search_document: " prefix for documents
            // and "search_query: " for queries. Since we don't know the context,
            // use "search_document: " for storage (the common case).
            let prefixed = if text.starts_with("search_query: ") || text.starts_with("search_document: ") {
                text.clone()
            } else {
                format!("search_document: {}", text)
            };

            let encoding = tokenizer.encode(prefixed.as_str(), true)
                .map_err(|e| anyhow::anyhow!("tokenization failed: {e}"))?;

            let token_ids: Vec<i64> = encoding.get_ids().iter().map(|&id| id as i64).collect();
            let attention_mask: Vec<i64> = encoding.get_attention_mask().iter().map(|&m| m as i64).collect();
            let token_type_ids: Vec<i64> = encoding.get_type_ids().iter().map(|&t| t as i64).collect();
            let seq_len = token_ids.len();

            let input_ids_arr = Array2::from_shape_vec((1, seq_len), token_ids)
                .map_err(|e| anyhow::anyhow!("input_ids shape: {e}"))?;
            let attn_mask_arr = Array2::from_shape_vec((1, seq_len), attention_mask.clone())
                .map_err(|e| anyhow::anyhow!("attn_mask shape: {e}"))?;
            let type_ids_arr = Array2::from_shape_vec((1, seq_len), token_type_ids)
                .map_err(|e| anyhow::anyhow!("type_ids shape: {e}"))?;

            let input_ids_tensor = TensorRef::from_array_view(input_ids_arr.view())?;
            let attn_mask_tensor = TensorRef::from_array_view(attn_mask_arr.view())?;
            let type_ids_tensor = TensorRef::from_array_view(type_ids_arr.view())?;

            let outputs = session.run(ort::inputs![
                "input_ids" => input_ids_tensor,
                "attention_mask" => attn_mask_tensor,
                "token_type_ids" => type_ids_tensor
            ])?;

            // Extract last_hidden_state: (1, seq_len, hidden_dim)
            let hidden_state = outputs["last_hidden_state"].try_extract_array::<f32>()?;
            let hidden_dim = hidden_state.shape()[2];

            // Mean pooling with attention mask
            let mut sum_emb = vec![0.0f32; hidden_dim];
            let mut mask_sum = 0.0f32;
            for t in 0..seq_len {
                let m = attention_mask[t] as f32;
                mask_sum += m;
                for d in 0..hidden_dim {
                    sum_emb[d] += hidden_state[[0, t, d]] * m;
                }
            }
            let mask_sum = mask_sum.max(1e-9);
            let mean_emb: Vec<f32> = sum_emb.iter().map(|&v| v / mask_sum).collect();

            // L2 normalize
            let embedding = l2_normalize(&mean_emb);

            results.push(embedding);
        }

        Ok(results)
    }

    // -----------------------------------------------------------------------
    // Cloud embeddings (Azure OpenAI / OpenAI)
    // -----------------------------------------------------------------------

    /// Cloud embedding via Azure OpenAI API.
    ///
    /// Endpoint: {api_endpoint}/openai/deployments/{deployment}/embeddings?api-version={version}
    /// Falls back to OpenAI-compatible format if no deployment_name is set.
    async fn cloud_embed(&self, texts: &[String]) -> Result<Vec<Vec<f32>>> {
        let (endpoint, api_key) = self.resolve_cloud_credentials();

        let url = if !self.config.deployment_name.is_empty() {
            // Azure OpenAI format
            format!(
                "{}/openai/deployments/{}/embeddings?api-version={}",
                endpoint.trim_end_matches('/'),
                self.config.deployment_name,
                self.config.api_version,
            )
        } else {
            // OpenAI-compatible format
            format!(
                "{}/embeddings",
                endpoint.trim_end_matches('/'),
            )
        };

        let body = if !self.config.deployment_name.is_empty() {
            serde_json::json!({
                "input": texts,
                "model": self.config.deployment_name,
            })
        } else {
            serde_json::json!({
                "input": texts,
                "model": self.config.model_name,
            })
        };

        let mut last_err = None;
        for attempt in 0..MAX_RETRIES {
            if attempt > 0 {
                let delay = 1u64 << attempt; // 2, 4 seconds
                tokio::time::sleep(std::time::Duration::from_secs(delay)).await;
                debug!("Cloud embedding retry attempt {}/{}", attempt + 1, MAX_RETRIES);
            }

            let mut req = self.client.post(&url).json(&body);

            // Azure uses api-key header; OpenAI uses Bearer token
            if !self.config.deployment_name.is_empty() {
                req = req.header("api-key", &api_key);
            } else {
                req = req.header("Authorization", format!("Bearer {}", api_key));
            }

            match req.send().await {
                Ok(resp) => {
                    if resp.status().is_success() {
                        let parsed: AzureEmbeddingResponse = resp
                            .json()
                            .await
                            .context("failed to parse embedding response")?;

                        // Sort by index and extract embeddings
                        let mut items = parsed.data;
                        items.sort_by_key(|item| item.index);

                        let embeddings: Vec<Vec<f32>> =
                            items.into_iter().map(|item| item.embedding).collect();

                        // Validate dimensions
                        for (i, emb) in embeddings.iter().enumerate() {
                            if emb.len() != self.config.dimension {
                                warn!(
                                    "Embedding {} dimension mismatch: got {}, expected {}",
                                    i,
                                    emb.len(),
                                    self.config.dimension
                                );
                            }
                        }

                        return Ok(embeddings);
                    }

                    let status = resp.status();
                    let body_text = resp.text().await.unwrap_or_default();

                    // Don't retry 4xx (except 429 rate limit)
                    if status.is_client_error() && status.as_u16() != 429 {
                        anyhow::bail!("Cloud embedding API error {}: {}", status, body_text);
                    }

                    last_err = Some(format!("HTTP {}: {}", status, body_text));
                }
                Err(e) => {
                    last_err = Some(format!("request failed: {}", e));
                }
            }
        }

        anyhow::bail!(
            "Cloud embedding failed after {} attempts: {}",
            MAX_RETRIES,
            last_err.unwrap_or_default()
        )
    }

    // -----------------------------------------------------------------------
    // Ollama embeddings
    // -----------------------------------------------------------------------

    /// Ollama embedding via /api/embed endpoint.
    ///
    /// Endpoint: {ollama_base_url}/api/embed
    async fn ollama_embed(&self, texts: &[String]) -> Result<Vec<Vec<f32>>> {
        let url = format!(
            "{}/api/embed",
            self.config.ollama_base_url.trim_end_matches('/')
        );

        let body = serde_json::json!({
            "model": self.config.ollama_model,
            "input": texts,
        });

        let resp = self
            .client
            .post(&url)
            .json(&body)
            .send()
            .await
            .context("Ollama embedding request failed")?;

        if !resp.status().is_success() {
            let status = resp.status();
            let body_text = resp.text().await.unwrap_or_default();
            anyhow::bail!("Ollama embedding error {}: {}", status, body_text);
        }

        let parsed: OllamaEmbeddingResponse = resp
            .json()
            .await
            .context("failed to parse Ollama embedding response")?;

        // L2 normalize each embedding (matches Python behavior)
        let embeddings: Vec<Vec<f32>> = parsed
            .embeddings
            .into_iter()
            .map(|emb| l2_normalize(&emb))
            .collect();

        Ok(embeddings)
    }

    /// Gemini embedding via batchEmbedContents endpoint.
    ///
    /// Uses the Gemini API format with x-goog-api-key header.
    /// Supports gemini-embedding-001 (text, 3072d) and gemini-embedding-2 (multimodal, 3072d).
    async fn gemini_embed(&self, texts: &[String]) -> Result<Vec<Vec<f32>>> {
        let api_key = self.resolve_gemini_key();
        if api_key.is_empty() {
            anyhow::bail!("Gemini API key not configured (set GEMINI_API_KEY or GOOGLE_API_KEY)");
        }

        let model = if self.config.model_name.is_empty() || self.config.model_name == "text-embedding-3-large" {
            "gemini-embedding-001"
        } else {
            &self.config.model_name
        };

        let url = format!(
            "https://generativelanguage.googleapis.com/v1beta/models/{}:batchEmbedContents",
            model,
        );

        let requests: Vec<serde_json::Value> = texts
            .iter()
            .map(|text| {
                let mut req = serde_json::json!({
                    "model": format!("models/{}", model),
                    "content": {
                        "parts": [{"text": text}]
                    }
                });
                if self.config.dimension > 0 && self.config.dimension != 3072 {
                    req["output_dimensionality"] = serde_json::json!(self.config.dimension);
                }
                req
            })
            .collect();

        let body = serde_json::json!({ "requests": requests });

        let mut last_err = None;
        for attempt in 0..MAX_RETRIES {
            if attempt > 0 {
                let delay = 1u64 << attempt;
                tokio::time::sleep(std::time::Duration::from_secs(delay)).await;
                debug!("Gemini embedding retry attempt {}/{}", attempt + 1, MAX_RETRIES);
            }

            match self.client
                .post(&url)
                .header("x-goog-api-key", &api_key)
                .header("Content-Type", "application/json")
                .json(&body)
                .send()
                .await
            {
                Ok(resp) => {
                    if resp.status().is_success() {
                        let parsed: GeminiEmbeddingResponse = resp
                            .json()
                            .await
                            .context("failed to parse Gemini embedding response")?;

                        let embeddings: Vec<Vec<f32>> = parsed
                            .embeddings
                            .into_iter()
                            .map(|item| l2_normalize(&item.values))
                            .collect();

                        if embeddings.len() != texts.len() {
                            anyhow::bail!(
                                "Gemini returned {} embeddings for {} texts",
                                embeddings.len(),
                                texts.len()
                            );
                        }

                        return Ok(embeddings);
                    }
                    let status = resp.status();
                    let body_text = resp.text().await.unwrap_or_default();
                    last_err = Some(anyhow::anyhow!(
                        "Gemini embedding API error {} {}: {}",
                        status.as_u16(),
                        status.canonical_reason().unwrap_or(""),
                        body_text,
                    ));
                }
                Err(e) => {
                    last_err = Some(anyhow::anyhow!("Gemini embedding request failed: {}", e));
                }
            }
        }

        Err(last_err.unwrap_or_else(|| anyhow::anyhow!("Gemini embedding failed after retries")))
    }
}

/// Gemini batch embedding response format.
#[derive(Debug, Deserialize)]
struct GeminiEmbeddingResponse {
    embeddings: Vec<GeminiEmbeddingItem>,
}

#[derive(Debug, Deserialize)]
struct GeminiEmbeddingItem {
    values: Vec<f32>,
}

/// L2 normalize a vector. Returns zero vector if norm is near-zero.
fn l2_normalize(v: &[f32]) -> Vec<f32> {
    let norm: f32 = v.iter().map(|x| x * x).sum::<f32>().sqrt();
    if norm < 1e-12 {
        return vec![0.0; v.len()];
    }
    v.iter().map(|x| x / norm).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn test_embed_local_with_model() {
        let config = EmbeddingConfig::default();
        let service = EmbeddingService::new(&config);

        let texts = vec!["hello world".into(), "test sentence".into()];
        let result = service.embed(&texts).await;

        if service.is_available() {
            // Model downloaded - should return real embeddings
            let vecs = result.unwrap();
            assert_eq!(vecs.len(), 2);
            assert_eq!(vecs[0].len(), config.dimension);
            // Should be L2-normalized (norm ~1.0)
            let norm: f32 = vecs[0].iter().map(|x| x * x).sum::<f32>().sqrt();
            assert!((norm - 1.0).abs() < 0.01, "Expected L2-normalized, got norm={}", norm);
        } else {
            // Model not downloaded - should fail with helpful message
            assert!(result.is_err());
        }
    }

    #[tokio::test]
    async fn test_embed_empty_input() {
        let config = EmbeddingConfig::default();
        let service = EmbeddingService::new(&config);

        let texts: Vec<String> = vec![];
        let result = service.embed(&texts).await.unwrap();

        assert!(result.is_empty());
    }

    #[test]
    fn test_fisher_params_unit_vector() {
        let emb = vec![1.0, 0.0, 0.0, 0.0];
        let params = EmbeddingService::compute_fisher_params(&emb);

        assert_eq!(params.mean.len(), 4);
        assert_eq!(params.variance.len(), 4);

        // First component has max signal -> min variance
        assert!((params.mean[0] - 1.0).abs() < 1e-6);
        assert!((params.variance[0] - FISHER_VAR_MIN).abs() < 1e-6);

        // Zero components have no signal -> max variance
        assert!((params.variance[1] - FISHER_VAR_MAX).abs() < 1e-6);
    }

    #[test]
    fn test_fisher_params_zero_vector() {
        let emb = vec![0.0, 0.0, 0.0];
        let params = EmbeddingService::compute_fisher_params(&emb);

        // Zero vector -> all max variance
        assert!(params.variance.iter().all(|&v| (v - FISHER_VAR_MAX).abs() < 1e-6));
    }

    #[test]
    fn test_fisher_params_variance_range() {
        let emb = vec![0.5, -0.3, 0.8, -0.1, 0.6];
        let params = EmbeddingService::compute_fisher_params(&emb);

        for &v in &params.variance {
            assert!(v >= FISHER_VAR_MIN, "variance {} below min {}", v, FISHER_VAR_MIN);
            assert!(v <= FISHER_VAR_MAX, "variance {} above max {}", v, FISHER_VAR_MAX);
        }
    }

    #[test]
    fn test_l2_normalize() {
        let v = vec![3.0, 4.0];
        let n = l2_normalize(&v);
        assert!((n[0] - 0.6).abs() < 1e-6);
        assert!((n[1] - 0.8).abs() < 1e-6);
    }

    #[test]
    fn test_l2_normalize_zero() {
        let v = vec![0.0, 0.0, 0.0];
        let n = l2_normalize(&v);
        assert!(n.iter().all(|&x| x == 0.0));
    }

    #[test]
    fn test_is_available_cloud() {
        let config = EmbeddingConfig {
            api_endpoint: "https://myendpoint.openai.azure.com".into(),
            api_key: "sk-test".into(),
            provider: "cloud".into(),
            ..EmbeddingConfig::default()
        };
        let service = EmbeddingService::new(&config);
        assert!(service.is_available());
    }

    #[test]
    fn test_is_available_cloud_no_key() {
        let config = EmbeddingConfig {
            api_endpoint: "https://myendpoint.openai.azure.com".into(),
            api_key: String::new(),
            provider: "cloud".into(),
            ..EmbeddingConfig::default()
        };
        let service = EmbeddingService::new(&config);
        assert!(!service.is_available());
    }

    #[test]
    fn test_is_available_ollama() {
        let config = EmbeddingConfig {
            provider: "ollama".into(),
            ollama_base_url: "http://localhost:11434".into(),
            ..EmbeddingConfig::default()
        };
        let service = EmbeddingService::new(&config);
        assert!(service.is_available());
    }

    #[test]
    fn test_is_available_local() {
        let config = EmbeddingConfig::default();
        let service = EmbeddingService::new(&config);
        // Available if model downloaded (via `slmrs warmup`), unavailable otherwise.
        // Either outcome is valid depending on whether warmup has been run.
        let _available = service.is_available();
    }
}
