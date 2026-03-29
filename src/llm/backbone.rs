//! Unified LLM backbone - single interface for multiple providers.
//!
//! Python source: llm/backbone.py
//!
//! LlmBackbone struct -> class LLMBackbone (llm/backbone.py)
//!
//! Key methods:
//!   new()      -> __init__() - configure provider, model, auth
//!   complete() -> generate() - send prompt, get response
//!
//! Supported providers (same as Python):
//!   openai, anthropic, azure, ollama, openrouter
//!
//! ChatMessage struct -> used inline in Python's generate()
//!   system(), user(), assistant() constructors for message roles
//!
//! Python uses httpx for HTTP; Rust uses reqwest.
//! Python has retry logic (_MAX_RETRIES=3, exponential backoff) and
//! hard socket-level timeout for SSL hangs.
//!
//! Response type: Python has LLMResponse(text, model, tokens_used, latency_ms).
//! Rust returns Result<String> for now.

use std::env;
use std::time::Duration;

use anyhow::{anyhow, Result};
use serde::{Deserialize, Serialize};
use tracing::{info, warn, error};

use crate::config::LLMConfig;

// ---------------------------------------------------------------------------
// Constants
// ---------------------------------------------------------------------------

const OPENAI_URL: &str = "https://api.openai.com/v1/chat/completions";
const OPENROUTER_URL: &str = "https://openrouter.ai/api/v1/chat/completions";
const ANTHROPIC_URL: &str = "https://api.anthropic.com/v1/messages";
const ANTHROPIC_API_VERSION: &str = "2023-06-01";
const AZURE_API_VERSION: &str = "2024-12-01-preview";
const OLLAMA_DEFAULT_BASE: &str = "http://localhost:11434";

const MAX_RETRIES: u32 = 3;
const RETRY_BASE_DELAY_SECS: u64 = 1;

// ---------------------------------------------------------------------------
// ChatMessage
// ---------------------------------------------------------------------------

/// A single message in a chat conversation.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ChatMessage {
    pub role: String,
    pub content: String,
}

impl ChatMessage {
    pub fn system(content: impl Into<String>) -> Self {
        Self { role: "system".into(), content: content.into() }
    }

    pub fn user(content: impl Into<String>) -> Self {
        Self { role: "user".into(), content: content.into() }
    }

    pub fn assistant(content: impl Into<String>) -> Self {
        Self { role: "assistant".into(), content: content.into() }
    }
}

// ---------------------------------------------------------------------------
// LlmBackbone
// ---------------------------------------------------------------------------

/// Unified LLM client driven by LLMConfig.
///
/// All HTTP via reqwest - no provider SDKs needed.
/// Includes retry logic (3 attempts, exponential backoff).
pub struct LlmBackbone {
    provider: String,
    model: String,
    api_key: String,
    base_url: String,
    timeout_seconds: f64,
    default_temperature: f64,
    default_max_tokens: usize,
    client: reqwest::Client,
}

impl LlmBackbone {
    /// Create a new LLM backbone from config.
    ///
    /// Resolves API key from config first, then falls back to environment variable.
    pub fn new(config: &LLMConfig) -> Self {
        let supported = ["openai", "anthropic", "azure", "ollama", "openrouter"];
        if !config.provider.is_empty() && !supported.contains(&config.provider.as_str()) {
            warn!(
                "Unsupported provider '{}'. Supported: {:?}",
                config.provider, supported
            );
        }

        let (api_key, base_url) = resolve_credentials(config);

        let client = reqwest::Client::builder()
            .timeout(Duration::from_secs_f64(config.timeout_seconds + 30.0))
            .connect_timeout(Duration::from_secs(10))
            .build()
            .expect("failed to build reqwest client");

        Self {
            provider: config.provider.clone(),
            model: config.model.clone(),
            api_key,
            base_url,
            timeout_seconds: config.timeout_seconds,
            default_temperature: config.temperature,
            default_max_tokens: config.max_tokens,
            client,
        }
    }

    /// True when the provider is ready for requests.
    ///
    /// Ollama is always available (no API key needed).
    /// Other providers require an API key.
    pub fn is_available(&self) -> bool {
        if self.provider.is_empty() {
            return false;
        }
        if self.provider == "ollama" {
            return true;
        }
        !self.api_key.is_empty()
    }

    pub fn provider(&self) -> &str {
        &self.provider
    }

    pub fn model(&self) -> &str {
        &self.model
    }

    /// Send a chat completion request and return the generated text.
    ///
    /// Retries up to 3 times with exponential backoff on transient errors (5xx, timeout).
    /// Returns empty string on content-filter errors (400) instead of failing.
    pub async fn chat_completion(
        &self,
        messages: &[ChatMessage],
        max_tokens: Option<usize>,
    ) -> Result<String> {
        if !self.is_available() {
            return Err(anyhow!(
                "No API key for provider '{}'. Set the appropriate env var or pass api_key.",
                self.provider
            ));
        }

        let tokens = max_tokens.unwrap_or(self.default_max_tokens);
        let (url, headers, body) = self.build_request(messages, tokens, self.default_temperature)?;

        let mut last_err_msg = String::new();

        for attempt in 0..MAX_RETRIES {
            let request = self.client
                .post(&url)
                .timeout(Duration::from_secs_f64(self.timeout_seconds));

            let mut req_builder = request;
            for (key, value) in &headers {
                req_builder = req_builder.header(key.as_str(), value.as_str());
            }

            match req_builder.json(&body).send().await {
                Ok(resp) => {
                    let status = resp.status();

                    if status.is_success() {
                        let data: serde_json::Value = resp.json().await?;
                        return Ok(self.extract_text(&data));
                    }

                    // 400 = content filter or bad request - not retryable
                    if status.as_u16() == 400 {
                        warn!("Content filter or bad request (400). Returning empty.");
                        return Ok(String::new());
                    }

                    let body_text = resp.text().await.unwrap_or_default();

                    // 5xx = transient, retry
                    if status.is_server_error() {
                        last_err_msg = format!("Server error {}: {}", status.as_u16(), body_text);
                    } else {
                        // 4xx (not 400) - not retryable
                        return Err(anyhow!("HTTP {}: {}", status.as_u16(), body_text));
                    }
                }
                Err(e) => {
                    if e.is_timeout() || e.is_connect() {
                        last_err_msg = format!("Request failed: {}", e);
                    } else {
                        return Err(anyhow!("Request failed: {}", e));
                    }
                }
            }

            if attempt < MAX_RETRIES - 1 {
                let delay = RETRY_BASE_DELAY_SECS * 2u64.pow(attempt);
                info!("Retry {}/{} after {}s", attempt + 1, MAX_RETRIES, delay);
                tokio::time::sleep(Duration::from_secs(delay)).await;
            }
        }

        error!("All {} retries exhausted: {}", MAX_RETRIES, last_err_msg);
        // Return empty string on exhausted retries, matching Python behavior
        Ok(String::new())
    }

    /// Convenience method: send a single prompt with optional system message.
    ///
    /// Temperature defaults to the config value if None.
    pub async fn generate(
        &self,
        prompt: &str,
        system: &str,
        temperature: Option<f64>,
        max_tokens: Option<usize>,
    ) -> Result<String> {
        if !self.is_available() {
            return Err(anyhow!(
                "No API key for provider '{}'. Set the appropriate env var or pass api_key.",
                self.provider
            ));
        }

        let mut messages = Vec::new();
        if !system.is_empty() {
            messages.push(ChatMessage::system(system));
        }
        messages.push(ChatMessage::user(prompt));

        let temp = temperature.unwrap_or(self.default_temperature);
        let tokens = max_tokens.unwrap_or(self.default_max_tokens);
        let (url, headers, body) = self.build_request(&messages, tokens, temp)?;

        for attempt in 0..MAX_RETRIES {
            let request = self.client
                .post(&url)
                .timeout(Duration::from_secs_f64(self.timeout_seconds));

            let mut req_builder = request;
            for (key, value) in &headers {
                req_builder = req_builder.header(key.as_str(), value.as_str());
            }

            match req_builder.json(&body).send().await {
                Ok(resp) => {
                    let status = resp.status();
                    if status.is_success() {
                        let data: serde_json::Value = resp.json().await?;
                        return Ok(self.extract_text(&data));
                    }
                    if status.as_u16() == 400 {
                        return Ok(String::new());
                    }
                    let body_text = resp.text().await.unwrap_or_default();
                    if status.is_server_error() || status.as_u16() == 429 {
                        warn!("Generate retry {}/{}: HTTP {}", attempt + 1, MAX_RETRIES, status.as_u16());
                    } else {
                        return Err(anyhow!("HTTP {}: {}", status.as_u16(), body_text));
                    }
                }
                Err(e) => {
                    if e.is_timeout() || e.is_connect() {
                        warn!("Generate retry {}/{}: {}", attempt + 1, MAX_RETRIES, e);
                    } else {
                        return Err(anyhow!("Request failed: {}", e));
                    }
                }
            }

            if attempt < MAX_RETRIES - 1 {
                let delay = RETRY_BASE_DELAY_SECS * 2u64.pow(attempt);
                tokio::time::sleep(Duration::from_secs(delay)).await;
            }
        }

        Ok(String::new())
    }

    // -- Request building ---------------------------------------------------

    fn build_request(
        &self,
        messages: &[ChatMessage],
        max_tokens: usize,
        temperature: f64,
    ) -> Result<(String, Vec<(String, String)>, serde_json::Value)> {
        match self.provider.as_str() {
            "ollama" => Ok(self.build_ollama(messages, max_tokens, temperature)),
            "anthropic" => Ok(self.build_anthropic(messages, max_tokens, temperature)),
            "azure" => self.build_azure(messages, max_tokens, temperature),
            // openai, openrouter, and any other provider use OpenAI-compatible format
            _ => Ok(self.build_openai(messages, max_tokens, temperature)),
        }
    }

    fn build_openai(
        &self,
        messages: &[ChatMessage],
        max_tokens: usize,
        temperature: f64,
    ) -> (String, Vec<(String, String)>, serde_json::Value) {
        let url = if self.base_url.is_empty() {
            OPENAI_URL.to_string()
        } else {
            self.base_url.clone()
        };

        let headers = vec![
            ("Authorization".into(), format!("Bearer {}", self.api_key)),
            ("Content-Type".into(), "application/json".into()),
        ];

        let msgs: Vec<serde_json::Value> = messages
            .iter()
            .map(|m| serde_json::json!({"role": m.role, "content": m.content}))
            .collect();

        let body = serde_json::json!({
            "model": self.model,
            "messages": msgs,
            "max_tokens": max_tokens,
            "temperature": temperature,
        });

        (url, headers, body)
    }

    fn build_ollama(
        &self,
        messages: &[ChatMessage],
        max_tokens: usize,
        temperature: f64,
    ) -> (String, Vec<(String, String)>, serde_json::Value) {
        let url = self.base_url.clone();

        let headers = vec![
            ("Content-Type".into(), "application/json".into()),
        ];

        let msgs: Vec<serde_json::Value> = messages
            .iter()
            .map(|m| serde_json::json!({"role": m.role, "content": m.content}))
            .collect();

        // Native /api/chat format - NOT /v1/chat/completions.
        // The OpenAI-compatible endpoint silently ignores options.num_ctx,
        // causing Ollama to use the model's default (131K for llama3.1 = 30 GB).
        let body = serde_json::json!({
            "model": self.model,
            "messages": msgs,
            "stream": false,
            "keep_alive": "30s",
            "options": {
                "num_predict": max_tokens,
                "temperature": temperature,
                "num_ctx": 4096,
            },
        });

        (url, headers, body)
    }

    fn build_anthropic(
        &self,
        messages: &[ChatMessage],
        max_tokens: usize,
        temperature: f64,
    ) -> (String, Vec<(String, String)>, serde_json::Value) {
        let headers = vec![
            ("x-api-key".into(), self.api_key.clone()),
            ("anthropic-version".into(), ANTHROPIC_API_VERSION.into()),
            ("Content-Type".into(), "application/json".into()),
        ];

        // Anthropic uses a different format: system is top-level, messages only has user/assistant
        let mut system_text = String::new();
        let mut user_messages: Vec<serde_json::Value> = Vec::new();

        for msg in messages {
            if msg.role == "system" {
                system_text = msg.content.clone();
            } else {
                user_messages.push(serde_json::json!({
                    "role": msg.role,
                    "content": msg.content,
                }));
            }
        }

        // If no user messages were provided, that's an edge case - add empty
        if user_messages.is_empty() {
            user_messages.push(serde_json::json!({
                "role": "user",
                "content": "",
            }));
        }

        let mut body = serde_json::json!({
            "model": self.model,
            "max_tokens": max_tokens,
            "temperature": temperature,
            "messages": user_messages,
        });

        if !system_text.is_empty() {
            body["system"] = serde_json::Value::String(system_text);
        }

        (ANTHROPIC_URL.to_string(), headers, body)
    }

    fn build_azure(
        &self,
        messages: &[ChatMessage],
        max_tokens: usize,
        temperature: f64,
    ) -> Result<(String, Vec<(String, String)>, serde_json::Value)> {
        if self.base_url.is_empty() {
            return Err(anyhow!("Azure provider requires api_base URL."));
        }

        let url = format!(
            "{}/openai/deployments/{}/chat/completions?api-version={}",
            self.base_url.trim_end_matches('/'),
            self.model,
            AZURE_API_VERSION,
        );

        let headers = vec![
            ("api-key".into(), self.api_key.clone()),
            ("Content-Type".into(), "application/json".into()),
        ];

        let msgs: Vec<serde_json::Value> = messages
            .iter()
            .map(|m| serde_json::json!({"role": m.role, "content": m.content}))
            .collect();

        let body = serde_json::json!({
            "messages": msgs,
            "max_tokens": max_tokens,
            "temperature": temperature,
        });

        Ok((url, headers, body))
    }

    // -- Response parsing ---------------------------------------------------

    fn extract_text(&self, data: &serde_json::Value) -> String {
        match self.provider.as_str() {
            "anthropic" => {
                // {"content": [{"text": "..."}]}
                data.get("content")
                    .and_then(|c| c.as_array())
                    .and_then(|arr| arr.first())
                    .and_then(|item| item.get("text"))
                    .and_then(|t| t.as_str())
                    .unwrap_or("")
                    .trim()
                    .to_string()
            }
            "ollama" => {
                // Native /api/chat: {"message": {"content": "..."}}
                data.get("message")
                    .and_then(|m| m.get("content"))
                    .and_then(|c| c.as_str())
                    .unwrap_or("")
                    .trim()
                    .to_string()
            }
            _ => {
                // OpenAI / Azure / OpenRouter share response format
                data.get("choices")
                    .and_then(|c| c.as_array())
                    .and_then(|arr| arr.first())
                    .and_then(|choice| choice.get("message"))
                    .and_then(|m| m.get("content"))
                    .and_then(|c| c.as_str())
                    .unwrap_or("")
                    .trim()
                    .to_string()
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------

/// Resolve API key and base URL from config, falling back to env vars.
fn resolve_credentials(config: &LLMConfig) -> (String, String) {
    match config.provider.as_str() {
        "ollama" => {
            let host = if config.api_base.is_empty() {
                env::var("OLLAMA_HOST").unwrap_or_else(|_| OLLAMA_DEFAULT_BASE.to_string())
            } else {
                config.api_base.clone()
            };
            let base_url = format!("{}/api/chat", host.trim_end_matches('/'));
            (String::new(), base_url)
        }
        "openrouter" => {
            let key = if config.api_key.is_empty() {
                env::var("OPENROUTER_API_KEY").unwrap_or_default()
            } else {
                config.api_key.clone()
            };
            let url = if config.api_base.is_empty() {
                OPENROUTER_URL.to_string()
            } else {
                config.api_base.clone()
            };
            (key, url)
        }
        "openai" => {
            let key = if config.api_key.is_empty() {
                env::var("OPENAI_API_KEY").unwrap_or_default()
            } else {
                config.api_key.clone()
            };
            let url = if config.api_base.is_empty() {
                String::new()
            } else {
                config.api_base.clone()
            };
            (key, url)
        }
        "anthropic" => {
            let key = if config.api_key.is_empty() {
                env::var("ANTHROPIC_API_KEY").unwrap_or_default()
            } else {
                config.api_key.clone()
            };
            (key, String::new())
        }
        "azure" => {
            let key = if config.api_key.is_empty() {
                env::var("AZURE_OPENAI_API_KEY").unwrap_or_default()
            } else {
                config.api_key.clone()
            };
            let url = config.api_base.clone();
            (key, url)
        }
        _ => (String::new(), String::new()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::LLMConfig;

    #[test]
    fn test_is_available_no_provider() {
        let config = LLMConfig::default();
        let backbone = LlmBackbone::new(&config);
        assert!(!backbone.is_available());
    }

    #[test]
    fn test_is_available_ollama() {
        let config = LLMConfig {
            provider: "ollama".into(),
            model: "llama3.2".into(),
            ..LLMConfig::default()
        };
        let backbone = LlmBackbone::new(&config);
        assert!(backbone.is_available());
    }

    #[test]
    fn test_is_available_openai_no_key() {
        let config = LLMConfig {
            provider: "openai".into(),
            model: "gpt-4o".into(),
            api_key: String::new(),
            ..LLMConfig::default()
        };
        let backbone = LlmBackbone::new(&config);
        // Without an API key in config and assuming env var is not set,
        // availability depends on env. We test the explicit-key path instead.
        // If OPENAI_API_KEY is set in env, this will be true - that's correct behavior.
        if env::var("OPENAI_API_KEY").unwrap_or_default().is_empty() {
            assert!(!backbone.is_available());
        }
    }

    #[test]
    fn test_is_available_openai_with_key() {
        let config = LLMConfig {
            provider: "openai".into(),
            model: "gpt-4o".into(),
            api_key: "sk-test".into(),
            ..LLMConfig::default()
        };
        let backbone = LlmBackbone::new(&config);
        assert!(backbone.is_available());
    }

    #[test]
    fn test_build_openai_request() {
        let config = LLMConfig {
            provider: "openai".into(),
            model: "gpt-4o".into(),
            api_key: "sk-test".into(),
            ..LLMConfig::default()
        };
        let backbone = LlmBackbone::new(&config);

        let messages = vec![
            ChatMessage::system("You are helpful."),
            ChatMessage::user("Hello"),
        ];

        let (url, headers, body) = backbone.build_request(&messages, 100, 0.7).unwrap();

        assert_eq!(url, OPENAI_URL);
        assert!(headers.iter().any(|(k, v)| k == "Authorization" && v.contains("sk-test")));
        assert_eq!(body["model"], "gpt-4o");
        assert_eq!(body["messages"].as_array().unwrap().len(), 2);
    }

    #[test]
    fn test_build_anthropic_request() {
        let config = LLMConfig {
            provider: "anthropic".into(),
            model: "claude-sonnet-4-6".into(),
            api_key: "sk-ant-test".into(),
            ..LLMConfig::default()
        };
        let backbone = LlmBackbone::new(&config);

        let messages = vec![
            ChatMessage::system("You are helpful."),
            ChatMessage::user("Hello"),
        ];

        let (url, headers, body) = backbone.build_request(&messages, 100, 0.7).unwrap();

        assert_eq!(url, ANTHROPIC_URL);
        assert!(headers.iter().any(|(k, v)| k == "x-api-key" && v == "sk-ant-test"));
        // System should be top-level, not in messages
        assert!(body.get("system").is_some());
        // Messages should only have user message
        assert_eq!(body["messages"].as_array().unwrap().len(), 1);
    }

    #[test]
    fn test_build_azure_request() {
        let config = LLMConfig {
            provider: "azure".into(),
            model: "gpt-4o".into(),
            api_key: "azure-key".into(),
            api_base: "https://myendpoint.openai.azure.com".into(),
            ..LLMConfig::default()
        };
        let backbone = LlmBackbone::new(&config);

        let messages = vec![ChatMessage::user("Hello")];

        let (url, headers, _body) = backbone.build_request(&messages, 100, 0.7).unwrap();

        assert!(url.contains("openai/deployments/gpt-4o/chat/completions"));
        assert!(url.contains("api-version="));
        assert!(headers.iter().any(|(k, v)| k == "api-key" && v == "azure-key"));
    }

    #[test]
    fn test_build_azure_no_base_url() {
        let config = LLMConfig {
            provider: "azure".into(),
            model: "gpt-4o".into(),
            api_key: "azure-key".into(),
            ..LLMConfig::default()
        };
        let backbone = LlmBackbone::new(&config);

        let messages = vec![ChatMessage::user("Hello")];
        let result = backbone.build_request(&messages, 100, 0.7);
        assert!(result.is_err());
    }

    #[test]
    fn test_build_ollama_request() {
        let config = LLMConfig {
            provider: "ollama".into(),
            model: "llama3.2".into(),
            ..LLMConfig::default()
        };
        let backbone = LlmBackbone::new(&config);

        let messages = vec![ChatMessage::user("Hello")];

        let (url, _headers, body) = backbone.build_request(&messages, 100, 0.7).unwrap();

        assert!(url.contains("/api/chat"));
        assert_eq!(body["stream"], false);
        assert_eq!(body["options"]["num_ctx"], 4096);
    }

    #[test]
    fn test_extract_openai_response() {
        let config = LLMConfig {
            provider: "openai".into(),
            model: "gpt-4o".into(),
            api_key: "sk-test".into(),
            ..LLMConfig::default()
        };
        let backbone = LlmBackbone::new(&config);

        let data = serde_json::json!({
            "choices": [{
                "message": {
                    "content": " Hello, world! "
                }
            }]
        });

        assert_eq!(backbone.extract_text(&data), "Hello, world!");
    }

    #[test]
    fn test_extract_anthropic_response() {
        let config = LLMConfig {
            provider: "anthropic".into(),
            model: "claude-sonnet-4-6".into(),
            api_key: "sk-ant-test".into(),
            ..LLMConfig::default()
        };
        let backbone = LlmBackbone::new(&config);

        let data = serde_json::json!({
            "content": [{
                "type": "text",
                "text": " Hello from Claude! "
            }]
        });

        assert_eq!(backbone.extract_text(&data), "Hello from Claude!");
    }

    #[test]
    fn test_extract_ollama_response() {
        let config = LLMConfig {
            provider: "ollama".into(),
            model: "llama3.2".into(),
            ..LLMConfig::default()
        };
        let backbone = LlmBackbone::new(&config);

        let data = serde_json::json!({
            "message": {
                "role": "assistant",
                "content": " Hello from Ollama! "
            }
        });

        assert_eq!(backbone.extract_text(&data), "Hello from Ollama!");
    }
}
