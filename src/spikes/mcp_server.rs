//! Spike: MCP server using rmcp with stdio transport.
//!
//! Proves we can build MCP tool servers in Rust that are compatible with
//! Claude Code. Registers three tools: echo, add, and status.
//!
//! Run:   cargo run --bin spike-mcp
//! Test:  npx @modelcontextprotocol/inspector cargo run --bin spike-mcp

use rmcp::{
    ServerHandler, ServiceExt,
    handler::server::{router::tool::ToolRouter, wrapper::Parameters},
    model::{ServerCapabilities, ServerInfo},
    schemars, tool, tool_handler, tool_router,
    transport::stdio,
};
use serde_json::json;

// -- Parameter types ----------------------------------------------------------

#[derive(Debug, serde::Deserialize, schemars::JsonSchema)]
struct EchoRequest {
    /// The message to echo back
    message: String,
}

#[derive(Debug, serde::Deserialize, schemars::JsonSchema)]
struct AddRequest {
    /// First number
    a: i64,
    /// Second number
    b: i64,
}

// -- Server struct ------------------------------------------------------------

#[derive(Debug, Clone)]
struct SlmrsServer {
    tool_router: ToolRouter<Self>,
}

#[tool_router]
impl SlmrsServer {
    fn new() -> Self {
        Self {
            tool_router: Self::tool_router(),
        }
    }

    /// Echo back the provided message
    #[tool(description = "Echo back the provided message")]
    fn echo(&self, Parameters(req): Parameters<EchoRequest>) -> String {
        req.message
    }

    /// Add two numbers and return the sum
    #[tool(description = "Add two integers and return the sum")]
    fn add(&self, Parameters(req): Parameters<AddRequest>) -> String {
        (req.a + req.b).to_string()
    }

    /// Return server status as a JSON object
    #[tool(description = "Return server status including version, name, and health")]
    fn status(&self) -> String {
        json!({
            "version": "0.1.0",
            "name": "slmrs",
            "status": "ok"
        })
        .to_string()
    }
}

#[tool_handler]
impl ServerHandler for SlmrsServer {
    fn get_info(&self) -> ServerInfo {
        ServerInfo::new(ServerCapabilities::builder().enable_tools().build())
            .with_instructions("slmrs - Rust MCP server spike".to_string())
    }
}

// -- Main ---------------------------------------------------------------------

#[tokio::main]
async fn main() -> anyhow::Result<()> {
    // Log to stderr so stdout stays clean for MCP JSON-RPC traffic
    tracing_subscriber::fmt()
        .with_env_filter(
            tracing_subscriber::EnvFilter::from_default_env()
                .add_directive(tracing::Level::DEBUG.into()),
        )
        .with_writer(std::io::stderr)
        .with_ansi(false)
        .init();

    tracing::info!("Starting slmrs MCP server on stdio");

    let service = SlmrsServer::new()
        .serve(stdio())
        .await
        .inspect_err(|e| {
            tracing::error!("serving error: {:?}", e);
        })?;

    service.waiting().await?;
    Ok(())
}
