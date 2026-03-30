//! Web server and real-time event infrastructure.
//!
//! Python source: server/api.py, server/websocket.py, infra/event_bus.py
//!
//! Submodules:
//!   event_bus -> infra/event_bus.py (in-memory pub/sub with SQLite persistence)
//!   ws        -> server/websocket.py (WebSocket manager for live event streaming)
//!   routes    -> server/routes/ (REST API handlers)
//!
//! Route endpoints:
//!   GET  /                          Dashboard index page
//!   GET  /ws/updates                WebSocket for live event streaming
//!   GET  /api/health                Health check (mode, profile, fact count, DB size)
//!   GET  /api/version               Version info
//!   GET  /api/mode                  Get current operating mode
//!   PUT  /api/mode                  Set operating mode
//!   GET  /api/events                List recent events
//!   GET  /api/memories              List memories (paginated)
//!   POST /api/memories/search       Search memories by query
//!   GET  /api/memories/{fact_id}    Get a single memory by ID
//!   PUT  /api/memories/{fact_id}    Update a memory
//!   DELETE /api/memories/{fact_id}  Delete a memory
//!   GET  /api/stats                 Aggregate statistics
//!   GET  /api/stats/timeline        Memory creation timeline
//!   GET  /api/stats/distribution    Fact type distribution
//!   GET  /api/graph                 Full knowledge graph (nodes + edges)
//!   GET  /api/graph/entities        Graph entity nodes
//!   GET  /api/graph/edges           Graph edges
//!   GET  /api/profiles              List profiles
//!   POST /api/profiles              Create a profile
//!   POST /api/profiles/{name}/switch  Switch active profile
//!   DELETE /api/profiles/{name}     Delete a profile
//!   GET  /api/backup/status         Backup status
//!   POST /api/backup/create         Create a backup
//!   GET  /api/backup/list           List available backups
//!   GET  /api/learning/status       Learning system status
//!   GET  /api/learning/patterns     Behavioral patterns
//!   GET  /api/trust/scores          Trust scores for all agents
//!   GET  /api/trust/signals/:id     Trust signals for an agent
//!   GET  /api/compliance/status     Compliance overview
//!   GET  /api/compliance/audit      Audit trail
//!   GET  /api/lifecycle/status      Lifecycle state distribution
//!   POST /api/lifecycle/compact     Trigger compaction
//!   GET  /api/v3/dashboard          V3.2 feature overview
//!   GET  /api/v3/associations       Association edges
//!   GET  /api/v3/associations/stats Association edge statistics
//!   GET  /api/v3/consolidation/status  Consolidation config + core blocks
//!   POST /api/v3/consolidation/trigger Trigger consolidation run
//!   GET  /api/v3/auto-invoke/config Auto-invoke configuration
//!   PUT  /api/v3/auto-invoke/config Update auto-invoke config
//!   GET  /api/v3/core-memory        Core memory blocks
//!   GET  /api/v3/temporal/status    Temporal validity status

pub mod event_bus;
pub mod routes;
pub mod ws;

use std::sync::Arc;

use axum::extract::ws::WebSocketUpgrade;
use axum::extract::State;
use axum::http::{header, HeaderValue, StatusCode};
use axum::response::{Html, IntoResponse, Response};
use axum::routing::{delete, get, post, put};
use axum::Router;
use rust_embed::Embed;
use tower_http::compression::CompressionLayer;
use tower_http::cors::{Any, CorsLayer};
use tower_http::limit::RequestBodyLimitLayer;
use tower_http::set_header::SetResponseHeaderLayer;
use tracing::info;

use crate::config::SLMConfig;
use crate::engine::MemoryEngine;

use self::event_bus::EventBus;
use self::ws::WsManager;

/// Embedded dashboard frontend assets (compiled React build).
/// Falls back gracefully if dashboard/build/ doesn't exist at compile time.
#[derive(Embed)]
#[folder = "dashboard/build/"]
#[prefix = ""]
struct DashboardAssets;

/// Shared application state for Axum handlers.
pub struct AppState {
    pub engine: Arc<tokio::sync::Mutex<MemoryEngine>>,
    pub event_bus: Arc<EventBus>,
    pub ws_manager: Arc<WsManager>,
}

/// Start the Axum web server on the given port.
///
/// Initializes the MemoryEngine, EventBus, and WsManager, then serves
/// HTTP + WebSocket routes until the process is terminated.
pub async fn start_server(port: u16) -> anyhow::Result<()> {
    let config = SLMConfig::load(None)?;
    let mut engine = MemoryEngine::initialize(config)?;
    let event_bus = Arc::new(EventBus::new(None));
    engine.set_event_bus(event_bus.clone());

    start_server_with_engine(
        Arc::new(tokio::sync::Mutex::new(engine)),
        event_bus,
        port,
    ).await
}

/// Start the web server using a pre-built engine and event bus.
///
/// Used by the daemon to share a single engine across the socket listener
/// and web dashboard. The standalone `slmrs dashboard` command uses
/// `start_server()` which creates its own engine and calls this.
pub async fn start_server_with_engine(
    engine: Arc<tokio::sync::Mutex<MemoryEngine>>,
    event_bus: Arc<EventBus>,
    port: u16,
) -> anyhow::Result<()> {
    let ws_manager = Arc::new(WsManager::new(event_bus.clone()));

    let state = Arc::new(AppState {
        engine,
        event_bus,
        ws_manager,
    });

    let cors = CorsLayer::new()
        .allow_origin([
            "http://localhost:8765".parse().unwrap(),
            "http://localhost:5173".parse().unwrap(),
            "http://127.0.0.1:8765".parse().unwrap(),
            "http://127.0.0.1:5173".parse().unwrap(),
        ])
        .allow_methods(Any)
        .allow_headers(Any);

    let app = Router::new()
        // Dashboard UI - static assets and SPA fallback
        .route("/", get(handler_index))
        .route("/assets/{*path}", get(handler_static))
        // WebSocket
        .route("/ws/updates", get(handler_ws_upgrade))
        // System
        .route("/api/health", get(handler_health))
        .route("/api/version", get(handler_version))
        .route("/api/mode", get(routes::system::get_mode).put(routes::system::set_mode))
        .route("/api/events", get(routes::system::get_events))
        // Memories
        .route("/api/memories", get(routes::memories::list_memories))
        .route("/api/memories/search", post(routes::memories::search_memories))
        .route("/api/memories/{fact_id}", get(routes::memories::get_memory)
            .put(routes::memories::update_memory)
            .delete(routes::memories::delete_memory))
        // Stats
        .route("/api/stats", get(routes::stats::get_stats))
        .route("/api/stats/timeline", get(routes::stats::get_timeline))
        .route("/api/stats/distribution", get(routes::stats::get_distribution))
        // Knowledge graph
        .route("/api/graph", get(routes::graph::get_graph))
        .route("/api/graph/entities", get(routes::graph::get_entities))
        .route("/api/graph/edges", get(routes::graph::get_edges))
        // Profiles
        .route("/api/profiles", get(routes::profiles::list_profiles)
            .post(routes::profiles::create_profile))
        .route("/api/profiles/{name}/switch", post(routes::profiles::switch_profile))
        .route("/api/profiles/{name}", delete(routes::profiles::delete_profile))
        // Backup
        .route("/api/backup/status", get(routes::backup::backup_status))
        .route("/api/backup/create", post(routes::backup::create_backup))
        .route("/api/backup/list", get(routes::backup::list_backups))
        // Learning
        .route("/api/learning/status", get(routes::learning::learning_status))
        .route("/api/learning/patterns", get(routes::learning::learning_patterns))
        // Trust
        .route("/api/trust/scores", get(routes::trust::trust_scores))
        .route("/api/trust/signals/{agent_id}", get(routes::trust::trust_signals))
        // Compliance
        .route("/api/compliance/status", get(routes::compliance::compliance_status))
        .route("/api/compliance/audit", get(routes::compliance::compliance_audit))
        // Lifecycle
        .route("/api/lifecycle/status", get(routes::lifecycle::lifecycle_status))
        .route("/api/lifecycle/compact", post(routes::lifecycle::lifecycle_compact))
        // V3.2 API
        .route("/api/v3/dashboard", get(routes::v3_api::v3_dashboard))
        .route("/api/v3/associations", get(routes::v3_api::get_associations))
        .route("/api/v3/associations/stats", get(routes::v3_api::get_association_stats))
        .route("/api/v3/consolidation/status", get(routes::v3_api::consolidation_status))
        .route("/api/v3/consolidation/trigger", post(routes::v3_api::trigger_consolidation))
        .route("/api/v3/auto-invoke/config", get(routes::v3_api::get_auto_invoke_config)
            .put(routes::v3_api::set_auto_invoke_config))
        .route("/api/v3/core-memory", get(routes::v3_api::get_core_memory))
        .route("/api/v3/temporal/status", get(routes::v3_api::temporal_status))
        // SPA fallback - serve index.html for all non-API, non-asset paths
        .fallback(get(handler_spa_fallback))
        // Middleware (applied bottom-to-top)
        .layer(cors)
        .layer(CompressionLayer::new())
        .layer(RequestBodyLimitLayer::new(256 * 1024)) // 256KB max body
        .layer(SetResponseHeaderLayer::overriding(
            header::X_CONTENT_TYPE_OPTIONS, HeaderValue::from_static("nosniff")))
        .layer(SetResponseHeaderLayer::overriding(
            header::X_FRAME_OPTIONS, HeaderValue::from_static("DENY")))
        .layer(SetResponseHeaderLayer::overriding(
            header::HeaderName::from_static("x-xss-protection"),
            HeaderValue::from_static("1; mode=block")))
        .with_state(state);

    let addr = format!("127.0.0.1:{}", port);
    let listener = tokio::net::TcpListener::bind(&addr).await?;
    info!("slmrs dashboard listening on http://{}", addr);
    println!("slmrs dashboard listening on http://{}", addr);

    axum::serve(listener, app).await?;
    Ok(())
}

// ---------------------------------------------------------------------------
// Route handlers
// ---------------------------------------------------------------------------

/// Serve the dashboard index.html from embedded assets, or a fallback page
/// if the frontend hasn't been built (`cd dashboard && npm run build`).
async fn handler_index() -> Response {
    serve_embedded_file("index.html")
}

/// Serve static assets (JS, CSS, images) from the embedded build.
async fn handler_static(axum::extract::Path(path): axum::extract::Path<String>) -> Response {
    serve_embedded_file(&format!("assets/{}", path))
}

/// SPA fallback - serves index.html for client-side routes (e.g., /memories, /graph).
async fn handler_spa_fallback() -> Response {
    serve_embedded_file("index.html")
}

/// Look up a file in the embedded dashboard assets and return it with the
/// correct content-type. Returns a fallback HTML page if the file isn't found
/// or the dashboard hasn't been compiled.
fn serve_embedded_file(path: &str) -> Response {
    match DashboardAssets::get(path) {
        Some(content) => {
            let mime = mime_guess::from_path(path)
                .first_or_octet_stream()
                .to_string();
            (
                StatusCode::OK,
                [(header::CONTENT_TYPE, mime)],
                content.data.to_vec(),
            ).into_response()
        }
        None => {
            // Fallback: dashboard not built
            Html(
                "<html><body style='font-family:system-ui;background:#0f172a;color:#f1f5f9;\
                 display:flex;justify-content:center;align-items:center;height:100vh;margin:0'>\
                 <div style='text-align:center'>\
                 <h1>slmrs dashboard</h1>\
                 <p style='color:#94a3b8'>Frontend not built. Run:</p>\
                 <pre style='color:#3b82f6'>cd dashboard && npm install && npm run build</pre>\
                 <p style='color:#94a3b8'>Then restart the dashboard server.</p>\
                 </div></body></html>",
            ).into_response()
        }
    }
}

async fn handler_health(State(state): State<Arc<AppState>>) -> impl IntoResponse {
    let engine = state.engine.lock().await;
    let fact_count = engine.db.get_fact_count(&engine.profile_id).unwrap_or(0);
    let db_size = engine.db.db_size_mb().unwrap_or(0.0);

    axum::Json(serde_json::json!({
        "status": "ok",
        "mode": engine.config.mode.as_str().to_uppercase(),
        "profile": engine.profile_id,
        "fact_count": fact_count,
        "db_size_mb": (db_size * 100.0).round() / 100.0,
    }))
}

async fn handler_version() -> impl IntoResponse {
    axum::Json(serde_json::json!({
        "version": crate::build_version(),
    }))
}

async fn handler_ws_upgrade(
    ws: WebSocketUpgrade,
    State(state): State<Arc<AppState>>,
) -> impl IntoResponse {
    let ws_manager = state.ws_manager.clone();
    ws.on_upgrade(move |socket| async move {
        ws_manager.handle_socket(socket).await;
    })
}
