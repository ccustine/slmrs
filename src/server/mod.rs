//! Web server and real-time event infrastructure.
//!
//! Python source: server/api.py, server/websocket.py, infra/event_bus.py
//!
//! Submodules:
//!   event_bus -> infra/event_bus.py (in-memory pub/sub with SQLite persistence)
//!   ws        -> server/websocket.py (WebSocket manager for live event streaming)

pub mod event_bus;
pub mod routes;
pub mod ws;

use std::sync::Arc;

use axum::extract::ws::WebSocketUpgrade;
use axum::extract::State;
use axum::response::{Html, IntoResponse};
use axum::routing::{delete, get, post};
use axum::Router;
use tower_http::compression::CompressionLayer;
use tower_http::cors::{Any, CorsLayer};
use tracing::info;

use crate::config::SLMConfig;
use crate::engine::MemoryEngine;

use self::event_bus::EventBus;
use self::ws::WsManager;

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

    let ws_manager = Arc::new(WsManager::new(event_bus.clone()));

    let state = Arc::new(AppState {
        engine: Arc::new(tokio::sync::Mutex::new(engine)),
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
        // Dashboard UI
        .route("/", get(handler_index))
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
        // Middleware
        .layer(cors)
        .layer(CompressionLayer::new())
        .with_state(state);

    let addr = format!("0.0.0.0:{}", port);
    let listener = tokio::net::TcpListener::bind(&addr).await?;
    info!("slmrs dashboard listening on http://{}", addr);
    println!("slmrs dashboard listening on http://{}", addr);

    axum::serve(listener, app).await?;
    Ok(())
}

// ---------------------------------------------------------------------------
// Route handlers
// ---------------------------------------------------------------------------

async fn handler_index() -> Html<&'static str> {
    Html(
        "<html><body>\
         <h1>slmrs dashboard</h1>\
         <p>SuperLocalMemory V3 - Rust edition</p>\
         </body></html>",
    )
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
