//! Backup management handlers.
//!
//! Routes:
//!   GET  /api/backups         -> list_backups
//!   GET  /api/backups/status  -> backup_status
//!   POST /api/backups         -> create_backup
//!
//! Uses the same logic as cmd_backup in cli/commands.rs:
//! timestamped copy to ~/.slmrs/backups/.

use axum::extract::State;
use axum::Json;
use serde_json::{json, Value};
use std::sync::Arc;

use crate::server::AppState;

type SharedState = Arc<AppState>;

/// Get backup status: latest backup info + count.
pub async fn backup_status(State(state): State<SharedState>) -> Json<Value> {
    let engine = state.engine.lock().await;
    let backups_dir = crate::config::default_base_dir().join("backups");

    let backups = list_backup_files(&backups_dir);
    let db_size_mb = engine.db.db_size_mb().unwrap_or(0.0);

    let latest = backups.last().map(|(name, size)| {
        json!({
            "name": name,
            "size_mb": (*size as f64 / 1_048_576.0 * 100.0).round() / 100.0,
        })
    });

    Json(json!({
        "backups_dir": backups_dir.to_string_lossy(),
        "total_backups": backups.len(),
        "latest": latest,
        "db_size_mb": (db_size_mb * 100.0).round() / 100.0,
    }))
}

/// Create a new timestamped backup.
pub async fn create_backup(State(state): State<SharedState>) -> Json<Value> {
    let engine = state.engine.lock().await;
    let db_path = engine.config.resolved_db_path();
    let backups_dir = crate::config::default_base_dir().join("backups");

    if let Err(e) = std::fs::create_dir_all(&backups_dir) {
        return Json(json!({ "error": format!("Failed to create backups dir: {}", e) }));
    }

    let timestamp = chrono::Utc::now().format("%Y%m%d-%H%M%S");
    let backup_name = format!("memory-{}.db", timestamp);
    let backup_path = backups_dir.join(&backup_name);

    match std::fs::copy(&db_path, &backup_path) {
        Ok(_) => {
            let size_mb = std::fs::metadata(&backup_path)
                .map(|m| m.len() as f64 / 1_048_576.0)
                .unwrap_or(0.0);

            let total = list_backup_files(&backups_dir).len();

            Json(json!({
                "created": true,
                "backup_name": backup_name,
                "backup_path": backup_path.to_string_lossy(),
                "size_mb": (size_mb * 100.0).round() / 100.0,
                "total_backups": total,
            }))
        }
        Err(e) => Json(json!({ "error": format!("Backup failed: {}", e) })),
    }
}

/// List all backups with their sizes.
pub async fn list_backups(State(_state): State<SharedState>) -> Json<Value> {
    let backups_dir = crate::config::default_base_dir().join("backups");

    let backups = list_backup_files(&backups_dir);

    let items: Vec<Value> = backups
        .iter()
        .map(|(name, size)| {
            json!({
                "name": name,
                "size_mb": (*size as f64 / 1_048_576.0 * 100.0).round() / 100.0,
            })
        })
        .collect();

    Json(json!({
        "backups": items,
        "count": items.len(),
        "backups_dir": backups_dir.to_string_lossy(),
    }))
}

/// List backup files sorted by name (oldest first). Returns (filename, size_bytes).
fn list_backup_files(backups_dir: &std::path::Path) -> Vec<(String, u64)> {
    let mut backups: Vec<(String, u64)> = std::fs::read_dir(backups_dir)
        .ok()
        .map(|entries| {
            entries
                .filter_map(|e| e.ok())
                .filter(|e| {
                    e.file_name()
                        .to_string_lossy()
                        .starts_with("memory-")
                })
                .map(|e| {
                    let name = e.file_name().to_string_lossy().to_string();
                    let size = e.metadata().map(|m| m.len()).unwrap_or(0);
                    (name, size)
                })
                .collect()
        })
        .unwrap_or_default();

    backups.sort_by(|a, b| a.0.cmp(&b.0));
    backups
}
