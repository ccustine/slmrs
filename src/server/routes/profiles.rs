//! Profile management handlers.
//!
//! Routes:
//!   GET    /api/profiles          -> list_profiles
//!   POST   /api/profiles          -> create_profile
//!   POST   /api/profiles/switch   -> switch_profile
//!   DELETE /api/profiles/:id      -> delete_profile

use axum::extract::{Path, State};
use axum::Json;
use serde::Deserialize;
use serde_json::{json, Value};
use std::sync::Arc;

use crate::config::SLMConfig;
use crate::models::{now_iso, Profile};

use crate::server::AppState;

type SharedState = Arc<AppState>;

/// List all profiles. Since DatabaseManager has no get_all_profiles method,
/// we query the active profile and the "default" profile as a baseline.
/// A proper implementation would add a DB method to SELECT * FROM profiles.
pub async fn list_profiles(State(state): State<SharedState>) -> Json<Value> {
    let engine = state.engine.lock().await;

    // Get the active profile
    let active_id = &engine.profile_id;
    let mut profiles: Vec<Value> = Vec::new();
    let mut seen = std::collections::HashSet::new();

    // Always include default
    if let Ok(Some(p)) = engine.db.get_profile("default") {
        seen.insert(p.profile_id.clone());
        profiles.push(json!({
            "profile_id": p.profile_id,
            "name": p.name,
            "description": p.description,
            "mode": p.mode.as_str().to_uppercase(),
            "created_at": p.created_at,
            "last_used": p.last_used,
            "active": p.profile_id == *active_id,
        }));
    }

    // Include active profile if different from default
    if !seen.contains(active_id) {
        if let Ok(Some(p)) = engine.db.get_profile(active_id) {
            profiles.push(json!({
                "profile_id": p.profile_id,
                "name": p.name,
                "description": p.description,
                "mode": p.mode.as_str().to_uppercase(),
                "created_at": p.created_at,
                "last_used": p.last_used,
                "active": true,
            }));
        }
    }

    Json(json!({
        "profiles": profiles,
        "active_profile": active_id,
        "count": profiles.len(),
    }))
}

#[derive(Deserialize)]
pub struct CreateProfileBody {
    pub profile_id: String,
    pub name: Option<String>,
    pub description: Option<String>,
}

/// Create a new profile.
pub async fn create_profile(
    State(state): State<SharedState>,
    Json(body): Json<CreateProfileBody>,
) -> Json<Value> {
    let engine = state.engine.lock().await;

    // Check if profile already exists
    if let Ok(Some(_)) = engine.db.get_profile(&body.profile_id) {
        return Json(json!({
            "error": "already_exists",
            "message": format!("Profile '{}' already exists", body.profile_id),
        }));
    }

    let profile = Profile {
        profile_id: body.profile_id.clone(),
        name: body.name.unwrap_or_else(|| body.profile_id.clone()),
        description: body.description.unwrap_or_default(),
        personality: String::new(),
        mode: engine.config.mode,
        created_at: now_iso(),
        last_used: None,
        config: Default::default(),
    };

    match engine.db.store_profile(&profile) {
        Ok(()) => Json(json!({
            "created": true,
            "profile_id": profile.profile_id,
            "name": profile.name,
        })),
        Err(e) => Json(json!({ "error": e.to_string() })),
    }
}

#[derive(Deserialize)]
pub struct SwitchProfileBody {
    pub profile_id: String,
}

/// Switch the active profile.
pub async fn switch_profile(
    State(state): State<SharedState>,
    Json(body): Json<SwitchProfileBody>,
) -> Json<Value> {
    let mut engine = state.engine.lock().await;

    // Save the new active profile to config
    let mut config = match SLMConfig::load(None) {
        Ok(c) => c,
        Err(e) => return Json(json!({ "error": format!("Failed to load config: {}", e) })),
    };

    let old_profile = engine.profile_id.clone();
    config.active_profile = body.profile_id.clone();

    if let Err(e) = config.save(None) {
        return Json(json!({ "error": format!("Failed to save config: {}", e) }));
    }

    engine.profile_id = body.profile_id.clone();

    Json(json!({
        "switched": true,
        "previous_profile": old_profile,
        "active_profile": body.profile_id,
    }))
}

/// Delete a profile by ID.
pub async fn delete_profile(
    State(state): State<SharedState>,
    Path(profile_id): Path<String>,
) -> Json<Value> {
    if profile_id == "default" {
        return Json(json!({
            "error": "cannot_delete_default",
            "message": "Cannot delete the default profile",
        }));
    }

    let engine = state.engine.lock().await;

    if engine.profile_id == profile_id {
        return Json(json!({
            "error": "cannot_delete_active",
            "message": "Cannot delete the currently active profile. Switch first.",
        }));
    }

    match engine.db.delete_profile(&profile_id) {
        Ok(true) => Json(json!({ "deleted": true, "profile_id": profile_id })),
        Ok(false) => Json(json!({ "error": "not_found", "profile_id": profile_id })),
        Err(e) => Json(json!({ "error": e.to_string() })),
    }
}
