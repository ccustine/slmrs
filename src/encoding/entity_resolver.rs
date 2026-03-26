//! Entity resolution - maps variant mentions to canonical entities.
//!
//! 4-tier strategy:
//!   a) Exact match (case-insensitive)
//!   b) Alias match
//!   c) Fuzzy match via Jaro-Winkler (threshold 0.85)
//!   d) LLM disambiguation (Mode B/C only - TODO)

use once_cell::sync::Lazy;
use regex::Regex;
use std::collections::{HashMap, HashSet};

use crate::models::{CanonicalEntity, EntityAlias, new_id, now_iso};

/// Auto-merge threshold for Jaro-Winkler similarity.
pub const JARO_WINKLER_AUTO_MERGE: f64 = 0.85;

/// Below this, never merge even with LLM confirmation.
pub const JARO_WINKLER_LLM_FLOOR: f64 = 0.70;

static PRONOUNS: Lazy<HashSet<&'static str>> = Lazy::new(|| {
    [
        "he", "she", "they", "him", "her", "them", "his", "hers", "their",
        "himself", "herself", "themselves", "it", "its", "i", "me", "my",
        "we", "us", "our", "you", "your",
    ].into_iter().collect()
});

const ORG_MARKERS: &[&str] = &[
    "Inc", "Corp", "LLC", "Ltd", "University", "Hospital", "Bank",
    "Foundation", "Institute", "Company", "Group", "Agency",
];

const PLACE_MARKERS: &[&str] = &[
    "City", "State", "County", "Island", "River", "Mountain",
    "Lake", "Park", "Street", "Avenue", "Road", "District",
];

const EVENT_MARKERS: &[&str] = &[
    "Festival", "Conference", "Summit", "Workshop", "Meeting",
    "Election", "War", "Match", "Game", "Concert", "Wedding",
];

static PERSON_RE: Lazy<Regex> = Lazy::new(|| {
    Regex::new(r"^[A-Z][a-z]+( [A-Z][a-z]+)?$").unwrap()
});

/// Heuristic entity type classification from name string.
pub fn guess_entity_type(name: &str) -> &'static str {
    if ORG_MARKERS.iter().any(|m| name.contains(m)) {
        return "organization";
    }
    if PLACE_MARKERS.iter().any(|m| name.contains(m)) {
        return "place";
    }
    if EVENT_MARKERS.iter().any(|m| name.contains(m)) {
        return "event";
    }
    if PERSON_RE.is_match(name) {
        return "person";
    }
    "concept"
}

/// In-memory entity resolver for Mode A (no database dependency).
///
/// Tracks canonical entities and aliases in memory. Suitable for
/// single-session encoding where the DB isn't needed during resolution.
#[derive(Debug)]
pub struct EntityResolver {
    /// entity_id -> CanonicalEntity
    entities: HashMap<String, CanonicalEntity>,
    /// lowercase name -> entity_id (canonical name index)
    name_index: HashMap<String, String>,
    /// lowercase alias -> entity_id
    alias_index: HashMap<String, String>,
    /// entity_id -> list of aliases
    aliases: HashMap<String, Vec<EntityAlias>>,
    /// Jaro-Winkler threshold for auto-merge
    threshold: f64,
}

impl EntityResolver {
    pub fn new(threshold: f64) -> Self {
        Self {
            entities: HashMap::new(),
            name_index: HashMap::new(),
            alias_index: HashMap::new(),
            aliases: HashMap::new(),
            threshold,
        }
    }

    /// Resolve raw entity mentions to canonical entity IDs.
    ///
    /// Returns mapping: raw_name -> canonical entity_id.
    pub fn resolve(&mut self, raw_entities: &[String]) -> HashMap<String, String> {
        let mut resolution = HashMap::new();

        for raw in raw_entities {
            let name = raw.trim();
            if name.is_empty() || PRONOUNS.contains(name.to_lowercase().as_str()) {
                continue;
            }

            // Tier a: exact match on canonical_name
            if let Some(entity_id) = self.name_index.get(&name.to_lowercase()) {
                resolution.insert(raw.clone(), entity_id.clone());
                continue;
            }

            // Tier b: alias match
            if let Some(entity_id) = self.alias_index.get(&name.to_lowercase()) {
                resolution.insert(raw.clone(), entity_id.clone());
                continue;
            }

            // Tier c: fuzzy match via Jaro-Winkler
            if let Some((entity_id, score)) = self.fuzzy_match(name) {
                if score >= self.threshold {
                    resolution.insert(raw.clone(), entity_id.clone());
                    self.add_alias(&entity_id, name, score, "jaro_winkler");
                    continue;
                }
            }

            // Tier d: LLM disambiguation - TODO for Mode B/C

            // No match - create new entity
            let entity_id = self.create_entity(name, None);
            resolution.insert(raw.clone(), entity_id);
        }

        resolution
    }

    /// Pre-create canonical entities for conversation speakers.
    pub fn create_speaker_entities(&mut self, speaker_a: &str, speaker_b: &str) {
        for speaker in [speaker_a, speaker_b] {
            let name = speaker.trim();
            if name.is_empty() || PRONOUNS.contains(name.to_lowercase().as_str()) {
                continue;
            }
            if !self.name_index.contains_key(&name.to_lowercase()) {
                self.create_entity(name, Some("person"));
            }
        }
    }

    /// Get all resolved canonical entities.
    pub fn entities(&self) -> &HashMap<String, CanonicalEntity> {
        &self.entities
    }

    /// Get all aliases.
    pub fn all_aliases(&self) -> &HashMap<String, Vec<EntityAlias>> {
        &self.aliases
    }

    fn create_entity(&mut self, name: &str, entity_type: Option<&str>) -> String {
        let etype = entity_type.unwrap_or_else(|| guess_entity_type(name));
        let now = now_iso();
        let entity = CanonicalEntity {
            entity_id: new_id(),
            profile_id: "default".into(),
            canonical_name: name.to_string(),
            entity_type: etype.to_string(),
            first_seen: now.clone(),
            last_seen: now,
            fact_count: 0,
        };
        let entity_id = entity.entity_id.clone();
        self.name_index.insert(name.to_lowercase(), entity_id.clone());
        self.entities.insert(entity_id.clone(), entity);
        // Add self-alias
        self.add_alias(&entity_id, name, 1.0, "canonical");
        entity_id
    }

    fn add_alias(&mut self, entity_id: &str, alias_text: &str, confidence: f64, source: &str) {
        let key = alias_text.to_lowercase();
        if self.alias_index.contains_key(&key) {
            return;
        }
        self.alias_index.insert(key, entity_id.to_string());
        let alias = EntityAlias {
            alias_id: new_id(),
            entity_id: entity_id.to_string(),
            alias: alias_text.to_string(),
            confidence,
            source: source.to_string(),
        };
        self.aliases.entry(entity_id.to_string()).or_default().push(alias);
    }

    fn fuzzy_match(&self, name: &str) -> Option<(String, f64)> {
        let name_lower = name.to_lowercase();
        let mut best_id: Option<String> = None;
        let mut best_score: f64 = 0.0;

        // Check canonical names
        for (entity_id, entity) in &self.entities {
            let score = strsim::jaro_winkler(&name_lower, &entity.canonical_name.to_lowercase());
            if score > best_score {
                best_score = score;
                best_id = Some(entity_id.clone());
            }
        }

        // Check aliases
        for alias_list in self.aliases.values() {
            for alias in alias_list {
                let score = strsim::jaro_winkler(&name_lower, &alias.alias.to_lowercase());
                if score > best_score {
                    best_score = score;
                    best_id = Some(alias.entity_id.clone());
                }
            }
        }

        best_id.map(|id| (id, best_score))
    }
}

impl Default for EntityResolver {
    fn default() -> Self {
        Self::new(JARO_WINKLER_AUTO_MERGE)
    }
}
