//! Entity resolution - maps variant mentions to canonical entities.
//!
//! Python source: encoding/entity_resolver.py
//!
//! EntityResolver struct -> class EntityResolver (encoding/entity_resolver.py)
//!
//! 4-tier matching strategy (same as Python):
//!   a) Exact match in canonical_entities (case-insensitive)
//!   b) Alias match in entity_aliases
//!   c) Fuzzy match via Jaro-Winkler (auto-merge threshold 0.85)
//!   d) LLM disambiguation (Mode B/C only) -> _llm_disambiguate() in Python
//!
//! Key methods:
//!   resolve()               -> resolve() - map mentions to canonical IDs
//!   resolve_with_llm()      -> resolve() with LLM for tier d (Mode B/C)
//!   llm_disambiguate()      -> _llm_disambiguate() - batch LLM entity matching
//!   create_speaker_entities() -> create_speaker_entities() - pre-create speaker entities
//!   guess_entity_type()     -> _guess_entity_type() - person/org/place/event/concept
//!
//! Constants match Python:
//!   JARO_WINKLER_AUTO_MERGE = 0.85
//!   JARO_WINKLER_LLM_FLOOR = 0.70

use std::sync::LazyLock;
use regex::Regex;
use std::collections::{HashMap, HashSet};
use tracing::{debug, info, warn};

use crate::llm::LlmBackbone;
use crate::models::{CanonicalEntity, EntityAlias, new_id, now_iso};

/// Auto-merge threshold for Jaro-Winkler similarity.
/// SYNC: must match JARO_WINKLER_AUTO_MERGE in Python encoding/entity_resolver.py
pub const JARO_WINKLER_AUTO_MERGE: f64 = 0.85;

/// Below this, never merge even with LLM confirmation.
pub const JARO_WINKLER_LLM_FLOOR: f64 = 0.70;

static PRONOUNS: LazyLock<HashSet<&'static str>> = LazyLock::new(|| {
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

static PERSON_RE: LazyLock<Regex> = LazyLock::new(|| {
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

            // Tier d: LLM disambiguation handled in resolve_with_llm()

            // No match - create new entity
            let entity_id = self.create_entity(name, None);
            resolution.insert(raw.clone(), entity_id);
        }

        resolution
    }

    /// Resolve raw entity mentions with LLM disambiguation for tier d (Mode B/C).
    ///
    /// Python source: resolve() + _llm_disambiguate() in encoding/entity_resolver.py
    ///
    /// When Jaro-Winkler score is between LLM_FLOOR (0.70) and AUTO_MERGE (0.85),
    /// queues the mention for batch LLM disambiguation instead of creating a new entity.
    pub fn resolve_with_llm(
        &mut self,
        raw_entities: &[String],
        llm: &LlmBackbone,
    ) -> HashMap<String, String> {
        let mut resolution = HashMap::new();
        let mut llm_candidates: Vec<(String, String, f64)> = Vec::new(); // (raw, best_entity_id, score)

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

            // Tier c/d: fuzzy match via Jaro-Winkler
            if let Some((entity_id, score)) = self.fuzzy_match(name) {
                if score >= self.threshold {
                    // Tier c: auto-merge (>= 0.85)
                    resolution.insert(raw.clone(), entity_id.clone());
                    self.add_alias(&entity_id, name, score, "jaro_winkler");
                    continue;
                }
                if score >= JARO_WINKLER_LLM_FLOOR {
                    // Tier d: ambiguous zone (0.70-0.85) - queue for LLM
                    llm_candidates.push((raw.clone(), entity_id, score));
                    continue;
                }
            }

            // No match - create new entity
            let entity_id = self.create_entity(name, None);
            resolution.insert(raw.clone(), entity_id);
        }

        // Batch LLM disambiguation for ambiguous candidates
        if !llm_candidates.is_empty() {
            let raw_names: Vec<String> = llm_candidates.iter().map(|(r, _, _)| r.clone()).collect();
            let llm_resolved = self.llm_disambiguate(&raw_names, llm);

            for (raw, best_entity_id, _score) in &llm_candidates {
                let mut resolved = false;

                if let Some(matched_name) = llm_resolved.get(raw.as_str()) {
                    // LLM confirmed a match to a known entity
                    if let Some(eid) = self.name_index.get(&matched_name.to_lowercase()).cloned() {
                        resolution.insert(raw.clone(), eid.clone());
                        self.add_alias(&eid, raw.trim(), 0.9, "llm");
                        resolved = true;
                    }

                    if !resolved {
                        // LLM matched to best_entity_id's canonical name
                        let canonical = self.entities.get(best_entity_id)
                            .map(|e| e.canonical_name.clone());
                        if let Some(cn) = &canonical {
                            if cn.to_lowercase() == matched_name.to_lowercase() {
                                resolution.insert(raw.clone(), best_entity_id.clone());
                                self.add_alias(best_entity_id, raw.trim(), 0.9, "llm");
                                resolved = true;
                            }
                        }
                    }
                }

                if !resolved {
                    // LLM couldn't resolve or said it's new - create new entity
                    let entity_id = self.create_entity(raw.trim(), None);
                    resolution.insert(raw.clone(), entity_id);
                }
            }
        }

        resolution
    }

    /// Ask LLM whether ambiguous mentions match existing entities.
    ///
    /// Python source: _llm_disambiguate() in encoding/entity_resolver.py (lines 207-260)
    ///
    /// Returns mapping: raw_mention -> canonical_name (if matched).
    fn llm_disambiguate(
        &self,
        raw_names: &[String],
        llm: &LlmBackbone,
    ) -> HashMap<String, String> {
        if raw_names.is_empty() {
            return HashMap::new();
        }

        let known_names: Vec<&str> = self.entities.values()
            .map(|e| e.canonical_name.as_str())
            .collect();

        if known_names.is_empty() {
            return HashMap::new();
        }

        let prompt = format!(
            "Entity resolution task. For each mention, decide if it refers to \
             one of the known entities or is a new entity.\n\n\
             Mentions to resolve: {:?}\n\
             Known entities: {:?}\n\n\
             Respond with ONLY a JSON object mapping each mention to a \
             known entity name if they match, or to itself if it is new.\n\
             Example: {{\"Ms. Smith\": \"Alice Smith\", \"Bob\": \"Bob\"}}",
            raw_names, known_names,
        );

        /// SYNC: must match system prompt in Python encoding/entity_resolver.py
        const SYSTEM: &str = "You are a precise entity resolution system.";

        let rt = match tokio::runtime::Handle::try_current() {
            Ok(h) => h,
            Err(_) => {
                debug!("No tokio runtime for LLM entity disambiguation");
                return HashMap::new();
            }
        };

        let raw = match rt.block_on(llm.generate(&prompt, SYSTEM, Some(0.0), Some(256))) {
            Ok(text) => text,
            Err(e) => {
                warn!("LLM entity disambiguation failed: {e}");
                return HashMap::new();
            }
        };

        // Parse JSON object from response
        static JSON_OBJ_RE: LazyLock<Regex> = LazyLock::new(|| {
            Regex::new(r"(?s)\{.*\}").unwrap()
        });

        let json_str = match JSON_OBJ_RE.find(&raw) {
            Some(m) => m.as_str(),
            None => {
                warn!("No JSON object found in LLM entity disambiguation response");
                return HashMap::new();
            }
        };

        let parsed: HashMap<String, String> = match serde_json::from_str(json_str) {
            Ok(v) => v,
            Err(e) => {
                warn!("JSON parse error in LLM entity disambiguation: {e}");
                return HashMap::new();
            }
        };

        // Filter: only include entries where the LLM mapped to a different known entity
        let mut result = HashMap::new();
        for (mention, canonical) in parsed {
            if mention.to_lowercase() != canonical.to_lowercase() {
                // LLM says this mention maps to a different known entity
                result.insert(mention, canonical);
            }
            // If mention == canonical, LLM says it's new - don't include in resolved
        }

        info!("LLM entity disambiguation: {} of {} mentions resolved", result.len(), raw_names.len());
        result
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_resolve_exact_match() {
        let mut resolver = EntityResolver::default();
        resolver.create_entity("Alice Smith", Some("person"));

        let result = resolver.resolve(&["Alice Smith".to_string()]);
        assert!(result.contains_key("Alice Smith"));
    }

    #[test]
    fn test_resolve_creates_new_entity() {
        let mut resolver = EntityResolver::default();

        let result = resolver.resolve(&["Bob Jones".to_string()]);
        assert!(result.contains_key("Bob Jones"));
        assert_eq!(resolver.entities.len(), 1);
    }

    #[test]
    fn test_resolve_skips_pronouns() {
        let mut resolver = EntityResolver::default();

        let result = resolver.resolve(&["he".to_string(), "she".to_string(), "Alice".to_string()]);
        assert!(!result.contains_key("he"));
        assert!(!result.contains_key("she"));
        assert!(result.contains_key("Alice"));
    }

    #[test]
    fn test_fuzzy_match_auto_merge() {
        let mut resolver = EntityResolver::default();
        resolver.create_entity("Robert Johnson", Some("person"));

        // "Robert Jonson" should fuzzy match (Jaro-Winkler > 0.85)
        let result = resolver.resolve(&["Robert Jonson".to_string()]);
        assert_eq!(resolver.entities.len(), 1); // Should merge, not create new
    }

    #[test]
    fn test_guess_entity_type() {
        assert_eq!(guess_entity_type("Google Inc"), "organization");
        assert_eq!(guess_entity_type("New York City"), "place");
        assert_eq!(guess_entity_type("Music Festival"), "event");
        assert_eq!(guess_entity_type("Alice Smith"), "person");
        assert_eq!(guess_entity_type("kubernetes"), "concept");
    }

    #[test]
    fn test_llm_disambiguate_parse_response() {
        // Test the JSON parsing logic used by llm_disambiguate
        let response = r#"{"Ms. Smith": "Alice Smith", "Bob": "Bob"}"#;
        let parsed: HashMap<String, String> = serde_json::from_str(response).unwrap();

        // Filter: only keep mappings where mention != canonical
        let mut resolved = HashMap::new();
        for (mention, canonical) in parsed {
            if mention.to_lowercase() != canonical.to_lowercase() {
                resolved.insert(mention, canonical);
            }
        }

        assert_eq!(resolved.len(), 1);
        assert_eq!(resolved.get("Ms. Smith").unwrap(), "Alice Smith");
        assert!(!resolved.contains_key("Bob")); // Same name = new entity, not resolved
    }

    #[test]
    fn test_speaker_entities() {
        let mut resolver = EntityResolver::default();
        resolver.create_speaker_entities("Alice", "Bob");

        assert_eq!(resolver.entities.len(), 2);
        assert!(resolver.name_index.contains_key("alice"));
        assert!(resolver.name_index.contains_key("bob"));
    }
}
