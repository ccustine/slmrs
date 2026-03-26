// Stub - see task #1 for full implementation

use std::collections::HashMap;

#[derive(Debug, Default)]
pub struct EntityResolver {
    _threshold: f64,
}

impl EntityResolver {
    pub fn new(threshold: f64) -> Self {
        Self { _threshold: threshold }
    }

    pub fn create_speaker_entities(&mut self, _speaker_a: &str, _speaker_b: &str) {}

    pub fn resolve(&self, _entities: &[String]) -> HashMap<String, String> {
        HashMap::new()
    }
}
