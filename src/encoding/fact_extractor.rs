// Stub - see task #1 for full implementation

use crate::config::EncodingConfig;
use crate::models::AtomicFact;

pub struct FactExtractor {
    _config: EncodingConfig,
}

impl FactExtractor {
    pub fn new(config: EncodingConfig) -> Self {
        Self { _config: config }
    }

    pub fn extract_facts(
        &self,
        _turns: &[String],
        _session_id: &str,
        _session_date: Option<&str>,
    ) -> Vec<AtomicFact> {
        Vec::new()
    }
}
