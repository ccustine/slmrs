// Stub - see task #1 for full implementation

use crate::models::AtomicFact;

pub struct TemporalParser;

impl TemporalParser {
    pub fn new(_session_date: Option<&str>) -> Self {
        Self
    }

    pub fn enrich_fact(&self, _fact: &mut AtomicFact, _session_date: Option<&str>) {}
}
