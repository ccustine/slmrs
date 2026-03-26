// Stub - see task #1 for full implementation

use crate::models::{AtomicFact, GraphEdge};

pub struct GraphBuilder {
    _profile_id: String,
}

impl GraphBuilder {
    pub fn new(profile_id: &str) -> Self {
        Self { _profile_id: profile_id.to_string() }
    }

    pub fn build_edges(&self, _facts: &[AtomicFact]) -> Vec<GraphEdge> {
        Vec::new()
    }
}
