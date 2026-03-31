//! Learning system - adaptive retrieval weight optimization.
//!
//! Python source: learning/*.py (15 submodules in Python)
//!
//! Submodules:
//!   adaptive   -> learning/adaptive.py (3-phase weight learning)
//!   behavioral -> learning/behavioral.py (query pattern detection)
//!   outcome    -> learning/outcomes.py (success/failure tracking)
//!
//! Not yet ported from Python:
//!   learning/ranker.py (adaptive ranking with learned weights)
//!   learning/feedback.py (feedback collection and analysis)
//!   learning/features.py (feature extraction for ML)
//!   learning/engagement.py (user engagement metrics)
//!   learning/cross_project.py (cross-project pattern learning)
//!   learning/source_quality.py (source credibility scoring)
//!   learning/bootstrap.py, learning/signals.py, learning/workflows.py,
//!   learning/consolidation_worker.py, learning/project_context.py,
//!   learning/behavioral_listener.py, learning/database.py

pub mod adaptive;
pub mod behavioral;
pub mod feedback;
pub mod features;
pub mod outcome;
pub mod signals;
