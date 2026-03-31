//! Learning system - adaptive retrieval weight optimization and ML ranking.
//!
//! Python source: learning/*.py (15 submodules in Python)
//!
//! Submodules:
//!   adaptive            -> learning/adaptive.py (3-phase weight learning)
//!   behavioral          -> learning/behavioral.py (query pattern detection)
//!   behavioral_listener -> learning/behavioral_listener.py (event bus pattern mining)
//!   bootstrap           -> learning/bootstrap.py (synthetic ML training data)
//!   consolidation_worker -> learning/consolidation_worker.py (background maintenance)
//!   cross_project       -> learning/cross_project.py (cross-profile transfer)
//!   engagement          -> learning/engagement.py (engagement tracking + health)
//!   features            -> learning/features.py (20-dim feature extraction for ML)
//!   feedback            -> learning/feedback.py (multi-signal feedback collection)
//!   outcome             -> learning/outcomes.py (success/failure tracking)
//!   project_context     -> learning/project_context.py (filesystem project detection)
//!   ranker              -> learning/ranker.py (3-phase adaptive ranker)
//!   signals             -> learning/signals.py (zero-cost learning signals)
//!   source_quality      -> learning/source_quality.py (beta-binomial Bayesian scoring)
//!   workflows           -> learning/workflows.py (n-gram workflow mining)
//!
//! Not yet ported from Python:
//!   learning/database.py (learning DB methods - integrated into storage/database.rs)

pub mod adaptive;
pub mod behavioral;
pub mod behavioral_listener;
pub mod bootstrap;
pub mod consolidation_worker;
pub mod cross_project;
pub mod engagement;
pub mod feedback;
pub mod features;
pub mod outcome;
pub mod project_context;
pub mod ranker;
pub mod signals;
pub mod source_quality;
pub mod workflows;
