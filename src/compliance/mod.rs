//! Compliance system - GDPR, EU AI Act, lifecycle management, retention.
//!
//! Python source: compliance/*.py
//!
//! Submodules:
//!   eu_ai_act -> compliance/eu_ai_act.py (EU AI Act verification)
//!   gdpr      -> compliance/gdpr.py (Right to Access/Erasure/Portability)
//!   lifecycle -> compliance/lifecycle.py (ACTIVE->WARM->COLD->ARCHIVED)
//!   retention -> compliance/retention.py (named retention rules)
//!
//! Not yet ported from Python:
//!   compliance/audit.py (tamper-proof audit chain with hash linking)
//!   compliance/abac.py (attribute-based access control)
//!   compliance/scheduler.py (automated compliance task scheduling)

pub mod eu_ai_act;
pub mod gdpr;
pub mod lifecycle;
pub mod retention;
