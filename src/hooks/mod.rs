//! Hooks system - auto-invoke, auto-capture, rules engine.
//!
//! Python source: hooks/*.py
//!
//! Submodules:
//!   auto_invoker -> hooks/auto_invoker.py (multi-signal auto-recall)
//!
//! Not yet ported from Python:
//!   hooks/auto_capture.py (content classification for auto-capture)
//!   hooks/rules_engine.py (user-defined triggers)

pub mod auto_invoker;
