//! TUI integration tests that exercise real database operations.
//!
//! Each test creates a fresh temporary database, inserts test data,
//! builds a MemoryEngine, and drives the TUI views against it.

use std::path::PathBuf;

use ratatui::backend::TestBackend;
use ratatui::buffer::Buffer;
use ratatui::Terminal;

use slmrs::config::SLMConfig;
use slmrs::engine::MemoryEngine;
use slmrs::models::*;
use slmrs::storage::database::DatabaseManager;
use slmrs::tui::views::recall::RecallView;
use slmrs::tui::views::recent::RecentView;
use slmrs::tui::views::triage::TriageView;

/// Helper: search the buffer for a substring in any row.
fn buffer_contains(buf: &Buffer, text: &str) -> bool {
    let area = buf.area;
    for y in area.y..area.y + area.height {
        let mut row = String::new();
        for x in area.x..area.x + area.width {
            row.push(buf[(x, y)].symbol().chars().next().unwrap_or(' '));
        }
        if row.contains(text) {
            return true;
        }
    }
    false
}

/// Create a temp database path that is unique per test.
fn temp_db_path(test_name: &str) -> PathBuf {
    let dir = std::env::temp_dir().join("slmrs_tui_tests");
    std::fs::create_dir_all(&dir).unwrap();
    dir.join(format!("{}-{}.db", test_name, std::process::id()))
}

/// Create a MemoryEngine with a fresh temp database.
fn test_engine(test_name: &str) -> (MemoryEngine, PathBuf) {
    let db_path = temp_db_path(test_name);
    // Remove if leftover from a previous run
    let _ = std::fs::remove_file(&db_path);
    let _ = std::fs::remove_file(db_path.with_extension("db-wal"));
    let _ = std::fs::remove_file(db_path.with_extension("db-shm"));

    let mut config = SLMConfig::default();
    config.db_path = Some(db_path.clone());
    config.active_profile = "test".to_string();

    let engine = MemoryEngine::initialize(config).unwrap();

    // Create the test profile (FK requirement: memories -> profiles)
    let profile = Profile {
        profile_id: "test".to_string(),
        name: "Test Profile".to_string(),
        description: "Test profile for TUI tests".to_string(),
        personality: String::new(),
        mode: Mode::A,
        created_at: now_iso(),
        last_used: Some(now_iso()),
        config: std::collections::HashMap::new(),
    };
    engine.db.store_profile(&profile).unwrap();

    (engine, db_path)
}

/// Insert test facts directly into the database.
/// Creates a parent MemoryRecord for each fact (FK constraint).
fn insert_test_facts(db: &DatabaseManager, profile_id: &str, facts: &[(&str, FactType)]) {
    for (content, fact_type) in facts {
        let memory_id = new_id();

        // Insert parent memory record (FK requirement)
        let record = MemoryRecord {
            memory_id: memory_id.clone(),
            profile_id: profile_id.to_string(),
            content: content.to_string(),
            session_id: "s-test".to_string(),
            speaker: "user".to_string(),
            role: "user".to_string(),
            session_date: Some(now_iso()),
            created_at: now_iso(),
            metadata: std::collections::HashMap::new(),
        };
        db.store_memory(&record).unwrap();

        let fact = AtomicFact {
            fact_id: new_id(),
            memory_id,
            profile_id: profile_id.to_string(),
            content: content.to_string(),
            fact_type: *fact_type,
            entities: vec![],
            canonical_entities: vec![],
            observation_date: None,
            referenced_date: None,
            interval_start: None,
            interval_end: None,
            confidence: 0.85,
            importance: 0.7,
            evidence_count: 1,
            access_count: 0,
            source_turn_ids: vec![],
            session_id: "s-test".to_string(),
            embedding: None,
            fisher_mean: None,
            fisher_variance: None,
            lifecycle: MemoryLifecycle::Active,
            langevin_position: None,
            emotional_valence: 0.0,
            emotional_arousal: 0.0,
            signal_type: SignalType::Factual,
            created_at: now_iso(),
        };
        db.store_fact(&fact).unwrap();
    }
}

/// Clean up temp database files after test.
fn cleanup_db(db_path: &PathBuf) {
    let _ = std::fs::remove_file(db_path);
    let _ = std::fs::remove_file(db_path.with_extension("db-wal"));
    let _ = std::fs::remove_file(db_path.with_extension("db-shm"));
}

// ─── Recent View + Real DB ──────────────────────────────────────

#[test]
fn test_recent_view_loads_from_database() {
    let (engine, db_path) = test_engine("recent_loads");

    insert_test_facts(&engine.db, &engine.profile_id, &[
        ("slmrs uses ONNX for local embeddings", FactType::Semantic),
        ("Dashboard built with React and D3.js", FactType::Semantic),
        ("Fisher-Rao metric for similarity scoring", FactType::Episodic),
    ]);

    let mut view = RecentView::new();
    view.load(&engine);

    assert_eq!(view.facts.len(), 3, "Should load all 3 facts from DB");
    assert!(view.list_state.selected().is_some(), "Should auto-select first item");

    // Render and verify content appears
    let backend = TestBackend::new(100, 30);
    let mut terminal = Terminal::new(backend).unwrap();
    terminal.draw(|frame| {
        view.render(frame, frame.area());
    }).unwrap();

    let buf = terminal.backend().buffer().clone();
    assert!(buffer_contains(&buf, "ONNX"), "Should render first fact content");
    assert!(buffer_contains(&buf, "React"), "Should render second fact content");

    cleanup_db(&db_path);
}

#[test]
fn test_recent_view_empty_database() {
    let (engine, db_path) = test_engine("recent_empty");

    let mut view = RecentView::new();
    view.load(&engine);

    assert_eq!(view.facts.len(), 0, "Empty DB should yield no facts");
    assert!(view.list_state.selected().is_none(), "Nothing to select");

    cleanup_db(&db_path);
}

#[test]
fn test_recent_view_refresh_picks_up_new_facts() {
    let (engine, db_path) = test_engine("recent_refresh");

    // Load with no data
    let mut view = RecentView::new();
    view.load(&engine);
    assert_eq!(view.facts.len(), 0);

    // Insert a fact after initial load
    insert_test_facts(&engine.db, &engine.profile_id, &[
        ("Newly added memory about Rust", FactType::Semantic),
    ]);

    // Refresh
    view.load(&engine);
    assert_eq!(view.facts.len(), 1, "Refresh should pick up new fact");
    assert!(view.facts[0].content.contains("Rust"));

    cleanup_db(&db_path);
}

#[test]
fn test_recent_view_navigate_and_render_detail() {
    let (engine, db_path) = test_engine("recent_navigate");

    insert_test_facts(&engine.db, &engine.profile_id, &[
        ("First memory about Alpha", FactType::Semantic),
        ("Second memory about Beta", FactType::Episodic),
        ("Third memory about Gamma", FactType::Opinion),
    ]);

    let mut view = RecentView::new();
    view.load(&engine);

    // Navigate to second item
    view.next();
    assert_eq!(view.list_state.selected(), Some(1));

    // Render and check detail pane shows second fact
    let backend = TestBackend::new(100, 30);
    let mut terminal = Terminal::new(backend).unwrap();
    terminal.draw(|frame| {
        view.render(frame, frame.area());
    }).unwrap();

    let buf = terminal.backend().buffer().clone();
    assert!(buffer_contains(&buf, "Beta"), "Detail should show selected fact content");

    cleanup_db(&db_path);
}

// ─── FTS Search via Recent + DB ─────────────────────────────────

#[test]
fn test_fts_search_returns_matching_facts() {
    let (engine, db_path) = test_engine("fts_search");

    insert_test_facts(&engine.db, &engine.profile_id, &[
        ("Rust programming language is fast", FactType::Semantic),
        ("Python is great for prototyping", FactType::Semantic),
        ("Rust ownership model prevents data races", FactType::Semantic),
        ("JavaScript runs in the browser", FactType::Semantic),
    ]);

    // Use the DB's FTS search directly
    let results = engine.db.search_fts("Rust", 10).unwrap();
    assert_eq!(results.len(), 2, "FTS should find 2 facts matching 'Rust'");
    assert!(results.iter().all(|f| f.content.contains("Rust")));

    // Search for something not present
    let results = engine.db.search_fts("Haskell", 10).unwrap();
    assert_eq!(results.len(), 0, "FTS should find nothing for 'Haskell'");

    cleanup_db(&db_path);
}

#[test]
fn test_fts_search_respects_limit() {
    let (engine, db_path) = test_engine("fts_limit");

    insert_test_facts(&engine.db, &engine.profile_id, &[
        ("Rust is systems programming", FactType::Semantic),
        ("Rust has zero-cost abstractions", FactType::Semantic),
        ("Rust memory safety without GC", FactType::Semantic),
        ("Rust async with tokio", FactType::Semantic),
        ("Rust pattern matching", FactType::Semantic),
    ]);

    let results = engine.db.search_fts("Rust", 3).unwrap();
    assert_eq!(results.len(), 3, "FTS should respect limit of 3");

    cleanup_db(&db_path);
}

// ─── Triage View + Real DB ──────────────────────────────────────

#[test]
fn test_triage_loads_facts_from_database() {
    let (engine, db_path) = test_engine("triage_loads");

    insert_test_facts(&engine.db, &engine.profile_id, &[
        ("Triage fact one", FactType::Semantic),
        ("Triage fact two", FactType::Episodic),
    ]);

    let mut view = TriageView::new();
    view.load(&engine);

    assert_eq!(view.facts.len(), 2);
    assert_eq!(view.current, 0);
    assert_eq!(view.completed, 0);

    cleanup_db(&db_path);
}

#[test]
fn test_triage_feedback_writes_to_database() {
    let (engine, db_path) = test_engine("triage_feedback");

    insert_test_facts(&engine.db, &engine.profile_id, &[
        ("Fact to review", FactType::Semantic),
    ]);

    let mut view = TriageView::new();
    view.load(&engine);

    // Mark as relevant
    use ratatui::crossterm::event::KeyCode;
    view.handle_key(KeyCode::Char('r'), &engine);

    // Check that feedback was recorded in the database
    let feedback_count = engine.db.count_feedback(&engine.profile_id).unwrap();
    assert_eq!(feedback_count, 1, "Feedback should be stored in DB");

    // View should have advanced
    assert_eq!(view.completed, 1);

    cleanup_db(&db_path);
}

#[test]
fn test_triage_delete_removes_from_database() {
    let (engine, db_path) = test_engine("triage_delete");

    insert_test_facts(&engine.db, &engine.profile_id, &[
        ("Keep this fact", FactType::Semantic),
        ("Delete this fact", FactType::Semantic),
    ]);

    let mut view = TriageView::new();
    view.load(&engine);

    // Navigate to second fact
    view.advance();
    assert_eq!(view.current, 1);

    // Delete it
    use ratatui::crossterm::event::KeyCode;
    view.handle_key(KeyCode::Char('d'), &engine);

    // Verify removed from view
    assert_eq!(view.facts.len(), 1);
    assert!(view.facts[0].content.contains("Keep"));

    // Verify removed from database
    let db_facts = engine.db.get_facts_by_profile(&engine.profile_id, 50).unwrap();
    assert_eq!(db_facts.len(), 1, "Deleted fact should be gone from DB");
    assert!(db_facts[0].content.contains("Keep"));

    cleanup_db(&db_path);
}

#[test]
fn test_triage_skip_does_not_write_feedback() {
    let (engine, db_path) = test_engine("triage_skip");

    insert_test_facts(&engine.db, &engine.profile_id, &[
        ("Fact to skip", FactType::Semantic),
        ("Next fact", FactType::Semantic),
    ]);

    let mut view = TriageView::new();
    view.load(&engine);

    use ratatui::crossterm::event::KeyCode;
    view.handle_key(KeyCode::Char('s'), &engine);

    let feedback_count = engine.db.count_feedback(&engine.profile_id).unwrap();
    assert_eq!(feedback_count, 0, "Skip should not record feedback");
    assert_eq!(view.current, 1, "Should advance to next");

    cleanup_db(&db_path);
}

#[test]
fn test_triage_full_workflow_renders_correctly() {
    let (engine, db_path) = test_engine("triage_render");

    insert_test_facts(&engine.db, &engine.profile_id, &[
        ("Memory about quantum computing", FactType::Semantic),
        ("Memory about machine learning", FactType::Semantic),
        ("Memory about distributed systems", FactType::Semantic),
    ]);

    let mut view = TriageView::new();
    view.load(&engine);

    let backend = TestBackend::new(100, 30);
    let mut terminal = Terminal::new(backend).unwrap();

    // First render - should show first fact
    terminal.draw(|frame| {
        view.render(frame, frame.area());
    }).unwrap();
    let buf = terminal.backend().buffer().clone();
    assert!(buffer_contains(&buf, "quantum"), "Should show first fact");
    assert!(buffer_contains(&buf, "1 / 3"), "Should show position");
    assert!(buffer_contains(&buf, "0/3"), "Progress should be 0/3");

    // Mark relevant, advance
    use ratatui::crossterm::event::KeyCode;
    view.handle_key(KeyCode::Char('r'), &engine);

    // Re-render - should show second fact
    terminal.draw(|frame| {
        view.render(frame, frame.area());
    }).unwrap();
    let buf = terminal.backend().buffer().clone();
    assert!(buffer_contains(&buf, "machine learning"), "Should show second fact");
    assert!(buffer_contains(&buf, "2 / 3"), "Should show position 2/3");
    assert!(buffer_contains(&buf, "1/3"), "Progress should be 1/3");

    cleanup_db(&db_path);
}

// ─── Recall View + Real DB ──────────────────────────────────────

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn test_recall_executes_query_within_async_runtime() {
    // This test verifies that recall works when called from within a tokio
    // runtime (as happens in the TUI event loop). Previously this panicked
    // with "Cannot start a runtime from within a runtime."
    let (engine, db_path) = test_engine("recall_async");

    insert_test_facts(&engine.db, &engine.profile_id, &[
        ("Rust is great for systems programming", FactType::Semantic),
        ("Python is popular for machine learning", FactType::Semantic),
    ]);

    let mut view = RecallView::new();
    view.query = "Rust systems".to_string();
    view.input_focused = false;

    // Simulate pressing Enter in the recall view to trigger execute_query.
    // This runs inside a tokio runtime (this is a #[tokio::test]),
    // which is exactly the scenario that previously panicked.
    use ratatui::crossterm::event::KeyCode;
    view.input_focused = true;
    view.handle_key(KeyCode::Enter, &engine);

    // The query should have executed without panicking.
    // Results may or may not match (no embeddings for semantic search),
    // but the point is it didn't panic.
    // FTS fallback should find something since "Rust" is in the content.

    cleanup_db(&db_path);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn test_recall_renders_after_query_in_async_context() {
    let (engine, db_path) = test_engine("recall_render_async");

    insert_test_facts(&engine.db, &engine.profile_id, &[
        ("ONNX runtime provides fast inference", FactType::Semantic),
        ("TensorFlow is a deep learning framework", FactType::Semantic),
    ]);

    let mut view = RecallView::new();
    view.query = "ONNX inference".to_string();
    view.input_focused = true;

    use ratatui::crossterm::event::KeyCode;
    view.handle_key(KeyCode::Enter, &engine);

    // Render the view - should not panic
    let backend = TestBackend::new(100, 30);
    let mut terminal = Terminal::new(backend).unwrap();
    terminal.draw(|frame| {
        view.render(frame, frame.area());
    }).unwrap();

    let buf = terminal.backend().buffer().clone();
    assert!(buffer_contains(&buf, "Recall"), "Should render recall view");

    cleanup_db(&db_path);
}

// ─── Profile Isolation ──────────────────────────────────────────

#[test]
fn test_recent_view_only_shows_current_profile() {
    let (engine, db_path) = test_engine("profile_isolation");

    // Insert facts for "test" profile
    insert_test_facts(&engine.db, "test", &[
        ("Fact for test profile", FactType::Semantic),
    ]);

    // Create and insert facts for a different profile
    let other = Profile {
        profile_id: "other_profile".to_string(),
        name: "Other".to_string(),
        description: String::new(),
        personality: String::new(),
        mode: Mode::A,
        created_at: now_iso(),
        last_used: Some(now_iso()),
        config: std::collections::HashMap::new(),
    };
    engine.db.store_profile(&other).unwrap();
    insert_test_facts(&engine.db, "other_profile", &[
        ("Fact for other profile", FactType::Semantic),
        ("Another other profile fact", FactType::Semantic),
    ]);

    let mut view = RecentView::new();
    view.load(&engine); // engine.profile_id is "test"

    assert_eq!(view.facts.len(), 1, "Should only load facts for current profile");
    assert!(view.facts[0].content.contains("test profile"));

    cleanup_db(&db_path);
}
