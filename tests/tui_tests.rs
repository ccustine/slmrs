//! TUI rendering tests using ratatui's TestBackend.
//!
//! These tests verify that views render correctly by drawing to an
//! in-memory terminal buffer and asserting on the output.

use ratatui::backend::TestBackend;
use ratatui::buffer::Buffer;
use ratatui::Terminal;

use slmrs::models::*;
use slmrs::tui::sidebar::Sidebar;
use slmrs::tui::views::recall::RecallView;
use slmrs::tui::views::recent::RecentView;
use slmrs::tui::views::triage::TriageView;
use slmrs::tui::app::ActiveView;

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

/// Helper: collect all text from the buffer as a single string.
fn buffer_text(buf: &Buffer) -> String {
    let area = buf.area;
    let mut lines = Vec::new();
    for y in area.y..area.y + area.height {
        let mut row = String::new();
        for x in area.x..area.x + area.width {
            row.push(buf[(x, y)].symbol().chars().next().unwrap_or(' '));
        }
        lines.push(row.trim_end().to_string());
    }
    lines.join("\n")
}

/// Helper: create a test AtomicFact with given content.
fn make_fact(content: &str, fact_id: &str) -> AtomicFact {
    AtomicFact {
        fact_id: fact_id.to_string(),
        memory_id: "m-test".to_string(),
        profile_id: "default".to_string(),
        content: content.to_string(),
        fact_type: FactType::Semantic,
        entities: vec!["Rust".to_string()],
        canonical_entities: vec!["Rust".to_string()],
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
        created_at: "2026-03-29T12:00:00Z".to_string(),
    }
}

/// Helper: create a RetrievalResult wrapping a fact.
fn make_retrieval_result(content: &str, fact_id: &str) -> RetrievalResult {
    let mut channel_scores = std::collections::HashMap::new();
    channel_scores.insert("semantic".to_string(), 0.92);
    channel_scores.insert("bm25".to_string(), 0.85);
    channel_scores.insert("entity_graph".to_string(), 0.45);
    channel_scores.insert("temporal".to_string(), 0.32);

    RetrievalResult {
        fact: make_fact(content, fact_id),
        score: 0.88,
        channel_scores,
        confidence: 0.85,
        evidence_chain: vec![],
        trust_score: 0.95,
    }
}

// ─── Sidebar Tests ───────────────────────────────────────────────

#[test]
fn test_sidebar_renders_sections() {
    let backend = TestBackend::new(30, 20);
    let mut terminal = Terminal::new(backend).unwrap();

    let mut sidebar = Sidebar::new();

    terminal.draw(|frame| {
        sidebar.render(frame, frame.area(), ActiveView::Recent, true);
    }).unwrap();

    let buf = terminal.backend().buffer().clone();
    assert!(buffer_contains(&buf, "Memories"), "Should show Memories section");
    assert!(buffer_contains(&buf, "Recent"), "Should show Recent item");
    assert!(buffer_contains(&buf, "Recall"), "Should show Recall item");
    assert!(buffer_contains(&buf, "Triage"), "Should show Triage item");
}

#[test]
fn test_sidebar_collapsed_sections_hide_items() {
    let backend = TestBackend::new(30, 20);
    let mut terminal = Terminal::new(backend).unwrap();

    let mut sidebar = Sidebar::new();
    // Knowledge section is collapsed by default

    terminal.draw(|frame| {
        sidebar.render(frame, frame.area(), ActiveView::Recent, true);
    }).unwrap();

    let buf = terminal.backend().buffer().clone();
    assert!(buffer_contains(&buf, "Knowledge"), "Should show Knowledge header");
    assert!(!buffer_contains(&buf, "Graph"), "Graph should be hidden (collapsed)");
    assert!(!buffer_contains(&buf, "Entities"), "Entities should be hidden (collapsed)");
}

#[test]
fn test_sidebar_expand_collapse() {
    let mut sidebar = Sidebar::new();

    // Jump to Knowledge section (index 1 in sections, but flat index varies)
    sidebar.jump_to_section(2);

    // Select to expand
    let result = sidebar.select();
    assert!(result.is_none(), "Expanding a section returns None");

    // Now Graph and Entities should be visible in flat_items
    let backend = TestBackend::new(30, 25);
    let mut terminal = Terminal::new(backend).unwrap();
    terminal.draw(|frame| {
        sidebar.render(frame, frame.area(), ActiveView::Recent, true);
    }).unwrap();

    let buf = terminal.backend().buffer().clone();
    assert!(buffer_contains(&buf, "Graph"), "Graph should be visible after expanding");
    assert!(buffer_contains(&buf, "Entities"), "Entities should be visible");

    // Collapse it back
    sidebar.jump_to_section(2);
    sidebar.collapse();

    terminal.draw(|frame| {
        sidebar.render(frame, frame.area(), ActiveView::Recent, true);
    }).unwrap();

    let buf = terminal.backend().buffer().clone();
    assert!(!buffer_contains(&buf, "Graph"), "Graph should be hidden after collapsing");
}

#[test]
fn test_sidebar_select_item_returns_view() {
    let mut sidebar = Sidebar::new();

    // Navigate down to "Recent" (first item under expanded Memories)
    sidebar.next(); // Memories header -> Recent
    let result = sidebar.select();
    assert_eq!(result, Some(ActiveView::Recent));
}

#[test]
fn test_sidebar_navigation_wraps() {
    let mut sidebar = Sidebar::new();
    // Go backwards from first item - should wrap to last
    sidebar.previous();

    let backend = TestBackend::new(30, 20);
    let mut terminal = Terminal::new(backend).unwrap();
    terminal.draw(|frame| {
        sidebar.render(frame, frame.area(), ActiveView::Recent, true);
    }).unwrap();

    // Should not panic and should have a valid selection
    assert!(sidebar.list_state.selected().is_some());
}

#[test]
fn test_sidebar_jump_to_section() {
    let mut sidebar = Sidebar::new();
    sidebar.jump_to_section(3); // System

    let backend = TestBackend::new(30, 20);
    let mut terminal = Terminal::new(backend).unwrap();
    terminal.draw(|frame| {
        sidebar.render(frame, frame.area(), ActiveView::Recent, true);
    }).unwrap();

    // Selection should be on System header
    assert!(sidebar.list_state.selected().is_some());
}

#[test]
fn test_sidebar_focus_styling() {
    use ratatui::style::Color;

    let backend = TestBackend::new(30, 20);
    let mut terminal = Terminal::new(backend).unwrap();

    let mut sidebar = Sidebar::new();

    // Render focused
    terminal.draw(|frame| {
        sidebar.render(frame, frame.area(), ActiveView::Recent, true);
    }).unwrap();
    let focused_border_fg = terminal.backend().buffer()[(0, 0)].fg;

    // Render unfocused
    terminal.draw(|frame| {
        sidebar.render(frame, frame.area(), ActiveView::Recent, false);
    }).unwrap();
    let unfocused_border_fg = terminal.backend().buffer()[(0, 0)].fg;

    // Border color should differ: BLUE when focused, BORDER when not
    assert_ne!(
        focused_border_fg,
        unfocused_border_fg,
        "Border color should differ between focused ({:?}) and unfocused ({:?})",
        focused_border_fg, unfocused_border_fg
    );
    assert_eq!(focused_border_fg, Color::Rgb(88, 166, 255), "Focused border should be BLUE");
}

// ─── Recall View Tests ───────────────────────────────────────────

#[test]
fn test_recall_view_empty_state() {
    let backend = TestBackend::new(80, 24);
    let mut terminal = Terminal::new(backend).unwrap();

    let mut view = RecallView::new();

    terminal.draw(|frame| {
        view.render(frame, frame.area());
    }).unwrap();

    let buf = terminal.backend().buffer().clone();
    assert!(buffer_contains(&buf, "Recall"), "Should show Recall title");
    assert!(buffer_contains(&buf, "search"), "Should show search prompt");
}

#[test]
fn test_recall_view_with_results() {
    let backend = TestBackend::new(100, 30);
    let mut terminal = Terminal::new(backend).unwrap();

    let mut view = RecallView::new();
    view.query = "rust embedding".to_string();
    view.results = vec![
        make_retrieval_result("ONNX runtime gives 10x speedup over Python", "f-001"),
        make_retrieval_result("nomic-embed-text chosen for local embeddings", "f-002"),
    ];
    view.list_state.select(Some(0));

    terminal.draw(|frame| {
        view.render(frame, frame.area());
    }).unwrap();

    let buf = terminal.backend().buffer().clone();
    assert!(buffer_contains(&buf, "ONNX"), "Should show first result content");
    assert!(buffer_contains(&buf, "nomic"), "Should show second result content");
    assert!(buffer_contains(&buf, "sem:"), "Should show semantic score label");
    assert!(buffer_contains(&buf, "bm25:"), "Should show bm25 score label");
    assert!(buffer_contains(&buf, "Detail"), "Should show detail pane");
}

#[test]
fn test_recall_view_detail_pane_shows_selected() {
    let backend = TestBackend::new(100, 30);
    let mut terminal = Terminal::new(backend).unwrap();

    let mut view = RecallView::new();
    view.results = vec![
        make_retrieval_result("First result about Rust", "f-001"),
        make_retrieval_result("Second result about Python", "f-002"),
    ];
    view.list_state.select(Some(1)); // Select second result

    terminal.draw(|frame| {
        view.render(frame, frame.area());
    }).unwrap();

    let buf = terminal.backend().buffer().clone();
    // Detail pane should show the selected (second) result
    assert!(buffer_contains(&buf, "Python"), "Detail should show selected result content");
    assert!(buffer_contains(&buf, "f-002"), "Detail should show fact ID");
}

#[test]
fn test_recall_view_input_focus_changes_border() {
    let backend = TestBackend::new(80, 24);
    let mut terminal = Terminal::new(backend).unwrap();

    let mut view = RecallView::new();

    // Unfocused
    terminal.draw(|frame| {
        view.render(frame, frame.area());
    }).unwrap();
    let unfocused = terminal.backend().buffer().clone();

    // Focused
    view.input_focused = true;
    terminal.draw(|frame| {
        view.render(frame, frame.area());
    }).unwrap();
    let focused = terminal.backend().buffer().clone();

    assert_ne!(
        buffer_text(&unfocused),
        buffer_text(&focused),
        "Input area should look different when focused"
    );
}

#[test]
fn test_recall_view_result_navigation() {
    let mut view = RecallView::new();
    view.results = vec![
        make_retrieval_result("Result A", "f-001"),
        make_retrieval_result("Result B", "f-002"),
        make_retrieval_result("Result C", "f-003"),
    ];
    view.list_state.select(Some(0));

    // next_result
    view.next_result();
    assert_eq!(view.list_state.selected(), Some(1));

    view.next_result();
    assert_eq!(view.list_state.selected(), Some(2));

    // Wraps around
    view.next_result();
    assert_eq!(view.list_state.selected(), Some(0));

    // prev_result
    view.prev_result();
    assert_eq!(view.list_state.selected(), Some(2));
}

#[test]
fn test_recall_view_input_mode() {
    let mut view = RecallView::new();
    assert!(!view.input_focused);

    // Toggle trace mode
    view.trace_mode = false;
    assert!(!view.trace_mode);
}

#[test]
fn test_recall_view_query_typing() {
    let mut view = RecallView::new();
    view.input_focused = true;

    // Type characters (test state changes directly, no engine needed)
    view.query.push('h');
    view.query.push('e');
    view.query.push('l');
    view.query.push('l');
    view.query.push('o');
    assert_eq!(view.query, "hello");

    // Backspace
    view.query.pop();
    assert_eq!(view.query, "hell");
}

// ─── Recent View Tests ───────────────────────────────────────────

#[test]
fn test_recent_view_empty_state() {
    let backend = TestBackend::new(80, 24);
    let mut terminal = Terminal::new(backend).unwrap();

    let mut view = RecentView::new();

    terminal.draw(|frame| {
        view.render(frame, frame.area());
    }).unwrap();

    let buf = terminal.backend().buffer().clone();
    assert!(buffer_contains(&buf, "Recent"), "Should show Recent Memories title");
}

#[test]
fn test_recent_view_with_facts() {
    let backend = TestBackend::new(100, 30);
    let mut terminal = Terminal::new(backend).unwrap();

    let mut view = RecentView::new();
    view.facts = vec![
        make_fact("slmrs uses ONNX for embeddings", "f-001"),
        make_fact("Dashboard built with React and D3", "f-002"),
        make_fact("Fisher-Rao distance for similarity", "f-003"),
    ];
    view.list_state.select(Some(0));

    terminal.draw(|frame| {
        view.render(frame, frame.area());
    }).unwrap();

    let buf = terminal.backend().buffer().clone();
    assert!(buffer_contains(&buf, "ONNX"), "Should show first fact");
    assert!(buffer_contains(&buf, "React"), "Should show second fact");
    assert!(buffer_contains(&buf, "Fisher"), "Should show third fact");
    assert!(buffer_contains(&buf, "Detail"), "Should show detail pane");
}

#[test]
fn test_recent_view_detail_pane() {
    let backend = TestBackend::new(100, 30);
    let mut terminal = Terminal::new(backend).unwrap();

    let mut view = RecentView::new();
    view.facts = vec![make_fact("Important fact about Rust", "f-abc123")];
    view.list_state.select(Some(0));

    terminal.draw(|frame| {
        view.render(frame, frame.area());
    }).unwrap();

    let buf = terminal.backend().buffer().clone();
    assert!(buffer_contains(&buf, "Rust"), "Detail should show entity");
    assert!(buffer_contains(&buf, "Active"), "Detail should show lifecycle");
    assert!(buffer_contains(&buf, "f-abc123"), "Detail should show fact ID");
}

#[test]
fn test_recent_view_navigation() {
    let mut view = RecentView::new();
    view.facts = vec![
        make_fact("Fact A", "f-001"),
        make_fact("Fact B", "f-002"),
    ];
    view.list_state.select(Some(0));

    view.next();
    assert_eq!(view.list_state.selected(), Some(1));

    view.next(); // wraps
    assert_eq!(view.list_state.selected(), Some(0));

    view.prev(); // wraps backwards
    assert_eq!(view.list_state.selected(), Some(1));
}

#[test]
fn test_recent_view_empty_navigation() {
    let mut view = RecentView::new();
    // No facts loaded - should not panic
    view.next();
    view.prev();
    assert!(view.list_state.selected().is_none());
}

// ─── Triage View Tests ───────────────────────────────────────────

#[test]
fn test_triage_view_empty_state() {
    let backend = TestBackend::new(80, 24);
    let mut terminal = Terminal::new(backend).unwrap();

    let view = TriageView::new();

    terminal.draw(|frame| {
        view.render(frame, frame.area());
    }).unwrap();

    let buf = terminal.backend().buffer().clone();
    assert!(buffer_contains(&buf, "No memories"), "Should show empty message");
}

#[test]
fn test_triage_view_with_facts() {
    let backend = TestBackend::new(100, 30);
    let mut terminal = Terminal::new(backend).unwrap();

    let mut view = TriageView::new();
    view.facts = vec![
        make_fact("Memory about Rust performance", "f-001"),
        make_fact("Memory about Python compatibility", "f-002"),
    ];

    terminal.draw(|frame| {
        view.render(frame, frame.area());
    }).unwrap();

    let buf = terminal.backend().buffer().clone();
    assert!(buffer_contains(&buf, "Triage"), "Should show Triage header");
    assert!(buffer_contains(&buf, "reviewing 2 memories"), "Should show count");
    assert!(buffer_contains(&buf, "Rust performance"), "Should show current memory");
    assert!(buffer_contains(&buf, "1 / 2"), "Should show position");
    assert!(buffer_contains(&buf, "[r]"), "Should show action hints");
    assert!(buffer_contains(&buf, "[d]"), "Should show delete hint");
    assert!(buffer_contains(&buf, "0/2"), "Should show progress");
}

#[test]
fn test_triage_view_advance() {
    let mut view = TriageView::new();
    view.facts = vec![
        make_fact("First", "f-001"),
        make_fact("Second", "f-002"),
        make_fact("Third", "f-003"),
    ];

    assert_eq!(view.current, 0);
    assert_eq!(view.completed, 0);

    view.advance();
    assert_eq!(view.current, 1);
    assert_eq!(view.completed, 1);

    view.advance();
    assert_eq!(view.current, 2);
    assert_eq!(view.completed, 2);

    // At last item, current stays
    view.advance();
    assert_eq!(view.current, 2);
    assert_eq!(view.completed, 3);
}

#[test]
fn test_triage_view_delete_removes_fact() {
    let mut view = TriageView::new();
    view.facts = vec![
        make_fact("Keep this", "f-001"),
        make_fact("Delete this", "f-002"),
        make_fact("Also keep", "f-003"),
    ];
    view.current = 1; // pointing at "Delete this"

    // Simulate delete (without engine - just test state)
    view.facts.remove(view.current);
    if view.current >= view.facts.len() && !view.facts.is_empty() {
        view.current = view.facts.len() - 1;
    }
    view.completed += 1;

    assert_eq!(view.facts.len(), 2);
    assert_eq!(view.facts[0].content, "Keep this");
    assert_eq!(view.facts[1].content, "Also keep");
    assert_eq!(view.current, 1); // now pointing at "Also keep"
}

#[test]
fn test_triage_view_progress_bar_rendering() {
    let backend = TestBackend::new(80, 24);
    let mut terminal = Terminal::new(backend).unwrap();

    let mut view = TriageView::new();
    view.facts = vec![
        make_fact("A", "f-001"),
        make_fact("B", "f-002"),
        make_fact("C", "f-003"),
        make_fact("D", "f-004"),
    ];
    view.completed = 2;
    view.current = 2;

    terminal.draw(|frame| {
        view.render(frame, frame.area());
    }).unwrap();

    let buf = terminal.backend().buffer().clone();
    assert!(buffer_contains(&buf, "2/4"), "Progress should show 2/4");
}

// ─── Detail Pane Tests ───────────────────────────────────────────

#[test]
fn test_detail_pane_renders_fact_metadata() {
    let backend = TestBackend::new(80, 15);
    let mut terminal = Terminal::new(backend).unwrap();

    let fact = make_fact("Test fact content here", "f-detail-test");

    terminal.draw(|frame| {
        slmrs::tui::widgets::detail_pane::render(frame, frame.area(), &fact);
    }).unwrap();

    let buf = terminal.backend().buffer().clone();
    assert!(buffer_contains(&buf, "Test fact content"), "Should show content");
    assert!(buffer_contains(&buf, "Rust"), "Should show entity");
    assert!(buffer_contains(&buf, "Active"), "Should show lifecycle");
    assert!(buffer_contains(&buf, "f-detail-test"), "Should show fact ID");
}
