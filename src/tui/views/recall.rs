//! Recall view - semantic search with 4-channel retrieval.
//! Query input at top, results list with channel scores, detail pane below.

use ratatui::layout::{Constraint, Layout, Rect};
use ratatui::style::{Modifier, Style};
use ratatui::text::{Line, Span};
use ratatui::widgets::{Block, List, ListItem, ListState, Paragraph};

use crate::engine::MemoryEngine;
use crate::models::{new_id, now_iso, FeedbackRecord, RetrievalResult};
use crate::tui::theme;
use crate::tui::widgets::detail_pane;

pub struct RecallView {
    pub query: String,
    pub results: Vec<RetrievalResult>,
    pub list_state: ListState,
    pub input_focused: bool,
    pub trace_mode: bool,
}

impl RecallView {
    pub fn new() -> Self {
        Self {
            query: String::new(),
            results: Vec::new(),
            list_state: ListState::default(),
            input_focused: false,
            trace_mode: false,
        }
    }

    pub fn handle_key(
        &mut self,
        key: ratatui::crossterm::event::KeyCode,
        engine: &MemoryEngine,
    ) {
        use ratatui::crossterm::event::KeyCode;

        if self.input_focused {
            match key {
                KeyCode::Esc => self.input_focused = false,
                KeyCode::Enter => {
                    self.input_focused = false;
                    self.execute_query(engine);
                }
                KeyCode::Char(c) => self.query.push(c),
                KeyCode::Backspace => {
                    self.query.pop();
                }
                _ => {}
            }
            return;
        }

        match key {
            KeyCode::Char('i') => self.input_focused = true,
            KeyCode::Char('j') | KeyCode::Down => self.next_result(),
            KeyCode::Char('k') | KeyCode::Up => self.prev_result(),
            KeyCode::Char('t') => self.trace_mode = !self.trace_mode,
            KeyCode::Char('d') => {
                if let Some(idx) = self.list_state.selected() {
                    if let Some(result) = self.results.get(idx) {
                        let _ = engine.db.delete_fact(&result.fact.fact_id);
                        self.results.remove(idx);
                        if idx >= self.results.len() && !self.results.is_empty() {
                            self.list_state.select(Some(self.results.len() - 1));
                        }
                    }
                }
            }
            KeyCode::Char('f') => {
                // Record "relevant" feedback for selected result
                if let Some(idx) = self.list_state.selected() {
                    if let Some(result) = self.results.get(idx) {
                        let record = FeedbackRecord {
                            feedback_id: new_id(),
                            profile_id: engine.profile_id.clone(),
                            query: self.query.clone(),
                            fact_id: result.fact.fact_id.clone(),
                            feedback_type: "relevant".into(),
                            dwell_time_ms: 0,
                            timestamp: now_iso(),
                        };
                        let _ = engine.db.store_feedback_record(&record);
                    }
                }
            }
            KeyCode::Char('o') => {
                // Report success outcome for selected result
                // NOTE: store_action_outcome is not yet implemented on DatabaseManager,
                // so we create the record but cannot persist it yet.
                if let Some(idx) = self.list_state.selected() {
                    if let Some(result) = self.results.get(idx) {
                        let _outcome = crate::learning::outcome::OutcomeTracker::record_outcome(
                            &engine.profile_id,
                            &self.query,
                            vec![result.fact.fact_id.clone()],
                            crate::learning::outcome::OutcomeType::Success,
                            std::collections::HashMap::new(),
                        );
                        // TODO: persist once engine.db.store_action_outcome() exists
                    }
                }
            }
            KeyCode::Char('y') => {
                // Copy content to clipboard
                if let Some(idx) = self.list_state.selected() {
                    if let Some(result) = self.results.get(idx) {
                        crate::tui::clipboard::copy(&result.fact.content);
                    }
                }
            }
            _ => {}
        }
    }

    fn execute_query(&mut self, engine: &MemoryEngine) {
        if self.query.is_empty() {
            return;
        }

        // block_in_place allows blocking within an async runtime without
        // panicking (unlike block_on which can't nest).
        let result = tokio::task::block_in_place(|| {
            tokio::runtime::Handle::current().block_on(engine.recall(&self.query, 10))
        });

        match result {
            Ok(result) => {
                self.results = result.response.results;
                if !self.results.is_empty() {
                    self.list_state.select(Some(0));
                }
            }
            Err(e) => {
                tracing::error!("Recall error: {}", e);
                self.results.clear();
            }
        }
    }

    pub fn next_result(&mut self) {
        if self.results.is_empty() {
            return;
        }
        let i = self.list_state.selected().unwrap_or(0);
        self.list_state.select(Some((i + 1) % self.results.len()));
    }

    pub fn prev_result(&mut self) {
        if self.results.is_empty() {
            return;
        }
        let i = self.list_state.selected().unwrap_or(0);
        self.list_state
            .select(Some(if i == 0 { self.results.len() - 1 } else { i - 1 }));
    }

    pub fn render(&mut self, frame: &mut ratatui::Frame, area: Rect) {
        let [query_area, results_area, detail_area] = Layout::vertical([
            Constraint::Length(3),
            Constraint::Percentage(40),
            Constraint::Fill(1),
        ])
        .areas(area);

        // Query input
        let input_style = if self.input_focused {
            Style::new().fg(theme::FG_BRIGHT)
        } else {
            Style::new().fg(theme::MUTED)
        };
        let cursor_hint = if self.input_focused { "_ " } else { "" };
        let input_text = if self.query.is_empty() && !self.input_focused {
            "Press 'i' to search...".to_string()
        } else {
            format!("{}{}", self.query, cursor_hint)
        };
        let input = Paragraph::new(input_text).style(input_style).block(
            Block::bordered().title("Recall").border_style(Style::new().fg(
                if self.input_focused {
                    theme::BLUE
                } else {
                    theme::BORDER
                },
            )),
        );
        frame.render_widget(input, query_area);

        // Results list
        let items: Vec<ListItem> = self
            .results
            .iter()
            .enumerate()
            .map(|(i, r)| {
                let semantic = r.channel_scores.get("semantic").copied().unwrap_or(0.0);
                let bm25 = r.channel_scores.get("bm25").copied().unwrap_or(0.0);
                let graph = r.channel_scores.get("entity_graph").copied().unwrap_or(0.0);
                let temporal = r.channel_scores.get("temporal").copied().unwrap_or(0.0);

                let score_color =
                    |v: f64| if v >= 0.7 { theme::GREEN } else { theme::CYAN };

                let spans = vec![
                    Span::styled(format!("{}. ", i + 1), Style::new().fg(theme::GREEN)),
                    Span::styled(
                        truncate(&r.fact.content, 60),
                        Style::new().fg(theme::FG_BRIGHT),
                    ),
                ];

                let score_line = Line::from(vec![
                    Span::styled("   sem:", Style::new().fg(theme::MUTED)),
                    Span::styled(
                        format!("{:.2}", semantic),
                        Style::new().fg(score_color(semantic)),
                    ),
                    Span::styled(" bm25:", Style::new().fg(theme::MUTED)),
                    Span::styled(
                        format!("{:.2}", bm25),
                        Style::new().fg(score_color(bm25)),
                    ),
                    Span::styled(" graph:", Style::new().fg(theme::MUTED)),
                    Span::styled(
                        format!("{:.2}", graph),
                        Style::new().fg(score_color(graph)),
                    ),
                    Span::styled(" temp:", Style::new().fg(theme::MUTED)),
                    Span::styled(
                        format!("{:.2}", temporal),
                        Style::new().fg(score_color(temporal)),
                    ),
                ]);

                ListItem::new(vec![Line::from(spans), score_line])
            })
            .collect();

        let list = List::new(items)
            .block(Block::bordered().border_style(Style::new().fg(theme::BORDER)))
            .highlight_style(
                Style::new()
                    .bg(theme::SURFACE)
                    .add_modifier(Modifier::BOLD),
            );

        frame.render_stateful_widget(list, results_area, &mut self.list_state);

        // Detail pane
        if let Some(idx) = self.list_state.selected() {
            if let Some(result) = self.results.get(idx) {
                let detail_block = Block::bordered()
                    .title("Detail")
                    .border_style(Style::new().fg(theme::BORDER));
                let inner = detail_block.inner(detail_area);
                frame.render_widget(detail_block, detail_area);
                detail_pane::render(frame, inner, &result.fact);
            }
        }
    }
}

fn truncate(s: &str, max: usize) -> String {
    if s.len() <= max {
        s.to_string()
    } else {
        format!("{}...", &s[..max - 3])
    }
}
