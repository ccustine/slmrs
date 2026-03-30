//! Search view - FTS5 full-text search.
//! Same layout as recall but uses BM25 ranking instead of 4-channel retrieval.

use ratatui::layout::{Constraint, Layout, Rect};
use ratatui::style::{Modifier, Style};
use ratatui::text::{Line, Span};
use ratatui::widgets::{Block, List, ListItem, ListState, Paragraph};

use crate::engine::MemoryEngine;
use crate::models::AtomicFact;
use crate::tui::theme;
use crate::tui::widgets::detail_pane;

pub struct SearchView {
    pub query: String,
    pub results: Vec<AtomicFact>,
    pub list_state: ListState,
    pub input_focused: bool,
}

impl SearchView {
    pub fn new() -> Self {
        Self {
            query: String::new(),
            results: Vec::new(),
            list_state: ListState::default(),
            input_focused: false,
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
                    self.execute_search(engine);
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
            _ => {}
        }
    }

    fn execute_search(&mut self, engine: &MemoryEngine) {
        if self.query.is_empty() {
            return;
        }

        match engine.db.search_fts(&self.query, 50) {
            Ok(facts) => {
                self.results = facts;
                if !self.results.is_empty() {
                    self.list_state.select(Some(0));
                }
            }
            Err(e) => {
                tracing::error!("FTS search error: {}", e);
                self.results.clear();
            }
        }
    }

    fn next_result(&mut self) {
        if self.results.is_empty() {
            return;
        }
        let i = self.list_state.selected().unwrap_or(0);
        self.list_state.select(Some((i + 1) % self.results.len()));
    }

    fn prev_result(&mut self) {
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
            "Press 'i' to search (FTS5)...".to_string()
        } else {
            format!("{}{}", self.query, cursor_hint)
        };
        let input = Paragraph::new(input_text).style(input_style).block(
            Block::bordered().title("Search (FTS5)").border_style(Style::new().fg(
                if self.input_focused {
                    theme::BLUE
                } else {
                    theme::BORDER
                },
            )),
        );
        frame.render_widget(input, query_area);

        // Results list with BM25 rank
        let items: Vec<ListItem> = self
            .results
            .iter()
            .enumerate()
            .map(|(i, fact)| {
                let content_line = Line::from(vec![
                    Span::styled(format!("{}. ", i + 1), Style::new().fg(theme::GREEN)),
                    Span::styled(
                        truncate(&fact.content, 70),
                        Style::new().fg(theme::FG_BRIGHT),
                    ),
                ]);

                let meta_line = Line::from(vec![
                    Span::styled("   rank:", Style::new().fg(theme::MUTED)),
                    Span::styled(format!("{}", i + 1), Style::new().fg(theme::CYAN)),
                    Span::styled("  type:", Style::new().fg(theme::MUTED)),
                    Span::styled(
                        format!("{:?}", fact.fact_type),
                        Style::new().fg(theme::FG),
                    ),
                    Span::styled("  ", Style::new()),
                    Span::styled(&fact.created_at, Style::new().fg(theme::MUTED)),
                ]);

                ListItem::new(vec![content_line, meta_line])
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
            if let Some(fact) = self.results.get(idx) {
                let detail_block = Block::bordered()
                    .title("Detail")
                    .border_style(Style::new().fg(theme::BORDER));
                let inner = detail_block.inner(detail_area);
                frame.render_widget(detail_block, detail_area);
                detail_pane::render(frame, inner, fact);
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
