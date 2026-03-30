//! Recent memories view - chronological list with detail pane.

use ratatui::layout::{Constraint, Layout, Rect};
use ratatui::style::{Modifier, Style};
use ratatui::text::{Line, Span};
use ratatui::widgets::{Block, List, ListItem, ListState};

use crate::engine::MemoryEngine;
use crate::models::{new_id, now_iso, AtomicFact, FeedbackRecord};
use crate::tui::theme;
use crate::tui::widgets::detail_pane;

pub struct RecentView {
    pub facts: Vec<AtomicFact>,
    pub list_state: ListState,
}

impl RecentView {
    pub fn new() -> Self {
        Self {
            facts: Vec::new(),
            list_state: ListState::default(),
        }
    }

    pub fn load(&mut self, engine: &MemoryEngine) {
        match engine.db.get_facts_by_profile(&engine.profile_id, 50) {
            Ok(facts) => {
                self.facts = facts;
                if !self.facts.is_empty() && self.list_state.selected().is_none() {
                    self.list_state.select(Some(0));
                }
            }
            Err(e) => tracing::error!("Failed to load recent facts: {}", e),
        }
    }

    pub fn handle_key(
        &mut self,
        key: ratatui::crossterm::event::KeyCode,
        engine: &MemoryEngine,
    ) {
        use ratatui::crossterm::event::KeyCode;
        match key {
            KeyCode::Char('j') | KeyCode::Down => self.next(),
            KeyCode::Char('k') | KeyCode::Up => self.prev(),
            KeyCode::Char('R') => self.load(engine),
            KeyCode::Char('d') => {
                if let Some(idx) = self.list_state.selected() {
                    if let Some(fact) = self.facts.get(idx) {
                        let _ = engine.db.delete_fact(&fact.fact_id);
                        self.facts.remove(idx);
                        if idx >= self.facts.len() && !self.facts.is_empty() {
                            self.list_state.select(Some(self.facts.len() - 1));
                        }
                    }
                }
            }
            KeyCode::Char('f') => {
                // Record "relevant" feedback for selected fact
                if let Some(idx) = self.list_state.selected() {
                    if let Some(fact) = self.facts.get(idx) {
                        let record = FeedbackRecord {
                            feedback_id: new_id(),
                            profile_id: engine.profile_id.clone(),
                            query: String::new(),
                            fact_id: fact.fact_id.clone(),
                            feedback_type: "relevant".into(),
                            dwell_time_ms: 0,
                            timestamp: now_iso(),
                        };
                        let _ = engine.db.store_feedback_record(&record);
                    }
                }
            }
            KeyCode::Char('o') => {
                // Report success outcome for selected fact
                // NOTE: store_action_outcome is not yet implemented on DatabaseManager,
                // so we create the record but cannot persist it yet.
                if let Some(idx) = self.list_state.selected() {
                    if let Some(fact) = self.facts.get(idx) {
                        let _outcome = crate::learning::outcome::OutcomeTracker::record_outcome(
                            &engine.profile_id,
                            "",
                            vec![fact.fact_id.clone()],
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
                    if let Some(fact) = self.facts.get(idx) {
                        crate::tui::clipboard::copy(&fact.content);
                    }
                }
            }
            _ => {}
        }
    }

    pub fn next(&mut self) {
        if self.facts.is_empty() {
            return;
        }
        let i = self.list_state.selected().unwrap_or(0);
        self.list_state.select(Some((i + 1) % self.facts.len()));
    }

    pub fn prev(&mut self) {
        if self.facts.is_empty() {
            return;
        }
        let i = self.list_state.selected().unwrap_or(0);
        self.list_state
            .select(Some(if i == 0 { self.facts.len() - 1 } else { i - 1 }));
    }

    pub fn render(&mut self, frame: &mut ratatui::Frame, area: Rect) {
        let [list_area, detail_area] = Layout::vertical([
            Constraint::Percentage(50),
            Constraint::Fill(1),
        ])
        .areas(area);

        // Fact list
        let items: Vec<ListItem> = self
            .facts
            .iter()
            .enumerate()
            .map(|(i, fact)| {
                let content_preview = if fact.content.len() > 70 {
                    format!("{}...", &fact.content[..67])
                } else {
                    fact.content.clone()
                };

                ListItem::new(vec![
                    Line::from(vec![
                        Span::styled(
                            format!("{}. ", i + 1),
                            Style::new().fg(theme::GREEN),
                        ),
                        Span::styled(content_preview, Style::new().fg(theme::FG_BRIGHT)),
                    ]),
                    Line::from(vec![Span::styled(
                        format!(
                            "   {:?} | {} | {}",
                            fact.fact_type, fact.lifecycle, fact.created_at
                        ),
                        Style::new().fg(theme::MUTED),
                    )]),
                ])
            })
            .collect();

        let list = List::new(items)
            .block(
                Block::bordered()
                    .title("Recent Memories")
                    .border_style(Style::new().fg(theme::BORDER)),
            )
            .highlight_style(
                Style::new()
                    .bg(theme::SURFACE)
                    .add_modifier(Modifier::BOLD),
            );

        frame.render_stateful_widget(list, list_area, &mut self.list_state);

        // Detail pane
        if let Some(idx) = self.list_state.selected() {
            if let Some(fact) = self.facts.get(idx) {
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
