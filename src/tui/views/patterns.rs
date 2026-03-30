//! Patterns view - behavioral patterns table.

use ratatui::layout::Rect;
use ratatui::style::{Modifier, Style};
use ratatui::text::{Line, Span};
use ratatui::widgets::{Block, List, ListItem, ListState, Paragraph};

use crate::engine::MemoryEngine;
use crate::models::BehavioralPattern;
use crate::tui::theme;

pub struct PatternsView {
    pub patterns: Vec<BehavioralPattern>,
    pub list_state: ListState,
}

impl PatternsView {
    pub fn new() -> Self {
        Self {
            patterns: Vec::new(),
            list_state: ListState::default(),
        }
    }

    pub fn load(&mut self, engine: &MemoryEngine) {
        match engine.db.get_behavioral_patterns(&engine.profile_id, 100) {
            Ok(patterns) => {
                self.patterns = patterns;
                if !self.patterns.is_empty() && self.list_state.selected().is_none() {
                    self.list_state.select(Some(0));
                }
            }
            Err(e) => tracing::error!("Failed to load patterns: {}", e),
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
            _ => {}
        }
    }

    fn next(&mut self) {
        if self.patterns.is_empty() {
            return;
        }
        let i = self.list_state.selected().unwrap_or(0);
        self.list_state
            .select(Some((i + 1) % self.patterns.len()));
    }

    fn prev(&mut self) {
        if self.patterns.is_empty() {
            return;
        }
        let i = self.list_state.selected().unwrap_or(0);
        self.list_state
            .select(Some(if i == 0 { self.patterns.len() - 1 } else { i - 1 }));
    }

    pub fn render(&mut self, frame: &mut ratatui::Frame, area: Rect) {
        if self.patterns.is_empty() {
            let empty = Paragraph::new("No behavioral patterns recorded. Press R to refresh.")
                .style(Style::new().fg(theme::MUTED))
                .block(
                    Block::bordered()
                        .title("Behavioral Patterns")
                        .border_style(Style::new().fg(theme::BORDER)),
                );
            frame.render_widget(empty, area);
            return;
        }

        let items: Vec<ListItem> = self
            .patterns
            .iter()
            .enumerate()
            .map(|(i, p)| {
                let value_preview = if p.pattern_value.len() > 40 {
                    format!("{}...", &p.pattern_value[..37])
                } else {
                    p.pattern_value.clone()
                };

                ListItem::new(vec![
                    Line::from(vec![
                        Span::styled(
                            format!("{}. ", i + 1),
                            Style::new().fg(theme::GREEN),
                        ),
                        Span::styled(&p.pattern_type, Style::new().fg(theme::PURPLE)),
                        Span::styled(" / ", Style::new().fg(theme::MUTED)),
                        Span::styled(&p.pattern_key, Style::new().fg(theme::FG_BRIGHT)),
                    ]),
                    Line::from(vec![
                        Span::styled("   ", Style::default()),
                        Span::styled(value_preview, Style::new().fg(theme::FG)),
                        Span::styled(
                            format!("  conf:{:.2}", p.confidence),
                            Style::new().fg(theme::ORANGE),
                        ),
                        Span::styled(
                            format!("  obs:{}", p.observation_count),
                            Style::new().fg(theme::CYAN),
                        ),
                    ]),
                ])
            })
            .collect();

        let title = format!("Behavioral Patterns ({})", self.patterns.len());
        let list = List::new(items)
            .block(
                Block::bordered()
                    .title(title)
                    .border_style(Style::new().fg(theme::BORDER)),
            )
            .highlight_style(
                Style::new()
                    .bg(theme::SURFACE)
                    .add_modifier(Modifier::BOLD),
            );

        frame.render_stateful_widget(list, area, &mut self.list_state);
    }
}
