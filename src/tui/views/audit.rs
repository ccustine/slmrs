//! Audit view - compliance audit trail.

use ratatui::layout::Rect;
use ratatui::style::{Modifier, Style};
use ratatui::text::{Line, Span};
use ratatui::widgets::{Block, List, ListItem, ListState, Paragraph};

use crate::engine::MemoryEngine;
use crate::models::ComplianceAuditEntry;
use crate::tui::theme;

pub struct AuditView {
    pub entries: Vec<ComplianceAuditEntry>,
    pub list_state: ListState,
}

impl AuditView {
    pub fn new() -> Self {
        Self {
            entries: Vec::new(),
            list_state: ListState::default(),
        }
    }

    pub fn load(&mut self, engine: &MemoryEngine) {
        match engine.db.get_audit_entries(&engine.profile_id, 100) {
            Ok(entries) => {
                self.entries = entries;
                if !self.entries.is_empty() && self.list_state.selected().is_none() {
                    self.list_state.select(Some(0));
                }
            }
            Err(e) => tracing::error!("Failed to load audit entries: {}", e),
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
        if self.entries.is_empty() {
            return;
        }
        let i = self.list_state.selected().unwrap_or(0);
        self.list_state
            .select(Some((i + 1) % self.entries.len()));
    }

    fn prev(&mut self) {
        if self.entries.is_empty() {
            return;
        }
        let i = self.list_state.selected().unwrap_or(0);
        self.list_state
            .select(Some(if i == 0 { self.entries.len() - 1 } else { i - 1 }));
    }

    pub fn render(&mut self, frame: &mut ratatui::Frame, area: Rect) {
        if self.entries.is_empty() {
            let empty = Paragraph::new("No audit entries found. Press R to refresh.")
                .style(Style::new().fg(theme::MUTED))
                .block(
                    Block::bordered()
                        .title("Compliance Audit")
                        .border_style(Style::new().fg(theme::BORDER)),
                );
            frame.render_widget(empty, area);
            return;
        }

        let items: Vec<ListItem> = self
            .entries
            .iter()
            .enumerate()
            .map(|(i, entry)| {
                let target_preview = if entry.target_id.len() > 12 {
                    format!("{}...", &entry.target_id[..12])
                } else {
                    entry.target_id.clone()
                };

                ListItem::new(vec![
                    Line::from(vec![
                        Span::styled(
                            format!("{}. ", i + 1),
                            Style::new().fg(theme::GREEN),
                        ),
                        Span::styled(&entry.action, Style::new().fg(theme::FG_BRIGHT)),
                        Span::styled(
                            format!("  [{}]", entry.target_type),
                            Style::new().fg(theme::PURPLE),
                        ),
                    ]),
                    Line::from(vec![
                        Span::styled("   ", Style::default()),
                        Span::styled(&entry.timestamp, Style::new().fg(theme::MUTED)),
                        Span::styled(
                            format!("  target:{}", target_preview),
                            Style::new().fg(theme::CYAN),
                        ),
                    ]),
                ])
            })
            .collect();

        let title = format!("Compliance Audit ({})", self.entries.len());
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
