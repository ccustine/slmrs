//! Export view - GDPR data export.

use ratatui::layout::Rect;
use ratatui::style::Style;
use ratatui::text::{Line, Span};
use ratatui::widgets::{Block, Paragraph};

use crate::engine::MemoryEngine;
use crate::tui::theme;

pub struct ExportView {
    pub db_path: String,
    pub status_message: Option<String>,
}

impl ExportView {
    pub fn new() -> Self {
        Self {
            db_path: String::new(),
            status_message: None,
        }
    }

    pub fn load(&mut self, engine: &MemoryEngine) {
        self.db_path = engine.config.resolved_db_path().display().to_string();
    }

    pub fn handle_key(
        &mut self,
        key: ratatui::crossterm::event::KeyCode,
    ) {
        use ratatui::crossterm::event::KeyCode;
        if matches!(key, KeyCode::Enter) {
            self.status_message =
                Some("Export not yet wired. Copy the DB file for a full export.".into());
        }
    }

    pub fn render(&self, frame: &mut ratatui::Frame, area: Rect) {
        let mut lines = vec![
            Line::from(""),
            Line::from(Span::styled(
                "GDPR Data Export",
                Style::new().fg(theme::FG_BRIGHT),
            )),
            Line::from(""),
            Line::from(vec![
                Span::styled("Database path: ", Style::new().fg(theme::MUTED)),
                Span::styled(&self.db_path, Style::new().fg(theme::CYAN)),
            ]),
            Line::from(""),
            Line::from(Span::styled(
                "Press Enter to export your data.",
                Style::new().fg(theme::FG),
            )),
            Line::from(Span::styled(
                "All memories, entities, and patterns for your profile will be included.",
                Style::new().fg(theme::MUTED),
            )),
        ];

        if let Some(msg) = &self.status_message {
            lines.push(Line::from(""));
            lines.push(Line::from(Span::styled(
                msg.as_str(),
                Style::new().fg(theme::ORANGE),
            )));
        }

        let content = Paragraph::new(lines).block(
            Block::bordered()
                .title("GDPR Export")
                .border_style(Style::new().fg(theme::BORDER)),
        );
        frame.render_widget(content, area);
    }
}
