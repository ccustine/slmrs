//! Settings view - read-only config display.

use ratatui::layout::Rect;
use ratatui::style::Style;
use ratatui::text::{Line, Span};
use ratatui::widgets::{Block, Paragraph};

use crate::engine::MemoryEngine;
use crate::tui::theme;

pub struct SettingsView {
    embed_provider: String,
    llm_provider: String,
    cold_after_days: String,
    archive_after_days: String,
}

impl SettingsView {
    pub fn new() -> Self {
        Self {
            embed_provider: String::new(),
            llm_provider: String::new(),
            cold_after_days: String::new(),
            archive_after_days: String::new(),
        }
    }

    pub fn load(&mut self, engine: &MemoryEngine) {
        self.embed_provider = if engine.config.embedding.provider.is_empty() {
            "auto (local ONNX)".into()
        } else {
            engine.config.embedding.provider.clone()
        };
        self.llm_provider = if engine.config.llm.provider.is_empty() {
            "none".into()
        } else {
            engine.config.llm.provider.clone()
        };
        self.cold_after_days = engine.config.cold_after_days
            .map(|d| format!("{} days", d))
            .unwrap_or_else(|| "not set".into());
        self.archive_after_days = engine.config.archive_after_days
            .map(|d| format!("{} days", d))
            .unwrap_or_else(|| "not set".into());
    }

    pub fn handle_key(
        &mut self,
        key: ratatui::crossterm::event::KeyCode,
        engine: &MemoryEngine,
    ) {
        use ratatui::crossterm::event::KeyCode;
        if let KeyCode::Char('R') = key {
            self.load(engine);
        }
    }

    pub fn render(&self, frame: &mut ratatui::Frame, area: Rect) {
        let rows: Vec<(&str, &str)> = vec![
            ("Embedding provider", &self.embed_provider),
            ("LLM provider", &self.llm_provider),
            ("Cold after", &self.cold_after_days),
            ("Archive after", &self.archive_after_days),
        ];

        let mut lines: Vec<Line> = Vec::new();
        lines.push(Line::from(""));

        for (label, value) in &rows {
            lines.push(Line::from(vec![
                Span::styled(format!("  {:<22}", label), Style::new().fg(theme::MUTED)),
                Span::styled(*value, Style::new().fg(theme::FG_BRIGHT)),
            ]));
        }

        lines.push(Line::from(""));
        lines.push(Line::from(vec![
            Span::styled("  Read-only. Edit ~/.slmrs/config.json to change.", Style::new().fg(theme::MUTED)),
        ]));

        lines.push(Line::from(""));
        lines.push(Line::from(vec![
            Span::styled("  R", Style::new().fg(theme::CYAN)),
            Span::styled(" refresh", Style::new().fg(theme::MUTED)),
        ]));

        let paragraph = Paragraph::new(lines).block(
            Block::bordered()
                .title("Settings")
                .border_style(Style::new().fg(theme::BORDER))
                .style(Style::new().bg(theme::BG)),
        );
        frame.render_widget(paragraph, area);
    }
}
