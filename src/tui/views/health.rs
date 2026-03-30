//! Component health check view.

use ratatui::layout::Rect;
use ratatui::style::Style;
use ratatui::text::{Line, Span};
use ratatui::widgets::{Block, Paragraph};

use crate::engine::MemoryEngine;
use crate::tui::theme;

pub struct HealthView {
    db_ok: bool,
    embedder_ok: bool,
    llm_ok: bool,
    llm_provider: String,
    embed_provider: String,
}

impl HealthView {
    pub fn new() -> Self {
        Self {
            db_ok: false,
            embedder_ok: false,
            llm_ok: false,
            llm_provider: String::new(),
            embed_provider: String::new(),
        }
    }

    pub fn load(&mut self, engine: &MemoryEngine) {
        // If we got here, the database is OK
        self.db_ok = true;
        self.embedder_ok = engine.embedder.is_available();
        self.llm_ok = engine.llm.is_some();
        self.llm_provider = engine.config.llm.provider.clone();
        self.embed_provider = if engine.config.embedding.provider.is_empty() {
            "auto".into()
        } else {
            engine.config.embedding.provider.clone()
        };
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
        let components: Vec<(&str, bool, &str)> = vec![
            ("Database", self.db_ok, "SQLite + WAL"),
            ("Embedder", self.embedder_ok, &self.embed_provider),
            ("LLM", self.llm_ok, &self.llm_provider),
        ];

        let mut lines: Vec<Line> = Vec::new();
        lines.push(Line::from(""));

        for (name, ok, detail) in &components {
            let (indicator, color) = if *ok {
                ("OK", theme::GREEN)
            } else {
                ("--", theme::RED)
            };
            lines.push(Line::from(vec![
                Span::styled(format!("  {:<16}", name), Style::new().fg(theme::MUTED)),
                Span::styled(format!("{:<6}", indicator), Style::new().fg(color)),
                Span::styled(*detail, Style::new().fg(theme::FG)),
            ]));
        }

        lines.push(Line::from(""));
        lines.push(Line::from(vec![
            Span::styled("  R", Style::new().fg(theme::CYAN)),
            Span::styled(" refresh", Style::new().fg(theme::MUTED)),
        ]));

        let paragraph = Paragraph::new(lines).block(
            Block::bordered()
                .title("Component Health")
                .border_style(Style::new().fg(theme::BORDER))
                .style(Style::new().bg(theme::BG)),
        );
        frame.render_widget(paragraph, area);
    }
}
