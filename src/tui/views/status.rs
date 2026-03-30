//! System status overview view.

use ratatui::layout::Rect;
use ratatui::style::{Color, Style};
use ratatui::text::{Line, Span};
use ratatui::widgets::{Block, Paragraph};

use crate::engine::MemoryEngine;
use crate::tui::theme;

pub struct StatusView {
    mode: String,
    profile: String,
    db_path: String,
    db_size: String,
    fact_count: i64,
    entity_count: i64,
    edge_count: i64,
}

impl StatusView {
    pub fn new() -> Self {
        Self {
            mode: String::new(),
            profile: String::new(),
            db_path: String::new(),
            db_size: String::new(),
            fact_count: 0,
            entity_count: 0,
            edge_count: 0,
        }
    }

    pub fn load(&mut self, engine: &MemoryEngine) {
        self.mode = format!("Mode {} - {}", engine.config.mode, match engine.config.mode {
            crate::models::Mode::A => "Local Guardian",
            crate::models::Mode::B => "Smart Local",
            crate::models::Mode::C => "Full Power",
        });
        self.profile = engine.profile_id.clone();
        let path = engine.config.resolved_db_path();
        self.db_path = path.display().to_string();
        self.db_size = match std::fs::metadata(&path) {
            Ok(m) => {
                let bytes = m.len();
                if bytes < 1024 {
                    format!("{} B", bytes)
                } else if bytes < 1024 * 1024 {
                    format!("{:.1} KB", bytes as f64 / 1024.0)
                } else {
                    format!("{:.1} MB", bytes as f64 / (1024.0 * 1024.0))
                }
            }
            Err(_) => "unknown".into(),
        };
        self.fact_count = engine.db.get_fact_count(&engine.profile_id).unwrap_or(0);
        self.entity_count = engine.db.get_entity_count(&engine.profile_id).unwrap_or(0);
        self.edge_count = engine.db.get_edge_count(&engine.profile_id).unwrap_or(0);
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
        let rows: Vec<(&str, &str, Color)> = vec![
            ("Mode", &self.mode, theme::BLUE),
            ("Profile", &self.profile, theme::GREEN),
            ("DB Path", &self.db_path, theme::FG),
            ("DB Size", &self.db_size, theme::FG),
        ];

        let mut lines: Vec<Line> = Vec::new();
        lines.push(Line::from(""));

        for (label, value, color) in &rows {
            lines.push(Line::from(vec![
                Span::styled(format!("  {:<16}", label), Style::new().fg(theme::MUTED)),
                Span::styled(*value, Style::new().fg(*color)),
            ]));
        }

        lines.push(Line::from(""));
        lines.push(Line::from(vec![
            Span::styled("  Counts", Style::new().fg(theme::ORANGE)),
        ]));

        let counts: Vec<(&str, i64)> = vec![
            ("Facts", self.fact_count),
            ("Entities", self.entity_count),
            ("Edges", self.edge_count),
        ];

        for (label, count) in &counts {
            lines.push(Line::from(vec![
                Span::styled(format!("  {:<16}", label), Style::new().fg(theme::MUTED)),
                Span::styled(format!("{}", count), Style::new().fg(theme::FG_BRIGHT)),
            ]));
        }

        lines.push(Line::from(""));
        lines.push(Line::from(vec![
            Span::styled("  R", Style::new().fg(theme::CYAN)),
            Span::styled(" refresh", Style::new().fg(theme::MUTED)),
        ]));

        let paragraph = Paragraph::new(lines).block(
            Block::bordered()
                .title("System Status")
                .border_style(Style::new().fg(theme::BORDER))
                .style(Style::new().bg(theme::BG)),
        );
        frame.render_widget(paragraph, area);
    }
}
