//! Math layer health stats view.

use ratatui::layout::Rect;
use ratatui::style::Style;
use ratatui::text::{Line, Span};
use ratatui::widgets::{Block, Paragraph};

use crate::engine::MemoryEngine;
use crate::tui::theme;

pub struct MathHealthView {
    fisher_count: i64,
    langevin_count: i64,
    total_facts: i64,
}

impl MathHealthView {
    pub fn new() -> Self {
        Self {
            fisher_count: 0,
            langevin_count: 0,
            total_facts: 0,
        }
    }

    pub fn load(&mut self, engine: &MemoryEngine) {
        let pid = &engine.profile_id;
        self.total_facts = engine.db.get_fact_count(pid).unwrap_or(0);
        self.fisher_count = engine.db.count_fisher_facts(pid).unwrap_or(0);
        self.langevin_count = engine.db.count_langevin_facts(pid).unwrap_or(0);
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
        let mut lines: Vec<Line> = Vec::new();
        lines.push(Line::from(""));

        let pct = |count: i64| -> String {
            if self.total_facts == 0 {
                "0.0%".into()
            } else {
                format!("{:.1}%", count as f64 / self.total_facts as f64 * 100.0)
            }
        };

        let rows: Vec<(&str, i64, ratatui::style::Color)> = vec![
            ("Fisher-Rao indexed", self.fisher_count, theme::BLUE),
            ("Langevin positioned", self.langevin_count, theme::PURPLE),
            ("Total facts", self.total_facts, theme::FG_BRIGHT),
        ];

        for (label, count, color) in &rows {
            let coverage = if *label != "Total facts" {
                format!("  ({})", pct(*count))
            } else {
                String::new()
            };
            lines.push(Line::from(vec![
                Span::styled(format!("  {:<22}", label), Style::new().fg(theme::MUTED)),
                Span::styled(format!("{}", count), Style::new().fg(*color)),
                Span::styled(coverage, Style::new().fg(theme::MUTED)),
            ]));
        }

        lines.push(Line::from(""));
        lines.push(Line::from(vec![
            Span::styled("  R", Style::new().fg(theme::CYAN)),
            Span::styled(" refresh", Style::new().fg(theme::MUTED)),
        ]));

        let paragraph = Paragraph::new(lines).block(
            Block::bordered()
                .title("Math Layer Health")
                .border_style(Style::new().fg(theme::BORDER))
                .style(Style::new().bg(theme::BG)),
        );
        frame.render_widget(paragraph, area);
    }
}
