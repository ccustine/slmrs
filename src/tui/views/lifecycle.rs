//! Lifecycle view - memory lifecycle state distribution.

use ratatui::layout::{Constraint, Layout, Rect};
use ratatui::style::Style;
use ratatui::text::{Line, Span};
use ratatui::widgets::{Block, Paragraph};

use crate::engine::MemoryEngine;
use crate::models::MemoryLifecycle;
use crate::tui::theme;

pub struct LifecycleView {
    pub active: usize,
    pub warm: usize,
    pub cold: usize,
    pub archived: usize,
    pub total: usize,
}

impl LifecycleView {
    pub fn new() -> Self {
        Self {
            active: 0,
            warm: 0,
            cold: 0,
            archived: 0,
            total: 0,
        }
    }

    pub fn load(&mut self, engine: &MemoryEngine) {
        match engine.db.get_facts_by_profile(&engine.profile_id, 10000) {
            Ok(facts) => {
                self.active = 0;
                self.warm = 0;
                self.cold = 0;
                self.archived = 0;
                for fact in &facts {
                    match fact.lifecycle {
                        MemoryLifecycle::Active => self.active += 1,
                        MemoryLifecycle::Warm => self.warm += 1,
                        MemoryLifecycle::Cold => self.cold += 1,
                        MemoryLifecycle::Archived => self.archived += 1,
                    }
                }
                self.total = facts.len();
            }
            Err(e) => tracing::error!("Failed to load lifecycle data: {}", e),
        }
    }

    pub fn handle_key(
        &mut self,
        key: ratatui::crossterm::event::KeyCode,
        engine: &MemoryEngine,
    ) {
        use ratatui::crossterm::event::KeyCode;
        if matches!(key, KeyCode::Char('R')) {
            self.load(engine);
        }
    }

    pub fn render(&self, frame: &mut ratatui::Frame, area: Rect) {
        let block = Block::bordered()
            .title("Memory Lifecycle")
            .border_style(Style::new().fg(theme::BORDER));
        let inner = block.inner(area);
        frame.render_widget(block, area);

        let [stats_area, _] = Layout::vertical([
            Constraint::Length(8),
            Constraint::Fill(1),
        ])
        .areas(inner);

        let max_count = self
            .active
            .max(self.warm)
            .max(self.cold)
            .max(self.archived)
            .max(1);

        let bar_width = (stats_area.width as usize).saturating_sub(22);

        let make_bar = |count: usize, label: &str, color: ratatui::style::Color| -> Line {
            let filled = if max_count > 0 {
                (count * bar_width) / max_count
            } else {
                0
            };
            let bar: String = "\u{2588}".repeat(filled);
            let pad: String = " ".repeat(bar_width.saturating_sub(filled));
            Line::from(vec![
                Span::styled(format!("{:<10}", label), Style::new().fg(theme::FG_BRIGHT)),
                Span::styled(bar, Style::new().fg(color)),
                Span::raw(pad),
                Span::styled(format!(" {}", count), Style::new().fg(theme::FG)),
            ])
        };

        let content = Paragraph::new(vec![
            Line::from(vec![
                Span::styled("Total memories: ", Style::new().fg(theme::MUTED)),
                Span::styled(
                    format!("{}", self.total),
                    Style::new().fg(theme::FG_BRIGHT),
                ),
            ]),
            Line::from(""),
            make_bar(self.active, "Active", theme::GREEN),
            make_bar(self.warm, "Warm", theme::ORANGE),
            make_bar(self.cold, "Cold", theme::BLUE),
            make_bar(self.archived, "Archived", theme::MUTED),
            Line::from(""),
            Line::from(Span::styled(
                "Press R to refresh",
                Style::new().fg(theme::MUTED),
            )),
        ]);
        frame.render_widget(content, stats_area);
    }
}
