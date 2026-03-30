//! Outcomes view - action outcome reports.

use ratatui::layout::Rect;
use ratatui::style::Style;
use ratatui::widgets::{Block, Paragraph};

use crate::tui::theme;

pub struct OutcomesView;

impl OutcomesView {
    pub fn new() -> Self {
        Self
    }

    pub fn handle_key(
        &mut self,
        _key: ratatui::crossterm::event::KeyCode,
    ) {
        // No interactive actions yet
    }

    pub fn render(&self, frame: &mut ratatui::Frame, area: Rect) {
        let content = Paragraph::new("No outcomes recorded yet.")
            .style(Style::new().fg(theme::MUTED))
            .block(
                Block::bordered()
                    .title("Action Outcomes")
                    .border_style(Style::new().fg(theme::BORDER)),
            );
        frame.render_widget(content, area);
    }
}
