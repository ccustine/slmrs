//! Bottom status bar showing mode, profile, fact count, daemon status.

use ratatui::layout::Rect;
use ratatui::style::Style;
use ratatui::text::{Line, Span};
use ratatui::widgets::Paragraph;

use super::theme;
use crate::models::Mode;

pub struct StatusBarData {
    pub mode: Mode,
    pub profile: String,
    pub fact_count: i64,
    pub daemon_connected: bool,
    pub pending_events: usize,
}

pub fn render(frame: &mut ratatui::Frame, area: Rect, data: &StatusBarData) {
    let mode_str = match data.mode {
        Mode::A => "A",
        Mode::B => "B",
        Mode::C => "C",
    };

    let daemon_indicator = if data.daemon_connected {
        Span::styled(" * daemon ", Style::new().fg(theme::GREEN).bg(theme::SURFACE))
    } else {
        Span::styled(" o daemon ", Style::new().fg(theme::MUTED).bg(theme::SURFACE))
    };

    let line = Line::from(vec![
        Span::styled(
            format!(" Mode: {} ", mode_str),
            Style::new().fg(theme::MUTED).bg(theme::SURFACE),
        ),
        Span::styled(
            format!(" Profile: {} ", data.profile),
            Style::new().fg(theme::MUTED).bg(theme::SURFACE),
        ),
        Span::styled(
            format!(" {} facts ", data.fact_count),
            Style::new().fg(theme::MUTED).bg(theme::SURFACE),
        ),
        daemon_indicator,
        Span::styled(
            format!(" {} events ", data.pending_events),
            Style::new().fg(theme::MUTED).bg(theme::SURFACE),
        ),
        Span::styled(
            " ?: help  /: cmd ",
            Style::new().fg(theme::MUTED).bg(theme::SURFACE),
        ),
    ]);

    let bar = Paragraph::new(line).style(Style::new().bg(theme::SURFACE));
    frame.render_widget(bar, area);
}
