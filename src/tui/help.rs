//! Help overlay showing all keybindings.

use ratatui::layout::Rect;
use ratatui::style::{Modifier, Style};
use ratatui::text::{Line, Span};
use ratatui::widgets::{Block, Clear, Paragraph, Wrap};

use super::theme;

pub struct HelpOverlay {
    pub visible: bool,
}

impl HelpOverlay {
    pub fn new() -> Self {
        Self { visible: false }
    }

    pub fn toggle(&mut self) {
        self.visible = !self.visible;
    }

    pub fn render(&self, frame: &mut ratatui::Frame, area: Rect) {
        if !self.visible {
            return;
        }

        // Center a popup
        let width = 60.min(area.width.saturating_sub(4));
        let height = 30.min(area.height.saturating_sub(4));
        let x = (area.width - width) / 2 + area.x;
        let y = (area.height - height) / 2 + area.y;
        let popup = Rect::new(x, y, width, height);

        frame.render_widget(Clear, popup);

        let lines = vec![
            Line::from(Span::styled(
                " slmrs Keybindings",
                Style::new().fg(theme::BLUE).add_modifier(Modifier::BOLD),
            )),
            Line::from(""),
            section("Global"),
            binding("Tab", "Toggle sidebar / main panel focus"),
            binding("?", "Toggle this help"),
            binding("/", "Open command palette"),
            binding("e", "Toggle events overlay (when sidebar focused)"),
            binding("q", "Quit"),
            binding("1-5", "Jump to sidebar section (when sidebar focused)"),
            Line::from(""),
            section("Sidebar"),
            binding("j/k", "Move up/down"),
            binding("Enter", "Select view / expand section"),
            binding("h/l", "Collapse / expand section"),
            Line::from(""),
            section("Recall / Search"),
            binding("i", "Focus query input"),
            binding("Esc", "Unfocus input"),
            binding("Enter", "Execute search"),
            binding("j/k", "Navigate results"),
            binding("t", "Toggle trace mode (recall only)"),
            Line::from(""),
            section("Detail Pane (Recent / Recall / Search)"),
            binding("e", "Edit selected memory"),
            binding("d", "Delete selected memory"),
            binding("y", "Yank (copy) content to clipboard"),
            binding("R", "Refresh"),
            Line::from(""),
            section("Triage"),
            binding("r", "Mark relevant"),
            binding("i", "Mark irrelevant"),
            binding("p", "Mark partial"),
            binding("s", "Skip"),
            binding("d", "Delete"),
            Line::from(""),
            section("Remember"),
            binding("Enter", "Store memory"),
            binding("Esc", "Clear input"),
        ];

        let paragraph = Paragraph::new(lines)
            .wrap(Wrap { trim: false })
            .block(
                Block::bordered()
                    .title(" Help (? to close) ")
                    .border_style(Style::new().fg(theme::BLUE))
                    .style(Style::new().bg(theme::SURFACE)),
            );

        frame.render_widget(paragraph, popup);
    }
}

fn section(name: &str) -> Line<'_> {
    Line::from(Span::styled(
        format!(" {name}"),
        Style::new().fg(theme::ORANGE).add_modifier(Modifier::BOLD),
    ))
}

fn binding<'a>(key: &'a str, desc: &'a str) -> Line<'a> {
    Line::from(vec![
        Span::styled(format!("   {key:<12}"), Style::new().fg(theme::CYAN)),
        Span::styled(desc, Style::new().fg(theme::FG)),
    ])
}
