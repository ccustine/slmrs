//! Remember view - store new memories via text input.

use ratatui::layout::{Constraint, Layout, Rect};
use ratatui::style::Style;
use ratatui::text::{Line, Span};
use ratatui::widgets::{Block, Paragraph, Wrap};

use crate::engine::MemoryEngine;
use crate::tui::theme;

pub struct RememberView {
    pub content: String,
    pub status_message: Option<String>,
}

impl RememberView {
    pub fn new() -> Self {
        Self {
            content: String::new(),
            status_message: None,
        }
    }

    pub fn handle_key(
        &mut self,
        key: ratatui::crossterm::event::KeyCode,
        modifiers: ratatui::crossterm::event::KeyModifiers,
        engine: &MemoryEngine,
    ) {
        use ratatui::crossterm::event::{KeyCode, KeyModifiers};

        match key {
            KeyCode::Char('s') if modifiers.contains(KeyModifiers::CONTROL) => {
                self.store(engine);
            }
            KeyCode::Enter => {
                self.store(engine);
            }
            KeyCode::Char(c) => {
                self.status_message = None;
                self.content.push(c);
            }
            KeyCode::Backspace => {
                self.status_message = None;
                self.content.pop();
            }
            KeyCode::Esc => {
                self.content.clear();
                self.status_message = None;
            }
            _ => {}
        }
    }

    fn store(&mut self, engine: &MemoryEngine) {
        if self.content.trim().is_empty() {
            self.status_message = Some("Nothing to store.".into());
            return;
        }

        let content = self.content.clone();
        let result = tokio::task::block_in_place(|| {
            tokio::runtime::Handle::current()
                .block_on(engine.store(&content, "tui", 0.5, "tui"))
        });

        match result {
            Ok(_) => {
                self.status_message = Some("Memory stored successfully.".into());
                self.content.clear();
            }
            Err(e) => {
                self.status_message = Some(format!("Error: {}", e));
            }
        }
    }

    pub fn render(&self, frame: &mut ratatui::Frame, area: Rect) {
        let [input_area, status_area, help_area] = Layout::vertical([
            Constraint::Fill(1),
            Constraint::Length(2),
            Constraint::Length(1),
        ])
        .areas(area);

        // Text input
        let cursor_hint = "_ ";
        let display_text = if self.content.is_empty() {
            "Type a memory to store...".to_string()
        } else {
            format!("{}{}", self.content, cursor_hint)
        };
        let style = if self.content.is_empty() {
            Style::new().fg(theme::MUTED)
        } else {
            Style::new().fg(theme::FG_BRIGHT)
        };
        let input = Paragraph::new(display_text)
            .style(style)
            .wrap(Wrap { trim: false })
            .block(
                Block::bordered()
                    .title("Remember")
                    .border_style(Style::new().fg(theme::BLUE)),
            );
        frame.render_widget(input, input_area);

        // Status message
        if let Some(msg) = &self.status_message {
            let color = if msg.starts_with("Error") {
                theme::RED
            } else {
                theme::GREEN
            };
            let status = Paragraph::new(Line::from(vec![
                Span::styled(" ", Style::default()),
                Span::styled(msg.as_str(), Style::new().fg(color)),
            ]));
            frame.render_widget(status, status_area);
        }

        // Help line
        let help = Paragraph::new(Line::from(vec![
            Span::styled(" Enter", Style::new().fg(theme::GREEN)),
            Span::styled("/", Style::new().fg(theme::MUTED)),
            Span::styled("Ctrl+S", Style::new().fg(theme::GREEN)),
            Span::styled(" store  ", Style::new().fg(theme::MUTED)),
            Span::styled("Esc", Style::new().fg(theme::ORANGE)),
            Span::styled(" clear", Style::new().fg(theme::MUTED)),
        ]));
        frame.render_widget(help, help_area);
    }
}
