//! Mode switching view with capability matrix.

use ratatui::layout::Rect;
use ratatui::style::Style;
use ratatui::text::{Line, Span};
use ratatui::widgets::{Block, Paragraph};

use crate::engine::MemoryEngine;
use crate::models::Mode;
use crate::tui::theme;

pub struct ModeView {
    current_mode: Mode,
    message: Option<String>,
}

impl ModeView {
    pub fn new() -> Self {
        Self {
            current_mode: Mode::A,
            message: None,
        }
    }

    pub fn load(&mut self, engine: &MemoryEngine) {
        self.current_mode = engine.config.mode;
        self.message = None;
    }

    pub fn handle_key(
        &mut self,
        key: ratatui::crossterm::event::KeyCode,
        _engine: &MemoryEngine,
    ) {
        use ratatui::crossterm::event::KeyCode;
        match key {
            KeyCode::Char('a') => {
                self.message = Some("Mode switching requires restart. Set mode in config.".into());
            }
            KeyCode::Char('b') => {
                self.message = Some("Mode switching requires restart. Set mode in config.".into());
            }
            KeyCode::Char('c') => {
                self.message = Some("Mode switching requires restart. Set mode in config.".into());
            }
            _ => {}
        }
    }

    pub fn render(&self, frame: &mut ratatui::Frame, area: Rect) {
        let mut lines: Vec<Line> = Vec::new();
        lines.push(Line::from(""));

        // Current mode
        let mode_desc = match self.current_mode {
            Mode::A => "Local Guardian - rule-based, no LLM",
            Mode::B => "Smart Local - Ollama LLM, local embeddings",
            Mode::C => "Full Power - cloud LLM, cloud embeddings",
        };
        lines.push(Line::from(vec![
            Span::styled("  Current:  ", Style::new().fg(theme::MUTED)),
            Span::styled(
                format!("Mode {} - {}", self.current_mode, mode_desc),
                Style::new().fg(theme::GREEN),
            ),
        ]));

        lines.push(Line::from(""));
        lines.push(Line::from(vec![
            Span::styled("  Capability Matrix", Style::new().fg(theme::ORANGE)),
        ]));
        lines.push(Line::from(""));

        // Header
        lines.push(Line::from(vec![
            Span::styled(format!("  {:<8}", ""), Style::new().fg(theme::MUTED)),
            Span::styled(format!("{:<16}", "LLM"), Style::new().fg(theme::FG_BRIGHT)),
            Span::styled(format!("{:<18}", "Embeddings"), Style::new().fg(theme::FG_BRIGHT)),
            Span::styled("EU AI Act", Style::new().fg(theme::FG_BRIGHT)),
        ]));

        // Modes
        let modes = vec![
            (Mode::A, "None", "Local ONNX", "Compliant"),
            (Mode::B, "Ollama", "Local ONNX", "Compliant"),
            (Mode::C, "Cloud", "Cloud", "Not compliant"),
        ];

        for (mode, llm, embed, eu) in &modes {
            let is_current = *mode == self.current_mode;
            let marker = if is_current { ">" } else { " " };
            let mode_color = if is_current { theme::GREEN } else { theme::FG };
            let eu_color = if *eu == "Compliant" { theme::GREEN } else { theme::RED };

            lines.push(Line::from(vec![
                Span::styled(format!(" {}{:<7}", marker, format!("Mode {}", mode)), Style::new().fg(mode_color)),
                Span::styled(format!("{:<16}", llm), Style::new().fg(theme::FG)),
                Span::styled(format!("{:<18}", embed), Style::new().fg(theme::FG)),
                Span::styled(*eu, Style::new().fg(eu_color)),
            ]));
        }

        lines.push(Line::from(""));

        if let Some(msg) = &self.message {
            lines.push(Line::from(vec![
                Span::styled(format!("  {}", msg), Style::new().fg(theme::ORANGE)),
            ]));
            lines.push(Line::from(""));
        }

        lines.push(Line::from(vec![
            Span::styled("  a", Style::new().fg(theme::CYAN)),
            Span::styled("/", Style::new().fg(theme::MUTED)),
            Span::styled("b", Style::new().fg(theme::CYAN)),
            Span::styled("/", Style::new().fg(theme::MUTED)),
            Span::styled("c", Style::new().fg(theme::CYAN)),
            Span::styled(" switch mode", Style::new().fg(theme::MUTED)),
        ]));

        let paragraph = Paragraph::new(lines).block(
            Block::bordered()
                .title("Operating Mode")
                .border_style(Style::new().fg(theme::BORDER))
                .style(Style::new().bg(theme::BG)),
        );
        frame.render_widget(paragraph, area);
    }
}
