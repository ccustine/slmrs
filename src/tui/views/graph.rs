//! Graph view - display facts with Langevin positions.

use ratatui::layout::Rect;
use ratatui::style::{Modifier, Style};
use ratatui::text::{Line, Span};
use ratatui::widgets::{Block, List, ListItem, ListState};

use crate::engine::MemoryEngine;
use crate::models::AtomicFact;
use crate::tui::theme;

pub struct GraphView {
    pub facts: Vec<AtomicFact>,
    pub list_state: ListState,
}

impl GraphView {
    pub fn new() -> Self {
        Self {
            facts: Vec::new(),
            list_state: ListState::default(),
        }
    }

    pub fn load(&mut self, engine: &MemoryEngine) {
        match engine.db.get_facts_by_profile(&engine.profile_id, 200) {
            Ok(all_facts) => {
                self.facts = all_facts
                    .into_iter()
                    .filter(|f| f.langevin_position.is_some())
                    .collect();
                if !self.facts.is_empty() && self.list_state.selected().is_none() {
                    self.list_state.select(Some(0));
                }
            }
            Err(e) => tracing::error!("Failed to load graph facts: {}", e),
        }
    }

    pub fn handle_key(
        &mut self,
        key: ratatui::crossterm::event::KeyCode,
        engine: &MemoryEngine,
    ) {
        use ratatui::crossterm::event::KeyCode;
        match key {
            KeyCode::Char('j') | KeyCode::Down => self.next(),
            KeyCode::Char('k') | KeyCode::Up => self.prev(),
            KeyCode::Char('R') => self.load(engine),
            _ => {}
        }
    }

    fn next(&mut self) {
        if self.facts.is_empty() {
            return;
        }
        let i = self.list_state.selected().unwrap_or(0);
        self.list_state.select(Some((i + 1) % self.facts.len()));
    }

    fn prev(&mut self) {
        if self.facts.is_empty() {
            return;
        }
        let i = self.list_state.selected().unwrap_or(0);
        self.list_state
            .select(Some(if i == 0 { self.facts.len() - 1 } else { i - 1 }));
    }

    pub fn render(&mut self, frame: &mut ratatui::Frame, area: Rect) {
        if self.facts.is_empty() {
            let empty = ratatui::widgets::Paragraph::new("No facts with Langevin positions found. Press R to refresh.")
                .style(Style::new().fg(theme::MUTED))
                .block(
                    Block::bordered()
                        .title("Knowledge Graph")
                        .border_style(Style::new().fg(theme::BORDER)),
                );
            frame.render_widget(empty, area);
            return;
        }

        let items: Vec<ListItem> = self
            .facts
            .iter()
            .enumerate()
            .map(|(i, fact)| {
                let pos = fact.langevin_position.as_ref().unwrap();
                let pos_str = if pos.len() >= 3 {
                    format!("({:.2}, {:.2}, {:.2})", pos[0], pos[1], pos[2])
                } else {
                    format!("{:?}", pos)
                };

                let content_preview = if fact.content.len() > 55 {
                    format!("{}...", &fact.content[..52])
                } else {
                    fact.content.clone()
                };

                ListItem::new(vec![
                    Line::from(vec![
                        Span::styled(
                            format!("{}. ", i + 1),
                            Style::new().fg(theme::GREEN),
                        ),
                        Span::styled(content_preview, Style::new().fg(theme::FG_BRIGHT)),
                    ]),
                    Line::from(vec![
                        Span::styled("   pos: ", Style::new().fg(theme::MUTED)),
                        Span::styled(pos_str, Style::new().fg(theme::CYAN)),
                    ]),
                ])
            })
            .collect();

        let title = format!("Knowledge Graph ({} positioned facts)", self.facts.len());
        let list = List::new(items)
            .block(
                Block::bordered()
                    .title(title)
                    .border_style(Style::new().fg(theme::BORDER)),
            )
            .highlight_style(
                Style::new()
                    .bg(theme::SURFACE)
                    .add_modifier(Modifier::BOLD),
            );

        frame.render_stateful_widget(list, area, &mut self.list_state);
    }
}
