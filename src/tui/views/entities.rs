//! Entities view - list canonical entities with detail.

use ratatui::layout::{Constraint, Layout, Rect};
use ratatui::style::{Modifier, Style};
use ratatui::text::{Line, Span};
use ratatui::widgets::{Block, List, ListItem, ListState, Paragraph};

use crate::engine::MemoryEngine;
use crate::models::CanonicalEntity;
use crate::tui::theme;

pub struct EntitiesView {
    pub entities: Vec<CanonicalEntity>,
    pub list_state: ListState,
}

impl EntitiesView {
    pub fn new() -> Self {
        Self {
            entities: Vec::new(),
            list_state: ListState::default(),
        }
    }

    pub fn load(&mut self, engine: &MemoryEngine) {
        match engine.db.get_entities_by_profile(&engine.profile_id) {
            Ok(entities) => {
                self.entities = entities;
                if !self.entities.is_empty() && self.list_state.selected().is_none() {
                    self.list_state.select(Some(0));
                }
            }
            Err(e) => tracing::error!("Failed to load entities: {}", e),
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
        if self.entities.is_empty() {
            return;
        }
        let i = self.list_state.selected().unwrap_or(0);
        self.list_state
            .select(Some((i + 1) % self.entities.len()));
    }

    fn prev(&mut self) {
        if self.entities.is_empty() {
            return;
        }
        let i = self.list_state.selected().unwrap_or(0);
        self.list_state
            .select(Some(if i == 0 { self.entities.len() - 1 } else { i - 1 }));
    }

    pub fn render(&mut self, frame: &mut ratatui::Frame, area: Rect) {
        if self.entities.is_empty() {
            let empty = Paragraph::new("No entities found. Press R to refresh.")
                .style(Style::new().fg(theme::MUTED))
                .block(
                    Block::bordered()
                        .title("Entities")
                        .border_style(Style::new().fg(theme::BORDER)),
                );
            frame.render_widget(empty, area);
            return;
        }

        let [list_area, detail_area] = Layout::vertical([
            Constraint::Percentage(60),
            Constraint::Fill(1),
        ])
        .areas(area);

        let items: Vec<ListItem> = self
            .entities
            .iter()
            .enumerate()
            .map(|(i, e)| {
                ListItem::new(Line::from(vec![
                    Span::styled(
                        format!("{}. ", i + 1),
                        Style::new().fg(theme::GREEN),
                    ),
                    Span::styled(&e.canonical_name, Style::new().fg(theme::FG_BRIGHT)),
                    Span::styled(
                        format!("  [{}]", e.entity_type),
                        Style::new().fg(theme::PURPLE),
                    ),
                    Span::styled(
                        format!("  {} facts", e.fact_count),
                        Style::new().fg(theme::MUTED),
                    ),
                ]))
            })
            .collect();

        let title = format!("Entities ({})", self.entities.len());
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
        frame.render_stateful_widget(list, list_area, &mut self.list_state);

        // Detail pane
        if let Some(idx) = self.list_state.selected() {
            if let Some(entity) = self.entities.get(idx) {
                let detail = Paragraph::new(vec![
                    Line::from(vec![
                        Span::styled("Name: ", Style::new().fg(theme::MUTED)),
                        Span::styled(&entity.canonical_name, Style::new().fg(theme::FG_BRIGHT)),
                    ]),
                    Line::from(vec![
                        Span::styled("Type: ", Style::new().fg(theme::MUTED)),
                        Span::styled(&entity.entity_type, Style::new().fg(theme::PURPLE)),
                    ]),
                    Line::from(vec![
                        Span::styled("Facts: ", Style::new().fg(theme::MUTED)),
                        Span::styled(
                            format!("{}", entity.fact_count),
                            Style::new().fg(theme::ORANGE),
                        ),
                    ]),
                    Line::from(vec![
                        Span::styled("First seen: ", Style::new().fg(theme::MUTED)),
                        Span::styled(&entity.first_seen, Style::new().fg(theme::FG)),
                    ]),
                    Line::from(vec![
                        Span::styled("Last seen: ", Style::new().fg(theme::MUTED)),
                        Span::styled(&entity.last_seen, Style::new().fg(theme::FG)),
                    ]),
                    Line::from(vec![
                        Span::styled("ID: ", Style::new().fg(theme::MUTED)),
                        Span::styled(&entity.entity_id, Style::new().fg(theme::MUTED)),
                    ]),
                ])
                .block(
                    Block::bordered()
                        .title("Detail")
                        .border_style(Style::new().fg(theme::BORDER)),
                );
                frame.render_widget(detail, detail_area);
            }
        }
    }
}
