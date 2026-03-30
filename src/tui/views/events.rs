//! Events overlay - toggleable slide-in panel showing live event bus events.
//! Renders at the bottom 30% of screen when visible.

use std::collections::VecDeque;

use ratatui::layout::{Constraint, Layout, Rect};
use ratatui::style::Style;
use ratatui::text::{Line, Span};
use ratatui::widgets::{Block, Clear, List, ListItem};

use crate::server::event_bus::Event;
use crate::tui::theme;

/// Maximum number of events to keep in the ring buffer.
const MAX_EVENTS: usize = 100;

pub struct EventsOverlay {
    pub visible: bool,
    pub events: VecDeque<Event>,
}

impl EventsOverlay {
    pub fn new() -> Self {
        Self {
            visible: false,
            events: VecDeque::with_capacity(MAX_EVENTS),
        }
    }

    pub fn toggle(&mut self) {
        self.visible = !self.visible;
    }

    pub fn push(&mut self, event: Event) {
        if self.events.len() >= MAX_EVENTS {
            self.events.pop_front();
        }
        self.events.push_back(event);
    }

    pub fn pending_count(&self) -> usize {
        self.events.len()
    }

    pub fn render(&self, frame: &mut ratatui::Frame, area: Rect) {
        if !self.visible {
            return;
        }

        // Bottom 30% of screen
        let [_top, events_area] = Layout::vertical([
            Constraint::Percentage(70),
            Constraint::Percentage(30),
        ])
        .areas(area);

        // Clear the area behind the overlay
        frame.render_widget(Clear, events_area);

        let items: Vec<ListItem> = self
            .events
            .iter()
            .rev()
            .map(|event| {
                let timestamp = extract_time(&event.timestamp);
                let type_color = event_type_color(&event.event_type);
                let payload_preview = truncate_payload(&event.payload);

                let line = Line::from(vec![
                    Span::styled(
                        format!("{} ", timestamp),
                        Style::new().fg(theme::MUTED),
                    ),
                    Span::styled(
                        format!("{:<20} ", event.event_type),
                        Style::new().fg(type_color),
                    ),
                    Span::styled(payload_preview, Style::new().fg(theme::FG)),
                ]);

                ListItem::new(line)
            })
            .collect();

        let list = List::new(items).block(
            Block::bordered()
                .title("Events")
                .border_style(Style::new().fg(theme::ORANGE))
                .style(Style::new().bg(theme::SURFACE)),
        );

        frame.render_widget(list, events_area);
    }
}

/// Extract HH:MM:SS from an ISO timestamp, or return the raw string truncated.
fn extract_time(timestamp: &str) -> String {
    // ISO format: 2026-03-29T14:30:00Z or similar
    if let Some(t_pos) = timestamp.find('T') {
        let time_part = &timestamp[t_pos + 1..];
        // Take up to 8 chars (HH:MM:SS)
        time_part.chars().take(8).collect()
    } else if timestamp.len() >= 8 {
        timestamp[..8].to_string()
    } else {
        timestamp.to_string()
    }
}

/// Color-code event types.
fn event_type_color(event_type: &str) -> ratatui::style::Color {
    if event_type.starts_with("memory.") {
        theme::GREEN
    } else if event_type.starts_with("recall.") || event_type.starts_with("search.") {
        theme::CYAN
    } else if event_type.starts_with("error.") {
        theme::RED
    } else if event_type.starts_with("system.") || event_type.starts_with("engine.") {
        theme::BLUE
    } else if event_type.starts_with("trust.") {
        theme::PURPLE
    } else {
        theme::ORANGE
    }
}

/// Truncate a JSON payload to a short preview string.
fn truncate_payload(payload: &serde_json::Value) -> String {
    let s = payload.to_string();
    if s.len() <= 80 {
        s
    } else {
        format!("{}...", &s[..77])
    }
}
