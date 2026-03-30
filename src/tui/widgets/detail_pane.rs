//! Reusable memory detail display widget.
//! Shows full content, metadata, entities, timestamps for a selected AtomicFact.

use ratatui::layout::{Constraint, Layout, Rect};
use ratatui::style::Style;
use ratatui::text::{Line, Span};
use ratatui::widgets::{Block, Paragraph, Wrap};

use crate::models::{AtomicFact, MemoryLifecycle};
use crate::tui::theme;

pub fn render(frame: &mut ratatui::Frame, area: Rect, fact: &AtomicFact) {
    let [content_area, meta_area, action_area] = Layout::vertical([
        Constraint::Fill(1),
        Constraint::Length(4),
        Constraint::Length(1),
    ])
    .areas(area);

    // Content
    let content = Paragraph::new(fact.content.as_str())
        .style(Style::new().fg(theme::FG_BRIGHT))
        .wrap(Wrap { trim: false })
        .block(Block::default());
    frame.render_widget(content, content_area);

    // Metadata
    let lifecycle_color = match fact.lifecycle {
        MemoryLifecycle::Active => theme::GREEN,
        MemoryLifecycle::Warm => theme::ORANGE,
        MemoryLifecycle::Cold => theme::CYAN,
        MemoryLifecycle::Archived => theme::MUTED,
    };

    let entities_str = if fact.canonical_entities.is_empty() {
        fact.entities.join(" ")
    } else {
        fact.canonical_entities.join(" ")
    };

    let meta_lines = vec![
        Line::from(vec![
            Span::styled("Entities: ", Style::new().fg(theme::MUTED)),
            Span::styled(&entities_str, Style::new().fg(theme::PURPLE)),
        ]),
        Line::from(vec![
            Span::styled("Lifecycle: ", Style::new().fg(theme::MUTED)),
            Span::styled(
                format!("{:?}", fact.lifecycle),
                Style::new().fg(lifecycle_color),
            ),
            Span::styled("  Importance: ", Style::new().fg(theme::MUTED)),
            Span::styled(
                format!("{:.1}", fact.importance),
                Style::new().fg(theme::ORANGE),
            ),
            Span::styled("  Confidence: ", Style::new().fg(theme::MUTED)),
            Span::styled(
                format!("{:.2}", fact.confidence),
                Style::new().fg(theme::CYAN),
            ),
        ]),
        Line::from(vec![
            Span::styled("ID: ", Style::new().fg(theme::MUTED)),
            Span::styled(&fact.fact_id, Style::new().fg(theme::FG)),
            Span::styled("  Type: ", Style::new().fg(theme::MUTED)),
            Span::styled(format!("{:?}", fact.fact_type), Style::new().fg(theme::FG)),
            Span::styled("  ", Style::new()),
            Span::styled(&fact.created_at, Style::new().fg(theme::MUTED)),
        ]),
    ];

    let meta = Paragraph::new(meta_lines);
    frame.render_widget(meta, meta_area);

    // Action hints
    let actions = Line::from(vec![
        Span::styled("[e]", Style::new().fg(theme::CYAN)),
        Span::styled("dit  ", Style::new().fg(theme::MUTED)),
        Span::styled("[d]", Style::new().fg(theme::RED)),
        Span::styled("elete  ", Style::new().fg(theme::MUTED)),
        Span::styled("[f]", Style::new().fg(theme::GREEN)),
        Span::styled("eedback  ", Style::new().fg(theme::MUTED)),
        Span::styled("[o]", Style::new().fg(theme::ORANGE)),
        Span::styled("utcome  ", Style::new().fg(theme::MUTED)),
        Span::styled("[y]", Style::new().fg(theme::PURPLE)),
        Span::styled("ank", Style::new().fg(theme::MUTED)),
    ]);
    let action_bar = Paragraph::new(actions);
    frame.render_widget(action_bar, action_area);
}
