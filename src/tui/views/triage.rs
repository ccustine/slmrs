//! Triage view - sequential one-at-a-time review workflow.

use ratatui::layout::{Constraint, Layout, Rect};
use ratatui::style::Style;
use ratatui::text::{Line, Span};
use ratatui::widgets::{Block, Gauge, Paragraph, Wrap};

use crate::engine::MemoryEngine;
use crate::models::{new_id, now_iso, AtomicFact, FeedbackRecord};
use crate::tui::theme;

pub struct TriageView {
    pub facts: Vec<AtomicFact>,
    pub current: usize,
    pub completed: usize,
}

impl TriageView {
    pub fn new() -> Self {
        Self {
            facts: Vec::new(),
            current: 0,
            completed: 0,
        }
    }

    pub fn load(&mut self, engine: &MemoryEngine) {
        match engine.db.get_facts_by_profile(&engine.profile_id, 50) {
            Ok(facts) => {
                self.facts = facts;
                self.current = 0;
                self.completed = 0;
            }
            Err(e) => tracing::error!("Failed to load triage facts: {}", e),
        }
    }

    pub fn handle_key(
        &mut self,
        key: ratatui::crossterm::event::KeyCode,
        engine: &MemoryEngine,
    ) {
        use ratatui::crossterm::event::KeyCode;

        if self.facts.is_empty() || self.current >= self.facts.len() {
            return;
        }

        match key {
            KeyCode::Char('r') => {
                self.record_feedback(engine, "relevant");
                self.advance();
            }
            KeyCode::Char('i') => {
                self.record_feedback(engine, "irrelevant");
                self.advance();
            }
            KeyCode::Char('p') => {
                self.record_feedback(engine, "partial");
                self.advance();
            }
            KeyCode::Char('s') => {
                self.advance();
            }
            KeyCode::Char('d') => {
                let fact = &self.facts[self.current];
                let _ = engine.db.delete_fact(&fact.fact_id);
                self.facts.remove(self.current);
                if self.current >= self.facts.len() && !self.facts.is_empty() {
                    self.current = self.facts.len() - 1;
                }
                self.completed += 1;
            }
            _ => {}
        }
    }

    fn record_feedback(&self, engine: &MemoryEngine, feedback_type: &str) {
        let fact = &self.facts[self.current];
        let _ = engine.db.store_feedback_record(&FeedbackRecord {
            feedback_id: new_id(),
            profile_id: engine.profile_id.clone(),
            query: String::new(),
            fact_id: fact.fact_id.clone(),
            feedback_type: feedback_type.into(),
            dwell_time_ms: 0,
            timestamp: now_iso(),
        });
    }

    pub fn advance(&mut self) {
        self.completed += 1;
        if self.current + 1 < self.facts.len() {
            self.current += 1;
        }
    }

    pub fn render(&self, frame: &mut ratatui::Frame, area: Rect) {
        if self.facts.is_empty() {
            let empty = Paragraph::new("No memories to triage.")
                .style(Style::new().fg(theme::MUTED))
                .block(
                    Block::bordered()
                        .title("Triage")
                        .border_style(Style::new().fg(theme::BORDER)),
                );
            frame.render_widget(empty, area);
            return;
        }

        let [header_area, content_area, meta_area, actions_area, progress_area] =
            Layout::vertical([
                Constraint::Length(1),
                Constraint::Fill(1),
                Constraint::Length(3),
                Constraint::Length(2),
                Constraint::Length(1),
            ])
            .areas(area);

        // Header
        let header = Line::from(vec![
            Span::styled("Triage", Style::new().fg(theme::FG_BRIGHT)),
            Span::styled(
                format!("  reviewing {} memories", self.facts.len()),
                Style::new().fg(theme::MUTED),
            ),
        ]);
        frame.render_widget(Paragraph::new(header), header_area);

        // Current memory content
        if let Some(fact) = self.facts.get(self.current) {
            let content = Paragraph::new(fact.content.as_str())
                .style(Style::new().fg(theme::FG_BRIGHT))
                .wrap(Wrap { trim: false })
                .block(
                    Block::bordered()
                        .title(format!("{} / {}", self.current + 1, self.facts.len()))
                        .border_style(Style::new().fg(theme::BORDER)),
                );
            frame.render_widget(content, content_area);

            // Metadata
            let meta = Paragraph::new(vec![
                Line::from(vec![
                    Span::styled("Type: ", Style::new().fg(theme::MUTED)),
                    Span::styled(
                        format!("{:?}", fact.fact_type),
                        Style::new().fg(theme::FG),
                    ),
                    Span::styled("   Confidence: ", Style::new().fg(theme::MUTED)),
                    Span::styled(
                        format!("{:.2}", fact.confidence),
                        Style::new().fg(theme::ORANGE),
                    ),
                ]),
                Line::from(vec![
                    Span::styled("Entities: ", Style::new().fg(theme::MUTED)),
                    Span::styled(
                        fact.canonical_entities.join(" "),
                        Style::new().fg(theme::PURPLE),
                    ),
                ]),
                Line::from(vec![
                    Span::styled("Importance: ", Style::new().fg(theme::MUTED)),
                    Span::styled(
                        format!("{:.1}", fact.importance),
                        Style::new().fg(theme::CYAN),
                    ),
                    Span::styled("   Created: ", Style::new().fg(theme::MUTED)),
                    Span::styled(&fact.created_at, Style::new().fg(theme::FG)),
                ]),
            ]);
            frame.render_widget(meta, meta_area);
        }

        // Action hints
        let actions = Paragraph::new(vec![Line::from(vec![
            Span::styled(" [r]", Style::new().fg(theme::GREEN)),
            Span::styled("elevant  ", Style::new().fg(theme::MUTED)),
            Span::styled("[i]", Style::new().fg(theme::RED)),
            Span::styled("rrelevant  ", Style::new().fg(theme::MUTED)),
            Span::styled("[p]", Style::new().fg(theme::ORANGE)),
            Span::styled("artial  ", Style::new().fg(theme::MUTED)),
            Span::styled("[e]", Style::new().fg(theme::CYAN)),
            Span::styled("dit  ", Style::new().fg(theme::MUTED)),
            Span::styled("[d]", Style::new().fg(theme::RED)),
            Span::styled("elete  ", Style::new().fg(theme::MUTED)),
            Span::styled("[s]", Style::new().fg(theme::MUTED)),
            Span::styled("kip  ", Style::new().fg(theme::MUTED)),
        ])]);
        frame.render_widget(actions, actions_area);

        // Progress bar
        let ratio = if self.facts.is_empty() {
            0.0
        } else {
            self.completed as f64 / self.facts.len() as f64
        };
        let gauge = Gauge::default()
            .gauge_style(Style::new().fg(theme::GREEN).bg(theme::SURFACE))
            .ratio(ratio.min(1.0))
            .label(format!("{}/{}", self.completed, self.facts.len()));
        frame.render_widget(gauge, progress_area);
    }
}
