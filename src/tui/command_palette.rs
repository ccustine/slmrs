//! Command palette - fuzzy-match overlay for navigating views.
//! Triggered by '/' key, renders as a centered popup.

use ratatui::layout::{Constraint, Flex, Layout, Rect};
use ratatui::style::{Modifier, Style};
use ratatui::text::{Line, Span};
use ratatui::widgets::{Block, Clear, List, ListItem, ListState, Paragraph};

use super::app::ActiveView;
use super::theme;

/// An entry in the filtered palette list.
#[derive(Clone)]
pub struct PaletteEntry {
    pub label: &'static str,
    pub view: ActiveView,
    pub score: f64,
}

/// All views available in the palette.
const ALL_VIEWS: &[(&str, ActiveView)] = &[
    ("Recent", ActiveView::Recent),
    ("Recall", ActiveView::Recall),
    ("Search", ActiveView::Search),
    ("Triage", ActiveView::Triage),
    ("Remember", ActiveView::Remember),
    ("Graph", ActiveView::Graph),
    ("Entities", ActiveView::Entities),
    ("Status", ActiveView::Status),
    ("Health", ActiveView::Health),
    ("Math Health", ActiveView::MathHealth),
    ("Profiles", ActiveView::Profiles),
    ("Mode", ActiveView::Mode),
    ("Settings", ActiveView::Settings),
    ("Patterns", ActiveView::Patterns),
    ("Outcomes", ActiveView::Outcomes),
    ("Audit Trail", ActiveView::AuditTrail),
    ("Lifecycle", ActiveView::Lifecycle),
    ("Export", ActiveView::Export),
];

pub struct CommandPalette {
    pub visible: bool,
    pub input: String,
    pub matches: Vec<PaletteEntry>,
    pub list_state: ListState,
}

impl CommandPalette {
    pub fn new() -> Self {
        let matches = ALL_VIEWS
            .iter()
            .map(|(label, view)| PaletteEntry {
                label,
                view: *view,
                score: 1.0,
            })
            .collect();

        Self {
            visible: false,
            input: String::new(),
            matches,
            list_state: ListState::default().with_selected(Some(0)),
        }
    }

    pub fn open(&mut self) {
        self.visible = true;
        self.input.clear();
        self.update_matches();
        self.list_state.select(Some(0));
    }

    pub fn close(&mut self) {
        self.visible = false;
    }

    /// Handle a key press. Returns Some(ActiveView) if a selection was made.
    pub fn handle_key(
        &mut self,
        key: ratatui::crossterm::event::KeyCode,
    ) -> Option<ActiveView> {
        use ratatui::crossterm::event::KeyCode;

        match key {
            KeyCode::Esc => {
                self.close();
                None
            }
            KeyCode::Enter => {
                let result = self.selected_view();
                self.close();
                result
            }
            KeyCode::Down | KeyCode::Tab => {
                self.next();
                None
            }
            KeyCode::Up => {
                self.prev();
                None
            }
            KeyCode::Char(c) => {
                self.input.push(c);
                self.update_matches();
                None
            }
            KeyCode::Backspace => {
                self.input.pop();
                self.update_matches();
                None
            }
            _ => None,
        }
    }

    fn selected_view(&self) -> Option<ActiveView> {
        let idx = self.list_state.selected()?;
        self.matches.get(idx).map(|e| e.view)
    }

    fn next(&mut self) {
        if self.matches.is_empty() {
            return;
        }
        let i = self.list_state.selected().unwrap_or(0);
        self.list_state.select(Some((i + 1) % self.matches.len()));
    }

    fn prev(&mut self) {
        if self.matches.is_empty() {
            return;
        }
        let i = self.list_state.selected().unwrap_or(0);
        self.list_state
            .select(Some(if i == 0 { self.matches.len() - 1 } else { i - 1 }));
    }

    fn update_matches(&mut self) {
        if self.input.is_empty() {
            self.matches = ALL_VIEWS
                .iter()
                .map(|(label, view)| PaletteEntry {
                    label,
                    view: *view,
                    score: 1.0,
                })
                .collect();
        } else {
            let query = self.input.to_lowercase();
            let mut scored: Vec<PaletteEntry> = ALL_VIEWS
                .iter()
                .map(|(label, view)| {
                    let score = strsim::jaro_winkler(&query, &label.to_lowercase());
                    PaletteEntry {
                        label,
                        view: *view,
                        score,
                    }
                })
                .filter(|e| e.score > 0.5)
                .collect();

            scored.sort_by(|a, b| b.score.partial_cmp(&a.score).unwrap_or(std::cmp::Ordering::Equal));
            self.matches = scored;
        }

        if self.matches.is_empty() {
            self.list_state.select(None);
        } else {
            self.list_state.select(Some(0));
        }
    }

    pub fn render(&mut self, frame: &mut ratatui::Frame, area: Rect) {
        if !self.visible {
            return;
        }

        // Centered popup: 40 wide, up to 14 tall
        let popup_width = 40u16.min(area.width.saturating_sub(4));
        let popup_height = (self.matches.len() as u16 + 4).min(14).min(area.height.saturating_sub(4));

        let [popup_area] = Layout::vertical([Constraint::Length(popup_height)])
            .flex(Flex::Center)
            .areas(
                Layout::horizontal([Constraint::Length(popup_width)])
                    .flex(Flex::Center)
                    .areas::<1>(area)[0],
            );

        // Clear the area behind the popup
        frame.render_widget(Clear, popup_area);

        let [input_area, list_area] = Layout::vertical([
            Constraint::Length(3),
            Constraint::Fill(1),
        ])
        .areas(popup_area);

        // Input field
        let cursor_hint = if self.input.is_empty() { "" } else { "_ " };
        let input_text = if self.input.is_empty() {
            "Type to filter views...".to_string()
        } else {
            format!("{}{}", self.input, cursor_hint)
        };
        let input_style = if self.input.is_empty() {
            Style::new().fg(theme::MUTED)
        } else {
            Style::new().fg(theme::FG_BRIGHT)
        };
        let input = Paragraph::new(input_text).style(input_style).block(
            Block::bordered()
                .title("Command Palette")
                .border_style(Style::new().fg(theme::BLUE))
                .style(Style::new().bg(theme::SURFACE)),
        );
        frame.render_widget(input, input_area);

        // Filtered list
        let items: Vec<ListItem> = self
            .matches
            .iter()
            .map(|entry| {
                let score_str = if !self.input.is_empty() {
                    format!(" ({:.0}%)", entry.score * 100.0)
                } else {
                    String::new()
                };
                let line = Line::from(vec![
                    Span::styled(format!("  {}", entry.label), Style::new().fg(theme::FG_BRIGHT)),
                    Span::styled(score_str, Style::new().fg(theme::MUTED)),
                ]);
                ListItem::new(line)
            })
            .collect();

        let list = List::new(items)
            .block(
                Block::bordered()
                    .border_style(Style::new().fg(theme::BLUE))
                    .style(Style::new().bg(theme::SURFACE)),
            )
            .highlight_style(
                Style::new()
                    .bg(theme::SELECTION)
                    .add_modifier(Modifier::BOLD),
            );

        frame.render_stateful_widget(list, list_area, &mut self.list_state);
    }
}
