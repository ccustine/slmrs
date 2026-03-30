//! Profile management view.

use ratatui::layout::Rect;
use ratatui::style::{Modifier, Style};
use ratatui::text::{Line, Span};
use ratatui::widgets::{Block, List, ListItem, ListState};

use crate::engine::MemoryEngine;
use crate::models::Profile;
use crate::tui::theme;

pub struct ProfilesView {
    pub profiles: Vec<Profile>,
    pub list_state: ListState,
    pub active_profile: String,
    pub confirm_delete: Option<usize>,
    pub message: Option<String>,
}

impl ProfilesView {
    pub fn new() -> Self {
        Self {
            profiles: Vec::new(),
            list_state: ListState::default(),
            active_profile: String::new(),
            confirm_delete: None,
            message: None,
        }
    }

    pub fn load(&mut self, engine: &MemoryEngine) {
        self.active_profile = engine.profile_id.clone();
        match engine.db.get_profiles() {
            Ok(profiles) => {
                self.profiles = profiles;
                if !self.profiles.is_empty() && self.list_state.selected().is_none() {
                    self.list_state.select(Some(0));
                }
            }
            Err(e) => {
                tracing::error!("Failed to load profiles: {}", e);
                self.message = Some(format!("Error: {}", e));
            }
        }
    }

    pub fn handle_key(
        &mut self,
        key: ratatui::crossterm::event::KeyCode,
        engine: &MemoryEngine,
    ) {
        use ratatui::crossterm::event::KeyCode;

        // Handle delete confirmation
        if let Some(idx) = self.confirm_delete {
            match key {
                KeyCode::Char('y') | KeyCode::Char('Y') => {
                    if let Some(profile) = self.profiles.get(idx) {
                        match engine.db.delete_profile(&profile.profile_id) {
                            Ok(true) => {
                                self.message = Some(format!("Deleted profile: {}", profile.profile_id));
                                self.confirm_delete = None;
                                self.load(engine);
                            }
                            Ok(false) => {
                                self.message = Some("Cannot delete default profile".into());
                                self.confirm_delete = None;
                            }
                            Err(e) => {
                                self.message = Some(format!("Error: {}", e));
                                self.confirm_delete = None;
                            }
                        }
                    }
                }
                _ => {
                    self.confirm_delete = None;
                    self.message = None;
                }
            }
            return;
        }

        match key {
            KeyCode::Char('j') | KeyCode::Down => {
                if self.profiles.is_empty() { return; }
                let i = self.list_state.selected().unwrap_or(0);
                self.list_state.select(Some((i + 1) % self.profiles.len()));
                self.message = None;
            }
            KeyCode::Char('k') | KeyCode::Up => {
                if self.profiles.is_empty() { return; }
                let i = self.list_state.selected().unwrap_or(0);
                self.list_state.select(Some(if i == 0 { self.profiles.len() - 1 } else { i - 1 }));
                self.message = None;
            }
            KeyCode::Char('n') => {
                self.message = Some("Profile creation not yet available in TUI".into());
            }
            KeyCode::Char('d') => {
                if let Some(idx) = self.list_state.selected() {
                    if let Some(profile) = self.profiles.get(idx) {
                        if profile.profile_id == "default" {
                            self.message = Some("Cannot delete default profile".into());
                        } else {
                            self.confirm_delete = Some(idx);
                            self.message = Some(format!(
                                "Delete profile '{}'? (y/n)",
                                profile.profile_id
                            ));
                        }
                    }
                }
            }
            KeyCode::Char('R') => {
                self.load(engine);
                self.message = None;
            }
            _ => {}
        }
    }

    pub fn render(&mut self, frame: &mut ratatui::Frame, area: Rect) {
        let items: Vec<ListItem> = self
            .profiles
            .iter()
            .map(|p| {
                let active_marker = if p.profile_id == self.active_profile { " *" } else { "" };
                ListItem::new(vec![
                    Line::from(vec![
                        Span::styled(
                            format!("{}{}", p.name, active_marker),
                            Style::new().fg(theme::FG_BRIGHT),
                        ),
                        Span::styled(
                            format!("  [Mode {}]", p.mode),
                            Style::new().fg(theme::BLUE),
                        ),
                    ]),
                    Line::from(vec![Span::styled(
                        format!("   {}", if p.description.is_empty() { &p.profile_id } else { &p.description }),
                        Style::new().fg(theme::MUTED),
                    )]),
                ])
            })
            .collect();

        let mut title = String::from("Profiles");
        if let Some(msg) = &self.message {
            title = format!("Profiles - {}", msg);
        }

        let list = List::new(items)
            .block(
                Block::bordered()
                    .title(title)
                    .border_style(Style::new().fg(theme::BORDER))
                    .style(Style::new().bg(theme::BG)),
            )
            .highlight_style(
                Style::new()
                    .bg(theme::SURFACE)
                    .add_modifier(Modifier::BOLD),
            );

        frame.render_stateful_widget(list, area, &mut self.list_state);
    }
}
