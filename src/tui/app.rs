//! TUI application state and event loop.

use anyhow::Result;
use ratatui::crossterm::event::{self, Event, KeyCode, KeyEventKind, KeyModifiers};
use ratatui::layout::{Constraint, Layout};
use ratatui::style::Style;
use ratatui::widgets::Paragraph;
use ratatui::DefaultTerminal;
use ratatui::Frame;
use std::time::Duration;

use super::command_palette::CommandPalette;
use super::help::HelpOverlay;
use super::sidebar::Sidebar;
use super::status_bar;
use super::theme;
use super::views::audit::AuditView;
use super::views::entities::EntitiesView;
use super::views::events::EventsOverlay;
use super::views::export::ExportView;
use super::views::graph::GraphView;
use super::views::health::HealthView;
use super::views::lifecycle::LifecycleView;
use super::views::math_health::MathHealthView;
use super::views::mode::ModeView;
use super::views::outcomes::OutcomesView;
use super::views::patterns::PatternsView;
use super::views::profiles::ProfilesView;
use super::views::recall::RecallView;
use super::views::recent::RecentView;
use super::views::remember::RememberView;
use super::views::search::SearchView;
use super::views::settings::SettingsView;
use super::views::status::StatusView;
use super::views::triage::TriageView;
use crate::config::SLMConfig;
use crate::daemon::client::DaemonConnection;
use crate::daemon::protocol::DaemonMessage;
use crate::engine::MemoryEngine;

/// Which sidebar section is active.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Section {
    Memories,
    Knowledge,
    System,
    Learning,
    Compliance,
}

/// Which view is displayed in the main panel.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum ActiveView {
    Recent,
    Recall,
    Search,
    Triage,
    Remember,
    Graph,
    Entities,
    Status,
    Health,
    MathHealth,
    Profiles,
    Mode,
    Settings,
    Patterns,
    Outcomes,
    AuditTrail,
    Lifecycle,
    Export,
}

pub struct App {
    pub engine: MemoryEngine,
    pub daemon_conn: Option<DaemonConnection>,
    pub active_view: ActiveView,
    pub sidebar: Sidebar,
    pub sidebar_focused: bool,
    pub recent_view: RecentView,
    pub recall_view: RecallView,
    pub search_view: SearchView,
    pub triage_view: TriageView,
    pub status_view: StatusView,
    pub health_view: HealthView,
    pub math_health_view: MathHealthView,
    pub profiles_view: ProfilesView,
    pub mode_view: ModeView,
    pub settings_view: SettingsView,
    pub remember_view: RememberView,
    pub graph_view: GraphView,
    pub entities_view: EntitiesView,
    pub patterns_view: PatternsView,
    pub outcomes_view: OutcomesView,
    pub audit_view: AuditView,
    pub lifecycle_view: LifecycleView,
    pub export_view: ExportView,
    pub events_overlay: EventsOverlay,
    pub command_palette: CommandPalette,
    pub help_overlay: HelpOverlay,
    pub should_quit: bool,
}

impl App {
    pub async fn new() -> Result<Self> {
        let config = SLMConfig::load(None)?;
        let engine = MemoryEngine::initialize(config)?;

        // Try to connect to daemon for events (non-fatal if unavailable)
        let daemon_conn = match crate::daemon::client::connect().await {
            Ok(mut conn) => {
                let _ = conn.subscribe().await;
                Some(conn)
            }
            Err(_) => None,
        };

        let mut recent_view = RecentView::new();
        recent_view.load(&engine);

        Ok(Self {
            engine,
            daemon_conn,
            active_view: ActiveView::Recent,
            sidebar: Sidebar::new(),
            sidebar_focused: true,
            recent_view,
            recall_view: RecallView::new(),
            search_view: SearchView::new(),
            triage_view: TriageView::new(),
            status_view: StatusView::new(),
            health_view: HealthView::new(),
            math_health_view: MathHealthView::new(),
            profiles_view: ProfilesView::new(),
            mode_view: ModeView::new(),
            settings_view: SettingsView::new(),
            remember_view: RememberView::new(),
            graph_view: GraphView::new(),
            entities_view: EntitiesView::new(),
            patterns_view: PatternsView::new(),
            outcomes_view: OutcomesView::new(),
            audit_view: AuditView::new(),
            lifecycle_view: LifecycleView::new(),
            export_view: ExportView::new(),
            events_overlay: EventsOverlay::new(),
            command_palette: CommandPalette::new(),
            help_overlay: HelpOverlay::new(),
            should_quit: false,
        })
    }

    pub async fn run(&mut self, terminal: &mut DefaultTerminal) -> Result<()> {
        while !self.should_quit {
            terminal.draw(|frame| self.render(frame))?;

            // Poll for keyboard events with a short timeout
            // so we can also check for daemon events
            if event::poll(Duration::from_millis(50))? {
                if let Event::Key(key) = event::read()? {
                    if key.kind == KeyEventKind::Press {
                        self.handle_key(key.code, key.modifiers);
                    }
                }
            }

            // Check for daemon events (non-blocking)
            self.poll_daemon_events().await;
        }

        Ok(())
    }

    fn handle_key(&mut self, key: KeyCode, modifiers: KeyModifiers) {
        // Help overlay captures ? to close, ignores everything else
        if self.help_overlay.visible {
            if key == KeyCode::Char('?') || key == KeyCode::Esc {
                self.help_overlay.toggle();
            }
            return;
        }

        // Command palette captures all keys when visible
        if self.command_palette.visible {
            if let Some(view) = self.command_palette.handle_key(key) {
                self.switch_view(view);
                self.sidebar_focused = false;
            }
            return;
        }

        // Input mode captures ALL keys (except Tab) for views with text input
        if self.active_view == ActiveView::Recall && self.recall_view.input_focused {
            if key == KeyCode::Tab {
                self.sidebar_focused = !self.sidebar_focused;
            } else {
                self.recall_view.handle_key(key, &self.engine);
            }
            return;
        }
        if self.active_view == ActiveView::Search && self.search_view.input_focused {
            if key == KeyCode::Tab {
                self.sidebar_focused = !self.sidebar_focused;
            } else {
                self.search_view.handle_key(key, &self.engine);
            }
            return;
        }

        // Global keys (work regardless of focus)
        match key {
            KeyCode::Char('?') => {
                self.help_overlay.toggle();
                return;
            }
            KeyCode::Char('/') => {
                self.command_palette.open();
                return;
            }
            KeyCode::Char('e') if modifiers.contains(KeyModifiers::NONE) && self.sidebar_focused => {
                self.events_overlay.toggle();
                return;
            }
            KeyCode::Char('q') => {
                self.should_quit = true;
                return;
            }
            KeyCode::Tab => {
                self.sidebar_focused = !self.sidebar_focused;
                return;
            }
            KeyCode::Char(c) if c.is_ascii_digit() && c != '0' => {
                // 1-5 jumps to sidebar section, but only when sidebar is focused
                // or no view is actively consuming input
                if self.sidebar_focused {
                    let num = c.to_digit(10).unwrap() as usize;
                    if num <= 5 {
                        self.sidebar.jump_to_section(num);
                    }
                    return;
                }
                // Otherwise let it fall through to the active view
            }
            _ => {}
        }

        if self.sidebar_focused {
            // Sidebar navigation
            match key {
                KeyCode::Char('j') | KeyCode::Down => self.sidebar.next(),
                KeyCode::Char('k') | KeyCode::Up => self.sidebar.previous(),
                KeyCode::Enter => {
                    if let Some(view) = self.sidebar.select() {
                        self.switch_view(view);
                        self.sidebar_focused = false; // auto-focus main panel
                    }
                }
                KeyCode::Char('l') | KeyCode::Right => {
                    // Expand section, or if on a leaf item, switch focus to main
                    self.sidebar.expand();
                }
                KeyCode::Char('h') | KeyCode::Left => self.sidebar.collapse(),
                _ => {}
            }
        } else {
            // Main panel - delegate everything to the active view
            match self.active_view {
                ActiveView::Recent => self.recent_view.handle_key(key, &self.engine),
                ActiveView::Recall => self.recall_view.handle_key(key, &self.engine),
                ActiveView::Search => self.search_view.handle_key(key, &self.engine),
                ActiveView::Triage => self.triage_view.handle_key(key, &self.engine),
                ActiveView::Status => self.status_view.handle_key(key, &self.engine),
                ActiveView::Health => self.health_view.handle_key(key, &self.engine),
                ActiveView::MathHealth => self.math_health_view.handle_key(key, &self.engine),
                ActiveView::Profiles => self.profiles_view.handle_key(key, &self.engine),
                ActiveView::Mode => self.mode_view.handle_key(key, &self.engine),
                ActiveView::Settings => self.settings_view.handle_key(key, &self.engine),
                ActiveView::Remember => self.remember_view.handle_key(key, modifiers, &self.engine),
                ActiveView::Graph => self.graph_view.handle_key(key, &self.engine),
                ActiveView::Entities => self.entities_view.handle_key(key, &self.engine),
                ActiveView::Patterns => self.patterns_view.handle_key(key, &self.engine),
                ActiveView::Outcomes => self.outcomes_view.handle_key(key),
                ActiveView::AuditTrail => self.audit_view.handle_key(key, &self.engine),
                ActiveView::Lifecycle => self.lifecycle_view.handle_key(key, &self.engine),
                ActiveView::Export => self.export_view.handle_key(key),
            }
        }
    }

    fn switch_view(&mut self, view: ActiveView) {
        self.active_view = view;
        match view {
            ActiveView::Recent => self.recent_view.load(&self.engine),
            ActiveView::Triage => self.triage_view.load(&self.engine),
            ActiveView::Status => self.status_view.load(&self.engine),
            ActiveView::Health => self.health_view.load(&self.engine),
            ActiveView::MathHealth => self.math_health_view.load(&self.engine),
            ActiveView::Profiles => self.profiles_view.load(&self.engine),
            ActiveView::Mode => self.mode_view.load(&self.engine),
            ActiveView::Settings => self.settings_view.load(&self.engine),
            ActiveView::Graph => self.graph_view.load(&self.engine),
            ActiveView::Entities => self.entities_view.load(&self.engine),
            ActiveView::Patterns => self.patterns_view.load(&self.engine),
            ActiveView::AuditTrail => self.audit_view.load(&self.engine),
            ActiveView::Lifecycle => self.lifecycle_view.load(&self.engine),
            _ => {}
        }
    }

    async fn poll_daemon_events(&mut self) {
        if let Some(ref mut conn) = self.daemon_conn {
            // Non-blocking check for events (1ms timeout)
            match tokio::time::timeout(
                std::time::Duration::from_millis(1),
                conn.recv(),
            )
            .await
            {
                Ok(Ok(Some(DaemonMessage::Event { event }))) => {
                    self.events_overlay.push(event);
                }
                Ok(Ok(Some(_))) => {
                    // McpResponse or Error - not expected on event subscription
                }
                Ok(Ok(None)) => {
                    // Daemon disconnected
                    self.daemon_conn = None;
                }
                Ok(Err(_)) => {
                    // Connection error
                    self.daemon_conn = None;
                }
                Err(_) => {} // Timeout - no event available, that's fine
            }
        }
    }

    fn render(&mut self, frame: &mut Frame) {
        let [header, body, footer] = Layout::vertical([
            Constraint::Length(1),
            Constraint::Fill(1),
            Constraint::Length(1),
        ])
        .areas(frame.area());

        let [sidebar, main] = Layout::horizontal([
            Constraint::Length(26),
            Constraint::Fill(1),
        ])
        .areas(body);

        // Header
        let header_text =
            Paragraph::new(" slmrs ").style(Style::new().fg(theme::BG).bg(theme::BLUE));
        frame.render_widget(header_text, header);

        // Sidebar (highlight border when focused)
        self.sidebar.render(frame, sidebar, self.active_view, self.sidebar_focused);

        // Main panel - render active view
        match self.active_view {
            ActiveView::Recent => self.recent_view.render(frame, main),
            ActiveView::Recall => self.recall_view.render(frame, main),
            ActiveView::Search => self.search_view.render(frame, main),
            ActiveView::Triage => self.triage_view.render(frame, main),
            ActiveView::Status => self.status_view.render(frame, main),
            ActiveView::Health => self.health_view.render(frame, main),
            ActiveView::MathHealth => self.math_health_view.render(frame, main),
            ActiveView::Profiles => self.profiles_view.render(frame, main),
            ActiveView::Mode => self.mode_view.render(frame, main),
            ActiveView::Settings => self.settings_view.render(frame, main),
            ActiveView::Remember => self.remember_view.render(frame, main),
            ActiveView::Graph => self.graph_view.render(frame, main),
            ActiveView::Entities => self.entities_view.render(frame, main),
            ActiveView::Patterns => self.patterns_view.render(frame, main),
            ActiveView::Outcomes => self.outcomes_view.render(frame, main),
            ActiveView::AuditTrail => self.audit_view.render(frame, main),
            ActiveView::Lifecycle => self.lifecycle_view.render(frame, main),
            ActiveView::Export => self.export_view.render(frame, main),
        }

        // Status bar
        let fact_count = self.engine.db.get_fact_count(&self.engine.profile_id).unwrap_or(0);
        status_bar::render(frame, footer, &status_bar::StatusBarData {
            mode: self.engine.config.mode,
            profile: self.engine.profile_id.clone(),
            fact_count,
            daemon_connected: self.daemon_conn.is_some(),
            pending_events: self.events_overlay.pending_count(),
        });

        // Overlays (rendered last, on top of everything)
        self.events_overlay.render(frame, frame.area());
        self.help_overlay.render(frame, frame.area());
        self.command_palette.render(frame, frame.area());
    }
}
