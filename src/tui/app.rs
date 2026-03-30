//! TUI application state and event loop.

use anyhow::Result;
use ratatui::crossterm::event::{self, Event, KeyCode, KeyEventKind};
use ratatui::layout::{Constraint, Layout};
use ratatui::style::Style;
use ratatui::widgets::{Block, Paragraph};
use ratatui::DefaultTerminal;
use ratatui::Frame;
use std::time::Duration;

use super::sidebar::Sidebar;
use super::status_bar;
use super::theme;
use super::views::recall::RecallView;
use super::views::recent::RecentView;
use super::views::triage::TriageView;
use crate::config::SLMConfig;
use crate::daemon::client::DaemonConnection;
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
    pub recent_view: RecentView,
    pub recall_view: RecallView,
    pub triage_view: TriageView,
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
            recent_view,
            recall_view: RecallView::new(),
            triage_view: TriageView::new(),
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
                        self.handle_key(key.code);
                    }
                }
            }

            // Check for daemon events (non-blocking)
            self.poll_daemon_events().await;
        }

        Ok(())
    }

    fn handle_key(&mut self, key: KeyCode) {
        // Global quit
        if key == KeyCode::Char('q') {
            self.should_quit = true;
            return;
        }

        // Delegate to active view first - views consume their own keys
        match self.active_view {
            ActiveView::Recent => {
                match key {
                    KeyCode::Char('j') | KeyCode::Down
                    | KeyCode::Char('k') | KeyCode::Up
                    | KeyCode::Char('R') => {
                        self.recent_view.handle_key(key, &self.engine);
                        return;
                    }
                    _ => {}
                }
            }
            ActiveView::Recall => {
                if self.recall_view.input_focused {
                    self.recall_view.handle_key(key, &self.engine);
                    return;
                }
                match key {
                    KeyCode::Char('i') | KeyCode::Char('t') => {
                        self.recall_view.handle_key(key, &self.engine);
                        return;
                    }
                    KeyCode::Char('j') | KeyCode::Down
                    | KeyCode::Char('k') | KeyCode::Up if !self.recall_view.results.is_empty() => {
                        self.recall_view.handle_key(key, &self.engine);
                        return;
                    }
                    _ => {}
                }
            }
            ActiveView::Triage => {
                match key {
                    KeyCode::Char('r') | KeyCode::Char('i') | KeyCode::Char('p')
                    | KeyCode::Char('s') | KeyCode::Char('d') => {
                        self.triage_view.handle_key(key, &self.engine);
                        return;
                    }
                    _ => {}
                }
            }
            _ => {}
        }

        // Sidebar navigation
        match key {
            KeyCode::Char('j') | KeyCode::Down => self.sidebar.next(),
            KeyCode::Char('k') | KeyCode::Up => self.sidebar.previous(),
            KeyCode::Enter => {
                if let Some(view) = self.sidebar.select() {
                    self.switch_view(view);
                }
            }
            KeyCode::Char('l') | KeyCode::Right => self.sidebar.expand(),
            KeyCode::Char('h') | KeyCode::Left => self.sidebar.collapse(),
            KeyCode::Char(c) if c.is_ascii_digit() => {
                let num = c.to_digit(10).unwrap() as usize;
                if num >= 1 && num <= 5 {
                    self.sidebar.jump_to_section(num);
                }
            }
            KeyCode::Char('?') => {} // TODO: help overlay
            _ => {}
        }
    }

    fn switch_view(&mut self, view: ActiveView) {
        self.active_view = view;
        match view {
            ActiveView::Recent => self.recent_view.load(&self.engine),
            ActiveView::Triage => self.triage_view.load(&self.engine),
            _ => {}
        }
    }

    async fn poll_daemon_events(&mut self) {
        // Will be implemented when event streaming is wired up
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

        // Sidebar
        self.sidebar.render(frame, sidebar, self.active_view);

        // Main panel - render active view
        match self.active_view {
            ActiveView::Recent => self.recent_view.render(frame, main),
            ActiveView::Recall => self.recall_view.render(frame, main),
            ActiveView::Triage => self.triage_view.render(frame, main),
            _ => {
                let placeholder = Paragraph::new(format!(
                    "  {:?} view - not yet implemented",
                    self.active_view
                ))
                .style(Style::new().fg(theme::MUTED))
                .block(
                    Block::bordered()
                        .border_style(Style::new().fg(theme::BORDER))
                        .style(Style::new().bg(theme::BG)),
                );
                frame.render_widget(placeholder, main);
            }
        }

        // Status bar
        let fact_count = self.engine.db.get_fact_count(&self.engine.profile_id).unwrap_or(0);
        status_bar::render(frame, footer, &status_bar::StatusBarData {
            mode: self.engine.config.mode,
            profile: self.engine.profile_id.clone(),
            fact_count,
            daemon_connected: self.daemon_conn.is_some(),
            pending_events: 0,
        });
    }
}
