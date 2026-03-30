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
use super::theme;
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

        Ok(Self {
            engine,
            daemon_conn,
            active_view: ActiveView::Recent,
            sidebar: Sidebar::new(),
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
        match key {
            KeyCode::Char('q') => self.should_quit = true,
            KeyCode::Char('j') | KeyCode::Down => self.sidebar.next(),
            KeyCode::Char('k') | KeyCode::Up => self.sidebar.previous(),
            KeyCode::Enter => {
                if let Some(view) = self.sidebar.select() {
                    self.active_view = view;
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

    async fn poll_daemon_events(&mut self) {
        // Will be implemented when views are added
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

        // Main panel placeholder
        let main_block = Block::bordered()
            .border_style(Style::new().fg(theme::BORDER))
            .style(Style::new().bg(theme::BG));
        frame.render_widget(main_block, main);

        // Status bar
        let daemon_status = if self.daemon_conn.is_some() {
            "* daemon"
        } else {
            "o daemon"
        };
        let status = format!(
            " Mode: {} | Profile: {} | {} ",
            self.engine.config.mode, self.engine.profile_id, daemon_status,
        );
        let status_bar =
            Paragraph::new(status).style(Style::new().fg(theme::MUTED).bg(theme::SURFACE));
        frame.render_widget(status_bar, footer);
    }
}
