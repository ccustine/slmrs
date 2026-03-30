//! Ratatui-based terminal user interface for slmrs.
//!
//! The TUI runs its own MemoryEngine with direct SQLite access (WAL)
//! and connects to the daemon via Unix domain socket for real-time
//! event streaming.

pub mod app;
pub mod clipboard;
pub mod command_palette;
pub mod help;
pub mod sidebar;
pub mod status_bar;
pub mod theme;
pub mod views;
pub mod widgets;

use anyhow::Result;

/// Entry point for the TUI. Called when `slmrs` is run with no arguments
/// in an interactive terminal.
pub async fn run() -> Result<()> {
    let mut terminal = ratatui::init();
    let result = app::App::new().await?.run(&mut terminal).await;
    ratatui::restore();
    result
}
