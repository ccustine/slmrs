//! Command-line interface.
//!
//! Python source: cli/main.py + cli/commands.py + cli/json_output.py
//!
//! Submodules:
//!   app      -> cli/main.py (argument parser, subcommand definitions)
//!   commands -> cli/commands.py (command handler implementations)
//!   output   -> cli/json_output.py (JSON envelope formatting)

pub mod app;
pub mod commands;
pub mod output;
