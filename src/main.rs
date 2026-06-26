//! Binary entry point.
//!
//! Python source: cli/main.py (main() function, argument parser, command dispatch).
//! The MCP server codepath corresponds to mcp/server.py's stdio entry point.

use clap::Parser;
use std::process;

use slmrs::cli::app::{Command, SlmCli};
use slmrs::cli::commands::{self, CmdCtx};

fn main() {
    let cli = SlmCli::parse();

    // No subcommand: launch TUI if interactive, print help otherwise
    if cli.command.is_none() {
        if atty::is(atty::Stream::Stdout) {
            let rt = tokio::runtime::Runtime::new().expect("failed to create tokio runtime");
            if let Err(e) = rt.block_on(slmrs::tui::run()) {
                eprintln!("TUI error: {:#}", e);
                process::exit(1);
            }
        } else {
            use clap::CommandFactory;
            SlmCli::command().print_help().unwrap();
        }
        return;
    }

    let command = cli.command.unwrap();

    // MCP subcommand - try shim mode first if daemon is running
    if matches!(command, Command::Mcp) {
        let rt = tokio::runtime::Runtime::new().expect("failed to create tokio runtime");
        if let Err(e) = rt.block_on(async {
            if slmrs::daemon::client::is_daemon_running().await {
                slmrs::mcp::server::run_stdio_shim().await
            } else {
                slmrs::mcp::server::run_stdio().await
            }
        }) {
            eprintln!("MCP server error: {:#}", e);
            process::exit(1);
        }
        return;
    }

    // Daemon subcommand - async runtime needed for 'start'
    if let Command::Daemon { ref action, port } = command {
        match action.as_str() {
            "start" => {
                let rt = tokio::runtime::Runtime::new().expect("failed to create tokio runtime");
                if let Err(e) = rt.block_on(slmrs::daemon::server::run_daemon(port)) {
                    eprintln!("Daemon error: {:#}", e);
                    process::exit(1);
                }
                return;
            }
            "stop" => {
                if let Err(e) = slmrs::daemon::server::stop_daemon() {
                    eprintln!("Error: {:#}", e);
                    process::exit(1);
                }
                return;
            }
            "status" => {
                if let Err(e) = slmrs::daemon::server::daemon_status() {
                    eprintln!("Error: {:#}", e);
                    process::exit(1);
                }
                return;
            }
            "install" => {
                if let Err(e) = slmrs::daemon::service::install() {
                    eprintln!("Error: {:#}", e);
                    process::exit(1);
                }
                return;
            }
            "uninstall" => {
                if let Err(e) = slmrs::daemon::service::uninstall() {
                    eprintln!("Error: {:#}", e);
                    process::exit(1);
                }
                return;
            }
            "logs" => {
                let log_path = dirs::home_dir()
                    .expect("home dir")
                    .join(".slmrs/daemon.log");
                if log_path.exists() {
                    let _ = std::process::Command::new("tail")
                        .args(["-f", "-n", "50"])
                        .arg(&log_path)
                        .status();
                } else {
                    eprintln!("No daemon log found at {}", log_path.display());
                    process::exit(1);
                }
                return;
            }
            other => {
                eprintln!("Unknown daemon action: {}. Use: start, stop, status, install, uninstall, logs", other);
                process::exit(1);
            }
        }
    }

    // Build shared context (loads config, opens DB)
    let mut ctx = match CmdCtx::new(cli.profile.as_deref()) {
        Ok(c) => c,
        Err(e) => {
            if cli.json {
                slmrs::cli::output::json_error("init", "INIT_ERROR", &e.to_string());
            } else {
                eprintln!("Error: {}", e);
            }
            process::exit(1);
        }
    };
    ctx.json = cli.json;

    let result = match command {
        Command::Remember {
            ref content,
            ref tags,
            importance,
            ref session_id,
        } => commands::cmd_remember(&ctx, content, tags, importance, session_id.as_deref()),

        Command::Recall { ref query, limit } => commands::cmd_recall(&ctx, query, limit),

        Command::Search { ref query, limit } => commands::cmd_search(&ctx, query, limit),

        Command::Status => commands::cmd_status(&ctx),

        Command::Mode {
            ref action,
            ref value,
        } => commands::cmd_mode(&ctx, action.as_deref(), value.as_deref()),

        Command::Profile {
            ref action,
            ref name,
        } => commands::cmd_profile(&ctx, action, name.as_deref()),

        Command::Health => commands::cmd_health(&ctx),

        Command::Version => commands::cmd_version(&ctx),

        Command::Export => commands::cmd_export(&ctx),

        Command::Compact { dry_run } => commands::cmd_compact(&ctx, dry_run),

        Command::List { limit } => commands::cmd_list(&ctx, limit),

        Command::Delete { ref fact_id, yes } => commands::cmd_delete(&ctx, fact_id, yes),

        Command::Trace { ref query } => commands::cmd_trace(&ctx, query),

        Command::Warmup => commands::cmd_warmup(&ctx),

        Command::Connect { ref ide, list } => commands::cmd_connect(&ctx, ide.as_deref(), list),

        Command::Consolidate { lightweight } => commands::cmd_consolidate(&ctx, lightweight),

        Command::Migrate => commands::cmd_migrate(&ctx),

        Command::Doctor => commands::cmd_doctor(&ctx),

        Command::RebuildFts => commands::cmd_rebuild_fts(&ctx),

        Command::Forget { ref query, yes } => commands::cmd_forget(&ctx, query, yes),

        Command::Update { ref fact_id, ref content } => commands::cmd_update(&ctx, fact_id, content),

        Command::Observe { ref content, async_mode } => commands::cmd_observe(&ctx, content.as_deref(), async_mode),

        Command::PruneGraph { max_degree, dry_run } => commands::cmd_prune_graph(&ctx, max_degree, dry_run),

        Command::Backup => commands::cmd_backup(&ctx),

        Command::SessionContext { ref query } => commands::cmd_session_context(&ctx, query.as_deref()),

        Command::ImportSessions { ref dir, ref since, dry_run, skip_llm } =>
            commands::cmd_import_sessions(&ctx, dir.as_deref(), since.as_deref(), dry_run, skip_llm),

        Command::ReEmbed { dimension, include_missing, dry_run } =>
            commands::cmd_re_embed(&ctx, dimension, include_missing, dry_run),

        Command::Hooks { ref action, ref config_dir } => commands::cmd_hooks(&ctx, action, config_dir.as_deref()),

        Command::Dashboard { port } => commands::cmd_dashboard(&ctx, port),

        Command::Mcp => unreachable!(), // handled above
        Command::Daemon { .. } => unreachable!(), // handled above
    };

    if let Err(e) = result {
        if cli.json {
            slmrs::cli::output::json_error("error", "COMMAND_ERROR", &e.to_string());
        } else {
            eprintln!("Error: {:#}", e);
        }
        process::exit(1);
    }
}
