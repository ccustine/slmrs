//! Service installation and management for launchd (macOS) and systemd (Linux).

use anyhow::{Context, Result};
use std::path::PathBuf;

/// Install the daemon as a system service.
pub fn install() -> Result<()> {
    #[cfg(target_os = "macos")]
    install_launchd()?;

    #[cfg(target_os = "linux")]
    install_systemd()?;

    #[cfg(not(any(target_os = "macos", target_os = "linux")))]
    anyhow::bail!("Service installation not supported on this OS");

    Ok(())
}

/// Uninstall the daemon service.
pub fn uninstall() -> Result<()> {
    #[cfg(target_os = "macos")]
    uninstall_launchd()?;

    #[cfg(target_os = "linux")]
    uninstall_systemd()?;

    #[cfg(not(any(target_os = "macos", target_os = "linux")))]
    anyhow::bail!("Service uninstallation not supported on this OS");

    Ok(())
}

#[cfg(target_os = "macos")]
fn launchd_plist_path() -> PathBuf {
    let home = dirs::home_dir().expect("home dir");
    home.join("Library/LaunchAgents/com.slmrs.daemon.plist")
}

#[cfg(target_os = "macos")]
fn install_launchd() -> Result<()> {
    let exe = std::env::current_exe().context("find current executable")?;
    let log_dir = dirs::home_dir().expect("home dir").join(".slmrs");
    std::fs::create_dir_all(&log_dir)?;

    let plist = format!(
        r#"<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
    <key>Label</key>
    <string>com.slmrs.daemon</string>
    <key>ProgramArguments</key>
    <array>
        <string>{exe}</string>
        <string>daemon</string>
        <string>start</string>
    </array>
    <key>RunAtLoad</key>
    <true/>
    <key>KeepAlive</key>
    <true/>
    <key>StandardOutPath</key>
    <string>{log_dir}/daemon.log</string>
    <key>StandardErrorPath</key>
    <string>{log_dir}/daemon.log</string>
    <key>EnvironmentVariables</key>
    <dict>
        <key>PATH</key>
        <string>/usr/local/bin:/usr/bin:/bin:/opt/homebrew/bin</string>
    </dict>
</dict>
</plist>"#,
        exe = exe.display(),
        log_dir = log_dir.display(),
    );

    let plist_path = launchd_plist_path();
    if let Some(parent) = plist_path.parent() {
        std::fs::create_dir_all(parent)?;
    }
    std::fs::write(&plist_path, &plist).context("write plist")?;

    // Load the service
    let status = std::process::Command::new("launchctl")
        .args(["load", "-w"])
        .arg(&plist_path)
        .status()
        .context("run launchctl load")?;

    if status.success() {
        println!("Installed launchd service: {}", plist_path.display());
        println!("Daemon will start automatically on login.");
    } else {
        anyhow::bail!("launchctl load failed");
    }

    Ok(())
}

#[cfg(target_os = "macos")]
fn uninstall_launchd() -> Result<()> {
    let plist_path = launchd_plist_path();

    if plist_path.exists() {
        let _ = std::process::Command::new("launchctl")
            .args(["unload", "-w"])
            .arg(&plist_path)
            .status();

        std::fs::remove_file(&plist_path).context("remove plist")?;
        println!("Uninstalled launchd service.");
    } else {
        println!("No launchd service found.");
    }

    Ok(())
}

#[cfg(target_os = "linux")]
fn systemd_unit_path() -> PathBuf {
    let home = dirs::home_dir().expect("home dir");
    home.join(".config/systemd/user/slmrs-daemon.service")
}

#[cfg(target_os = "linux")]
fn install_systemd() -> Result<()> {
    let exe = std::env::current_exe().context("find current executable")?;

    let unit = format!(
        r#"[Unit]
Description=slmrs daemon - SuperLocalMemory persistent server
After=default.target

[Service]
Type=simple
ExecStart={exe} daemon start
Restart=on-failure
RestartSec=5

[Install]
WantedBy=default.target
"#,
        exe = exe.display(),
    );

    let unit_path = systemd_unit_path();
    if let Some(parent) = unit_path.parent() {
        std::fs::create_dir_all(parent)?;
    }
    std::fs::write(&unit_path, &unit).context("write systemd unit")?;

    let reload = std::process::Command::new("systemctl")
        .args(["--user", "daemon-reload"])
        .status()
        .context("systemctl daemon-reload")?;

    if !reload.success() {
        anyhow::bail!("systemctl daemon-reload failed");
    }

    let enable = std::process::Command::new("systemctl")
        .args(["--user", "enable", "--now", "slmrs-daemon"])
        .status()
        .context("systemctl enable")?;

    if enable.success() {
        println!("Installed systemd user service: {}", unit_path.display());
        println!("Daemon will start automatically on login.");
    } else {
        anyhow::bail!("systemctl enable failed");
    }

    Ok(())
}

#[cfg(target_os = "linux")]
fn uninstall_systemd() -> Result<()> {
    let unit_path = systemd_unit_path();

    let _ = std::process::Command::new("systemctl")
        .args(["--user", "disable", "--now", "slmrs-daemon"])
        .status();

    if unit_path.exists() {
        std::fs::remove_file(&unit_path).context("remove unit file")?;
        let _ = std::process::Command::new("systemctl")
            .args(["--user", "daemon-reload"])
            .status();
        println!("Uninstalled systemd user service.");
    } else {
        println!("No systemd service found.");
    }

    Ok(())
}
