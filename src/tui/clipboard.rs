//! Clipboard support via system commands.

use std::io::Write;
use std::process::{Command, Stdio};

/// Copy text to the system clipboard. Errors are silently ignored.
pub fn copy(text: &str) {
    let _ = copy_inner(text);
}

fn copy_inner(text: &str) -> Result<(), Box<dyn std::error::Error>> {
    #[cfg(target_os = "macos")]
    let mut child = Command::new("pbcopy")
        .stdin(Stdio::piped())
        .spawn()?;

    #[cfg(target_os = "linux")]
    let mut child = Command::new("xclip")
        .args(["-selection", "clipboard"])
        .stdin(Stdio::piped())
        .spawn()?;

    #[cfg(not(any(target_os = "macos", target_os = "linux")))]
    return Ok(());

    if let Some(mut stdin) = child.stdin.take() {
        stdin.write_all(text.as_bytes())?;
    }
    child.wait()?;
    Ok(())
}
