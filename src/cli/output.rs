//! CLI output formatting - JSON envelope and text helpers.
//!
//! Python source: cli/json_output.py
//!
//! JsonEnvelope struct -> json_print() envelope format in cli/json_output.py
//! NextAction struct   -> next_actions list in JSON output
//!
//! Functions:
//!   json_success()             -> json_print() with success=True
//!   json_success_with_actions() -> json_print() with next_actions
//!   json_error()               -> json_print() with success=False
//!
//! All JSON output follows the Python agent-native format:
//! { success, command, version, data, error, next_actions }

use serde::Serialize;
use serde_json::Value;
use std::collections::HashMap;

fn version() -> String {
    crate::build_version()
}

/// Standard JSON envelope matching the Python agent-native format.
#[derive(Debug, Serialize)]
pub struct JsonEnvelope {
    pub success: bool,
    pub command: String,
    pub version: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub data: Option<Value>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub error: Option<Value>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub next_actions: Option<Vec<NextAction>>,
}

#[derive(Debug, Serialize)]
pub struct NextAction {
    pub command: String,
    pub description: String,
}

/// Print a success JSON envelope to stdout.
pub fn json_success(command: &str, data: Value) {
    let envelope = JsonEnvelope {
        success: true,
        command: command.to_string(),
        version: version(),
        data: Some(data),
        error: None,
        next_actions: None,
    };
    println!("{}", serde_json::to_string_pretty(&envelope).unwrap());
}

/// Print a success JSON envelope with next_actions.
pub fn json_success_with_actions(
    command: &str,
    data: Value,
    actions: Vec<NextAction>,
) {
    let envelope = JsonEnvelope {
        success: true,
        command: command.to_string(),
        version: version(),
        data: Some(data),
        error: None,
        next_actions: if actions.is_empty() {
            None
        } else {
            Some(actions)
        },
    };
    println!("{}", serde_json::to_string_pretty(&envelope).unwrap());
}

/// Print an error JSON envelope to stdout.
pub fn json_error(command: &str, code: &str, message: &str) {
    let mut err = HashMap::new();
    err.insert("code", code);
    err.insert("message", message);
    let envelope = JsonEnvelope {
        success: false,
        command: command.to_string(),
        version: version(),
        data: None,
        error: Some(serde_json::to_value(err).unwrap()),
        next_actions: None,
    };
    println!("{}", serde_json::to_string_pretty(&envelope).unwrap());
}
