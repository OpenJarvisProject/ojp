//! What ojpd and the helper say to each other over the helper's socket: one JSON line
//! each way per connection.

use std::io::{BufRead, BufReader, Write};
use std::os::unix::net::UnixStream;
use std::path::Path;
use std::time::Duration;

use serde::{Deserialize, Serialize};

use crate::classify::Class;
use crate::retention::Snap;

pub const SOCKET: &str = "/run/ojp-root/sock";

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "op", rename_all = "snake_case")]
pub enum Request {
    /// How a command would be treated, without running it.
    Check { command: String },
    /// Run a command as root. `why` goes in the log.
    Run {
        command: String,
        why: String,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        pin: Option<String>,
    },
    Status,
    Snapshots,
    Snapshot { label: String },
    /// Keep a snapshot whatever the rules say, or let it go again.
    Pin { id: String, pinned: bool },
    /// Files changed since a snapshot (as far as the filesystem can tell).
    Changed { id: String },
    /// Put one file back as it was in a snapshot.
    Restore {
        id: String,
        path: String,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        pin: Option<String>,
    },
    /// Make the system as it was in a snapshot, from the next boot on. Always needs the PIN.
    Rollback {
        id: String,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        pin: Option<String>,
    },
    /// The one-time setup this machine needs, as steps to show the owner.
    Plan,
    /// Carry out that setup. Always needs the PIN.
    Setup {
        #[serde(default, skip_serializing_if = "Option::is_none")]
        pin: Option<String>,
    },
    /// The last lines of the helper's own log.
    Log { lines: usize },
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Status {
    pub snapshots_on: bool,
    /// Why snapshots are off, if they are.
    #[serde(default)]
    pub snapshots_why_not: String,
    pub snapshot_count: usize,
    pub free_percent: u8,
    pub min_free_percent: u8,
    /// Mount points a system snapshot doesn't cover.
    pub uncovered: Vec<String>,
    pub pin_set: bool,
    /// Seconds until wrong PINs are accepted again, if locked.
    pub pin_locked_for: u64,
    pub version: String,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Step {
    pub title: String,
    pub why: String,
    pub commands: Vec<String>,
    /// Touches how the machine boots: shown with extra care.
    #[serde(default)]
    pub boot: bool,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Plan {
    /// What was found, in plain words.
    pub facts: Vec<String>,
    pub steps: Vec<Step>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "reply", rename_all = "snake_case")]
pub enum Reply {
    Class { class: Class },
    Ran {
        code: i32,
        output: String,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        snapshot: Option<String>,
        seconds: u64,
    },
    /// Would run with the owner's PIN (none, or a wrong one, was given).
    NeedsPin { why: String, wrong: bool },
    Refused { why: String },
    Status { status: Status },
    Snapshots { snapshots: Vec<Snap> },
    Plan { plan: Plan },
    Text { text: String },
    Lines { lines: Vec<String> },
    Error { why: String },
}

/// Send one request to the helper and wait for its reply (commands may take a while).
pub fn call(socket: &Path, request: &Request, wait: Duration) -> std::io::Result<Reply> {
    let mut stream = UnixStream::connect(socket)?;
    stream.set_read_timeout(Some(wait))?;
    stream.set_write_timeout(Some(Duration::from_secs(10)))?;
    let mut line = serde_json::to_string(request).map_err(std::io::Error::other)?;
    line.push('\n');
    stream.write_all(line.as_bytes())?;
    let mut reader = BufReader::new(stream);
    let mut reply = String::new();
    reader.read_line(&mut reply)?;
    serde_json::from_str(&reply).map_err(std::io::Error::other)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn requests_read_as_plain_json() {
        let r: Request = serde_json::from_str(r#"{"op":"run","command":"reboot","why":"the user asked"}"#).unwrap();
        assert_eq!(r, Request::Run { command: "reboot".into(), why: "the user asked".into(), pin: None });
        let s = serde_json::to_string(&Reply::Class { class: Class::Review("x".into()) }).unwrap();
        assert_eq!(s, r#"{"reply":"class","class":{"class":"review","why":"x"}}"#);
    }
}
