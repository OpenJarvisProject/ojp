//! What the assistant did to the computer: every command it ran (as the user or as
//! root), why, what came of it, and how to tell it worked. Kept so the user can look
//! back, and so the night's review has facts to go on rather than the model's word.
//!
//! Checks are said up front, in a few plain forms, and tested by code, not a model:
//!   `installed: ffmpeg`            the program is on the PATH
//!   `active: sshd`                 the service is running (system or user)
//!   `contains: /etc/x.conf text`   the file holds that text
//!   `runs: ffmpeg -version`        that lookup command succeeds (run like check_command)
//! Several are separated by `;`. Anything else is kept as a note for the review.

use std::path::PathBuf;

use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CheckResult {
    pub check: String,
    /// `None`: not something code can test (left for the review).
    pub ok: Option<bool>,
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub detail: String,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Action {
    /// Unix milliseconds; also its id.
    pub id: u64,
    /// What the user said that led to it (the last thing they said).
    pub asked: String,
    pub command: String,
    pub why: String,
    pub root: bool,
    /// How the root helper sorted it (auto, review), or how it was allowed (asked, allowed).
    pub how: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub snapshot: Option<String>,
    pub code: i32,
    /// The output's end.
    pub output: String,
    #[serde(default)]
    pub checks: Vec<CheckResult>,
    /// Pages or files read in the same request (what it may have been steered by).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub sources: Vec<String>,
    /// Filled in by the night's review.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub review: Option<serde_json::Value>,
}

fn path() -> PathBuf {
    crate::tools::data_dir().join("actions.jsonl")
}

pub fn now_ms() -> u64 {
    std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map(|d| d.as_millis() as u64).unwrap_or(0)
}

/// Add one to the log (one JSON line each; the file is only ever appended to here).
pub fn record(action: &Action) -> anyhow::Result<()> {
    use std::io::Write;
    let p = path();
    if let Some(dir) = p.parent() {
        std::fs::create_dir_all(dir)?;
    }
    let mut f = std::fs::OpenOptions::new().create(true).append(true).open(&p)?;
    writeln!(f, "{}", serde_json::to_string(action)?)?;
    Ok(())
}

/// All of them, oldest first; a later line with the same id (a review) replaces the earlier.
pub fn all() -> Vec<Action> {
    let text = std::fs::read_to_string(path()).unwrap_or_default();
    let mut out: Vec<Action> = Vec::new();
    for a in text.lines().filter_map(|l| serde_json::from_str::<Action>(l).ok()) {
        match out.iter_mut().find(|x| x.id == a.id) {
            Some(x) => *x = a,
            None => out.push(a),
        }
    }
    out
}

pub fn recent(n: usize) -> Vec<Action> {
    let all = all();
    all[all.len().saturating_sub(n)..].to_vec()
}

/// The log as the user reads it (`/actions`).
pub fn describe(actions: &[Action]) -> String {
    if actions.is_empty() {
        return "I haven't run any commands on this computer yet.".into();
    }
    let mut out = String::new();
    for a in actions.iter().rev() {
        let when = crate::when::stamp(a.id / 1000, crate::reminders::now());
        let who = if a.root { "as root" } else { "as you" };
        let result = if a.code == 0 { "worked".to_string() } else { format!("failed (exit {})", a.code) };
        out.push_str(&format!("- {when}, {who}: `{}` — {result}", a.command));
        if let Some(s) = &a.snapshot {
            out.push_str(&format!(", snapshot {s} before"));
        }
        let bad: Vec<&str> = a.checks.iter().filter(|c| c.ok == Some(false)).map(|c| c.check.as_str()).collect();
        if !bad.is_empty() {
            out.push_str(&format!(". Checks that failed: {}", bad.join("; ")));
        }
        if !a.why.is_empty() {
            out.push_str(&format!(". Why: {}", a.why));
        }
        out.push('\n');
    }
    out
}

/// Test each check; returns them in order.
pub fn run_checks(checks: &str) -> Vec<CheckResult> {
    checks.split(';').map(str::trim).filter(|c| !c.is_empty()).take(8).map(check_one).collect()
}

fn check_one(check: &str) -> CheckResult {
    let (kind, rest) = check.split_once(':').map(|(k, r)| (k.trim().to_lowercase(), r.trim())).unwrap_or_default();
    let result = |ok: bool, detail: String| CheckResult { check: check.to_string(), ok: Some(ok), detail };
    match kind.as_str() {
        "installed" if !rest.is_empty() && !rest.contains(char::is_whitespace) => {
            let found = std::env::var_os("PATH").into_iter().flat_map(|p| std::env::split_paths(&p).collect::<Vec<_>>()).chain(["/usr/sbin".into(), "/sbin".into()]).map(|d| d.join(rest)).find(|p| p.is_file());
            match found {
                Some(p) => result(true, p.display().to_string()),
                None => result(false, format!("{rest} isn't on the PATH")),
            }
        }
        "active" if !rest.is_empty() && !rest.contains(char::is_whitespace) => {
            let state = |user: bool| {
                let mut c = std::process::Command::new("systemctl");
                if user {
                    c.arg("--user");
                }
                c.args(["is-active", rest]).output().ok().map(|o| String::from_utf8_lossy(&o.stdout).trim().to_string()).unwrap_or_default()
            };
            let system = state(false);
            if system == "active" {
                return result(true, "running".into());
            }
            let user = state(true);
            if user == "active" { result(true, "running (user service)".into()) } else { result(false, format!("not running ({})", if system.is_empty() { "unknown" } else { &system })) }
        }
        "contains" => {
            let Some((file, text)) = rest.split_once(char::is_whitespace) else { return result(false, "give a file and the text".into()) };
            match std::fs::read_to_string(file) {
                Ok(body) if body.contains(text.trim()) => result(true, String::new()),
                Ok(_) => result(false, format!("{file} doesn't contain that")),
                Err(e) => CheckResult { check: check.into(), ok: None, detail: format!("couldn't read {file}: {e}") },
            }
        }
        "runs" if !rest.is_empty() => match crate::commands::output_of(rest) {
            Some(out) => result(true, crate::tools::clip(out.trim(), 200)),
            None => result(false, "it failed or printed nothing".into()),
        },
        _ => CheckResult { check: check.to_string(), ok: None, detail: String::new() },
    }
}

/// The checks as a short line for the model and the user.
pub fn summary(checks: &[CheckResult]) -> String {
    checks
        .iter()
        .map(|c| match c.ok {
            Some(true) => format!("{}: ok", c.check),
            Some(false) => format!("{}: FAILED ({})", c.check, c.detail),
            None => format!("{}: (for the review)", c.check),
        })
        .collect::<Vec<_>>()
        .join("; ")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn checks_are_tested_by_code() {
        let r = run_checks("installed: sh; installed: no-such-program-ojp; contains: /etc/hostname ; the desktop looks right");
        assert_eq!(r[0].ok, Some(true));
        assert_eq!(r[1].ok, Some(false));
        assert_eq!(r[2].ok, Some(false), "no text given");
        assert_eq!(r[3].ok, None);
        assert!(summary(&r).contains("FAILED"));
    }

    #[test]
    fn the_log_keeps_the_latest_line_for_each_action() {
        let _env = crate::TEST_ENV.lock().unwrap_or_else(|e| e.into_inner());
        let dir = std::env::temp_dir().join(format!("ojp-actions-{}", std::process::id()));
        // SAFETY: tests that touch the environment hold TEST_ENV.
        unsafe { std::env::set_var("XDG_DATA_HOME", &dir) };
        let mut a = Action { id: 1, asked: "update".into(), command: "pacman -Syu".into(), why: "asked".into(), root: true, how: "auto".into(), snapshot: Some("s".into()), code: 0, output: String::new(), checks: vec![], sources: vec![], review: None };
        record(&a).unwrap();
        a.review = Some(serde_json::json!({"verdict": "fine"}));
        record(&a).unwrap();
        record(&Action { id: 2, code: 1, ..a.clone() }).unwrap();
        let all = all();
        assert_eq!(all.len(), 2);
        assert!(all[0].review.is_some());
        assert!(describe(&all).contains("failed (exit 1)"));
        unsafe { std::env::remove_var("XDG_DATA_HOME") };
        let _ = std::fs::remove_dir_all(&dir);
    }
}
