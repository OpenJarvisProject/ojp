//! The phone's helper for the paired computer, apart from the app.
//!
//! The app starts it through Shizuku, so it runs with adb's rights, in its own session: it lives on when
//! Android closes the app, until the phone restarts (or Shizuku stops). It connects to the paired
//! computer's ojpd as the phone, lends the phone's tools that work from a shell (brightness, Wi-Fi,
//! Bluetooth, volume, apps...) and does what conversations there ask of them.
//!
//! `ojp-agent DIR`: DIR holds `link/` (a copy of the phone's pairing files, made by the app) and gets
//! `pid`, `status` and `version`. Only adb (and root) can read it: the start script makes it 0700.
//! `ojp-agent --version` prints the version.
use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use anyhow::{Context, Result, bail};
use ojp_core::daemon::{ClientMsg, Connection, DaemonMsg, write_msg};
use ojp_core::serde_json::{self, Value};
use ojp_core::{platform, tools};

const VERSION: &str = env!("CARGO_PKG_VERSION");
/// The phone tools that work from a shell. Not the flashlight (no shell command for it), calls and texts
/// (they need a yes from someone holding the phone), reminders (they live in the app).
const LENT: &[&str] = &[
    "phone_brightness", "phone_wifi", "phone_bluetooth", "phone_airplane", "phone_volume", "phone_media", "phone_open_app",
    "phone_alarm", "phone_screenshot", "phone_read", "phone_system_status", "phone_open_settings",
];
/// No message for this long: the connection is taken for dead (a Wi-Fi change leaves it hanging).
const SILENCE: Duration = Duration::from_secs(150);
/// How often ojpd is asked for its status, so a live connection is never silent that long.
const PING: Duration = Duration::from_secs(60);

fn main() {
    let arg = std::env::args().nth(1).unwrap_or_default();
    if arg == "--version" {
        println!("{VERSION}");
        return;
    }
    if arg.is_empty() {
        eprintln!("usage: ojp-agent DIR | --version");
        std::process::exit(2);
    }
    let dir = PathBuf::from(arg);
    // SAFETY: set before any other thread exists.
    unsafe { std::env::set_var("OJP_LINK_DIR", dir.join("link")) };
    let _ = std::fs::write(dir.join("pid"), std::process::id().to_string());
    let _ = std::fs::write(dir.join("version"), VERSION);
    platform::install(native);
    let mut wait = Duration::from_secs(5);
    loop {
        match serve(&dir) {
            // It was connected for a while: the next try is soon.
            Ok(()) => wait = Duration::from_secs(5),
            Err(e) => {
                status(&dir, &format!("can't reach the computer: {e:#}"));
                // Away from home this keeps failing: slower and slower, to spare the battery.
                wait = (wait * 2).min(Duration::from_secs(120));
            }
        }
        std::thread::sleep(wait);
    }
}

fn status(dir: &Path, text: &str) {
    let now = SystemTime::now().duration_since(UNIX_EPOCH).map_or(0, |d| d.as_secs());
    let _ = std::fs::write(dir.join("status"), format!("{now}\t{text}"));
}

/// The first paired computer whose ojpd answers.
fn connect() -> Result<(Connection, String)> {
    let port = ojp_core::config::Daemon::default().port;
    let mut last = anyhow::anyhow!("no computer is paired");
    for peer in ojp_core::link::Peers::load().peers {
        match Connection::remote(&peer.name, port) {
            Ok(mut c) => match c.recv() {
                Ok(Some(DaemonMsg::Hello { .. })) => return Ok((c, peer.name)),
                Ok(Some(DaemonMsg::Error { text })) => last = anyhow::anyhow!(text),
                Ok(_) => last = anyhow::anyhow!("{} didn't answer", peer.name),
                Err(e) => last = e,
            },
            Err(e) => last = e,
        }
    }
    Err(last)
}

/// One connection, for as long as it lasts. Ok once it was connected.
fn serve(dir: &Path) -> Result<()> {
    let (mut conn, name) = connect()?;
    // Nobody looks at anything here: notifications go to the phone as usual.
    conn.send(&ClientMsg::Presence { active: false })?;
    let offered: Vec<Value> = tools::phone_schemas().into_iter().filter(|s| s["function"]["name"].as_str().is_some_and(|n| LENT.contains(&n))).collect();
    conn.send(&ClientMsg::Tools { tools: offered, lend: true })?;
    status(dir, &format!("connected to {name}"));
    let out = Arc::new(std::sync::Mutex::new(conn.sender()?));
    let heard = Arc::new(AtomicU64::new(now_ms()));
    let mut incoming = conn.reader()?;
    // Pings, and ends a connection that went silent (its reader then sees the end).
    {
        let (out, heard) = (out.clone(), heard.clone());
        std::thread::spawn(move || {
            loop {
                std::thread::sleep(PING);
                let mut out = out.lock().unwrap_or_else(|e| e.into_inner());
                let silent = Duration::from_millis(now_ms().saturating_sub(heard.load(Ordering::Relaxed)));
                if silent > SILENCE || write_msg(&mut out, &ClientMsg::Status).is_err() {
                    let _ = out.shutdown(std::net::Shutdown::Both);
                    return;
                }
            }
        });
    }
    loop {
        let msg = match incoming.recv() {
            Ok(Some(msg)) => msg,
            Ok(None) | Err(_) => break,
        };
        heard.store(now_ms(), Ordering::Relaxed);
        if let DaemonMsg::Call { id, tool, args } = msg {
            let out = out.clone();
            std::thread::spawn(move || {
                let (text, ok) = match run(&tool, &args) {
                    Ok(text) => (text, true),
                    Err(e) => (format!("{e:#}"), false),
                };
                let _ = write_msg(&mut out.lock().unwrap_or_else(|e| e.into_inner()), &ClientMsg::Result { id, text, ok });
            });
        }
    }
    let _ = out.lock().unwrap_or_else(|e| e.into_inner()).shutdown(std::net::Shutdown::Both);
    status(dir, &format!("lost the connection to {name}; trying again"));
    Ok(())
}

fn now_ms() -> u64 {
    SystemTime::now().duration_since(UNIX_EPOCH).map_or(0, |d| d.as_millis() as u64)
}

fn run(tool: &str, args: &Value) -> Result<String> {
    if !LENT.contains(&tool) {
        bail!("{tool} only works from the OpenJarvis app on the phone");
    }
    let call = tools::phone_call(tool, args).with_context(|| format!("the phone doesn't have {tool}"))?;
    if tools::needs_confirmation(&call).is_some() {
        bail!("this needs a yes on the phone itself: ask for it in the OpenJarvis app on the phone");
    }
    tools::run_call(&call).map(|o| o.text)
}

/// What the app's Java layer does, done here with a shell instead (see `PhoneActions.java`).
fn native(method: &str, arg: &str) -> Result<String> {
    match method {
        "shizuku_state" => Ok("ready".into()),
        "shell" => sh(arg),
        "volume" => {
            let level: u64 = arg.parse().context("volume")?;
            // "volume is 5 in range [0..15]"
            let now = ok(&sh("cmd media_session volume --stream 3 --get")?)?;
            let max: u64 = now.split("..").nth(1).and_then(|r| r.trim_end_matches(|c: char| !c.is_ascii_digit()).parse().ok()).unwrap_or(15);
            ok(&sh(&format!("cmd media_session volume --stream 3 --set {}", (level * max + 50) / 100))?)
        }
        "mute" => ok(&sh(&format!("cmd media_session volume --stream 3 --adj {}", if arg == "on" { "mute" } else { "unmute" }))?),
        "media" => {
            let what = match arg {
                "play_pause" => "play-pause",
                "next" => "next",
                "previous" => "previous",
                _ => bail!("unknown media action {arg:?}"),
            };
            ok(&sh(&format!("cmd media_session dispatch {what}"))?)
        }
        "open_url" => ok(&sh(&format!("am start -a android.intent.action.VIEW -d {}", platform::quote(arg)))?),
        "open_app" => open_app(arg),
        "alarm" => {
            let mut parts = arg.split('\t');
            let (h, m) = (parts.next().unwrap_or("0"), parts.next().unwrap_or("0"));
            let (h, m): (u32, u32) = (h.parse().context("hour")?, m.parse().context("minute")?);
            ok(&sh(&format!(
                "am start -a android.intent.action.SET_ALARM --ei android.intent.extra.alarm.HOUR {h} --ei android.intent.extra.alarm.MINUTES {m} --ez android.intent.extra.alarm.SKIP_UI true"
            ))?)
        }
        "battery" => {
            let out = ok(&sh("dumpsys battery")?)?;
            let field = |key: &str| out.lines().find_map(|l| l.trim().strip_prefix(key).map(|v| v.trim().to_string()));
            let level = field("level:").context("no battery level")?;
            // 2: charging, 5: full.
            let state = match field("status:").as_deref() {
                Some("2") => " (charging)",
                Some("5") => " (full)",
                _ => "",
            };
            Ok(format!("battery {level}%{state}"))
        }
        "settings_page" => {
            let action = match arg {
                "wifi" => "android.settings.WIFI_SETTINGS",
                "bluetooth" => "android.settings.BLUETOOTH_SETTINGS",
                "airplane" => "android.settings.AIRPLANE_MODE_SETTINGS",
                "display" => "android.settings.DISPLAY_SETTINGS",
                "sound" => "android.settings.SOUND_SETTINGS",
                "battery" => "android.intent.action.POWER_USAGE_SUMMARY",
                _ => "android.settings.SETTINGS",
            };
            ok(&sh(&format!("am start -a {action}"))?)?;
            Ok(arg.to_string())
        }
        _ => bail!("that only works from the OpenJarvis app on the phone"),
    }
}

/// An app by (part of) its name: the launchable package whose name has it.
fn open_app(name: &str) -> Result<String> {
    let want: String = name.to_lowercase().chars().filter(|c| c.is_alphanumeric()).collect();
    if want.is_empty() {
        bail!("which app?");
    }
    let list = ok(&sh("cmd package query-activities --brief -a android.intent.action.MAIN -c android.intent.category.LAUNCHER")?)?;
    let packages: Vec<&str> = list.lines().filter_map(|l| l.trim().split('/').next()).filter(|p| p.contains('.')).collect();
    let last = |p: &&str| p.rsplit('.').next().unwrap_or_default().to_lowercase();
    let found = packages.iter().find(|p| last(p) == want).or_else(|| packages.iter().find(|p| p.to_lowercase().replace('.', "").contains(&want)));
    let Some(package) = found else { bail!("no app called {name:?} found on the phone") };
    ok(&sh(&format!("monkey -p {} -c android.intent.category.LAUNCHER 1", platform::quote(package)))?)?;
    Ok(name.to_string())
}

/// What `platform::shell` expects: "exit=N" on the first line, then the output.
fn sh(command: &str) -> Result<String> {
    let mut child = Command::new("sh").arg("-c").arg(command).stdin(Stdio::null()).stdout(Stdio::piped()).stderr(Stdio::piped()).spawn()?;
    let (mut so, mut se) = (child.stdout.take().context("stdout")?, child.stderr.take().context("stderr")?);
    let a = std::thread::spawn(move || {
        let mut v = Vec::new();
        let _ = so.by_ref().take(64 * 1024).read_to_end(&mut v);
        v
    });
    let b = std::thread::spawn(move || {
        let mut v = Vec::new();
        let _ = se.by_ref().take(16 * 1024).read_to_end(&mut v);
        v
    });
    let until = Instant::now() + Duration::from_secs(30);
    let code = loop {
        if let Some(s) = child.try_wait()? {
            break s.code().unwrap_or(-1);
        }
        if Instant::now() > until {
            let _ = child.kill();
            return Ok("exit=124\n(timed out after 30 seconds)".into());
        }
        std::thread::sleep(Duration::from_millis(50));
    };
    let mut out = a.join().unwrap_or_default();
    out.extend(b.join().unwrap_or_default());
    let mut text = format!("exit={code}\n");
    text.push_str(&String::from_utf8_lossy(&out));
    let _ = std::io::stdout().flush();
    Ok(text)
}

/// The output of a command run with `sh`, or its failure.
fn ok(out: &str) -> Result<String> {
    let (status, body) = out.split_once('\n').unwrap_or((out, ""));
    match status.strip_prefix("exit=").and_then(|n| n.trim().parse::<i32>().ok()) {
        Some(0) | None => Ok(body.trim().to_string()),
        Some(code) => bail!("the command failed (exit {code}): {}", body.trim()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lends_only_what_works_without_the_app() {
        let names: Vec<String> = tools::phone_schemas().iter().filter_map(|s| s["function"]["name"].as_str().map(str::to_string)).collect();
        for lent in LENT {
            assert!(names.iter().any(|n| n == lent), "{lent} isn't a phone tool any more");
        }
        assert!(run("phone_flashlight", &serde_json::json!({"state": "on"})).unwrap_err().to_string().contains("app"));
    }

    #[test]
    fn shell_results_read_as_the_app_gives_them() {
        assert_eq!(ok(&sh("echo hi").unwrap()).unwrap(), "hi");
        assert!(ok(&sh("echo no >&2; exit 3").unwrap()).unwrap_err().to_string().contains("exit 3"));
    }
}
