//! The assistant daemon (`ojpd`) and the protocol its clients speak.
//!
//! The daemon owns the brain, the tools, memory and reminders; clients (the terminal client `ojpc`,
//! later the desktop and phone apps) only send what the user says and show what comes back. They talk
//! over a Unix socket that only this user can open, one JSON object per line in each direction. This is
//! the first concrete form of OJP-2 (the client-daemon API); docs/ojpd-protocol.md describes it.
use std::io::{BufRead, BufReader, Write};
use std::os::unix::net::{UnixListener, UnixStream};
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{self, Receiver};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use anyhow::{Context, Result};
use serde::{Deserialize, Serialize};

use crate::agent::{Agent, AgentEvent};
use crate::brain::{self, Brain};
use crate::config::Config;

/// What a client sends.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum ClientMsg {
    /// Something the user said.
    Say { text: String },
    /// The answer to the last `ask`.
    Approve { yes: bool },
    /// Stop the current reply.
    Stop,
    /// Start a new conversation.
    New,
    /// What is loaded and how much graphics memory is free.
    Status,
    /// Free the graphics card now.
    Unload,
}

/// What the daemon sends.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum DaemonMsg {
    /// First line on every connection.
    Hello { name: String, version: String },
    /// Reply text as it is written.
    Text { text: String },
    /// A grey line: model loading, limits, ...
    Notice { text: String },
    /// A tool is being run.
    Tool { call: String },
    ToolResult { text: String, ok: bool },
    /// "Shall I go ahead?": answer with `approve`.
    Ask { question: String },
    /// The request is finished; `text` is the whole final answer.
    Done { text: String },
    Error { text: String },
    Status { brain: String, free_vram_mb: Option<u64> },
}

/// Where the daemon listens: `$XDG_RUNTIME_DIR/ojp/ojpd.sock` (private to this user), or
/// `$OJPD_SOCKET` if set.
pub fn socket_path() -> PathBuf {
    if let Some(p) = std::env::var_os("OJPD_SOCKET") {
        return PathBuf::from(p);
    }
    let dir = std::env::var_os("XDG_RUNTIME_DIR").map(PathBuf::from).unwrap_or_else(|| crate::config::desktop_paths().1);
    dir.join("ojp").join("ojpd.sock")
}

/// One line of JSON, written whole.
fn send(stream: &Mutex<UnixStream>, msg: &DaemonMsg) -> std::io::Result<()> {
    let mut line = serde_json::to_string(msg).expect("messages always serialize");
    line.push('\n');
    stream.lock().unwrap_or_else(|e| e.into_inner()).write_all(line.as_bytes())
}

/// Run the daemon until the process is killed.
pub fn serve(config: Config) -> Result<()> {
    let path = socket_path();
    if let Some(dir) = path.parent() {
        std::fs::create_dir_all(dir)?;
        use std::os::unix::fs::PermissionsExt;
        std::fs::set_permissions(dir, std::fs::Permissions::from_mode(0o700))?;
    }
    if UnixStream::connect(&path).is_ok() {
        anyhow::bail!("ojpd is already running ({})", path.display());
    }
    let _ = std::fs::remove_file(&path);
    let listener = UnixListener::bind(&path).with_context(|| format!("listening on {}", path.display()))?;
    crate::tools_ext::set_policy(crate::tools_ext::Policy { internet: config.tools.internet });
    crate::reminders::start_watcher();

    let brain = Arc::new(Mutex::new(Brain::new(config.brain.clone())));
    eprintln!("ojpd: listening on {} ({})", path.display(), brain.lock().unwrap().describe());
    // Free the graphics card when nothing has used the model for a while.
    {
        let brain = brain.clone();
        std::thread::spawn(move || loop {
            std::thread::sleep(Duration::from_secs(30));
            if let Ok(mut b) = brain.try_lock()
                && b.unload_if_idle()
            {
                eprintln!("ojpd: unloaded the model after being idle");
            }
        });
    }
    let config = Arc::new(config);
    for stream in listener.incoming() {
        let Ok(stream) = stream else { continue };
        let (brain, config) = (brain.clone(), config.clone());
        std::thread::spawn(move || {
            if let Err(e) = session(stream, &config, &brain) {
                eprintln!("ojpd: a client session ended with an error: {e:#}");
            }
        });
    }
    Ok(())
}

/// One client connection: its own conversation, sharing the one brain with other clients.
fn session(stream: UnixStream, config: &Config, brain: &Mutex<Brain>) -> Result<()> {
    let out = Arc::new(Mutex::new(stream.try_clone()?));
    let stop = Arc::new(AtomicBool::new(false));
    let (tx, rx) = mpsc::channel::<ClientMsg>();
    // Reads the client's lines; `stop` takes effect at once, even in the middle of a reply.
    {
        let (stop, out) = (stop.clone(), out.clone());
        std::thread::spawn(move || {
            for line in BufReader::new(stream).lines() {
                let Ok(line) = line else { break };
                if line.trim().is_empty() {
                    continue;
                }
                match serde_json::from_str::<ClientMsg>(&line) {
                    Ok(ClientMsg::Stop) => stop.store(true, Ordering::Relaxed),
                    Ok(msg) => {
                        if tx.send(msg).is_err() {
                            break;
                        }
                    }
                    Err(e) => {
                        let _ = send(&out, &DaemonMsg::Error { text: format!("couldn't read that message: {e}") });
                    }
                }
            }
            // The client went away: stop whatever it asked for.
            stop.store(true, Ordering::Relaxed);
        });
    }
    send(&out, &DaemonMsg::Hello { name: config.persona.name.clone(), version: env!("CARGO_PKG_VERSION").into() })?;
    let mut agent = Agent::new(config);
    while let Ok(msg) = rx.recv() {
        match msg {
            ClientMsg::Say { text } => {
                stop.store(false, Ordering::Relaxed);
                let reply = run_turn(&mut agent, brain, &text, &stop, &out, &rx);
                match reply {
                    Ok(text) => send(&out, &DaemonMsg::Done { text })?,
                    Err(e) => send(&out, &DaemonMsg::Error { text: format!("{e:#}") })?,
                }
            }
            ClientMsg::Approve { .. } => send(&out, &DaemonMsg::Error { text: "nothing is waiting for a yes or no".into() })?,
            ClientMsg::New => {
                agent.clear();
                send(&out, &DaemonMsg::Done { text: String::new() })?;
            }
            ClientMsg::Status => {
                let described = match brain.try_lock() {
                    Ok(b) => b.describe(),
                    Err(_) => "busy with a request".into(),
                };
                send(&out, &DaemonMsg::Status { brain: described, free_vram_mb: brain::free_vram_mb() })?;
            }
            ClientMsg::Unload => {
                brain.lock().unwrap_or_else(|e| e.into_inner()).unload();
                send(&out, &DaemonMsg::Done { text: "unloaded".into() })?;
            }
            ClientMsg::Stop => {}
        }
    }
    Ok(())
}

fn run_turn(agent: &mut Agent, brain: &Mutex<Brain>, text: &str, stop: &AtomicBool, out: &Mutex<UnixStream>, rx: &Receiver<ClientMsg>) -> Result<String> {
    let mut guard = match brain.try_lock() {
        Ok(g) => g,
        Err(_) => {
            let _ = send(out, &DaemonMsg::Notice { text: "waiting for another request to finish".into() });
            brain.lock().unwrap_or_else(|e| e.into_inner())
        }
    };
    let mut events = |e: AgentEvent| {
        let msg = match e {
            AgentEvent::Text(text) => DaemonMsg::Text { text },
            AgentEvent::Notice(text) => DaemonMsg::Notice { text },
            AgentEvent::Tool(call) => DaemonMsg::Tool { call },
            AgentEvent::ToolResult { text, ok } => DaemonMsg::ToolResult { text, ok },
        };
        if send(out, &msg).is_err() {
            stop.store(true, Ordering::Relaxed); // nobody is listening any more
        }
    };
    let mut approve = |question: &str| -> bool {
        if send(out, &DaemonMsg::Ask { question: question.to_string() }).is_err() {
            return false;
        }
        // Wait for the answer; anything else that arrives meanwhile counts as "no".
        loop {
            if stop.load(Ordering::Relaxed) {
                return false;
            }
            match rx.recv_timeout(Duration::from_millis(200)) {
                Ok(ClientMsg::Approve { yes }) => return yes,
                Ok(_) => return false,
                Err(mpsc::RecvTimeoutError::Timeout) => continue,
                Err(mpsc::RecvTimeoutError::Disconnected) => return false,
            }
        }
    };
    agent.turn(&mut guard, text, stop, &mut events, &mut approve)
}

/// A client connection (used by `ojpc`, and usable by any Rust client).
pub struct Connection {
    writer: UnixStream,
    reader: BufReader<UnixStream>,
}

impl Connection {
    pub fn open() -> Result<Connection> {
        let path = socket_path();
        let stream = UnixStream::connect(&path).with_context(|| format!("couldn't reach ojpd at {} (is it running?)", path.display()))?;
        Ok(Connection { writer: stream.try_clone()?, reader: BufReader::new(stream) })
    }

    pub fn send(&mut self, msg: &ClientMsg) -> Result<()> {
        let mut line = serde_json::to_string(msg)?;
        line.push('\n');
        self.writer.write_all(line.as_bytes())?;
        Ok(())
    }

    /// The next message from the daemon (None when it closed the connection).
    pub fn recv(&mut self) -> Result<Option<DaemonMsg>> {
        let mut line = String::new();
        loop {
            line.clear();
            if self.reader.read_line(&mut line)? == 0 {
                return Ok(None);
            }
            if !line.trim().is_empty() {
                return Ok(Some(serde_json::from_str(line.trim())?));
            }
        }
    }

    /// Another handle on the same connection for sending (e.g. a Stop from another thread).
    pub fn sender(&self) -> Result<UnixStream> {
        Ok(self.writer.try_clone()?)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn messages_are_one_json_object_with_a_type() {
        let m = serde_json::to_string(&ClientMsg::Say { text: "hi".into() }).unwrap();
        assert_eq!(m, r#"{"type":"say","text":"hi"}"#);
        assert_eq!(serde_json::from_str::<ClientMsg>(r#"{"type":"stop"}"#).unwrap(), ClientMsg::Stop);
        assert_eq!(serde_json::from_str::<ClientMsg>(r#"{"type":"approve","yes":true}"#).unwrap(), ClientMsg::Approve { yes: true });
        let d = serde_json::to_string(&DaemonMsg::ToolResult { text: "ok".into(), ok: true }).unwrap();
        assert_eq!(d, r#"{"type":"tool_result","text":"ok","ok":true}"#);
    }
}
