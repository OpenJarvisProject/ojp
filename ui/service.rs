// The app as a window onto the assistant daemon (ojpd): when one is running, it does the thinking, with
// its larger model, and the app's own small models stay unloaded.
use std::os::unix::net::UnixStream;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Mutex, mpsc};
use std::time::Duration;

use anyhow::Context;
use ojp_core::chats::{ChatInfo, StoredChat, StoredMessage};
use ojp_core::daemon::{ClientMsg, Connection, DaemonMsg, Said, write_msg};

use super::Request;

/// The sending half, for what can't wait for the worker thread (busy with the reply): Stop, yes and no.
static SENDER: Mutex<Option<UnixStream>> = Mutex::new(None);
/// Where the answer to a question of this device's own goes (a tool ojpd wants used here that needs a yes).
static HERE: Mutex<Option<mpsc::Sender<bool>>> = Mutex::new(None);
static NEXT: AtomicU64 = AtomicU64::new(1);

pub struct Service {
    conn: Connection,
    replies: mpsc::Receiver<DaemonMsg>,
    /// Tells this connection's end apart from an earlier one's.
    pub id: u64,
    /// The paired device it runs on; empty: this one.
    pub device: String,
    /// It keeps the chats, for every device (an older ojpd doesn't: then the app keeps its own).
    pub synced: bool,
    /// The id ojpd gave the chat being written in, when its first message was saved.
    opened: Option<String>,
}

fn send_now(msg: &ClientMsg) {
    if let Some(out) = SENDER.lock().unwrap_or_else(|e| e.into_inner()).as_mut() {
        let _ = write_msg(out, msg);
    }
}

/// Does this paired device run ojpd, and let this one use it?
pub fn answers(device: &str) -> bool {
    Connection::remote(device, ojp_core::config::Daemon::default().port).is_ok_and(|mut c| matches!(c.recv(), Ok(Some(DaemonMsg::Hello { .. }))))
}

pub fn stop() {
    answer_here(false);
    send_now(&ClientMsg::Stop);
}

pub fn answer(yes: bool) {
    if !answer_here(yes) {
        send_now(&ClientMsg::Approve { yes });
    }
}

fn answer_here(yes: bool) -> bool {
    HERE.lock().unwrap_or_else(|e| e.into_inner()).take().is_some_and(|tx| tx.send(yes).is_ok())
}

/// Use a tool of this phone for ojpd, after asking where it needs that.
fn run_here(tool: &str, args: &ojp_core::serde_json::Value, on: &mut dyn FnMut(DaemonMsg)) -> anyhow::Result<String> {
    use ojp_core::tools;
    let call = tools::phone_call(tool, args).with_context(|| format!("this phone didn't offer {tool}"))?;
    if let Some(plan) = tools::needs_confirmation(&call) {
        let (tx, rx) = mpsc::channel();
        *HERE.lock().unwrap_or_else(|e| e.into_inner()) = Some(tx);
        on(DaemonMsg::Ask { question: format!("I'd like to {}. Shall I go ahead?", plan?) });
        if !rx.recv_timeout(Duration::from_secs(110)).unwrap_or(false) {
            HERE.lock().unwrap_or_else(|e| e.into_inner()).take();
            anyhow::bail!("the user said no");
        }
        return tools::run_confirmed(&call).map(|o| o.text);
    }
    tools::run_call(&call).map(|o| o.text)
}

impl Service {
    /// Connect to ojpd: the one here, or with `remote` the first paired device that lets this one use its
    /// assistant. Events (a reminder is due, game mode) and the end of the
    /// connection go to the worker as requests; everything else is part of a reply.
    pub fn connect(tx: &mpsc::Sender<Request>, remote: bool) -> anyhow::Result<Service> {
        if !remote {
            return Service::start(Connection::open()?, String::new(), tx);
        }
        let mut last = anyhow::anyhow!("no computer is paired yet (run `ojpd --pair` on it and enter the code here)");
        for peer in ojp_core::link::Peers::load().peers {
            match Connection::remote(&peer.name, ojp_core::config::Daemon::default().port).and_then(|c| Service::start(c, peer.name.clone(), tx)) {
                Ok(service) => return Ok(service),
                Err(e) => last = e,
            }
        }
        Err(last)
    }

    fn start(mut conn: Connection, device: String, tx: &mpsc::Sender<Request>) -> anyhow::Result<Service> {
        let mut incoming = conn.reader()?;
        let id = NEXT.fetch_add(1, Ordering::Relaxed);
        let (replies_tx, replies) = mpsc::channel();
        let tx = tx.clone();
        std::thread::spawn(move || {
            while let Ok(Some(msg)) = incoming.recv() {
                let sent = match msg {
                    DaemonMsg::Event { kind, text } => tx.send(Request::ServiceEvent { kind, text }).is_ok(),
                    DaemonMsg::ChatChanged { id, messages, deleted, .. } => tx.send(Request::ChatChanged { id, messages, deleted }).is_ok(),
                    msg => replies_tx.send(msg).is_ok(),
                };
                if !sent {
                    break;
                }
            }
            drop(replies_tx);
            let _ = tx.send(Request::ServiceGone(id));
        });
        match replies.recv_timeout(Duration::from_secs(5)) {
            Ok(DaemonMsg::Hello { .. }) => {}
            Ok(DaemonMsg::Error { text }) => anyhow::bail!(text),
            _ => anyhow::bail!("ojpd didn't answer"),
        }
        *SENDER.lock().unwrap_or_else(|e| e.into_inner()) = conn.sender().ok();
        if ojp_core::tools::phone_mode() {
            conn.send(&ClientMsg::Tools { tools: ojp_core::tools::phone_schemas() })?;
        }
        let mut service = Service { conn, replies, id, device, synced: false, opened: None };
        service.synced = service.chat_list().is_some();
        Ok(service)
    }

    /// The chats ojpd keeps, newest first; None from an ojpd that doesn't keep them.
    pub fn chat_list(&mut self) -> Option<Vec<ChatInfo>> {
        self.conn.send(&ClientMsg::ChatList).ok()?;
        self.wait(|m| match m {
            DaemonMsg::Chats { chats } => Some(Some(chats)),
            DaemonMsg::Error { .. } => Some(None),
            _ => None,
        })
        .flatten()
    }

    /// Go on with a kept chat (or start a new one, with None); returns it as kept.
    pub fn open(&mut self, id: Option<&str>) -> anyhow::Result<StoredChat> {
        self.opened = None;
        self.conn.send(&ClientMsg::Open { id: id.map(str::to_string) })?;
        self.chat_reply()
    }

    /// A kept chat, without going on with it.
    pub fn get(&mut self, id: &str) -> anyhow::Result<StoredChat> {
        self.conn.send(&ClientMsg::Get { id: id.into() })?;
        self.chat_reply()
    }

    fn chat_reply(&mut self) -> anyhow::Result<StoredChat> {
        match self.wait(|m| match m {
            DaemonMsg::Chat { chat } => Some(Ok(chat)),
            DaemonMsg::Error { text } => Some(Err(anyhow::anyhow!(text))),
            _ => None,
        }) {
            Some(r) => r,
            None => anyhow::bail!("the assistant service didn't answer"),
        }
    }

    pub fn rename(&mut self, id: &str, title: &str) -> anyhow::Result<String> {
        self.call(ClientMsg::Rename { id: id.into(), title: title.into() })
    }

    pub fn delete(&mut self, id: &str) -> anyhow::Result<String> {
        self.call(ClientMsg::Delete { id: id.into() })
    }

    /// Hand over a chat made while ojpd couldn't be reached; returns the id it is kept under.
    pub fn import(&mut self, chat: StoredChat) -> anyhow::Result<String> {
        self.call(ClientMsg::Import { chat })
    }

    /// The id the chat being written in got from ojpd, once.
    pub fn take_opened(&mut self) -> Option<String> {
        self.opened.take()
    }

    fn call(&mut self, msg: ClientMsg) -> anyhow::Result<String> {
        self.conn.send(&msg)?;
        match self.wait(|m| match m {
            DaemonMsg::Done { text } => Some(Ok(text)),
            DaemonMsg::Error { text } => Some(Err(anyhow::anyhow!(text))),
            _ => None,
        }) {
            Some(r) => r,
            None => anyhow::bail!("the assistant service didn't answer"),
        }
    }

    /// What ojpd should take as the conversation so far (a saved chat was opened, or a new one started).
    pub fn set_history(&mut self, messages: &[StoredMessage]) {
        let messages = messages.iter().map(|m| Said { user: m.from_user, text: m.text.clone() }).collect();
        if self.conn.send(&ClientMsg::History { messages }).is_ok() {
            self.wait(|m| matches!(m, DaemonMsg::Done { .. } | DaemonMsg::Error { .. }).then_some(()));
        }
    }

    /// The line under the title: "8B loaded", "not loaded; tiers: 8B, 4B".
    pub fn status(&mut self) -> Option<String> {
        self.conn.send(&ClientMsg::Status).ok()?;
        self.wait(|m| match m {
            DaemonMsg::Status { brain, game, .. } => {
                let brain = brain.split(" (").next().unwrap_or_default();
                let brain = if brain.starts_with("not loaded") { "model loads when you ask something" } else { brain };
                Some(format!("{} · {brain}{}", if self.device.is_empty() { "ojpd" } else { &self.device }, game.map_or(String::new(), |g| format!(" · playing {g}"))))
            }
            _ => None,
        })
    }

    /// What ojpd says about itself: what is loaded, free graphics memory, the game running.
    pub fn details(&mut self) -> Option<(String, Option<u64>, Option<String>)> {
        self.conn.send(&ClientMsg::Status).ok()?;
        self.wait(|m| match m {
            DaemonMsg::Status { brain, free_vram_mb, game } => Some((brain, free_vram_mb, game)),
            _ => None,
        })
    }

    /// Free the graphics card now.
    pub fn unload(&mut self) -> bool {
        self.conn.send(&ClientMsg::Unload).is_ok() && self.wait(|m| matches!(m, DaemonMsg::Done { .. } | DaemonMsg::Error { .. }).then_some(())).is_some()
    }

    fn wait<T>(&self, mut pick: impl FnMut(DaemonMsg) -> Option<T>) -> Option<T> {
        loop {
            if let Some(t) = pick(self.replies.recv_timeout(Duration::from_secs(5)).ok()?) {
                return Some(t);
            }
        }
    }

    /// Ask something; `on` gets the reply's parts as they come. Returns the whole final answer.
    pub fn ask(&mut self, text: &str, on: &mut dyn FnMut(DaemonMsg)) -> anyhow::Result<String> {
        while self.replies.try_recv().is_ok() {}
        self.conn.send(&ClientMsg::Say { text: text.into() })?;
        loop {
            match self.replies.recv() {
                Ok(DaemonMsg::Done { text }) => return Ok(text),
                Ok(DaemonMsg::Error { text }) => anyhow::bail!(text),
                Ok(DaemonMsg::Opened { id }) => self.opened = Some(id),
                Ok(DaemonMsg::Call { id, tool, args }) => {
                    let (text, ok) = match run_here(&tool, &args, on) {
                        Ok(text) => (text, true),
                        Err(e) => (format!("{e:#}"), false),
                    };
                    self.conn.send(&ClientMsg::Result { id, text, ok })?;
                }
                Ok(msg) => on(msg),
                Err(_) => anyhow::bail!("the assistant service (ojpd) stopped"),
            }
        }
    }
}

impl Drop for Service {
    fn drop(&mut self) {
        // Also ends the reader thread.
        if let Some(out) = SENDER.lock().unwrap_or_else(|e| e.into_inner()).take() {
            let _ = out.shutdown(std::net::Shutdown::Both);
        }
    }
}
