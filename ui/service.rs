// The app as a window onto the assistant daemon (ojpd): when one is running, it does the thinking, with
// its larger model, and the app's own small models stay unloaded.
use std::os::unix::net::UnixStream;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Mutex, mpsc};
use std::time::Duration;

use ojp_core::chats::StoredMessage;
use ojp_core::daemon::{ClientMsg, Connection, DaemonMsg, Said, write_msg};

use super::Request;

/// The sending half, for what can't wait for the worker thread (busy with the reply): Stop, yes and no.
static SENDER: Mutex<Option<UnixStream>> = Mutex::new(None);
static NEXT: AtomicU64 = AtomicU64::new(1);

pub struct Service {
    conn: Connection,
    replies: mpsc::Receiver<DaemonMsg>,
    /// Tells this connection's end apart from an earlier one's.
    pub id: u64,
}

fn send_now(msg: &ClientMsg) {
    if let Some(out) = SENDER.lock().unwrap_or_else(|e| e.into_inner()).as_mut() {
        let _ = write_msg(out, msg);
    }
}

pub fn stop() {
    send_now(&ClientMsg::Stop);
}

pub fn answer(yes: bool) {
    send_now(&ClientMsg::Approve { yes });
}

impl Service {
    /// Connect to ojpd if it is running. Events (a reminder is due, game mode) and the end of the
    /// connection go to the worker as requests; everything else is part of a reply.
    pub fn connect(tx: &mpsc::Sender<Request>) -> Option<Service> {
        let mut conn = Connection::open().ok()?;
        let mut incoming = conn.reader().ok()?;
        let id = NEXT.fetch_add(1, Ordering::Relaxed);
        let (replies_tx, replies) = mpsc::channel();
        let tx = tx.clone();
        std::thread::spawn(move || {
            while let Ok(Some(msg)) = incoming.recv() {
                let sent = match msg {
                    DaemonMsg::Event { kind, text } => tx.send(Request::ServiceEvent { kind, text }).is_ok(),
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
            _ => return None,
        }
        *SENDER.lock().unwrap_or_else(|e| e.into_inner()) = conn.sender().ok();
        Some(Service { conn, replies, id })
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
                Some(format!("ojpd · {brain}{}", game.map_or(String::new(), |g| format!(" · playing {g}"))))
            }
            _ => None,
        })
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
