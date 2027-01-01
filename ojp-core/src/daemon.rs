//! The assistant daemon (`ojpd`) and the protocol its clients speak.
//!
//! The daemon owns the brain, the tools, memory and reminders; clients (the terminal client `ojpc`,
//! later the desktop and phone apps) only send what the user says and show what comes back. They talk
//! over a Unix socket that only this user can open, one JSON object per line in each direction. This is
//! the first concrete form of OJP-2 (the client-daemon API); docs/ojpd-protocol.md describes it.
use std::io::{BufRead, BufReader, Read, Write};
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
use crate::chats::StoredMessage;
use crate::config::Config;

/// What a client sends.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum ClientMsg {
    /// Something the user said.
    Say { text: String },
    /// The answer to the last `ask`. `always`: yes, and from now on without asking (when the ask offered it).
    Approve {
        yes: bool,
        #[serde(default, skip_serializing_if = "std::ops::Not::not")]
        always: bool,
        /// The owner's PIN, when the ask wanted one (`pin: true`).
        #[serde(default, skip_serializing_if = "Option::is_none")]
        pin: Option<String>,
    },
    /// Stop the current reply.
    Stop,
    /// Start a new conversation.
    New,
    /// Continue an earlier conversation that the client kept (empty: a new one).
    History { messages: Vec<Said> },
    /// Tools that run on the client's own device, a phone (OpenAI function schemas, names `phone_...`).
    /// The model may use them in this conversation; each use arrives as `call`. `lend`: conversations on
    /// other devices (the computer's own app, `ojpc`) may use them too while this one is connected; those
    /// calls have numbers from [`BORROWED`] up and come at any time, also while this client is idle.
    Tools {
        tools: Vec<serde_json::Value>,
        #[serde(default)]
        lend: bool,
    },
    /// What the `call` with this number gave.
    Result { id: u64, text: String, ok: bool },
    /// What is loaded and how much graphics memory is free.
    Status,
    /// Free the graphics card now.
    Unload,
    /// The saved chats (answered with `chats`). Chats are kept by ojpd, so every device sees the same ones.
    ChatList,
    /// Go on with saved chat `id`, or start a new one (no id); answered with `chat`. From then on this
    /// connection's conversation is saved by ojpd (a client that never sends this keeps its own chats).
    Open {
        #[serde(default)]
        id: Option<String>,
    },
    /// A saved chat, to look at (copying it, say) without going on with it; answered with `chat`.
    Get { id: String },
    /// Give a chat a title (empty: back to the automatic one); answered with `done`.
    Rename { id: String, title: String },
    /// Delete a chat on every device; answered with `done`.
    Delete { id: String },
    /// Archive a chat (or bring it back) and set its tags, on every device; answered with `done`.
    Organize {
        id: String,
        #[serde(default)]
        archived: bool,
        #[serde(default)]
        tags: Vec<String>,
    },
    /// A chat this device made while it couldn't reach ojpd, to keep with the others; answered with
    /// `done`, whose text is the id it is kept under.
    Import { chat: crate::chats::StoredChat },
    /// Something that happened on the client, to add to the chat being written in as if it had been said
    /// (the phone's own check of what it can do, say), so every device and the model see it; answered
    /// with `done`, whose text is the chat's id (empty when chats aren't kept).
    Note { messages: Vec<crate::chats::StoredMessage> },
    /// Whether someone is looking at the app (sent by phones when it goes to the background and comes
    /// back; a client that never sends it counts as looking while connected). Not answered.
    Presence { active: bool },
    /// Where this paired device wants notifications while nobody looks at its app: a Web Push address
    /// and keys (see `push`); an empty endpoint: none any more. Not answered.
    Push {
        endpoint: String,
        #[serde(default)]
        p256dh: String,
        #[serde(default)]
        auth: String,
    },
}

/// What this ojpd understands beyond the first version of the protocol, listed in `hello`: "chats"
/// (`chat_list` and the rest), "push" (`presence` and `push`).
pub const FEATURES: &[&str] = &["chats", "push", "notes"];

/// One message of an earlier conversation.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Said {
    pub user: bool,
    pub text: String,
}

/// What the daemon sends.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum DaemonMsg {
    /// First line on every connection. `features`: see [`FEATURES`] (missing from older daemons).
    Hello {
        name: String,
        version: String,
        #[serde(default)]
        features: Vec<String>,
        /// To a client on another device: every address this computer has right now (home network, VPN such
        /// as Tailscale or Netbird), so it can still reach it from elsewhere. Kept with the pairing.
        #[serde(default, skip_serializing_if = "Vec::is_empty")]
        ips: Vec<String>,
    },
    /// Reply text as it is written.
    Text { text: String },
    /// A grey line: model loading, limits, ...
    Notice { text: String },
    /// A tool is being run.
    Tool { call: String },
    ToolResult { text: String, ok: bool },
    /// "Shall I go ahead?": answer with `approve`. `always`: what "always" would allow from now on, when the
    /// user may answer that (a button such as "Always allow"); missing when not.
    Ask {
        question: String,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        always: Option<String>,
        /// Yes alone isn't enough: the answer must carry the owner's PIN (for root commands a snapshot
        /// can't undo). Clients without a PIN field answer no.
        #[serde(default, skip_serializing_if = "std::ops::Not::not")]
        pin: bool,
    },
    /// Run this tool of yours; answer with `result`.
    Call { id: u64, tool: String, args: serde_json::Value },
    /// The request is finished; `text` is the whole final answer.
    Done { text: String },
    Error { text: String },
    Status { brain: String, free_vram_mb: Option<u64>, game: Option<String> },
    /// The saved chats, newest first.
    Chats { chats: Vec<crate::chats::ChatInfo> },
    /// A saved chat (the answer to `open`; empty for a new one). A very long one comes with only its
    /// newest messages.
    Chat { chat: crate::chats::StoredChat },
    /// The chat this connection is in was saved for the first time, under this id.
    Opened { id: String },
    /// A saved chat changed, on any device (sent to every client): `messages` is how many it has now.
    ChatChanged { id: String, title: String, updated: u64, messages: usize, deleted: bool },
    /// Something that happened by itself, sent to every connected client: `kind` is "reminder" (a timer
    /// or reminder is due), "brain" (game mode loaded or unloaded the model), "memory" (something was
    /// remembered), "task" (a task left for later finished, or there is news about tasks) or "problem"
    /// (something the user should fix, such as a mistake in config.toml; sent on connecting).
    Event { kind: String, text: String },
}

/// Something wrong with how ojpd was started (a mistake in config.toml), told to every client that
/// connects as an event of kind "problem", so the user sees it where they are and not only in the log.
static PROBLEM: Mutex<Option<String>> = Mutex::new(None);

pub fn report_problem(text: impl Into<String>) {
    *PROBLEM.lock().unwrap_or_else(|e| e.into_inner()) = Some(text.into());
}

/// Numbers of calls to a device's tools made for a conversation on another device ("set my phone's
/// brightness" typed on the computer): from here up, so they can't be taken for the device's own.
pub const BORROWED: u64 = 1 << 48;

/// A connected device that lends its tools to the other conversations.
#[derive(Clone)]
struct Lender {
    out: Arc<Mutex<UnixStream>>,
    /// The device's key, and its name on this computer.
    key: String,
    name: String,
    tools: Vec<serde_json::Value>,
}

/// Every connected client's sending half, for events that go to all of them.
#[derive(Clone, Default)]
struct Clients {
    /// Devices whose tools any conversation may use, newest last.
    lenders: Arc<Mutex<Vec<Lender>>>,
    /// Borrowed calls waiting for their device's answer.
    waiting: Arc<Mutex<Vec<(u64, mpsc::Sender<(String, bool)>)>>>,
    all: Arc<Mutex<Vec<Arc<Mutex<UnixStream>>>>>,
    /// Those that asked for the kept chats: only they are told when one changes (an older client
    /// wouldn't know the message).
    chats: Arc<Mutex<Vec<Arc<Mutex<UnixStream>>>>>,
    /// Connections from paired devices: the device's key and whether someone looks at its app.
    devices: Arc<Mutex<Vec<(Arc<Mutex<UnixStream>>, String, Arc<AtomicBool>)>>>,
}

impl Clients {
    fn add(&self, out: Arc<Mutex<UnixStream>>) {
        self.all.lock().unwrap_or_else(|e| e.into_inner()).push(out);
    }

    fn wants_chats(&self, out: &Arc<Mutex<UnixStream>>) {
        let mut list = self.chats.lock().unwrap_or_else(|e| e.into_inner());
        if !list.iter().any(|c| Arc::ptr_eq(c, out)) {
            list.push(out.clone());
        }
    }

    fn remove(&self, out: &Arc<Mutex<UnixStream>>) {
        self.all.lock().unwrap_or_else(|e| e.into_inner()).retain(|c| !Arc::ptr_eq(c, out));
        self.chats.lock().unwrap_or_else(|e| e.into_inner()).retain(|c| !Arc::ptr_eq(c, out));
        self.devices.lock().unwrap_or_else(|e| e.into_inner()).retain(|(c, ..)| !Arc::ptr_eq(c, out));
        self.lenders.lock().unwrap_or_else(|e| e.into_inner()).retain(|l| !Arc::ptr_eq(&l.out, out));
    }

    fn lend(&self, out: &Arc<Mutex<UnixStream>>, key: &str, tools: Vec<serde_json::Value>) {
        let mut list = self.lenders.lock().unwrap_or_else(|e| e.into_inner());
        list.retain(|l| !Arc::ptr_eq(&l.out, out));
        if !tools.is_empty() {
            list.push(Lender { out: out.clone(), key: key.into(), name: device_name(key), tools });
        }
    }

    /// The devices whose tools a conversation without its own may use, one per device (its app and its
    /// Shizuku helper may both lend: the one with more tools, the app's, else the newest), the main one
    /// first: in the order they were paired.
    fn lenders(&self) -> Vec<Lender> {
        let list = self.lenders.lock().unwrap_or_else(|e| e.into_inner()).clone();
        let mut one: Vec<Lender> = Vec::new();
        for l in list.into_iter().rev() {
            match one.iter_mut().find(|o| o.key == l.key) {
                Some(o) if l.tools.len() > o.tools.len() => *o = l,
                Some(_) => {}
                None => one.push(l),
            }
        }
        let order: Vec<String> = crate::link::Peers::load().peers.into_iter().map(|p| p.public).collect();
        one.sort_by_key(|l| order.iter().position(|k| *k == l.key).unwrap_or(usize::MAX));
        one
    }

    /// A device answered a borrowed call; false if nothing waits for it any more.
    fn answer(&self, id: u64, text: String, ok: bool) -> bool {
        let mut waiting = self.waiting.lock().unwrap_or_else(|e| e.into_inner());
        match waiting.iter().position(|(i, _)| *i == id) {
            Some(at) => waiting.remove(at).1.send((text, ok)).is_ok(),
            None => false,
        }
    }

    /// Use a lent tool and wait for what it gives (or the request is stopped, or the device is gone).
    fn borrow(&self, lender: &Lender, tool: &str, args: &serde_json::Value, stop: &AtomicBool) -> Result<String> {
        static NEXT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(BORROWED);
        let id = NEXT.fetch_add(1, Ordering::Relaxed);
        let (tx, rx) = mpsc::channel();
        self.waiting.lock().unwrap_or_else(|e| e.into_inner()).push((id, tx));
        let forget = || self.waiting.lock().unwrap_or_else(|e| e.into_inner()).retain(|(i, _)| *i != id);
        if send(&lender.out, &DaemonMsg::Call { id, tool: tool.into(), args: args.clone() }).is_err() {
            forget();
            anyhow::bail!("the {} isn't connected any more", lender.name);
        }
        let until = std::time::Instant::now() + Duration::from_secs(60);
        while !stop.load(Ordering::Relaxed) && std::time::Instant::now() < until {
            match rx.recv_timeout(Duration::from_millis(200)) {
                Ok((text, true)) => return Ok(text),
                Ok((text, false)) => anyhow::bail!(text),
                Err(mpsc::RecvTimeoutError::Timeout) => continue,
                Err(mpsc::RecvTimeoutError::Disconnected) => break,
            }
        }
        forget();
        let still = self.lenders.lock().unwrap_or_else(|e| e.into_inner()).iter().any(|l| Arc::ptr_eq(&l.out, &lender.out));
        anyhow::bail!(if still { format!("the {} didn't answer", lender.name) } else { format!("the {} disconnected", lender.name) })
    }

    fn add_device(&self, out: &Arc<Mutex<UnixStream>>, peer: &str, active: &Arc<AtomicBool>) {
        self.devices.lock().unwrap_or_else(|e| e.into_inner()).push((out.clone(), peer.to_string(), active.clone()));
    }

    /// The paired devices where someone looks at the app now: they see what happens without a notification.
    fn attending(&self) -> Vec<String> {
        self.devices.lock().unwrap_or_else(|e| e.into_inner()).iter().filter(|(_, _, a)| a.load(Ordering::Relaxed)).map(|(_, p, _)| p.clone()).collect()
    }

    /// Send to every client; returns how many got it.
    fn broadcast(&self, msg: &DaemonMsg) -> usize {
        let mut list = self.all.lock().unwrap_or_else(|e| e.into_inner());
        list.retain(|c| send(c, msg).is_ok());
        list.len()
    }

    /// Tell the clients that keep up with the chats.
    fn broadcast_chats(&self, msg: &DaemonMsg) {
        self.chats.lock().unwrap_or_else(|e| e.into_inner()).retain(|c| send(c, msg).is_ok());
    }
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
    serve_with(config, true)
}

/// `reminders`: also announce the user's due timers and reminders (off in tests, which must not touch them).
fn serve_with(config: Config, reminders: bool) -> Result<()> {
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
    crate::tools_ext::set_folders(&config.tools.folders);
    crate::commands::set_allowed(&config.tools.allow);
    crate::tools_ext::set_search_url(config.tools.search_url.as_deref());
    let clients = Clients::default();
    if reminders {
        crate::config::protect_data_dir();
        let clients = clients.clone();
        crate::reminders::set_listener(move |text| {
            clients.broadcast(&DaemonMsg::Event { kind: "reminder".into(), text: text.to_string() });
        });
        crate::reminders::start_watcher();
    }

    let brain = Arc::new(Mutex::new(Brain::new(config.brain.clone())));
    eprintln!("ojpd: listening on {} ({})", path.display(), brain.lock().unwrap().describe());
    // A game may already be running.
    let game = Arc::new(Mutex::new(crate::games::running(&config.brain.game_processes)));
    brain.lock().unwrap_or_else(|e| e.into_inner()).game_check(game.lock().unwrap_or_else(|e| e.into_inner()).as_deref(), false);
    {
        let (brain, clients, game, extra) = (brain.clone(), clients.clone(), game.clone(), config.brain.game_processes.clone());
        std::thread::spawn(move || watch(&brain, &clients, &game, &extra));
    }
    if config.daemon.tasks && reminders {
        crate::tasks::recover();
        let (brain, clients, game, config) = (brain.clone(), clients.clone(), game.clone(), config.clone());
        std::thread::spawn(move || work_on_tasks(&config, &brain, &clients, &game));
    }
    if config.daemon.learn && reminders {
        let (brain, clients, game) = (brain.clone(), clients.clone(), game.clone());
        std::thread::spawn(move || learn(&brain, &clients, &game));
    }
    if reminders {
        let (brain, clients, game, config) = (brain.clone(), clients.clone(), game.clone(), config.clone());
        std::thread::spawn(move || night_review(&config, &brain, &clients, &game));
    }
    if reminders && let Some(problem) = PROBLEM.lock().unwrap_or_else(|e| e.into_inner()).clone() {
        crate::push::notify(crate::push::Kind::Problem, &format!("{} needs a fix", title(&config)), &problem, None, &[]);
    }
    let config = Arc::new(config);
    if config.daemon.remote {
        let (brain, config, clients, game) = (brain.clone(), config.clone(), clients.clone(), game.clone());
        let remote = std::net::TcpListener::bind(("0.0.0.0", config.daemon.port)).with_context(|| format!("listening for other devices on port {}", config.daemon.port))?;
        let me = crate::link::Identity::load_or_create()?;
        eprintln!("ojpd: paired devices can connect on port {} (this device: {})", config.daemon.port, me.name);
        std::thread::spawn(move || accept_remote(remote, me, brain, config, clients, game));
    }
    for stream in listener.incoming() {
        let Ok(stream) = stream else { continue };
        let (brain, config, clients, game) = (brain.clone(), config.clone(), clients.clone(), game.clone());
        std::thread::spawn(move || {
            if let Err(e) = session(stream, None, &config, &brain, &clients, &game) {
                if !left(&e) {
                    eprintln!("ojpd: a client session ended with an error: {e:#}");
                }
            }
        });
    }
    Ok(())
}

/// A client that left while being answered (closed, lost its network): normal, not worth a line in the log.
fn left(e: &anyhow::Error) -> bool {
    e.downcast_ref::<std::io::Error>().is_some_and(|e| matches!(e.kind(), std::io::ErrorKind::BrokenPipe | std::io::ErrorKind::ConnectionReset))
}

/// Most remote clients connected at once.
const MAX_REMOTE: usize = 8;

/// Clients on other devices: an encrypted channel (Noise, each side proves its key), accepted only from
/// devices paired through `ojpd --pair`; the protocol lines travel inside it and are bridged to an
/// ordinary session, so everything works the same as locally.
fn accept_remote(listener: std::net::TcpListener, me: crate::link::Identity, brain: Arc<Mutex<Brain>>, config: Arc<Config>, clients: Clients, game: Arc<Mutex<Option<String>>>) {
    let live = Arc::new(std::sync::atomic::AtomicUsize::new(0));
    for stream in listener.incoming().flatten() {
        if live.fetch_add(1, Ordering::SeqCst) >= MAX_REMOTE {
            live.fetch_sub(1, Ordering::SeqCst);
            continue;
        }
        let (me, brain, config, clients, game, live) = (me.clone(), brain.clone(), config.clone(), clients.clone(), game.clone(), live.clone());
        std::thread::spawn(move || {
            let from = stream.peer_addr().map(|a| a.to_string()).unwrap_or_default();
            let result = (|| -> Result<()> {
                let mut ch = crate::link::Channel::respond(stream, &me.private_key())?;
                let peer = crate::link::Peers::load().by_key(&ch.remote).cloned();
                let Some(peer) = peer.filter(|p| p.perms.daemon) else {
                    let refusal = DaemonMsg::Error { text: format!("{} doesn't let this device use its assistant; pair with `ojpd --pair` there first", me.name) };
                    let _ = ch.send(&crate::link::Msg::Daemon { line: serde_json::to_string(&refusal)? });
                    anyhow::bail!("refused {from}: not a device paired with ojpd --pair")
                };
                eprintln!("ojpd: {} connected from {from}", peer.name);
                ch.set_timeout(None)?;
                let (local, bridge) = UnixStream::pair()?;
                let relay = std::thread::spawn(move || bridge_channel(ch, bridge));
                let r = session(local, Some(&peer.public), &config, &brain, &clients, &game);
                let _ = relay.join();
                eprintln!("ojpd: {} disconnected", peer.name);
                r
            })();
            if let Err(e) = result
                && !left(&e)
            {
                eprintln!("ojpd: remote client: {e:#}");
            }
            live.fetch_sub(1, Ordering::SeqCst);
        });
    }
}

/// Pass protocol lines between an encrypted channel and a local socket until either side closes.
fn bridge_channel(ch: crate::link::Channel, local: UnixStream) {
    use crate::link::Msg;
    let Ok((mut reader, mut writer)) = ch.split() else { return };
    let Ok(mut local_out) = local.try_clone() else { return };
    let inbound = std::thread::spawn(move || {
        while let Ok(Some(msg)) = reader.recv() {
            let Msg::Daemon { mut line } = msg else { continue };
            line.push('\n');
            if local_out.write_all(line.as_bytes()).is_err() {
                break;
            }
        }
        let _ = local_out.shutdown(std::net::Shutdown::Both);
    });
    for line in BufReader::new(local).lines() {
        let Ok(line) = line else { break };
        if writer.send(&Msg::Daemon { line }).is_err() {
            break;
        }
    }
    writer.shutdown();
    let _ = inbound.join();
}

/// Pair with another device so it can use this daemon (`ojpc --join` there). Shows a code; returns the
/// new device's name.
pub fn pair(config: &Config, announce: &mut dyn FnMut(&str, &crate::link::Identity)) -> Result<String> {
    let me = crate::link::Identity::load_or_create()?;
    let peer = crate::link::pair::host(&me, config.daemon.port, Duration::from_secs(180), &mut |offer| announce(&offer.code, &me))?;
    let mut peers = crate::link::Peers::load();
    let p = peers.peers.iter_mut().find(|p| p.public == peer.public).context("the paired device wasn't saved")?;
    p.perms.daemon = true;
    let name = p.name.clone();
    peers.save()?;
    Ok(name)
}

/// Every few seconds: game mode (free the card when a game starts or runs short of memory) and
/// unloading a model nothing has used for a while.
fn watch(brain: &Mutex<Brain>, clients: &Clients, game: &Mutex<Option<String>>, extra: &[String]) {
    let mut last: Option<String> = game.lock().unwrap_or_else(|e| e.into_inner()).clone();
    // A game that started while the brain was busy with a request: handled once the request is done.
    let mut unhandled_start = false;
    let mut ticks = 0u32;
    loop {
        std::thread::sleep(Duration::from_secs(5));
        ticks += 1;
        let now = crate::games::running(extra);
        if now.is_some() && last.is_none() {
            unhandled_start = true;
            eprintln!("ojpd: game started: {}", now.as_deref().unwrap_or(""));
        }
        if now.is_none() && last.is_some() {
            unhandled_start = false;
            eprintln!("ojpd: game ended");
        }
        *game.lock().unwrap_or_else(|e| e.into_inner()) = now.clone();
        last = now.clone();
        let Ok(mut b) = brain.try_lock() else { continue };
        if let Some(text) = b.game_check(now.as_deref(), unhandled_start) {
            eprintln!("ojpd: {text}");
            clients.broadcast(&DaemonMsg::Event { kind: "brain".into(), text });
        }
        unhandled_start = false;
        if ticks.is_multiple_of(6) && b.unload_if_idle() {
            eprintln!("ojpd: unloaded the model after being idle");
        }
    }
}

/// Set when someone wants the model while it is looking back over a conversation: that can wait.
static HURRY: AtomicBool = AtomicBool::new(false);

/// Make memories from conversations that have gone quiet, while nobody needs the model and no game runs.
fn learn(brain: &Mutex<Brain>, clients: &Clients, game: &Mutex<Option<String>>) {
    loop {
        std::thread::sleep(Duration::from_secs(10));
        if !crate::learn::waiting() || game.lock().unwrap_or_else(|e| e.into_inner()).is_some() {
            continue;
        }
        let Ok(mut b) = brain.try_lock() else { continue };
        if !b.good_model() {
            drop(b);
            std::thread::sleep(Duration::from_secs(60));
            continue;
        }
        HURRY.store(false, Ordering::Relaxed);
        let made = b.ensure(&mut |_| {}).and_then(|_| crate::learn::look_back(&mut b, &HURRY));
        drop(b);
        match made {
            Ok(made) if !made.is_empty() => {
                clients.broadcast(&DaemonMsg::Event { kind: "memory".into(), text: crate::learn::describe(&made) });
            }
            Ok(_) => {}
            // Not what was said: this goes to the system log.
            Err(e) => {
                eprintln!("ojpd: couldn't look back over a conversation: {e:#}");
                std::thread::sleep(Duration::from_secs(60));
            }
        }
    }
}

/// Once a night (1 to 7 in the morning), on the graphics card, while no game runs and nobody has asked
/// anything for a while: review what was done to the computer (see `review`). The user hears about it only
/// when something needs them.
fn night_review(config: &Config, brain: &Mutex<Brain>, clients: &Clients, game: &Mutex<Option<String>>) {
    let quiet = config.daemon.tasks_after_minutes * 60;
    let stamp = crate::tools::data_dir().join("night-review.day");
    loop {
        std::thread::sleep(Duration::from_secs(300));
        let now = crate::when::now();
        let done_today = std::fs::read_to_string(&stamp).ok().and_then(|d| d.trim().parse::<i64>().ok()) == Some(now.day as i64);
        if !(1..7).contains(&(now.minute / 60)) || done_today {
            continue;
        }
        if game.lock().unwrap_or_else(|e| e.into_inner()).is_some() || crate::reminders::now() < LAST_REQUEST.load(Ordering::Relaxed) + quiet {
            continue;
        }
        let Ok(mut b) = brain.try_lock() else { continue };
        if !b.good_model() || b.ensure(&mut |_| {}).is_err() || !b.on_gpu() {
            continue;
        }
        HURRY.store(false, Ordering::Relaxed);
        let mut judge = crate::review::BrainJudge { brain: &mut b, stop: &HURRY };
        let changed = &mut |id: &str| match crate::root::ask(&crate::root::Request::Changed { id: id.to_string() }, Duration::from_secs(60)) {
            Ok(crate::root::Reply::Lines { lines }) => lines,
            _ => Vec::new(),
        };
        let result = crate::review::night(&mut judge, changed, crate::actions::now_ms());
        drop(b);
        match result {
            Ok(text) => {
                let _ = std::fs::write(&stamp, now.day.to_string());
                eprintln!("ojpd: {}", text.lines().next().unwrap_or_default());
                if text.contains("for you to look at") && !text.contains(" 0 for you to look at") {
                    let first = text.lines().next().unwrap_or_default().to_string();
                    clients.broadcast(&DaemonMsg::Event { kind: "task".into(), text: format!("{first} /night shows it.") });
                    crate::push::notify(crate::push::Kind::Task, &title(config), &format!("{first} /night shows it."), None, &clients.attending());
                }
            }
            Err(e) => eprintln!("ojpd: the night review failed: {e:#}"),
        }
    }
}

/// When a client last asked for something (seconds since 1970): tasks wait until it has been quiet a while.
static LAST_REQUEST: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Work on the tasks left for later, one at a time, while no game runs and nobody has asked anything for a few
/// minutes. A game or a request stops the task; it starts again later.
fn work_on_tasks(config: &Config, brain: &Mutex<Brain>, clients: &Clients, game: &Mutex<Option<String>>) {
    let quiet = config.daemon.tasks_after_minutes * 60;
    loop {
        std::thread::sleep(Duration::from_secs(15));
        let gaming = || game.lock().unwrap_or_else(|e| e.into_inner()).is_some();
        if gaming() || crate::reminders::now() < LAST_REQUEST.load(Ordering::Relaxed) + quiet || !crate::tasks::any_waiting() {
            continue;
        }
        let Ok(mut b) = brain.try_lock() else { continue };
        let Some(task) = crate::tasks::start_next() else { continue };
        eprintln!("ojpd: working on task #{}", task.id);
        HURRY.store(false, Ordering::Relaxed);
        let stop = AtomicBool::new(false);
        let finished = AtomicBool::new(false);
        let (outcome, done, asks, interrupted) = std::thread::scope(|s| {
            // Out of the way as soon as a game starts or someone wants the model; and not for ever.
            // Also when the user cancels it.
            s.spawn(|| {
                let started = std::time::Instant::now();
                let mut looks = 0u32;
                while !finished.load(Ordering::Relaxed) {
                    looks += 1;
                    let cancelled = looks % 5 == 0 && crate::tasks::cancelled(task.id);
                    if HURRY.load(Ordering::Relaxed) || gaming() || cancelled || started.elapsed() > Duration::from_secs(15 * 60) {
                        stop.store(true, Ordering::Relaxed);
                    }
                    std::thread::sleep(Duration::from_millis(300));
                }
            });
            let r = run_task(config, &mut b, &task, &stop);
            let interrupted = stop.load(Ordering::Relaxed) && (HURRY.load(Ordering::Relaxed) || gaming());
            finished.store(true, Ordering::Relaxed);
            (r.0, r.1, r.2, interrupted)
        });
        drop(b);
        let saved = if interrupted { crate::tasks::interrupted(task.id, done, asks) } else { crate::tasks::finish(task.id, outcome, done, asks) };
        match saved {
            Ok(t) if t.state == crate::tasks::State::Waiting => eprintln!("ojpd: task #{} interrupted; it goes on later", t.id),
            Ok(t) if t.state == crate::tasks::State::Cancelled => eprintln!("ojpd: task #{} stopped: it was cancelled", t.id),
            Ok(t) => {
                let waits = match t.open_asks() {
                    0 => String::new(),
                    n => format!(" ({n} thing(s) wait for your OK)"),
                };
                let text = format!("Task #{} {}{waits}: /task {} shows the result", t.id, if t.state == crate::tasks::State::Done { "is done" } else { "failed" }, t.id);
                eprintln!("ojpd: {text}");
                if clients.broadcast(&DaemonMsg::Event { kind: "task".into(), text: text.clone() }) == 0 {
                    crate::tasks::notify(&text);
                }
                crate::push::notify(crate::push::Kind::Task, &title(config), &text, None, &clients.attending());
            }
            Err(e) => eprintln!("ojpd: couldn't save task #{}: {e:#}", task.id),
        }
    }
}

/// One go at a task: the answer, the tool calls made, and what waits for the user's OK.
fn run_task(config: &Config, brain: &mut Brain, task: &crate::tasks::Task, stop: &AtomicBool) -> (Result<String>, Vec<String>, Vec<crate::tasks::Ask>) {
    let mut agent = Agent::new(config);
    agent.deferred = Some(Vec::new());
    agent.game = None;
    let mut done = Vec::new();
    let mut events = |e: AgentEvent| {
        if let AgentEvent::Tool(call) = e {
            done.push(call);
        }
    };
    crate::tools::IN_TASK.with(|t| t.set(true));
    // Nobody is there to answer: whatever still asks counts as "no".
    let answer = agent.turn(brain, &crate::tasks::prompt(task), stop, &mut events, &mut |_: &str| false);
    crate::tools::IN_TASK.with(|t| t.set(false));
    let asks = agent.deferred.take().unwrap_or_default().into_iter().map(|(plan, call)| crate::tasks::Ask { plan, call, yes: None, result: String::new() }).collect();
    (answer, done, asks)
}

/// Numbers for conversations, different from those a previous run left waiting.
fn next_chat() -> u64 {
    static NEXT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    let now = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap_or_default().as_millis() as u64;
    NEXT.fetch_max(now, Ordering::SeqCst);
    NEXT.fetch_add(1, Ordering::SeqCst)
}

/// One client connection: its own conversation, sharing the one brain with other clients. `peer`: the
/// paired device it comes from (its key), None for this computer.
fn session(stream: UnixStream, peer: Option<&str>, config: &Config, brain: &Mutex<Brain>, clients: &Clients, game: &Mutex<Option<String>>) -> Result<()> {
    let out = Arc::new(Mutex::new(stream.try_clone()?));
    clients.add(out.clone());
    let active = Arc::new(AtomicBool::new(true));
    if let Some(peer) = peer {
        clients.add_device(&out, peer, &active);
    }
    let result = session_loop(stream, peer, config, brain, game, &out, clients, &active);
    clients.remove(&out);
    result
}

/// A phone's tools, with a `phone` argument to choose which, when more than one is connected.
fn with_phone_choice(tools: &[serde_json::Value], phones: &[String]) -> Vec<serde_json::Value> {
    if phones.len() < 2 {
        return tools.to_vec();
    }
    tools
        .iter()
        .cloned()
        .map(|mut t| {
            if let Some(props) = t["function"]["parameters"]["properties"].as_object_mut() {
                props.insert("phone".into(), serde_json::json!({"type": "string", "enum": phones, "description": format!("which phone; leave out for the main one ({})", phones[0])}));
            }
            t
        })
        .collect()
}

/// What a paired device is called, from its key.
fn device_name(peer: &str) -> String {
    crate::link::Peers::load().peers.into_iter().find(|p| p.public == peer).map_or_else(|| "phone".into(), |p| p.name)
}

/// Why no phone's tools can be used, for the model to pass on.
fn why_no_phone() -> String {
    let phones: Vec<String> = crate::link::Peers::load().peers.into_iter().filter(|p| p.kind == "phone").map(|p| p.name).collect();
    if phones.is_empty() {
        "no phone is paired with this computer (pair one with `ojpd --pair` and the OpenJarvis app)".into()
    } else {
        format!(
            "the phone ({}) isn't connected right now. Open OpenJarvis on it, or turn on \"Keep running in the background\" in its Settings, and ask again (an app older than 0.1.0-dev.8 can't be controlled from the computer)",
            phones.join(", ")
        )
    }
}

/// The notification title: the assistant's name.
fn title(config: &Config) -> String {
    if config.persona.name.trim().is_empty() { "OpenJarvis".into() } else { config.persona.name.clone() }
}

#[allow(clippy::too_many_arguments)]
fn session_loop(stream: UnixStream, peer: Option<&str>, config: &Config, brain: &Mutex<Brain>, game: &Mutex<Option<String>>, out: &Arc<Mutex<UnixStream>>, clients: &Clients, active: &Arc<AtomicBool>) -> Result<()> {
    let out = out.clone();
    let stop = Arc::new(AtomicBool::new(false));
    // A reply in a chat ojpd keeps goes on when the client goes away (a phone lost its network, the app
    // was closed): it is saved, and the device told when it's done.
    let keep = Arc::new(AtomicBool::new(false));
    let (tx, rx) = mpsc::channel::<ClientMsg>();
    // Reads the client's lines; `stop` takes effect at once, even in the middle of a reply.
    {
        let (stop, keep, active, out, peer, clients) = (stop.clone(), keep.clone(), active.clone(), out.clone(), peer.map(str::to_string), clients.clone());
        std::thread::spawn(move || {
            let mut reader = BufReader::new(stream);
            loop {
                let line = match read_line(&mut reader) {
                    Ok(Some(line)) => line,
                    Ok(None) | Err(_) => break,
                };
                let Ok(line) = line else {
                    let _ = send(&out, &DaemonMsg::Error { text: format!("that message is too long (over {} MB)", MAX_LINE >> 20) });
                    continue;
                };
                if line.trim().is_empty() {
                    continue;
                }
                match serde_json::from_str::<ClientMsg>(&line) {
                    Ok(ClientMsg::Stop) => stop.store(true, Ordering::Relaxed),
                    // What this device's tools gave a conversation on another device.
                    Ok(ClientMsg::Result { id, text, ok }) if id >= BORROWED => {
                        clients.answer(id, text, ok);
                    }
                    // Handled here, so they never get in the way of a reply waiting for a yes or a phone tool.
                    Ok(ClientMsg::Presence { active: on }) => active.store(on, Ordering::Relaxed),
                    Ok(ClientMsg::Push { endpoint, p256dh, auth }) => {
                        let sub = (!endpoint.is_empty()).then_some(crate::push::Subscription { endpoint, p256dh, auth });
                        let done = match &peer {
                            Some(peer) => crate::push::subscribe(peer, sub),
                            None => Err(anyhow::anyhow!("only paired devices get notifications this way")),
                        };
                        if let Err(e) = done {
                            let _ = send(&out, &DaemonMsg::Event { kind: "problem".into(), text: format!("Notifications on this device won't work: {e:#}") });
                        }
                    }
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
            // The client went away: nobody looks there any more; stop whatever it asked for, unless it is kept.
            active.store(false, Ordering::Relaxed);
            if !keep.load(Ordering::Relaxed) {
                stop.store(true, Ordering::Relaxed);
            }
        });
    }
    let ips = if peer.is_some() { crate::link::net::local_ips().iter().map(|ip| ip.to_string()).collect() } else { Vec::new() };
    send(&out, &DaemonMsg::Hello { name: config.persona.name.clone(), version: env!("CARGO_PKG_VERSION").into(), features: FEATURES.iter().map(|f| f.to_string()).collect(), ips })?;
    if config.daemon.tasks && let Some(news) = crate::tasks::news() {
        send(&out, &DaemonMsg::Event { kind: "task".into(), text: news })?;
    }
    let problem = PROBLEM.lock().unwrap_or_else(|e| e.into_inner()).clone();
    if let Some(text) = problem {
        send(&out, &DaemonMsg::Event { kind: "problem".into(), text })?;
    }
    let mut agent = Agent::new(config);
    // This client's device offered tools of its own (a phone); without them, a connected phone's are borrowed.
    let mut own_tools = false;
    // For making memories: this conversation's number, or None when the user doesn't want any from it.
    let mut chat = Some(next_chat());
    // The saved chat this connection is in, once the client asked ojpd to keep its chats (`open`).
    let mut saved = Saved::default();
    let store = crate::chats::ChatStore::new(&crate::tools::data_dir());
    while let Ok(msg) = rx.recv() {
        match msg {
            ClientMsg::Say { text } if text.trim() == "/compact" => {
                stop.store(false, Ordering::Relaxed);
                if saved.on {
                    saved.before_turn(&store, &mut agent);
                }
                let mut guard = brain.lock().unwrap_or_else(|e| e.into_inner());
                let answer = guard
                    .ensure(&mut |n| {
                        let _ = send(&out, &DaemonMsg::Notice { text: n });
                    })
                    .and_then(|()| agent.compact(&mut guard, 0, &stop));
                drop(guard);
                match answer {
                    Ok(Some(summary)) => {
                        saved.keep_summary(&store, &agent);
                        send(&out, &DaemonMsg::Done { text: format!("I summarized our conversation and go on from this:\n\n{summary}") })?;
                    }
                    Ok(None) => send(&out, &DaemonMsg::Done { text: "There's nothing to summarize yet.".into() })?,
                    Err(e) => send(&out, &DaemonMsg::Error { text: format!("couldn't summarize: {e:#}") })?,
                }
            }
            ClientMsg::Say { text } if text.trim() == "/tidy" => {
                stop.store(false, Ordering::Relaxed);
                let gaming = game.lock().unwrap_or_else(|e| e.into_inner()).is_some();
                let mut guard = brain.lock().unwrap_or_else(|e| e.into_inner());
                // Not beside a game: the plain rules alone then.
                let model = !gaming && guard.good_model() && !crate::memory::list().is_empty();
                let ready = if model {
                    guard.ensure(&mut |n| {
                        let _ = send(&out, &DaemonMsg::Notice { text: n });
                    })
                } else {
                    Ok(())
                };
                // It may have had to fall back to the processor: too slow for this, the rules do it then.
                let model = model && ready.is_ok() && guard.on_gpu();
                let answer = ready.and_then(|()| crate::learn::plan_tidy(model.then_some(&mut *guard), &stop));
                drop(guard);
                match answer {
                    Ok(text) => send(&out, &DaemonMsg::Done { text })?,
                    Err(e) => send(&out, &DaemonMsg::Error { text: format!("couldn't look over the memories: {e:#}") })?,
                }
            }
            ClientMsg::Say { text } if text.trim() == "/private" => {
                if let Some(chat) = chat.take() {
                    crate::learn::drop_chat(chat);
                }
                send(&out, &DaemonMsg::Done { text: "I won't remember anything from this conversation by myself. A new conversation is normal again.".into() })?;
            }
            ClientMsg::Say { text } if text.trim() == "/rollback" || text.trim().starts_with("/rollback ") => {
                let id = text.trim().trim_start_matches("/rollback").trim().to_string();
                if id.is_empty() {
                    send(&out, &DaemonMsg::Done { text: "Which snapshot? /snapshots lists them.".into() })?;
                    continue;
                }
                let mut client = SessionClient { out: &out, rx: &rx, stop: &stop, calls: 0, active, clients, title: title(config), borrow: Vec::new() };
                let question = format!("Roll the system back to snapshot {id}? From the next start it will be as it was then; today's system is kept aside on the disk, not deleted.");
                let answer = match crate::agent::Client::approve_pin(&mut client, &question) {
                    None => Ok("Not rolled back.".to_string()),
                    Some(pin) => crate::root::ask(&crate::root::Request::Rollback { id, pin: Some(pin) }, Duration::from_secs(600)).and_then(|r| match r {
                        crate::root::Reply::Text { text } => Ok(text),
                        crate::root::Reply::NeedsPin { .. } => Ok("Not rolled back: the PIN was wrong.".into()),
                        crate::root::Reply::Refused { why } | crate::root::Reply::Error { why } => Err(anyhow::anyhow!(why)),
                        other => Err(anyhow::anyhow!("unexpected answer from the root helper: {other:?}")),
                    }),
                };
                match answer {
                    Ok(text) => send(&out, &DaemonMsg::Done { text })?,
                    Err(e) => send(&out, &DaemonMsg::Error { text: format!("{e:#}") })?,
                }
            }
            ClientMsg::Say { text } if let Some(answer) = crate::tasks::command(&text) => match answer {
                Ok(text) => send(&out, &DaemonMsg::Done { text })?,
                Err(e) => send(&out, &DaemonMsg::Error { text: format!("{e:#}") })?,
            },
            ClientMsg::Say { text } if config.daemon.tasks && let Some(job) = crate::tasks::for_later(&text) => match crate::tasks::add(&job) {
                Ok(t) => send(&out, &DaemonMsg::Done { text: format!("Saved as task #{}: {}\nI'll do it when the computer is free (no game, nobody asking me anything); /tasks shows how it's going.", t.id, t.text) })?,
                Err(e) => send(&out, &DaemonMsg::Error { text: format!("{e:#}") })?,
            },
            ClientMsg::Say { text } if let Some(answer) = crate::learn::command(&text) => match answer {
                Ok(text) => send(&out, &DaemonMsg::Done { text })?,
                Err(e) => send(&out, &DaemonMsg::Error { text: format!("{e:#}") })?,
            },
            ClientMsg::Say { text } => {
                stop.store(false, Ordering::Relaxed);
                if let Some(chat) = chat.filter(|_| config.daemon.learn) {
                    crate::learn::heard(chat, &text);
                }
                agent.game = game.lock().unwrap_or_else(|e| e.into_inner()).clone();
                let started = std::time::Instant::now();
                if saved.on {
                    saved.before_turn(&store, &mut agent);
                    saved.add(&store, &out, clients, vec![StoredMessage::new(true, text.clone(), "")]);
                }
                keep.store(saved.on, Ordering::Relaxed);
                let mut meta = Vec::new();
                let borrow = if own_tools { Vec::new() } else { clients.lenders() };
                if !own_tools {
                    agent.phones = borrow.iter().map(|l| l.name.clone()).collect();
                    agent.set_offered(borrow.first().map(|l| with_phone_choice(&l.tools, &agent.phones)).unwrap_or_default());
                    agent.phone_away = if borrow.is_empty() { Some(why_no_phone()) } else { None };
                    agent.tools_lent = !borrow.is_empty();
                }
                let mut client = SessionClient { out: &out, rx: &rx, stop: &stop, calls: 0, active, clients, title: title(config), borrow };
                crate::memory::set_chat(chat.unwrap_or(0));
                let reply = run_turn(&mut agent, brain, &text, &stop, &keep, &mut client, &mut meta);
                crate::memory::set_chat(0);
                keep.store(false, Ordering::Relaxed);
                // Told on the paired devices if nobody was looking here when it finished (and it wasn't stopped).
                if !active.load(Ordering::Relaxed) && !stop.load(Ordering::Relaxed) {
                    let said = match &reply {
                        Ok(text) => text.clone(),
                        Err(e) => format!("That didn't work: {e:#}"),
                    };
                    crate::push::notify(crate::push::Kind::Reply, &title(config), &said, saved.id.as_deref(), &clients.attending());
                }
                if saved.on {
                    meta.push(if stop.load(Ordering::Relaxed) { "stopped".into() } else { String::new() });
                    if let Err(e) = &reply {
                        meta.push(format!("error: {e:#}"));
                    }
                    meta.push(format!("{:.1} s", started.elapsed().as_secs_f32()));
                    let meta = meta.into_iter().filter(|m| !m.is_empty()).collect::<Vec<_>>().join(" · ");
                    let text = reply.as_ref().map_or(String::new(), |t| t.clone());
                    saved.add(&store, &out, clients, vec![StoredMessage::new(false, text, meta)]);
                    saved.keep_summary(&store, &agent);
                }
                match reply {
                    Ok(text) => send(&out, &DaemonMsg::Done { text })?,
                    Err(e) => send(&out, &DaemonMsg::Error { text: format!("{e:#}") })?,
                }
            }
            ClientMsg::ChatList => {
                clients.wants_chats(&out);
                send(&out, &DaemonMsg::Chats { chats: store.infos() })?;
            }
            ClientMsg::Open { id } => {
                clients.wants_chats(&out);
                let loaded = match id.as_deref().filter(|id| !id.is_empty()) {
                    Some(id) => match store.load(id) {
                        Ok(c) => c,
                        Err(_) => {
                            send(&out, &DaemonMsg::Error { text: "that chat isn't kept here any more (deleted on another device?)".into() })?;
                            continue;
                        }
                    },
                    None => crate::chats::StoredChat { id: String::new(), ..Default::default() },
                };
                chat.into_iter().for_each(crate::learn::ended);
                chat = Some(next_chat());
                restore(&mut agent, &loaded);
                saved = Saved { on: true, id: (!loaded.id.is_empty()).then(|| loaded.id.clone()), seen: loaded.messages.len() };
                send(&out, &DaemonMsg::Chat { chat: fit(loaded) })?;
            }
            ClientMsg::Get { id } => match store.load(&id) {
                Ok(c) => send(&out, &DaemonMsg::Chat { chat: fit(c) })?,
                Err(_) => send(&out, &DaemonMsg::Error { text: "that chat isn't kept here any more (deleted on another device?)".into() })?,
            },
            ClientMsg::Organize { id, archived, tags } => match store.organize(&id, archived, &tags) {
                Ok(()) => {
                    if let Ok(c) = store.load(&id) {
                        changed(clients, &c, false);
                    }
                    send(&out, &DaemonMsg::Done { text: String::new() })?;
                }
                Err(e) => send(&out, &DaemonMsg::Error { text: format!("couldn't change the chat: {e:#}") })?,
            },
            ClientMsg::Rename { id, title } => match store.rename(&id, &title) {
                Ok(()) => {
                    if let Ok(c) = store.load(&id) {
                        changed(clients, &c, false);
                    }
                    send(&out, &DaemonMsg::Done { text: String::new() })?;
                }
                Err(e) => send(&out, &DaemonMsg::Error { text: format!("couldn't rename the chat: {e:#}") })?,
            },
            ClientMsg::Delete { id } => match store.delete(&id) {
                Ok(()) => {
                    clients.broadcast_chats(&DaemonMsg::ChatChanged { id, title: String::new(), updated: 0, messages: 0, deleted: true });
                    send(&out, &DaemonMsg::Done { text: String::new() })?;
                }
                Err(e) => send(&out, &DaemonMsg::Error { text: format!("couldn't delete the chat: {e:#}") })?,
            },
            ClientMsg::Import { chat: imported } => match store.import(imported) {
                Ok(id) => {
                    if let Ok(c) = store.load(&id) {
                        changed(clients, &c, false);
                    }
                    send(&out, &DaemonMsg::Done { text: id })?;
                }
                Err(e) => send(&out, &DaemonMsg::Error { text: format!("couldn't keep that chat: {e:#}") })?,
            },
            ClientMsg::Note { messages } => {
                let messages: Vec<StoredMessage> = messages.into_iter().filter(|m| !m.text.trim().is_empty()).take(4).collect();
                if saved.on {
                    saved.before_turn(&store, &mut agent);
                    saved.add(&store, &out, clients, messages.clone());
                }
                agent.note(messages.into_iter().map(|m| (m.from_user, m.text)));
                send(&out, &DaemonMsg::Done { text: saved.id.clone().unwrap_or_default() })?;
            }
            ClientMsg::Tools { tools, lend } => {
                own_tools = !tools.is_empty();
                if lend && let Some(peer) = peer {
                    clients.lend(&out, peer, tools.clone());
                }
                agent.set_offered(tools);
            }
            // The answer to a call that isn't waited for any more.
            ClientMsg::Result { .. } => {}
            ClientMsg::Approve { .. } => send(&out, &DaemonMsg::Error { text: "nothing is waiting for a yes or no".into() })?,
            ClientMsg::New => {
                agent.clear();
                saved.id = None;
                saved.seen = 0;
                chat.into_iter().for_each(crate::learn::ended);
                chat = Some(next_chat());
                send(&out, &DaemonMsg::Done { text: String::new() })?;
            }
            ClientMsg::History { messages } => {
                saved = Saved::default();
                chat.into_iter().for_each(crate::learn::ended);
                chat = Some(next_chat());
                agent.set_history(messages.into_iter().map(|m| (m.user, m.text)));
                send(&out, &DaemonMsg::Done { text: String::new() })?;
            }
            ClientMsg::Status => {
                let described = match brain.try_lock() {
                    Ok(b) => b.describe(),
                    Err(_) => "busy with a request".into(),
                };
                let game = game.lock().unwrap_or_else(|e| e.into_inner()).clone();
                send(&out, &DaemonMsg::Status { brain: described, free_vram_mb: brain::free_vram_mb(), game })?;
            }
            ClientMsg::Unload => {
                brain.lock().unwrap_or_else(|e| e.into_inner()).unload();
                send(&out, &DaemonMsg::Done { text: "unloaded".into() })?;
            }
            // Handled by the reader.
            ClientMsg::Stop | ClientMsg::Presence { .. } | ClientMsg::Push { .. } => {}
        }
    }
    chat.into_iter().for_each(crate::learn::ended);
    Ok(())
}

fn run_turn(agent: &mut Agent, brain: &Mutex<Brain>, text: &str, stop: &AtomicBool, keep: &AtomicBool, client: &mut SessionClient, meta: &mut Vec<String>) -> Result<String> {
    LAST_REQUEST.store(crate::reminders::now(), Ordering::Relaxed);
    let reply = run_turn_locked(agent, brain, text, stop, keep, client, meta);
    LAST_REQUEST.store(crate::reminders::now(), Ordering::Relaxed);
    reply
}

fn run_turn_locked(agent: &mut Agent, brain: &Mutex<Brain>, text: &str, stop: &AtomicBool, keep: &AtomicBool, client: &mut SessionClient, meta: &mut Vec<String>) -> Result<String> {
    let out = client.out;
    let mut guard = match brain.try_lock() {
        Ok(g) => g,
        Err(_) => {
            HURRY.store(true, Ordering::Relaxed);
            let _ = send(out, &DaemonMsg::Notice { text: "waiting for another request to finish".into() });
            brain.lock().unwrap_or_else(|e| e.into_inner())
        }
    };
    let mut events = |e: AgentEvent| {
        // The grey line kept under the reply in a saved chat, as the apps draw it.
        match &e {
            AgentEvent::Notice(text) | AgentEvent::Tool(text) => meta.push(text.clone()),
            AgentEvent::ToolResult { text, ok: false } => {
                if let Some(last) = meta.last_mut() {
                    last.push_str(if text == "declined" { " (you said no)" } else { " (didn't work)" });
                }
            }
            _ => {}
        }
        let msg = match e {
            AgentEvent::Text(text) => DaemonMsg::Text { text },
            AgentEvent::Notice(text) => DaemonMsg::Notice { text },
            AgentEvent::Tool(call) => DaemonMsg::Tool { call },
            AgentEvent::ToolResult { text, ok } => DaemonMsg::ToolResult { text, ok },
        };
        if send(out, &msg).is_err() && !keep.load(Ordering::Relaxed) {
            stop.store(true, Ordering::Relaxed); // nobody is listening any more
        }
    };
    agent.turn(&mut guard, text, stop, &mut events, client)
}

/// The longest line a client may send: enough for a long conversation's history.
const MAX_LINE: usize = 16 << 20;

/// The next line from a client: None at the end, `Err(())` inside for a line over `MAX_LINE` (skipped
/// without keeping it). Text that isn't valid UTF-8 is kept with replacement characters, so the line
/// is answered with an error rather than ending the session.
fn read_line(reader: &mut impl BufRead) -> std::io::Result<Option<Result<String, ()>>> {
    let mut buf = Vec::new();
    if reader.by_ref().take(MAX_LINE as u64 + 1).read_until(b'\n', &mut buf)? == 0 {
        return Ok(None);
    }
    if buf.len() > MAX_LINE && buf.last() != Some(&b'\n') {
        loop {
            let chunk = reader.fill_buf()?;
            if chunk.is_empty() {
                break;
            }
            match chunk.iter().position(|&b| b == b'\n') {
                Some(i) => {
                    reader.consume(i + 1);
                    break;
                }
                None => {
                    let n = chunk.len();
                    reader.consume(n);
                }
            }
        }
        return Ok(Some(Err(())));
    }
    Ok(Some(Ok(String::from_utf8_lossy(&buf).into_owned())))
}

/// The saved chat a connection is in.
#[derive(Default)]
struct Saved {
    /// The client asked ojpd to keep its chats.
    on: bool,
    /// None until the chat's first message is saved.
    id: Option<String>,
    /// How many of its messages this connection's conversation has: fewer than the store means another
    /// device went on with the chat meanwhile.
    seen: usize,
}

/// Go on with a saved chat: from its summary, if it was compacted, and the messages after it.
fn restore(agent: &mut Agent, chat: &crate::chats::StoredChat) {
    let from = if chat.summary.is_some() { chat.summary_covers.min(chat.messages.len()) } else { 0 };
    agent.set_history(chat.messages[from..].iter().map(|m| (m.from_user, m.text.clone())));
    if from > 0 {
        agent.set_summary(chat.summary.clone());
    }
}

impl Saved {
    /// The conversation was compacted: keep its summary with the chat, and which messages it covers (all
    /// but those of the requests the agent still has word for word).
    fn keep_summary(&mut self, store: &crate::chats::ChatStore, agent: &Agent) {
        let Some(mut chat) = self.id.as_deref().and_then(|id| store.load(id).ok()) else { return };
        let Some(summary) = agent.summary() else { return };
        if chat.summary.as_deref() == Some(summary) {
            return;
        }
        let users: Vec<usize> = chat.messages.iter().enumerate().filter(|(_, m)| m.from_user).map(|(i, _)| i).collect();
        let kept = agent.turns_kept();
        chat.summary_covers = if kept == 0 { chat.messages.len() } else { users.get(users.len().saturating_sub(kept)).copied().unwrap_or(0) };
        chat.summary = Some(summary.to_string());
        let _ = store.save(&chat);
    }

    /// Take in what other devices added to the chat since this connection last looked.
    fn before_turn(&mut self, store: &crate::chats::ChatStore, agent: &mut Agent) {
        let Some(chat) = self.id.as_deref().and_then(|id| store.load(id).ok()) else { return };
        if chat.messages.len() != self.seen {
            restore(agent, &chat);
            self.seen = chat.messages.len();
        }
    }

    fn add(&mut self, store: &crate::chats::ChatStore, out: &Mutex<UnixStream>, clients: &Clients, messages: Vec<StoredMessage>) {
        match store.append(self.id.as_deref(), messages) {
            Ok(chat) => {
                if self.id.as_deref() != Some(chat.id.as_str()) {
                    let _ = send(out, &DaemonMsg::Opened { id: chat.id.clone() });
                    self.id = Some(chat.id.clone());
                }
                self.seen = chat.messages.len();
                changed(clients, &chat, false);
            }
            Err(e) => {
                let _ = send(out, &DaemonMsg::Notice { text: format!("couldn't save the chat: {e:#}") });
            }
        }
    }
}

/// Tell every client that a saved chat changed.
fn changed(clients: &Clients, chat: &crate::chats::StoredChat, deleted: bool) {
    clients.broadcast_chats(&DaemonMsg::ChatChanged { id: chat.id.clone(), title: chat.title.clone(), updated: chat.updated, messages: chat.messages.len(), deleted });
}

/// A chat small enough to send in one message over the device link (8 MB): very long ones lose their
/// oldest messages.
fn fit(mut chat: crate::chats::StoredChat) -> crate::chats::StoredChat {
    const MOST: usize = 4 << 20;
    let mut size: usize = chat.messages.iter().map(|m| m.text.len() + m.meta.len() + 64).sum();
    while size > MOST && chat.messages.len() > 1 {
        let m = chat.messages.remove(0);
        size -= m.text.len() + m.meta.len() + 64;
    }
    chat
}

/// The agent's way to the client of a session.
struct SessionClient<'a> {
    out: &'a Mutex<UnixStream>,
    rx: &'a Receiver<ClientMsg>,
    stop: &'a AtomicBool,
    calls: u64,
    /// Whether someone looks at the app; if not, a question is also sent as a notification.
    active: &'a AtomicBool,
    clients: &'a Clients,
    title: String,
    /// The connected devices whose tools this conversation uses when its own device has none, main first.
    borrow: Vec<Lender>,
}

impl SessionClient<'_> {
    /// The client's next message, or None when the request was stopped, the client is gone or it took too long.
    fn next(&self, limit: Duration) -> Option<ClientMsg> {
        let until = std::time::Instant::now() + limit;
        while !self.stop.load(Ordering::Relaxed) && std::time::Instant::now() < until {
            match self.rx.recv_timeout(Duration::from_millis(200)) {
                Ok(msg) => return Some(msg),
                Err(mpsc::RecvTimeoutError::Timeout) => continue,
                Err(mpsc::RecvTimeoutError::Disconnected) => return None,
            }
        }
        None
    }
}

impl crate::agent::Client for SessionClient<'_> {
    fn approve(&mut self, question: &str) -> bool {
        self.ask(question, None) != crate::agent::Answer::No
    }

    fn approve_always(&mut self, question: &str, always: &str) -> crate::agent::Answer {
        self.ask(question, Some(always.to_string()))
    }

    fn approve_pin(&mut self, question: &str) -> Option<String> {
        self.ask_full(question, None, true).1
    }

    fn call(&mut self, tool: &str, args: &serde_json::Value) -> Result<String> {
        self.call_tool(tool, args)
    }
}

impl SessionClient<'_> {
    fn ask(&mut self, question: &str, always: Option<String>) -> crate::agent::Answer {
        self.ask_full(question, always, false).0
    }

    /// The answer, and the PIN typed with a yes when one was asked for.
    fn ask_full(&mut self, question: &str, always: Option<String>, pin: bool) -> (crate::agent::Answer, Option<String>) {
        use crate::agent::Answer;
        let offered = always.is_some();
        if send(self.out, &DaemonMsg::Ask { question: question.to_string(), always, pin }).is_err() {
            return (Answer::No, None);
        }
        // Anything else that arrives meanwhile counts as "no". Waits up to a day; if nobody is looking
        // at the app (now or later), the question goes to the paired devices as a notification, once.
        let until = std::time::Instant::now() + Duration::from_secs(24 * 3600);
        let mut told = false;
        while std::time::Instant::now() < until {
            if !told && !self.active.load(Ordering::Relaxed) {
                told = true;
                crate::push::notify(crate::push::Kind::Ask, &format!("{} needs your OK", self.title), question, None, &self.clients.attending());
            }
            if self.stop.load(Ordering::Relaxed) {
                return (Answer::No, None);
            }
            match self.rx.recv_timeout(Duration::from_millis(200)) {
                Ok(ClientMsg::Result { .. }) => continue,
                Ok(ClientMsg::Approve { yes: true, always, pin: typed }) => {
                    if pin && typed.as_deref().is_none_or(str::is_empty) {
                        return (Answer::No, None);
                    }
                    return (if always && offered { Answer::Always } else { Answer::Yes }, typed.filter(|_| pin));
                }
                Ok(_) => return (Answer::No, None),
                Err(mpsc::RecvTimeoutError::Timeout) => {}
                // The client is gone: nobody can say yes.
                Err(mpsc::RecvTimeoutError::Disconnected) => return (Answer::No, None),
            }
        }
        (Answer::No, None)
    }

    fn call_tool(&mut self, tool: &str, args: &serde_json::Value) -> Result<String> {
        if !self.borrow.is_empty() {
            // Which phone: the one named in the call, else the main one.
            let wanted = args.get("phone").and_then(|p| p.as_str()).map(str::to_lowercase);
            let lender = match &wanted {
                Some(w) => self.borrow.iter().find(|l| l.name.to_lowercase() == *w).or_else(|| self.borrow.iter().find(|l| l.name.to_lowercase().contains(w.as_str()))),
                None => self.borrow.first(),
            };
            let Some(lender) = lender else {
                let names: Vec<&str> = self.borrow.iter().map(|l| l.name.as_str()).collect();
                anyhow::bail!("no phone called {:?} is connected (connected: {})", wanted.unwrap_or_default(), names.join(", "));
            };
            let mut args = args.clone();
            if let Some(map) = args.as_object_mut() {
                map.remove("phone");
            }
            return self.clients.borrow(lender, tool, &args, self.stop);
        }
        static CALLS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1);
        self.calls = CALLS.fetch_add(1, Ordering::Relaxed);
        send(self.out, &DaemonMsg::Call { id: self.calls, tool: tool.into(), args: args.clone() })?;
        // Long enough for the phone's user to answer a question of its own.
        loop {
            match self.next(Duration::from_secs(120)) {
                Some(ClientMsg::Result { id, text, ok }) if id == self.calls => return if ok { Ok(text) } else { Err(anyhow::anyhow!(text)) },
                Some(_) => continue,
                None => anyhow::bail!("the phone didn't answer"),
            }
        }
    }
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

    /// Connect to ojpd on a paired device (paired with `ojpd --pair` there and `join` here), trying each
    /// address it was seen at on `port`.
    pub fn remote(device: &str, port: u16) -> Result<Connection> {
        use crate::link::{Channel, Identity, Peers};
        let me = Identity::load_or_create()?;
        let peer = Peers::load().by_name(device).cloned().with_context(|| format!("no paired device called {device} (pair with `ojpd --pair` there and `ojpc --join <code>` here)"))?;
        let want = crate::link::unhex(&peer.public).unwrap_or_default();
        let mut hosts: Vec<std::net::IpAddr> = Vec::new();
        for a in &peer.addrs {
            if let Ok(addr) = a.parse::<std::net::SocketAddr>()
                && !hosts.contains(&addr.ip())
            {
                hosts.push(addr.ip());
            }
        }
        if hosts.is_empty() {
            anyhow::bail!("no known address for {device}");
        }
        // All at once: away from home the home-network address only times out, and the VPN one answers. A VPN
        // address is also tried through a VPN running as a plain program (Tailscale or Netbird in userspace
        // mode, in Termux: no VPN slot, no root), which offers a SOCKS5 proxy on this device.
        let mut routes: Vec<(std::net::IpAddr, Option<std::net::SocketAddr>)> = hosts.iter().map(|ip| (*ip, None)).collect();
        for ip in hosts.iter().filter(|ip| crate::link::net::is_vpn(ip)) {
            routes.extend(crate::link::net::proxies().into_iter().map(|p| (*ip, Some(p))));
        }
        let (tx, rx) = std::sync::mpsc::channel();
        for (ip, proxy) in routes {
            let (tx, key) = (tx.clone(), me.private_key());
            let want = want.clone();
            std::thread::spawn(move || {
                let addr = std::net::SocketAddr::new(ip, port);
                let stream = match proxy {
                    None => std::net::TcpStream::connect_timeout(&addr, Duration::from_secs(5)),
                    Some(proxy) => crate::link::net::socks5(proxy, addr, Duration::from_secs(8)),
                };
                let attempt = stream
                    .map_err(anyhow::Error::from)
                    .and_then(|s| Channel::initiate(s, &key))
                    .and_then(|ch| if ch.remote == want { Ok(ch) } else { anyhow::bail!("a different device answered at {addr}") });
                let how = proxy.map_or_else(String::new, |p| format!(" through the proxy at {p}"));
                // Nothing listening on a proxy port is the usual case, not worth reporting over a real failure.
                let quiet = proxy.is_some() && attempt.as_ref().err().is_some_and(|e| e.downcast_ref::<std::io::Error>().is_some_and(|e| e.kind() == std::io::ErrorKind::ConnectionRefused));
                let _ = tx.send((ip, quiet, attempt.map_err(|e| e.context(format!("trying {addr}{how}")))));
            });
        }
        drop(tx);
        let mut last = anyhow::anyhow!("no answer");
        for (used, quiet, attempt) in rx {
            match attempt {
                Ok(mut ch) => {
                    ch.set_timeout(Some(Duration::from_secs(20)))?;
                    // The first line is the daemon's hello, with where it can be reached now: kept for next time.
                    let first = match ch.recv()? {
                        Some(crate::link::Msg::Daemon { line }) => line,
                        _ => anyhow::bail!("{device} hung up"),
                    };
                    if let Ok(DaemonMsg::Hello { ips, .. }) = serde_json::from_str::<DaemonMsg>(&first) {
                        keep_addresses(&peer.public, &ips, port, used);
                    }
                    ch.set_timeout(None)?;
                    let (local, mut bridge) = UnixStream::pair()?;
                    bridge.write_all(format!("{first}\n").as_bytes())?;
                    std::thread::spawn(move || bridge_channel(ch, bridge));
                    return Ok(Connection { writer: local.try_clone()?, reader: BufReader::new(local) });
                }
                Err(e) if !quiet => last = e,
                Err(_) => {}
            }
        }
        Err(last.context(format!("couldn't reach ojpd on {device} (is `[daemon] remote = true` set there? Away from home it is reached through a VPN such as Tailscale or Netbird, on both devices)")))
    }

    /// Pair with a device running `ojpd --pair`, entering the code it shows. `addr` is its address
    /// ("ip:port" from its screen) when it can't be found on this network by itself.
    pub fn join(code: &str, addr: Option<std::net::SocketAddr>) -> Result<String> {
        let me = crate::link::Identity::load_or_create()?;
        Ok(crate::link::pair::join(&me, code, 0, addr)?.name)
    }

    pub fn send(&mut self, msg: &ClientMsg) -> Result<()> {
        write_msg(&mut self.writer, msg)
    }

    /// The next message from the daemon (None when it closed the connection).
    pub fn recv(&mut self) -> Result<Option<DaemonMsg>> {
        read_msg(&mut self.reader)
    }

    /// Hand the receiving side to another thread (e.g. one that shows events as they arrive); after
    /// this, read only from the returned [`Incoming`], not from `recv`.
    pub fn reader(&mut self) -> Result<Incoming> {
        let fresh = BufReader::new(self.writer.try_clone()?);
        Ok(Incoming(std::mem::replace(&mut self.reader, fresh)))
    }

    /// Another handle on the same connection for sending (e.g. a Stop from another thread).
    pub fn sender(&self) -> Result<UnixStream> {
        Ok(self.writer.try_clone()?)
    }
}

/// Keep the addresses a paired device gave (`ips`, reached on `port`) as the ones to try for it: they are
/// where it says it can be reached now (its `[link] share`), so older ones it no longer gives are dropped.
/// The one this connection came through (`used`) stays too, since it works. At most 8; an empty list
/// changes nothing.
fn keep_addresses(public: &str, ips: &[String], port: u16, used: std::net::IpAddr) {
    let mut given: Vec<String> = Vec::new();
    for ip in ips {
        let Ok(ip) = ip.parse::<std::net::IpAddr>() else { continue };
        let addr = std::net::SocketAddr::new(ip, port).to_string();
        if !given.contains(&addr) && given.len() < 8 {
            given.push(addr);
        }
    }
    if given.is_empty() {
        return;
    }
    let used = std::net::SocketAddr::new(used, port).to_string();
    if !given.contains(&used) {
        given.truncate(7);
        given.push(used);
    }
    let mut peers = crate::link::Peers::load();
    let Some(p) = peers.peers.iter_mut().find(|p| p.public == public) else { return };
    if p.addrs != given {
        p.addrs = given;
        let _ = peers.save();
    }
}

/// Send a message on a connection's other handle (see [`Connection::sender`]).
pub fn write_msg(out: &mut UnixStream, msg: &ClientMsg) -> Result<()> {
    let mut line = serde_json::to_string(msg)?;
    line.push('\n');
    out.write_all(line.as_bytes())?;
    Ok(())
}

/// The receiving half of a [`Connection`].
pub struct Incoming(BufReader<UnixStream>);

impl Incoming {
    /// The next message from the daemon (None when it closed the connection).
    pub fn recv(&mut self) -> Result<Option<DaemonMsg>> {
        read_msg(&mut self.0)
    }
}

/// The next message from the daemon. A line this client doesn't understand (a kind of message from a
/// newer ojpd) is skipped: ending the connection over it would make the client reconnect, get the same
/// line and lose the connection again, over and over.
fn read_msg(reader: &mut impl BufRead) -> Result<Option<DaemonMsg>> {
    let mut line = Vec::new();
    loop {
        line.clear();
        if reader.read_until(b'\n', &mut line)? == 0 {
            return Ok(None);
        }
        if let Ok(msg) = serde_json::from_slice::<DaemonMsg>(line.trim_ascii()) {
            return Ok(Some(msg));
        }
    }
}

#[cfg(test)]
mod tests {

    #[test]
    fn messages_from_a_newer_daemon_are_skipped() {
        let lines = "{\"type\":\"hello\",\"name\":\"J\",\"version\":\"9\",\"new_field\":1}\n\
                     {\"type\":\"chat_list\",\"chats\":[]}\n\nnot json\n{\"type\":\"done\",\"text\":\"hi\"}\n";
        let mut r = std::io::Cursor::new(lines.as_bytes());
        assert!(matches!(read_msg(&mut r).unwrap(), Some(DaemonMsg::Hello { .. })), "unknown fields are fine");
        assert_eq!(read_msg(&mut r).unwrap(), Some(DaemonMsg::Done { text: "hi".into() }));
        assert_eq!(read_msg(&mut r).unwrap(), None);
    }


    #[test]
    fn bad_and_overlong_lines_are_answered_not_fatal() {
        let mut input = b"{\"type\":\"status\"}\n\xff\xfe junk\n".to_vec();
        input.extend(std::iter::repeat_n(b'x', MAX_LINE + 10));
        input.extend(b"\n{\"type\":\"new\"}\nno newline at the end");
        let mut r = std::io::Cursor::new(input);
        let mut lines = Vec::new();
        while let Some(line) = read_line(&mut r).unwrap() {
            lines.push(line.map(|l| l.chars().take(30).collect::<String>()));
        }
        assert_eq!(lines, [Ok("{\"type\":\"status\"}\n".into()), Ok("\u{fffd}\u{fffd} junk\n".into()), Err(()), Ok("{\"type\":\"new\"}\n".into()), Ok("no newline at the end".into())]);
    }

    use super::*;

    /// A stand-in for llama-server: answers each chat request with the next scripted SSE reply, and
    /// hands back the request bodies it saw.
    fn fake_model(replies: Vec<String>) -> (u16, std::sync::mpsc::Receiver<serde_json::Value>) {
        use std::io::Read;
        let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let port = listener.local_addr().unwrap().port();
        let (tx, rx) = mpsc::channel();
        std::thread::spawn(move || {
            for (reply, stream) in replies.into_iter().zip(listener.incoming()) {
                let mut stream = stream.unwrap();
                let mut reader = BufReader::new(stream.try_clone().unwrap());
                let mut length = 0;
                loop {
                    let mut line = String::new();
                    reader.read_line(&mut line).unwrap();
                    if line.trim().is_empty() {
                        break;
                    }
                    if let Some(v) = line.to_ascii_lowercase().strip_prefix("content-length:") {
                        length = v.trim().parse().unwrap();
                    }
                }
                let mut body = vec![0; length];
                reader.read_exact(&mut body).unwrap();
                tx.send(serde_json::from_slice(&body).unwrap()).unwrap();
                let head = format!("HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nContent-Length: {}\r\nConnection: close\r\n\r\n", reply.len());
                stream.write_all(head.as_bytes()).unwrap();
                stream.write_all(reply.as_bytes()).unwrap();
            }
        });
        (port, rx)
    }

    fn sse_tool(name: &str, args: &str) -> String {
        let chunk = serde_json::json!({"choices": [{"delta": {"tool_calls": [{"index": 0, "id": "c1", "function": {"name": name, "arguments": args}}]}}]});
        format!("data: {chunk}\n\ndata: [DONE]\n\n")
    }

    fn sse_text(text: &str) -> String {
        let chunk = serde_json::json!({"choices": [{"delta": {"content": text}}]});
        format!("data: {chunk}\n\ndata: [DONE]\n\n")
    }

    #[test]
    fn a_request_runs_tools_asks_first_and_answers() {
        let (port, requests) = fake_model(vec![
            sse_tool("get_time", "{}"),
            sse_tool("write_file", r#"{"path": "~/ojp-daemon-test-never-written.txt", "text": "x"}"#),
            sse_text("All right, I left it alone."),
        ]);
        let dir = std::env::temp_dir().join(format!("ojpd-test-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let socket = dir.join("ojpd.sock");
        // SAFETY: the only test in this crate that reads OJPD_SOCKET.
        unsafe { std::env::set_var("OJPD_SOCKET", &socket) };
        let mut config = Config::default();
        config.persona.name = "Testy".into();
        config.brain.url = Some(format!("http://127.0.0.1:{port}"));
        config.brain.game_mode = false;
        config.daemon.learn = false;
        std::thread::spawn(move || serve_with(config, false));
        let mut conn = (0..100)
            .find_map(|_| {
                std::thread::sleep(Duration::from_millis(20));
                Connection::open().ok()
            })
            .expect("the daemon starts listening");

        assert!(matches!(conn.recv().unwrap(), Some(DaemonMsg::Hello { name, .. }) if name == "Testy"));
        conn.send(&ClientMsg::Say { text: "write x to a file".into() }).unwrap();
        let mut seen = Vec::new();
        let answer = loop {
            match conn.recv().unwrap().expect("the daemon keeps the connection") {
                DaemonMsg::Ask { question, .. } => {
                    assert!(question.contains("ojp-daemon-test-never-written.txt"), "{question}");
                    conn.send(&ClientMsg::Approve { yes: false, always: false, pin: None }).unwrap();
                    seen.push("ask".to_string());
                }
                DaemonMsg::Done { text } => break text,
                DaemonMsg::Error { text } => panic!("error: {text}"),
                DaemonMsg::Tool { call } => seen.push(call),
                _ => {}
            }
        };
        assert_eq!(answer, "All right, I left it alone.");
        assert_eq!(seen[0], "get_time()");
        assert!(seen.contains(&"ask".to_string()));
        // The model was offered the tools, and heard both the time and the refusal.
        let first = requests.recv().unwrap();
        assert!(first["tools"].as_array().unwrap().iter().any(|t| t["function"]["name"] == "get_time"));
        let _second = requests.recv().unwrap();
        let last = requests.recv().unwrap();
        let tool_results: Vec<&str> = last["messages"].as_array().unwrap().iter().filter(|m| m["role"] == "tool").filter_map(|m| m["content"].as_str()).collect();
        assert_eq!(tool_results.len(), 2);
        assert!(tool_results[1].contains("said no"), "{tool_results:?}");
        assert!(!std::path::Path::new(&std::env::var("HOME").unwrap()).join("ojp-daemon-test-never-written.txt").exists());

        conn.send(&ClientMsg::Status).unwrap();
        assert!(matches!(conn.recv().unwrap(), Some(DaemonMsg::Status { brain, .. }) if brain.contains("127.0.0.1")));
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// A stand-in push server: hands back each message's headers and body, answers 201.
    fn fake_push() -> (String, std::sync::mpsc::Receiver<(String, Vec<u8>)>) {
        use std::io::Read;
        let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let url = format!("http://127.0.0.1:{}/wpush/v1/abc", listener.local_addr().unwrap().port());
        let (tx, rx) = mpsc::channel();
        std::thread::spawn(move || {
            for stream in listener.incoming() {
                let mut stream = stream.unwrap();
                let mut reader = BufReader::new(stream.try_clone().unwrap());
                let (mut head, mut length) = (String::new(), 0);
                loop {
                    let mut line = String::new();
                    reader.read_line(&mut line).unwrap();
                    if line.trim().is_empty() {
                        break;
                    }
                    if let Some(v) = line.to_ascii_lowercase().strip_prefix("content-length:") {
                        length = v.trim().parse().unwrap();
                    }
                    head.push_str(&line);
                }
                let mut body = vec![0; length];
                reader.read_exact(&mut body).unwrap();
                stream.write_all(b"HTTP/1.1 201 Created\r\nContent-Length: 0\r\nConnection: close\r\n\r\n").unwrap();
                let _ = tx.send((head, body));
            }
        });
        (url, rx)
    }

    #[test]
    fn a_phone_learns_where_the_computer_is_and_tries_everywhere_at_once() {
        let _g = crate::TEST_ENV.lock().unwrap_or_else(|e| e.into_inner());
        let dir = std::env::temp_dir().join(format!("ojpd-away-test-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        // SAFETY: every test that sets OJP_LINK_DIR holds TEST_ENV.
        unsafe { std::env::set_var("OJP_LINK_DIR", &dir) };
        // Both ends share the folder here: the phone's own identity, and each side's pairing with the other.
        let phone = crate::link::Identity::load_or_create().unwrap();
        let pc = crate::link::Identity::generate("pc", "desktop").unwrap();
        let perms = crate::link::Perms { daemon: true, ..Default::default() };
        let mut peers = crate::link::Peers::default();
        // Paired at home before there was a VPN: an address that no longer answers, and this one.
        peers.peers.push(crate::link::Peer { name: "pc".into(), kind: "desktop".into(), public: crate::link::hex(&pc.public_key()), addrs: vec!["10.255.255.1:47610".into(), "127.0.0.1:47610".into()], perms: perms.clone() });
        peers.peers.push(crate::link::Peer { name: "phone".into(), kind: "phone".into(), public: crate::link::hex(&phone.public_key()), addrs: vec![], perms });
        peers.save().unwrap();
        let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let port = listener.local_addr().unwrap().port();
        let mut config = Config::default();
        config.brain.url = Some("http://127.0.0.1:9".into());
        config.daemon.learn = false;
        config.daemon.tasks = false;
        let config = Arc::new(config);
        let brain = Arc::new(Mutex::new(Brain::new(config.brain.clone())));
        std::thread::spawn(move || accept_remote(listener, pc, brain, config, Clients::default(), Arc::new(Mutex::new(None))));
        let started = std::time::Instant::now();
        let mut conn = Connection::remote("pc", port).unwrap();
        assert!(started.elapsed() < Duration::from_secs(3), "the dead address isn't waited for: {:?}", started.elapsed());
        let Some(DaemonMsg::Hello { ips, .. }) = conn.recv().unwrap() else { panic!("no hello") };
        assert_eq!(ips, crate::link::net::local_ips().iter().map(|ip| ip.to_string()).collect::<Vec<_>>());
        let kept = crate::link::Peers::load().by_name("pc").unwrap().addrs.clone();
        // What the computer gave now, and the address that worked; the dead one is dropped.
        for ip in &ips {
            assert!(kept.contains(&format!("{ip}:{port}")), "{ip} in {kept:?}");
        }
        assert!(kept.contains(&format!("127.0.0.1:{port}")) && !kept.iter().any(|a| a.starts_with("10.255.255.1:")), "{kept:?}");
        conn.send(&ClientMsg::Status).unwrap();
        assert!(matches!(conn.recv().unwrap(), Some(DaemonMsg::Status { .. })), "the rest goes through as before");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn a_vpn_without_a_vpn_slot_is_used_through_its_proxy() {
        use std::io::Read;
        let _g = crate::TEST_ENV.lock().unwrap_or_else(|e| e.into_inner());
        let dir = std::env::temp_dir().join(format!("ojpd-socks-test-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        // SAFETY: every test that sets OJP_LINK_DIR (and OJP_LINK_PROXY) holds TEST_ENV.
        unsafe { std::env::set_var("OJP_LINK_DIR", &dir) };
        let phone = crate::link::Identity::load_or_create().unwrap();
        let pc = crate::link::Identity::generate("pc", "desktop").unwrap();
        let perms = crate::link::Perms { daemon: true, ..Default::default() };
        let mut peers = crate::link::Peers::default();
        // Only its Tailscale address is known, which this machine can't reach by itself.
        peers.peers.push(crate::link::Peer { name: "pc".into(), kind: "desktop".into(), public: crate::link::hex(&pc.public_key()), addrs: vec!["100.64.0.7:47610".into()], perms: perms.clone() });
        peers.peers.push(crate::link::Peer { name: "phone".into(), kind: "phone".into(), public: crate::link::hex(&phone.public_key()), addrs: vec![], perms });
        peers.save().unwrap();
        let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let daemon = listener.local_addr().unwrap();
        let mut config = Config::default();
        config.brain.url = Some("http://127.0.0.1:9".into());
        config.daemon.learn = false;
        config.daemon.tasks = false;
        let config = Arc::new(config);
        let brain = Arc::new(Mutex::new(Brain::new(config.brain.clone())));
        std::thread::spawn(move || accept_remote(listener, pc, brain, config, Clients::default(), Arc::new(Mutex::new(None))));
        // A stand-in for tailscaled's SOCKS5 proxy: hands back where it was asked to go, and takes it to the daemon.
        let proxy = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let proxy_addr = proxy.local_addr().unwrap();
        let (asked_tx, asked) = mpsc::channel();
        std::thread::spawn(move || {
            let (mut c, _) = proxy.accept().unwrap();
            let mut b = [0u8; 3];
            c.read_exact(&mut b).unwrap();
            c.write_all(&[5, 0]).unwrap();
            let mut req = [0u8; 10];
            c.read_exact(&mut req).unwrap();
            asked_tx.send(format!("{}.{}.{}.{}:{}", req[4], req[5], req[6], req[7], u16::from_be_bytes([req[8], req[9]]))).unwrap();
            c.write_all(&[5, 0, 0, 1, 0, 0, 0, 0, 0, 0]).unwrap();
            let d = std::net::TcpStream::connect(daemon).unwrap();
            let (mut c2, mut d2) = (c.try_clone().unwrap(), d.try_clone().unwrap());
            std::thread::spawn(move || std::io::copy(&mut c2, &mut d2));
            let (mut c, mut d) = (c, d);
            let _ = std::io::copy(&mut d, &mut c);
        });
        // A closed port first: nothing listening there isn't the error that is reported.
        unsafe { std::env::set_var("OJP_LINK_PROXY", format!("127.0.0.1:1,{proxy_addr}")) };
        let conn = Connection::remote("pc", daemon.port());
        unsafe { std::env::remove_var("OJP_LINK_PROXY") };
        let mut conn = conn.unwrap();
        assert_eq!(asked.recv().unwrap(), format!("100.64.0.7:{}", daemon.port()));
        assert!(matches!(conn.recv().unwrap(), Some(DaemonMsg::Hello { .. })));
        conn.send(&ClientMsg::Status).unwrap();
        assert!(matches!(conn.recv().unwrap(), Some(DaemonMsg::Status { .. })));
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn vpn_addresses_are_recognized() {
        let vpn = |a: &str| crate::link::net::is_vpn(&a.parse().unwrap());
        assert!(vpn("100.80.153.89") && vpn("100.127.0.1") && vpn("fd7a:115c:a1e0::8039:995a"));
        assert!(!vpn("100.128.0.1") && !vpn("192.168.4.32") && !vpn("100.63.0.1") && !vpn("fe80::1"));
    }

    #[test]
    fn the_computer_uses_a_connected_phones_tools() {
        let _g = crate::TEST_ENV.lock().unwrap_or_else(|e| e.into_inner());
        let dir = std::env::temp_dir().join(format!("ojpd-lend-test-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        // SAFETY: every test that sets OJP_LINK_DIR holds TEST_ENV.
        unsafe { std::env::set_var("OJP_LINK_DIR", &dir) };
        let mut peers = crate::link::Peers::default();
        let perms = crate::link::Perms { daemon: true, ..Default::default() };
        peers.peers.push(crate::link::Peer { name: "pixel".into(), kind: "phone".into(), public: "aa".into(), addrs: vec![], perms });
        peers.save().unwrap();
        let (port, requests) = fake_model(vec![
            sse_text("Your phone isn't connected."),
            sse_tool("phone_brightness", r#"{"level": 100}"#),
            sse_text("The phone's brightness is at maximum."),
        ]);
        let mut config = Config::default();
        config.brain.url = Some(format!("http://127.0.0.1:{port}"));
        config.brain.game_mode = false;
        config.daemon.learn = false;
        config.daemon.tasks = false;
        let (brain, game, clients) = (Arc::new(Mutex::new(Brain::new(config.brain.clone()))), Arc::new(Mutex::new(None)), Clients::default());
        let open = |peer: Option<&'static str>| {
            let (ours, theirs) = UnixStream::pair().unwrap();
            let (config, brain, game, clients) = (config.clone(), brain.clone(), game.clone(), clients.clone());
            std::thread::spawn(move || {
                let _ = session(theirs, peer, &config, &brain, &clients, &game);
            });
            (ours.try_clone().unwrap(), BufReader::new(ours))
        };
        let until_done = |reader: &mut BufReader<UnixStream>| loop {
            match read_msg(reader).unwrap().expect("open") {
                DaemonMsg::Done { text } => return text,
                DaemonMsg::Error { text } => panic!("{text}"),
                _ => {}
            }
        };
        let (mut computer, mut computer_in) = open(None);
        // No phone yet: the model is told why, so it can say so.
        write_msg(&mut computer, &ClientMsg::Say { text: "set brightness on my phone to max".into() }).unwrap();
        assert_eq!(until_done(&mut computer_in), "Your phone isn't connected.");
        let asked = requests.recv_timeout(Duration::from_secs(5)).unwrap().to_string();
        assert!(!asked.contains("phone_brightness"), "no phone tools without a phone");

        let (mut phone, mut phone_in) = open(Some("aa"));
        assert!(matches!(read_msg(&mut phone_in).unwrap(), Some(DaemonMsg::Hello { .. })));
        write_msg(&mut phone, &ClientMsg::Tools { tools: crate::tools::phone_schemas(), lend: true }).unwrap();
        std::thread::sleep(Duration::from_millis(300));
        write_msg(&mut computer, &ClientMsg::Say { text: "try again".into() }).unwrap();
        // The phone, idle, is asked to use its tool, and answers.
        let call = loop {
            if let Some(DaemonMsg::Call { id, tool, args }) = read_msg(&mut phone_in).unwrap() {
                break (id, tool, args);
            }
        };
        assert!(call.0 >= BORROWED && call.1 == "phone_brightness" && call.2["level"] == 100, "{call:?}");
        write_msg(&mut phone, &ClientMsg::Result { id: call.0, text: "Brightness set to 100%.".into(), ok: true }).unwrap();
        assert_eq!(until_done(&mut computer_in), "The phone's brightness is at maximum.");
        let asked = requests.recv_timeout(Duration::from_secs(5)).unwrap().to_string();
        assert!(asked.contains("talking to you on the computer"), "{asked}");
        let _ = requests.recv_timeout(Duration::from_secs(5));
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn a_compacted_chat_goes_on_from_its_summary() {
        let (_guard, home) = crate::tools_ext::tests::fake_home();
        let data = std::env::var_os("XDG_DATA_HOME");
        unsafe { std::env::set_var("XDG_DATA_HOME", home.join(".local/share")) };
        let long = "word ".repeat(600);
        let (port, requests) = fake_model(vec![
            sse_text("Hello!"),
            sse_text("- The user greeted me.\n- Phone brightness was 40%, set to 0%."),
            sse_text("It was 40%."),
            // Long requests: the conversation summarizes itself before the third.
            sse_text("ok 1"),
            sse_text("ok 2"),
            sse_text("- Earlier: brightness 40%. Then long messages."),
            sse_text("ok 3"),
        ]);
        let mut config = Config::default();
        config.brain.url = Some(format!("http://127.0.0.1:{port}"));
        config.brain.game_mode = false;
        config.daemon.learn = false;
        config.daemon.tasks = false;
        let (brain, game, clients) = (Arc::new(Mutex::new(Brain::new(config.brain.clone()))), Arc::new(Mutex::new(None)), Clients::default());
        let (ours, theirs) = UnixStream::pair().unwrap();
        std::thread::spawn(move || {
            let _ = session(theirs, None, &config, &brain, &clients, &game);
        });
        let (mut w, mut r) = (ours.try_clone().unwrap(), BufReader::new(ours));
        assert!(matches!(read_msg(&mut r).unwrap(), Some(DaemonMsg::Hello { .. })));
        let id = std::cell::RefCell::new(String::new());
        let until_done = |r: &mut BufReader<UnixStream>| loop {
            match read_msg(r).unwrap().expect("open") {
                DaemonMsg::Done { text } => return text,
                DaemonMsg::Opened { id: new } => *id.borrow_mut() = new,
                DaemonMsg::Error { text } => panic!("{text}"),
                _ => {}
            }
        };
        write_msg(&mut w, &ClientMsg::Open { id: None }).unwrap();
        assert!(matches!(read_msg(&mut r).unwrap(), Some(DaemonMsg::Chat { .. })));
        write_msg(&mut w, &ClientMsg::Say { text: "hi".into() }).unwrap();
        assert_eq!(until_done(&mut r), "Hello!");
        let _ = requests.recv_timeout(Duration::from_secs(5)).unwrap();
        write_msg(&mut w, &ClientMsg::Say { text: "/compact".into() }).unwrap();
        let done = until_done(&mut r);
        assert!(done.contains("Phone brightness was 40%"), "{done}");
        let asked = requests.recv_timeout(Duration::from_secs(5)).unwrap().to_string();
        assert!(asked.contains("User: hi") && asked.contains("Assistant: Hello!") && !asked.contains("[Now:"), "{asked}");
        write_msg(&mut w, &ClientMsg::Say { text: "what was it before?".into() }).unwrap();
        assert_eq!(until_done(&mut r), "It was 40%.");
        let sent = requests.recv_timeout(Duration::from_secs(5)).unwrap();
        let sent_text = sent.to_string();
        assert!(sent_text.contains("<notes>") && sent_text.contains("Phone brightness was 40%"), "{sent_text}");
        assert!(!sent_text.contains("Hello!"), "what the summary covers isn't sent again");
        // Kept with the chat: opened again (on another device), it goes on from the summary too.
        let store = crate::chats::ChatStore::new(&crate::tools::data_dir());
        let id = id.borrow().clone();
        let chat = store.load(&id).unwrap();
        assert_eq!((chat.summary_covers, chat.messages.len()), (2, 4));
        for n in 1..=2 {
            write_msg(&mut w, &ClientMsg::Say { text: format!("{n} {long}") }).unwrap();
            assert_eq!(until_done(&mut r), format!("ok {n}"));
            let _ = requests.recv_timeout(Duration::from_secs(5)).unwrap();
        }
        write_msg(&mut w, &ClientMsg::Say { text: format!("3 {long}") }).unwrap();
        assert_eq!(until_done(&mut r), "ok 3");
        let summarize = requests.recv_timeout(Duration::from_secs(5)).unwrap().to_string();
        assert!(summarize.contains("Your notes on what came before") && summarize.contains("User: what was it before?"), "the old summary is summarized again with what followed");
        let sent = requests.recv_timeout(Duration::from_secs(5)).unwrap().to_string();
        assert!(sent.contains("Then long messages") && !sent.contains("what was it before?") && sent.contains("1 word") && sent.contains("3 word"), "the last requests stay");
        let chat = store.load(&id).unwrap();
        assert_eq!(chat.summary.as_deref(), Some("- Earlier: brightness 40%. Then long messages."));
        assert_eq!(chat.summary_covers, 4, "everything before the request \"1 ...\"");
        match data {
            Some(d) => unsafe { std::env::set_var("XDG_DATA_HOME", d) },
            None => unsafe { std::env::remove_var("XDG_DATA_HOME") },
        }
    }

    #[test]
    fn with_two_phones_the_one_named_is_used() {
        let _g = crate::TEST_ENV.lock().unwrap_or_else(|e| e.into_inner());
        let dir = std::env::temp_dir().join(format!("ojpd-two-phones-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        // SAFETY: every test that sets OJP_LINK_DIR holds TEST_ENV.
        unsafe { std::env::set_var("OJP_LINK_DIR", &dir) };
        let mut peers = crate::link::Peers::default();
        let perms = crate::link::Perms { daemon: true, ..Default::default() };
        for (name, key) in [("Pixel", "aa"), ("Moto", "bb")] {
            peers.peers.push(crate::link::Peer { name: name.into(), kind: "phone".into(), public: key.into(), addrs: vec![], perms });
        }
        peers.save().unwrap();
        let (port, requests) = fake_model(vec![
            sse_tool("phone_brightness", r#"{"level": "10", "phone": "Moto"}"#),
            sse_text("Done on the Moto."),
            sse_tool("phone_brightness", r#"{"level": "auto"}"#),
            sse_text("Done on the main one."),
        ]);
        let mut config = Config::default();
        config.brain.url = Some(format!("http://127.0.0.1:{port}"));
        config.brain.game_mode = false;
        config.daemon.learn = false;
        config.daemon.tasks = false;
        let (brain, game, clients) = (Arc::new(Mutex::new(Brain::new(config.brain.clone()))), Arc::new(Mutex::new(None)), Clients::default());
        let open = |peer: Option<&'static str>| {
            let (ours, theirs) = UnixStream::pair().unwrap();
            let (config, brain, game, clients) = (config.clone(), brain.clone(), game.clone(), clients.clone());
            std::thread::spawn(move || {
                let _ = session(theirs, peer, &config, &brain, &clients, &game);
            });
            (ours.try_clone().unwrap(), BufReader::new(ours))
        };
        // The Moto connects first; the Pixel, paired first, is still the main one.
        let mut phones = Vec::new();
        for key in ["bb", "aa"] {
            let (mut w, mut r) = open(Some(key));
            assert!(matches!(read_msg(&mut r).unwrap(), Some(DaemonMsg::Hello { .. })));
            write_msg(&mut w, &ClientMsg::Tools { tools: crate::tools::phone_schemas(), lend: true }).unwrap();
            // Each phone answers what it is asked, saying which it is.
            std::thread::spawn(move || {
                while let Ok(Some(msg)) = read_msg(&mut r) {
                    if let DaemonMsg::Call { id, args, .. } = msg {
                        assert!(args.get("phone").is_none(), "the choice isn't passed on");
                        write_msg(&mut w, &ClientMsg::Result { id, text: format!("set on {key}: {}", args["level"]), ok: true }).unwrap();
                    }
                }
            });
            phones.push(key);
        }
        std::thread::sleep(Duration::from_millis(300));
        let (mut computer, mut computer_in) = open(None);
        let until_done = |reader: &mut BufReader<UnixStream>| loop {
            match read_msg(reader).unwrap().expect("open") {
                DaemonMsg::Done { text } => return text,
                DaemonMsg::Error { text } => panic!("{text}"),
                _ => {}
            }
        };
        write_msg(&mut computer, &ClientMsg::Say { text: "dim my moto to 10".into() }).unwrap();
        assert_eq!(until_done(&mut computer_in), "Done on the Moto.");
        let first = requests.recv_timeout(Duration::from_secs(5)).unwrap();
        assert!(first.to_string().contains("Pixel (the main one) and Moto"), "the model is told which phones there are");
        let result = requests.recv_timeout(Duration::from_secs(5)).unwrap().to_string();
        assert!(result.contains("set on bb"), "{result}");
        write_msg(&mut computer, &ClientMsg::Say { text: "set my phone's brightness to auto".into() }).unwrap();
        assert_eq!(until_done(&mut computer_in), "Done on the main one.");
        let _ = requests.recv_timeout(Duration::from_secs(5));
        let result = requests.recv_timeout(Duration::from_secs(5)).unwrap().to_string();
        assert!(result.contains("set on aa"), "{result}");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn what_a_phone_found_by_itself_becomes_part_of_the_conversation() {
        let _g = crate::TEST_ENV.lock().unwrap_or_else(|e| e.into_inner());
        let (port, requests) = fake_model(vec![sse_text("The flashlight worked.")]);
        let mut config = Config::default();
        config.brain.url = Some(format!("http://127.0.0.1:{port}"));
        config.brain.game_mode = false;
        config.daemon.learn = false;
        config.daemon.tasks = false;
        let (ours, theirs) = UnixStream::pair().unwrap();
        std::thread::spawn(move || {
            let (brain, game) = (Mutex::new(Brain::new(config.brain.clone())), Mutex::new(None));
            let _ = session(theirs, None, &config, &brain, &Clients::default(), &game);
        });
        let mut writer = ours.try_clone().unwrap();
        let mut reader = BufReader::new(ours);
        let mut until_done = || loop {
            match read_msg(&mut reader).unwrap().expect("open") {
                DaemonMsg::Done { text } => return text,
                DaemonMsg::Error { text } => panic!("{text}"),
                _ => {}
            }
        };
        let said = |user: bool, text: &str| StoredMessage::new(user, text, "");
        write_msg(&mut writer, &ClientMsg::Note { messages: vec![said(true, "Run the phone check"), said(false, "Phone check: OK flashlight: turned on, then off")] }).unwrap();
        // Chats aren't kept on this connection, so there is no chat id.
        assert_eq!(until_done(), "");
        write_msg(&mut writer, &ClientMsg::Say { text: "what worked in the check?".into() }).unwrap();
        assert_eq!(until_done(), "The flashlight worked.");
        let asked = requests.recv_timeout(Duration::from_secs(5)).unwrap().to_string();
        assert!(asked.contains("OK flashlight: turned on, then off") && asked.contains("Run the phone check"), "{asked}");
    }

    #[test]
    fn a_phone_not_looking_is_told_by_notification_and_one_looking_is_not() {
        let _g = crate::TEST_ENV.lock().unwrap_or_else(|e| e.into_inner());
        let dir = std::env::temp_dir().join(format!("ojpd-push-test-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        // SAFETY: every test that sets OJP_LINK_DIR holds TEST_ENV.
        unsafe { std::env::set_var("OJP_LINK_DIR", &dir) };
        let mut peers = crate::link::Peers::default();
        let perms = crate::link::Perms { daemon: true, ..Default::default() };
        peers.peers.push(crate::link::Peer { name: "phone".into(), kind: "phone".into(), public: "aa".into(), addrs: vec![], perms });
        peers.save().unwrap();

        let (port, _requests) = fake_model(vec![
            sse_text("First answer."),
            sse_text("Second answer."),
            sse_tool("write_file", r#"{"path": "~/ojp-push-test-never-written.txt", "text": "x"}"#),
        ]);
        let (endpoint, pushes) = fake_push();
        let mut config = Config::default();
        config.persona.name = "Testy".into();
        config.brain.url = Some(format!("http://127.0.0.1:{port}"));
        config.brain.game_mode = false;
        config.daemon.learn = false;
        config.daemon.tasks = false;
        let (ours, theirs) = UnixStream::pair().unwrap();
        std::thread::spawn(move || {
            let (brain, game) = (Mutex::new(Brain::new(config.brain.clone())), Mutex::new(None));
            let _ = session(theirs, Some("aa"), &config, &brain, &Clients::default(), &game);
        });
        let mut writer = ours.try_clone().unwrap();
        let mut reader = BufReader::new(ours);
        let mut until_done = |writer: &mut UnixStream| loop {
            match read_msg(&mut reader).unwrap().expect("open") {
                DaemonMsg::Done { text } => return text,
                DaemonMsg::Ask { .. } => write_msg(writer, &ClientMsg::Approve { yes: false, always: false, pin: None }).unwrap(),
                DaemonMsg::Error { text } | DaemonMsg::Event { text, .. } => panic!("{text}"),
                _ => {}
            }
        };
        let sub = crate::push::tests::rfc_phone();
        write_msg(&mut writer, &ClientMsg::Push { endpoint, p256dh: sub.p256dh, auth: sub.auth }).unwrap();
        write_msg(&mut writer, &ClientMsg::Presence { active: false }).unwrap();
        write_msg(&mut writer, &ClientMsg::Say { text: "hi".into() }).unwrap();
        assert_eq!(until_done(&mut writer), "First answer.");
        let (head, body) = pushes.recv_timeout(Duration::from_secs(10)).expect("a notification");
        assert!(head.to_ascii_lowercase().contains("content-encoding: aes128gcm"), "{head}");
        assert!(!body.windows(5).any(|w| w == b"First"), "the push server can't read it");
        let said: serde_json::Value = serde_json::from_slice(&crate::push::tests::rfc_phone_reads(&body)).unwrap();
        assert_eq!((said["kind"].as_str(), said["title"].as_str(), said["text"].as_str()), (Some("reply"), Some("Testy"), Some("First answer.")));

        // Someone looks at the app: no notification.
        write_msg(&mut writer, &ClientMsg::Presence { active: true }).unwrap();
        write_msg(&mut writer, &ClientMsg::Say { text: "again".into() }).unwrap();
        assert_eq!(until_done(&mut writer), "Second answer.");
        assert!(pushes.recv_timeout(Duration::from_millis(500)).is_err());

        // Away again: the question comes as a notification too (and the answer, after "no").
        write_msg(&mut writer, &ClientMsg::Presence { active: false }).unwrap();
        write_msg(&mut writer, &ClientMsg::Say { text: "write x".into() }).unwrap();
        let answer = until_done(&mut writer);
        let mut kinds: Vec<serde_json::Value> = (0..2).map(|_| serde_json::from_slice(&crate::push::tests::rfc_phone_reads(&pushes.recv_timeout(Duration::from_secs(10)).unwrap().1)).unwrap()).collect();
        // Each is sent on a thread of its own, so they may arrive either way round.
        kinds.sort_by_key(|k| k["kind"] != "ask");
        assert_eq!(kinds[0]["kind"], "ask");
        assert!(kinds[0]["text"].as_str().unwrap().contains("ojp-push-test-never-written.txt"));
        assert_eq!(kinds[1]["kind"], "reply");
        assert_eq!(kinds[1]["text"].as_str(), Some(answer.as_str()));
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn a_background_task_leaves_what_needs_an_ok_for_later() {
        let (port, requests) = fake_model(vec![
            sse_tool("get_time", "{}"),
            sse_tool("write_file", r#"{"path": "~/ojp-task-test-never-written.txt", "text": "x"}"#),
            sse_tool("write_file", r#"{"path": "~/ojp-task-test-never-written.txt", "text": "x"}"#),
            sse_tool("task_add", r#"{"text": "more"}"#),
            sse_text("Checked the time. The file waits for your OK."),
        ]);
        let mut config = Config::default();
        config.brain.url = Some(format!("http://127.0.0.1:{port}"));
        config.brain.game_mode = false;
        let mut brain = Brain::new(config.brain.clone());
        let task = crate::tasks::Task { id: 1, text: "write x to a file".into(), added: 0, state: crate::tasks::State::Running, answer: String::new(), done: vec!["web_search(query=x)".into()], asks: Vec::new(), tries: 2, seen: false };
        let (answer, done, asks) = run_task(&config, &mut brain, &task, &AtomicBool::new(false));
        assert_eq!(answer.unwrap(), "Checked the time. The file waits for your OK.");
        assert_eq!(done.len(), 3, "the same call again is caught as a repeat: {done:?}");
        assert_eq!(asks.len(), 1, "{asks:?}");
        assert!(asks[0].plan.contains("ojp-task-test-never-written.txt") && asks[0].call["tool"] == "write_file");
        assert!(!std::path::Path::new(&std::env::var("HOME").unwrap()).join("ojp-task-test-never-written.txt").exists());
        let first = requests.recv().unwrap();
        let said = first["messages"].as_array().unwrap().iter().find(|m| m["role"] == "user").unwrap()["content"].as_str().unwrap().to_string();
        assert!(said.contains("on your own") && said.contains("web_search(query=x)") && said.ends_with("write x to a file"), "{said}");
        let last = (0..4).map(|_| requests.recv().unwrap()).last().unwrap();
        let results: Vec<&str> = last["messages"].as_array().unwrap().iter().filter(|m| m["role"] == "tool").filter_map(|m| m["content"].as_str()).collect();
        assert!(results[1].contains("on their list") && results[3].contains("already a background task"), "{results:?}");
        assert!(!crate::tools::IN_TASK.with(std::cell::Cell::get));
    }

    #[test]
    fn messages_are_one_json_object_with_a_type() {
        let m = serde_json::to_string(&ClientMsg::Say { text: "hi".into() }).unwrap();
        assert_eq!(m, r#"{"type":"say","text":"hi"}"#);
        assert_eq!(serde_json::from_str::<ClientMsg>(r#"{"type":"stop"}"#).unwrap(), ClientMsg::Stop);
        assert_eq!(serde_json::from_str::<ClientMsg>(r#"{"type":"approve","yes":true}"#).unwrap(), ClientMsg::Approve { yes: true, always: false, pin: None });
        assert_eq!(serde_json::to_string(&ClientMsg::Approve { yes: true, always: false, pin: None }).unwrap(), r#"{"type":"approve","yes":true}"#);
        assert_eq!(serde_json::to_string(&DaemonMsg::Ask { question: "q".into(), always: None, pin: false }).unwrap(), r#"{"type":"ask","question":"q"}"#);
        let d = serde_json::to_string(&DaemonMsg::ToolResult { text: "ok".into(), ok: true }).unwrap();
        assert_eq!(d, r#"{"type":"tool_result","text":"ok","ok":true}"#);
    }
}
