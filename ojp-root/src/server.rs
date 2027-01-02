//! The helper itself: answers requests one at a time, snapshots before commands,
//! thins out old snapshots, and writes everything it does to a log only root can change.

use std::fs;
use std::io::{BufRead, BufReader, Read, Write};
use std::os::unix::fs::{OpenOptionsExt, PermissionsExt};
use std::os::unix::net::{UnixListener, UnixStream};
use std::os::unix::process::CommandExt;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use crate::classify::{self, Class};
use crate::pin::{self, Guard, Verdict};
use crate::policy::{self, Paths, Policy};
use crate::proto::{Reply, Request, Status};
use crate::retention::{self, Kind, Snap};
use crate::{mounts, rollback, setup, snap};

const OUTPUT_MAX: usize = 16_000;
const PACMAN_LOCK: &str = "/var/lib/pacman/db.lck";

/// "Free space: 85.1 GB before, 110.3 GB after (25.2 GB freed)."
fn space_change(before: u64, after: u64) -> String {
    let gb = |b: u64| b as f64 / 1e9;
    let change = if after > before + (50 << 20) {
        format!("{:.1} GB freed", gb(after - before))
    } else if before > after + (50 << 20) {
        format!("{:.1} GB more used", gb(before - after))
    } else {
        "nothing freed".to_string()
    };
    format!("Free space: {:.1} GB before, {:.1} GB after ({change}).", gb(before), gb(after))
}

/// The last `max` bytes of `text`, cut at a character boundary.
fn tail(text: &str, max: usize) -> &str {
    let mut start = text.len().saturating_sub(max);
    while !text.is_char_boundary(start) {
        start += 1;
    }
    &text[start..]
}

/// pacman fails at once while another one (an update checker such as pamac) holds its lock: wait for it
/// to let go first, up to `limit`. (apt gets DPkg::Lock::Timeout instead.)
fn wait_for_pacman(command: &str, lock: &Path, limit: Duration) {
    if !classify::commands(command).iter().any(|c| c.first().is_some_and(|p| p.rsplit('/').next() == Some("pacman"))) {
        return;
    }
    let started = Instant::now();
    while lock.exists() && started.elapsed() < limit {
        std::thread::sleep(Duration::from_millis(500));
    }
}

pub struct Helper {
    pub paths: Paths,
    pub policy: Policy,
    guard: Guard,
}

/// Who is asking: the owner's ojpd over the socket needs the PIN for what needs it;
/// root at the machine doesn't.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Asker {
    Owner,
    Root,
}

impl Helper {
    pub fn new(paths: Paths, policy: Policy) -> Self {
        Helper { paths, policy, guard: Guard::default() }
    }

    pub fn load(paths: Paths) -> Result<Self, String> {
        let policy = policy::load(&paths.policy)?;
        Ok(Self::new(paths, policy))
    }

    fn index(&self) -> snap::Index {
        snap::Index { dir: self.paths.snapshots.clone() }
    }

    fn snapshots_on(&self) -> Result<(), String> {
        if !self.policy.snapshots {
            return Err("snapshots are turned off in the policy".into());
        }
        if !snap::is_btrfs(&self.paths.root) {
            return Err("the system isn't on btrfs".into());
        }
        if !self.paths.snapshots.is_dir() {
            return Err(format!("{} doesn't exist yet (the setup makes it)", self.paths.snapshots.display()));
        }
        Ok(())
    }

    fn uncovered(&self) -> Vec<String> {
        let root = self.paths.root.to_string_lossy();
        let mut u = mounts::uncovered(&mounts::read(), &root);
        // Paths as the command sees them (relative to the system root).
        if root != "/" {
            u = u.iter().filter_map(|m| m.strip_prefix(root.trim_end_matches('/')).map(str::to_string)).collect();
        }
        // Subvolumes inside the system (/var/tmp after the setup, flatpak, docker): a snapshot of the system
        // leaves them out, so what is deleted there can't be brought back.
        for rel in rollback::NESTED.iter().filter(|r| **r != ".ojp-snapshots") {
            let path = self.paths.root.join(rel);
            let shown = format!("/{rel}");
            if snap::is_subvolume(&path) && !u.contains(&shown) {
                u.push(shown);
            }
        }
        u
    }

    pub fn classify(&self, command: &str) -> Class {
        classify::classify(command, &self.uncovered(), &self.policy.review, &self.policy.refuse)
    }

    fn stored_pin(&self) -> Option<String> {
        fs::read_to_string(&self.paths.pin).ok().filter(|s| !s.trim().is_empty())
    }

    /// `None` when the PIN (or who is asking) is good enough; the reply to send otherwise.
    fn pin_ok(&mut self, asker: Asker, pin: Option<&str>, why: &str) -> Option<Reply> {
        if asker == Asker::Root {
            return None;
        }
        let stored = self.stored_pin();
        if stored.is_none() {
            return Some(Reply::Refused { why: format!("{why}, and no PIN is set yet, so it can't be approved from here. Set one at the machine: sudo ojp-root set-pin") });
        }
        let Some(given) = pin.filter(|p| !p.is_empty()) else {
            return Some(Reply::NeedsPin { why: why.to_string(), wrong: false });
        };
        match self.guard.check(stored.as_deref(), given, snap::now()) {
            Verdict::Ok => None,
            Verdict::Wrong => Some(Reply::NeedsPin { why: why.to_string(), wrong: true }),
            Verdict::Locked(secs) => Some(Reply::Refused { why: format!("too many wrong PINs; try again in {} minutes", secs.div_ceil(60)) }),
        }
    }

    fn log(&self, entry: serde_json::Value) {
        let mut entry = entry;
        entry["time"] = snap::stamp(snap::now()).into();
        if let Ok(mut f) = fs::OpenOptions::new().create(true).append(true).mode(0o600).open(&self.paths.log) {
            let _ = writeln!(f, "{entry}");
        }
    }

    fn take(&self, kind: Kind, label: &str) -> Result<Snap, String> {
        self.snapshots_on()?;
        snap::snapshot(&self.index(), &self.paths.root, kind, label)
    }

    pub fn handle(&mut self, request: Request, asker: Asker) -> Reply {
        match request {
            Request::Check { command } => Reply::Class { class: self.classify(&command) },
            Request::Run { command, why, pin } => self.run(&command, &why, pin.as_deref(), asker),
            Request::Status => Reply::Status { status: self.status() },
            Request::Snapshots => Reply::Snapshots { snapshots: self.index().read() },
            Request::Snapshot { label } => match self.take(Kind::Manual, &label) {
                Ok(s) => {
                    self.log(serde_json::json!({"op": "snapshot", "id": s.id, "label": label}));
                    Reply::Text { text: format!("Took snapshot {}.", s.id) }
                }
                Err(e) => Reply::Error { why: format!("couldn't take a snapshot: {e}") },
            },
            Request::Pin { id, pinned } => match self.index().change(|snaps| snaps.iter_mut().find(|s| s.id == id).map(|s| s.pinned = pinned).is_some()) {
                Ok(true) => Reply::Text { text: format!("Snapshot {id} is {}.", if pinned { "kept until unpinned" } else { "back under the usual rules" }) },
                Ok(false) => Reply::Error { why: format!("there's no snapshot {id}") },
                Err(e) => Reply::Error { why: e },
            },
            Request::Changed { id } => {
                let Some(s) = self.index().read().into_iter().find(|s| s.id == id) else { return Reply::Error { why: format!("there's no snapshot {id}") } };
                match snap::changed_since(&self.paths.root, s.generation, 300) {
                    Ok(lines) => Reply::Lines { lines },
                    Err(e) => Reply::Error { why: e },
                }
            }
            Request::Restore { id, path, pin } => self.restore(&id, &path, pin.as_deref(), asker),
            Request::Rollback { id, pin } => self.rollback(&id, pin.as_deref(), asker),
            Request::Plan => Reply::Plan { plan: setup::plan(&setup::gather(&self.paths)) },
            Request::Setup { pin } => self.setup(pin.as_deref(), asker),
            Request::Log { lines } => {
                let text = fs::read_to_string(&self.paths.log).unwrap_or_default();
                let all: Vec<&str> = text.lines().collect();
                Reply::Lines { lines: all[all.len().saturating_sub(lines.min(500))..].iter().map(|s| s.to_string()).collect() }
            }
        }
    }

    fn status(&self) -> Status {
        let on = self.snapshots_on();
        Status {
            snapshots_on: on.is_ok(),
            snapshots_why_not: on.err().unwrap_or_default(),
            snapshot_count: self.index().read().len(),
            free_percent: snap::free_percent(&self.paths.root),
            min_free_percent: self.policy.keep.min_free_percent,
            uncovered: self.uncovered(),
            pin_set: self.stored_pin().is_some(),
            pin_locked_for: self.guard.locked_for(snap::now()),
            version: env!("CARGO_PKG_VERSION").into(),
        }
    }

    fn run(&mut self, command: &str, why: &str, pin: Option<&str>, asker: Asker) -> Reply {
        let command = command.trim();
        if command.is_empty() || command.len() > 2000 {
            return Reply::Error { why: "no command, or a very long one".into() };
        }
        let class = self.classify(command);
        let mut approved = false;
        match &class {
            Class::Refuse(why_not) => {
                self.log(serde_json::json!({"op": "refused", "command": command, "why": why_not}));
                return Reply::Refused { why: why_not.clone() };
            }
            Class::Review(reason) => {
                if let Some(reply) = self.pin_ok(asker, pin, reason) {
                    return reply;
                }
                approved = true;
            }
            Class::Auto => {}
        }
        // Clearing caches: nothing to undo, and a snapshot would hold on to the space it frees.
        let cache_only = class == Class::Auto && classify::cache_only(command);
        let snapshot = match self.take(Kind::Action, &format!("before: {command}")) {
            _ if cache_only => None,
            Ok(s) => Some(s.id),
            // Without a snapshot it can't be undone: only with the PIN.
            Err(e) if !approved => {
                if let Some(reply) = self.pin_ok(asker, pin, &format!("no snapshot can be taken first ({e}), so it couldn't be undone")) {
                    return reply;
                }
                None
            }
            Err(_) => None,
        };
        let free_before = snap::free_bytes(&self.paths.root);
        let (code, output, seconds) = run_shell(command, Duration::from_secs(self.policy.timeout_minutes.max(1) * 60));
        // btrfs gives deleted space back when its transaction is written out.
        unsafe { libc::sync() };
        let free_after = snap::free_bytes(&self.paths.root);
        self.log(serde_json::json!({"op": "run", "command": command, "why": why, "class": class, "snapshot": snapshot, "code": code, "seconds": seconds, "pin": approved}));
        self.prune();
        let output = if cache_only { format!("(No snapshot first: it only clears caches, and a snapshot would keep that space taken.)\n{output}") } else { output };
        // So that "I freed up space" can be checked: what the disk says, not what the command printed.
        let delta = free_after as i128 - free_before as i128;
        let output = if cache_only || delta.abs() >= 100 << 20 { format!("{output}\n{}", space_change(free_before, free_after)) } else { output };
        Reply::Ran { code, output, snapshot, seconds }
    }

    fn restore(&mut self, id: &str, path: &str, pin: Option<&str>, asker: Asker) -> Reply {
        if !path.starts_with('/') || path.split('/').any(|p| p == "..") {
            return Reply::Error { why: "give the file's full path".into() };
        }
        let rel = path.trim_start_matches('/');
        let source = self.paths.snapshots.join(id).join(rel);
        if fs::symlink_metadata(&source).is_err() {
            return Reply::Error { why: format!("{path} isn't in snapshot {id}") };
        }
        // Putting a file back is a change like any other.
        match self.classify(&format!("cp {path}")) {
            Class::Refuse(w) => return Reply::Refused { why: w },
            Class::Review(w) => {
                if let Some(reply) = self.pin_ok(asker, pin, &w) {
                    return reply;
                }
            }
            Class::Auto => {}
        }
        let before = self.take(Kind::Action, &format!("before putting back {path}")).ok().map(|s| s.id);
        let target = self.paths.root.join(rel);
        let out = Command::new("cp").args(["-a", "--reflink=auto", "--"]).arg(&source).arg(&target).output();
        self.log(serde_json::json!({"op": "restore", "id": id, "path": path, "snapshot": before, "ok": out.as_ref().is_ok_and(|o| o.status.success())}));
        match out {
            Ok(o) if o.status.success() => Reply::Text { text: format!("Put {path} back as it was in snapshot {id}.") },
            Ok(o) => Reply::Error { why: String::from_utf8_lossy(&o.stderr).trim().to_string() },
            Err(e) => Reply::Error { why: e.to_string() },
        }
    }

    fn rollback(&mut self, id: &str, pin: Option<&str>, asker: Asker) -> Reply {
        if let Some(reply) = self.pin_ok(asker, pin, "a rollback replaces the whole system at the next boot") {
            return reply;
        }
        if !self.index().read().iter().any(|s| s.id == id) {
            return Reply::Error { why: format!("there's no snapshot {id}") };
        }
        let mounts = mounts::read();
        let root = self.paths.root.to_string_lossy().into_owned();
        let Some(sys) = mounts::of(&mounts, &root).cloned() else { return Reply::Error { why: "can't tell how the system is mounted".into() } };
        let Some(sub) = sys.subvol.clone().filter(|s| s != "/") else {
            return Reply::Error { why: "the system isn't a subvolume of its own, so it can't be swapped; single files can still be put back".into() };
        };
        if let Err(e) = fs::read_to_string(&self.paths.fstab).map_err(|e| e.to_string()).and_then(|t| rollback::boots_by_name(&t)) {
            return Reply::Error { why: e };
        }
        let top = PathBuf::from("/run/ojp-root/top");
        let _ = fs::create_dir_all(&top);
        let mounted = Command::new("mount").args(["-t", "btrfs", "-o", "subvolid=5"]).arg(&sys.source).arg(&top).status();
        if !mounted.is_ok_and(|s| s.success()) {
            return Reply::Error { why: format!("couldn't mount the whole filesystem {}", sys.source) };
        }
        let snapshot_in_sys = self.paths.snapshots.strip_prefix(&self.paths.root).unwrap_or(&self.paths.snapshots).join(id);
        let result = rollback::swap(&top, &sub, &snapshot_in_sys, &snap::stamp(snap::now()));
        let _ = Command::new("umount").arg(&top).status();
        self.log(serde_json::json!({"op": "rollback", "id": id, "result": format!("{result:?}")}));
        match result {
            Ok(kept) => Reply::Text { text: format!("The system will be as it was in snapshot {id} from the next boot on. Today's system is kept as {kept} on the same disk, in case you want anything from it. Reboot soon to finish: until then /var/tmp starts empty and no new snapshots are kept.") },
            Err(e) => Reply::Error { why: e },
        }
    }

    fn setup(&mut self, pin: Option<&str>, asker: Asker) -> Reply {
        if let Some(reply) = self.pin_ok(asker, pin, "the setup changes how the system is laid out") {
            return reply;
        }
        let plan = setup::plan(&setup::gather(&self.paths));
        if plan.steps.is_empty() {
            return Reply::Text { text: "Nothing left to set up.".into() };
        }
        let mut done = Vec::new();
        for step in &plan.steps {
            for command in &step.commands {
                let (code, output, _) = run_shell(command, Duration::from_secs(30 * 60));
                if code == 0 {
                    self.log(serde_json::json!({"op": "setup", "command": command, "code": code}));
                } else {
                    self.log(serde_json::json!({"op": "setup", "command": command, "code": code, "output": tail(&output, 2000)}));
                }
                if code != 0 {
                    return Reply::Error { why: format!("setup stopped at \"{}\": `{command}` failed: {}\nDone before that: {}", step.title, output.trim(), if done.is_empty() { "nothing".to_string() } else { done.join(", ") }) };
                }
            }
            done.push(step.title.clone());
            // The first snapshot as soon as there is a place for it.
            if step.title.starts_with("Make a place") {
                let _ = self.take(Kind::Setup, "before the rest of the setup");
            }
        }
        Reply::Text { text: format!("Set up: {}.", done.join(", ")) }
    }

    /// The once-a-day snapshot and thinning out; called now and then by the service.
    pub fn tick(&mut self) {
        if self.snapshots_on().is_err() {
            return;
        }
        let newest = self.index().read().iter().map(|s| s.time).max().unwrap_or(0);
        if snap::now().saturating_sub(newest) > 86_400
            && let Ok(s) = self.take(Kind::Daily, "the daily snapshot")
        {
            self.log(serde_json::json!({"op": "snapshot", "id": s.id, "label": "daily"}));
        }
        self.prune();
    }

    /// Delete what the rules don't keep, then the oldest while space is short.
    pub fn prune(&mut self) -> Vec<String> {
        let index = self.index();
        let mut gone = Vec::new();
        let expired = retention::expired(&index.read(), snap::now(), &self.policy.keep);
        for id in expired {
            if snap::delete(&index.dir.join(&id)).is_ok() {
                gone.push(id);
            }
        }
        for _ in 0..20 {
            if snap::free_percent(&self.paths.root) >= self.policy.keep.min_free_percent {
                break;
            }
            let Some(id) = retention::next_for_space(&index.read()) else { break };
            if snap::delete(&index.dir.join(&id)).is_err() {
                break;
            }
            // Space comes back only once btrfs has cleaned up after the deletion.
            let _ = Command::new("btrfs").args(["subvolume", "sync"]).arg(&index.dir).status();
            gone.push(id);
        }
        if !gone.is_empty() {
            let _ = index.change(|snaps| snaps.retain(|s| !gone.contains(&s.id)));
            self.log(serde_json::json!({"op": "prune", "deleted": gone}));
        }
        gone
    }

    /// For the package-manager hook: a snapshot unless one was just taken.
    pub fn package_snapshot(&mut self) -> Result<Option<String>, String> {
        let newest = self.index().read().iter().map(|s| s.time).max().unwrap_or(0);
        if snap::now().saturating_sub(newest) < 120 {
            return Ok(None);
        }
        let s = self.take(Kind::Package, "before a package change")?;
        self.log(serde_json::json!({"op": "snapshot", "id": s.id, "label": "package"}));
        self.prune();
        Ok(Some(s.id))
    }
}

/// Run `command` with `sh -c`, a clean environment and no input; stopped after `limit`.
/// Returns the exit code (-1 if stopped or failed to start), the output's tail and the seconds it took.
pub fn run_shell(command: &str, limit: Duration) -> (i32, String, u64) {
    let started = Instant::now();
    wait_for_pacman(command, Path::new(PACMAN_LOCK), Duration::from_secs(300));
    let child = Command::new("/bin/sh")
        .arg("-c")
        .arg(command)
        .env_clear()
        .env("PATH", "/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin")
        .env("HOME", "/root")
        .env("LANG", "C.UTF-8")
        .env("TERM", "dumb")
        .env("DEBIAN_FRONTEND", "noninteractive")
        .current_dir("/")
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .process_group(0)
        .spawn();
    let mut child = match child {
        Ok(c) => c,
        Err(e) => return (-1, format!("couldn't start it: {e}"), 0),
    };
    let output = Arc::new(Mutex::new(Vec::<u8>::new()));
    let readers: Vec<_> = [child.stdout.take().map(|s| Box::new(s) as Box<dyn Read + Send>), child.stderr.take().map(|s| Box::new(s) as Box<dyn Read + Send>)]
        .into_iter()
        .flatten()
        .map(|mut pipe| {
            let output = output.clone();
            std::thread::spawn(move || {
                let mut buf = [0u8; 8192];
                while let Ok(n) = pipe.read(&mut buf) {
                    if n == 0 {
                        break;
                    }
                    let mut o = output.lock().unwrap();
                    o.extend_from_slice(&buf[..n]);
                    // Keep only the tail.
                    if o.len() > OUTPUT_MAX * 2 {
                        let cut = o.len() - OUTPUT_MAX;
                        o.drain(..cut);
                    }
                }
            })
        })
        .collect();
    let mut stopped = false;
    let code = loop {
        match child.try_wait() {
            Ok(Some(status)) => break status.code().unwrap_or(-1),
            Ok(None) if started.elapsed() > limit => {
                unsafe { libc::kill(-(child.id() as i32), libc::SIGKILL) };
                let _ = child.wait();
                stopped = true;
                break -1;
            }
            Ok(None) => std::thread::sleep(Duration::from_millis(50)),
            Err(_) => break -1,
        }
    };
    for r in readers {
        let _ = r.join();
    }
    let bytes = output.lock().unwrap().clone();
    let mut text = String::from_utf8_lossy(&bytes[bytes.len().saturating_sub(OUTPUT_MAX)..]).into_owned();
    if stopped {
        text.push_str(&format!("\n(stopped after {} minutes)", limit.as_secs() / 60));
    }
    (code, text, started.elapsed().as_secs())
}

/// The user id on the other end of a socket.
fn peer_uid(stream: &UnixStream) -> Option<u32> {
    use std::os::fd::AsRawFd;
    let mut cred: libc::ucred = unsafe { std::mem::zeroed() };
    let mut len = std::mem::size_of::<libc::ucred>() as libc::socklen_t;
    let ok = unsafe { libc::getsockopt(stream.as_raw_fd(), libc::SOL_SOCKET, libc::SO_PEERCRED, &mut cred as *mut _ as *mut libc::c_void, &mut len) } == 0;
    ok.then_some(cred.uid)
}

fn answer(helper: &mut Helper, stream: UnixStream) {
    let uid = peer_uid(&stream);
    let asker = match uid {
        Some(0) => Asker::Root,
        Some(u) if u == helper.policy.owner => Asker::Owner,
        _ => return,
    };
    let _ = stream.set_read_timeout(Some(Duration::from_secs(10)));
    let mut reader = BufReader::new(&stream);
    let mut line = String::new();
    if reader.read_line(&mut line).is_err() || line.len() > 64 * 1024 {
        return;
    }
    let reply = match serde_json::from_str::<Request>(&line) {
        Ok(req) => helper.handle(req, asker),
        Err(e) => Reply::Error { why: format!("couldn't read that request: {e}") },
    };
    let mut out = serde_json::to_string(&reply).unwrap_or_default();
    out.push('\n');
    let mut stream = &stream;
    let _ = stream.write_all(out.as_bytes());
}

/// Listen on the socket until stopped, one request at a time.
pub fn serve(mut helper: Helper) -> Result<(), String> {
    let socket = helper.paths.socket.clone();
    if let Some(dir) = socket.parent() {
        fs::create_dir_all(dir).map_err(|e| format!("{}: {e}", dir.display()))?;
    }
    let _ = fs::remove_file(&socket);
    let listener = UnixListener::bind(&socket).map_err(|e| format!("{}: {e}", socket.display()))?;
    // Anyone may connect; only root and the owner get answers (checked per connection).
    fs::set_permissions(&socket, fs::Permissions::from_mode(0o666)).map_err(|e| e.to_string())?;
    listener.set_nonblocking(true).map_err(|e| e.to_string())?;
    let mut last_tick = Instant::now() - Duration::from_secs(3600);
    loop {
        if last_tick.elapsed() >= Duration::from_secs(3600) {
            helper.tick();
            last_tick = Instant::now();
        }
        match listener.accept() {
            Ok((stream, _)) => {
                let _ = stream.set_nonblocking(false);
                answer(&mut helper, stream);
            }
            Err(e) if e.kind() == std::io::ErrorKind::WouldBlock => std::thread::sleep(Duration::from_millis(100)),
            Err(e) => return Err(e.to_string()),
        }
    }
}

/// Set up the policy file for `owner` if there is none yet.
pub fn init(paths: &Paths, owner: u32) -> Result<String, String> {
    if let Some(dir) = paths.policy.parent() {
        fs::create_dir_all(dir).map_err(|e| e.to_string())?;
        fs::set_permissions(dir, fs::Permissions::from_mode(0o700)).map_err(|e| e.to_string())?;
    }
    if paths.policy.exists() {
        return Ok(format!("{} is already there; left as it is.", paths.policy.display()));
    }
    let text = policy::TEMPLATE.replace("{owner}", &owner.to_string());
    fs::OpenOptions::new().create_new(true).write(true).mode(0o600).open(&paths.policy).and_then(|mut f| f.write_all(text.as_bytes())).map_err(|e| e.to_string())?;
    Ok(format!("Wrote {}.", paths.policy.display()))
}

pub fn set_pin(paths: &Paths, pin: &str) -> Result<(), String> {
    pin::acceptable(pin)?;
    let tmp = paths.pin.with_extension("new");
    fs::OpenOptions::new().create(true).truncate(true).write(true).mode(0o600).open(&tmp).and_then(|mut f| f.write_all(pin::hash(pin).as_bytes())).map_err(|e| e.to_string())?;
    fs::rename(&tmp, &paths.pin).map_err(|e| e.to_string())
}

pub fn path_display(p: &Path) -> String {
    p.display().to_string()
}

#[cfg(test)]
mod tests {
    #[test]
    fn space_change_reads_plainly() {
        assert_eq!(space_change(85_000_000_000, 110_200_000_000), "Free space: 85.0 GB before, 110.2 GB after (25.2 GB freed).");
        assert!(space_change(85_000_000_000, 85_000_001_000).ends_with("(nothing freed)."));
    }

    #[test]
    fn subvolumes_inside_the_system_are_not_covered() {
        let base = std::env::var_os("HOME").map(PathBuf::from).unwrap_or_default().join(".cache/ojp-root-test");
        let _ = fs::create_dir_all(&base);
        if !snap::is_btrfs(&base) {
            return;
        }
        let dir = base.join(format!("nested-{}", std::process::id()));
        let root = dir.join("sys");
        fs::create_dir_all(root.join("var")).unwrap();
        assert!(Command::new("btrfs").args(["-q", "subvolume", "create"]).arg(root.join("var/tmp")).status().unwrap().success());
        let paths = Paths { policy: dir.join("root.toml"), pin: dir.join("pin"), socket: dir.join("sock"), log: dir.join("log"), root: root.clone(), snapshots: root.join(".ojp-snapshots"), fstab: dir.join("fstab") };
        let helper = Helper::new(paths, Policy::default());
        assert!(helper.uncovered().contains(&"/var/tmp".to_string()));
        assert!(matches!(helper.classify("pacman -Sc --noconfirm && rm -rf /var/tmp/*"), Class::Review(_)), "{:?}", helper.classify("rm -rf /var/tmp/*"));
        assert_eq!(helper.classify("pacman -Sc --noconfirm"), Class::Auto);
        let _ = snap::delete(&root.join("var/tmp"));
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn pacman_waits_for_its_lock_and_others_do_not() {
        let dir = std::env::temp_dir().join(format!("ojp-root-lock-{}", std::process::id()));
        fs::create_dir_all(&dir).unwrap();
        let lock = dir.join("db.lck");
        fs::write(&lock, "").unwrap();
        let t = Instant::now();
        wait_for_pacman("ls /", &lock, Duration::from_secs(5));
        assert!(t.elapsed() < Duration::from_millis(100));
        let l = lock.clone();
        std::thread::spawn(move || {
            std::thread::sleep(Duration::from_millis(700));
            let _ = fs::remove_file(l);
        });
        let t = Instant::now();
        wait_for_pacman("sudo /usr/bin/pacman -S x", &lock, Duration::from_secs(5));
        assert!(t.elapsed() >= Duration::from_millis(600) && t.elapsed() < Duration::from_secs(4));
        assert_eq!(tail("héllo", 4), "llo");
        let _ = fs::remove_dir_all(&dir);
    }

    use super::*;

    /// A helper whose "system" is a btrfs subvolume the test owns.
    fn helper(name: &str) -> Option<(Helper, PathBuf)> {
        let base = std::env::var_os("HOME").map(PathBuf::from).unwrap_or_default().join(".cache/ojp-root-test");
        let _ = fs::create_dir_all(&base);
        if !snap::is_btrfs(&base) {
            eprintln!("skipped: {} isn't on btrfs", base.display());
            return None;
        }
        let dir = base.join(format!("{name}-{}", std::process::id()));
        let _ = fs::create_dir_all(&dir);
        let root = dir.join("sys");
        assert!(Command::new("btrfs").args(["-q", "subvolume", "create"]).arg(&root).status().unwrap().success());
        let snapshots = root.join(".ojp-snapshots");
        assert!(Command::new("btrfs").args(["-q", "subvolume", "create"]).arg(&snapshots).status().unwrap().success());
        let paths = Paths { policy: dir.join("root.toml"), pin: dir.join("pin"), socket: dir.join("sock"), log: dir.join("log"), root, snapshots, fstab: dir.join("fstab") };
        let policy = Policy { owner: unsafe { libc::getuid() }, keep: retention::Keep { recent: 3, daily: 0, weekly: 0, min_free_percent: 0 }, ..Policy::default() };
        Some((Helper::new(paths, policy), dir))
    }

    fn clean(h: &Helper, dir: &Path) {
        for s in h.index().read() {
            let _ = snap::delete(&h.paths.snapshots.join(&s.id));
        }
        let _ = snap::delete(&h.paths.snapshots);
        let _ = snap::delete(&h.paths.root);
        let _ = fs::remove_dir_all(dir);
    }

    #[test]
    fn commands_run_after_a_snapshot_and_old_ones_are_thinned() {
        let Some((mut h, dir)) = helper("run") else { return };
        let file = h.paths.root.join("app.conf");
        fs::write(&file, "v1").unwrap();
        let cmd = format!("echo v2 > {}", file.display());
        let Reply::Ran { code, snapshot, .. } = h.handle(Request::Run { command: cmd, why: "test".into(), pin: None }, Asker::Owner) else { panic!() };
        assert_eq!(code, 0);
        let id = snapshot.expect("a snapshot first");
        assert_eq!(fs::read_to_string(&file).unwrap().trim(), "v2");
        assert_eq!(fs::read_to_string(h.paths.snapshots.join(&id).join("app.conf")).unwrap(), "v1");
        // Put it back from the snapshot.
        let reply = h.handle(Request::Restore { id: id.clone(), path: "/app.conf".into(), pin: None }, Asker::Owner);
        assert!(matches!(reply, Reply::Text { .. }), "{reply:?}");
        assert_eq!(fs::read_to_string(&file).unwrap(), "v1");
        // Only the last 3 are kept.
        for i in 0..4 {
            h.handle(Request::Run { command: format!("echo {i}"), why: "test".into(), pin: None }, Asker::Owner);
        }
        assert_eq!(h.index().read().len(), 3);
        let log = fs::read_to_string(&h.paths.log).unwrap();
        assert!(log.contains("\"op\":\"run\"") && log.contains("\"op\":\"prune\""));
        clean(&h, &dir);
    }

    #[test]
    fn review_commands_wait_for_the_right_pin() {
        let Some((mut h, dir)) = helper("pin") else { return };
        let marker = h.paths.root.join("ran");
        let cmd = format!("touch {}; usermod --help >/dev/null 2>&1; true", marker.display());
        let run = |h: &mut Helper, pin: Option<&str>| h.handle(Request::Run { command: cmd.clone(), why: "t".into(), pin: pin.map(str::to_string) }, Asker::Owner);
        // No PIN set: refused outright.
        assert!(matches!(run(&mut h, None), Reply::Refused { .. }));
        set_pin(&h.paths, "482913").unwrap();
        assert!(matches!(run(&mut h, None), Reply::NeedsPin { wrong: false, .. }));
        assert!(matches!(run(&mut h, Some("000000")), Reply::NeedsPin { wrong: true, .. }));
        assert!(!marker.exists());
        assert!(matches!(run(&mut h, Some("482913")), Reply::Ran { code: 0, .. }));
        assert!(marker.exists());
        // Root at the machine needs none; the helper's own files are never touched.
        assert!(matches!(h.handle(Request::Run { command: "systemctl stop ojp-root".into(), why: "t".into(), pin: Some("482913".into()) }, Asker::Root), Reply::Refused { .. }));
        clean(&h, &dir);
    }

    #[test]
    fn the_socket_answers_only_its_owner() {
        let Some((mut h, dir)) = helper("sock") else { return };
        let socket = h.paths.socket.clone();
        h.policy.owner = u32::MAX - 1;
        h.policy.snapshots = false;
        let paths = h.paths.clone();
        std::thread::spawn(move || serve(h));
        for _ in 0..50 {
            if socket.exists() {
                break;
            }
            std::thread::sleep(Duration::from_millis(20));
        }
        // Not the owner: the connection is closed without an answer.
        assert!(crate::proto::call(&socket, &Request::Status, Duration::from_secs(5)).is_err());
        let h2 = Helper::new(paths, Policy::default());
        clean(&h2, &dir);
    }
}
