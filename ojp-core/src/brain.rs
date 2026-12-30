//! The daemon's brain: a larger model served by llama.cpp's `llama-server`, spoken to through the
//! OpenAI-compatible chat API with native tool calls.
//!
//! [`Brain`] starts the server itself when a request needs it and stops it after a while with nothing
//! to do, so the model only holds the graphics card while it is being used. When it starts the server it
//! picks the first configured tier that fits in the card's free memory (a smaller model while a game holds
//! part of the card), and the last tier when none fits. With `[brain] url` set it uses a server the user
//! runs themselves and never starts or stops anything.
use std::io::{BufRead, BufReader};
use std::path::Path;
use std::process::{Child, Command, Stdio};
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};

use anyhow::{Context, Result, bail};
use serde_json::{Value, json};

use crate::config::{Brain as BrainConfig, BrainTier};

/// Free graphics memory in MB, summed over the cards this can measure (AMD and Intel through sysfs,
/// NVIDIA through `nvidia-smi`). None when there is no card it can measure.
pub fn free_vram_mb() -> Option<u64> {
    let mut total: Option<u64> = None;
    if let Ok(cards) = std::fs::read_dir("/sys/class/drm") {
        for card in cards.flatten() {
            let name = card.file_name();
            let name = name.to_string_lossy();
            // card0, card1 ...: not the connectors (card0-DP-1).
            if !name.starts_with("card") || name.contains('-') {
                continue;
            }
            let dev = card.path().join("device");
            let read = |f: &str| std::fs::read_to_string(dev.join(f)).ok().and_then(|s| s.trim().parse::<u64>().ok());
            if let (Some(all), Some(used)) = (read("mem_info_vram_total"), read("mem_info_vram_used")) {
                *total.get_or_insert(0) += all.saturating_sub(used) / (1024 * 1024);
            }
        }
    }
    if total.is_none()
        && let Ok(out) = Command::new("nvidia-smi").args(["--query-gpu=memory.free", "--format=csv,noheader,nounits"]).output()
        && out.status.success()
    {
        let sum: u64 = String::from_utf8_lossy(&out.stdout).lines().filter_map(|l| l.trim().parse::<u64>().ok()).sum();
        total = Some(sum);
    }
    total
}

/// Available system memory in MB.
fn free_ram_mb() -> Option<u64> {
    let info = std::fs::read_to_string("/proc/meminfo").ok()?;
    let line = info.lines().find(|l| l.starts_with("MemAvailable:"))?;
    Some(line.split_whitespace().nth(1)?.parse::<u64>().ok()? / 1024)
}

/// What a model can have right now. Memory in MB, None when it can't be measured.
#[derive(Debug, Clone, Copy, Default)]
pub struct Room {
    pub vram: Option<u64>,
    pub ram: Option<u64>,
    pub gaming: bool,
}

/// The tier to load: the first that there is room for, else the last one. When graphics memory can't be
/// measured only tiers that need none fit.
pub fn pick_tier(tiers: &[BrainTier], room: Room) -> Option<usize> {
    if tiers.is_empty() {
        return None;
    }
    let fits = |t: &BrainTier| {
        (t.min_free_vram_mb == 0 || room.vram.is_some_and(|f| f >= t.min_free_vram_mb)) && room.ram.is_none_or(|f| f >= t.min_free_ram_mb) && (t.while_gaming || !room.gaming)
    };
    Some(tiers.iter().position(fits).unwrap_or(tiers.len() - 1))
}

/// One reply from the model: text, tool calls, or both.
#[derive(Debug, Default, Clone, PartialEq)]
pub struct Reply {
    pub content: String,
    /// (id, name, arguments as the model wrote them: normally a JSON object in a string)
    pub tool_calls: Vec<(String, String, String)>,
    /// Tokens generated, and generation speed, when the server reports them.
    pub tokens: Option<u64>,
    pub tokens_per_second: Option<f64>,
}

impl Reply {
    /// The reply as a chat message, to append to the conversation.
    pub fn to_message(&self) -> Value {
        let mut m = json!({"role": "assistant", "content": self.content});
        if !self.tool_calls.is_empty() {
            m["tool_calls"] = self
                .tool_calls
                .iter()
                .map(|(id, name, args)| json!({"id": id, "type": "function", "function": {"name": name, "arguments": args}}))
                .collect();
        }
        m
    }
}

/// A llama-server this brain started, and what it is running.
struct Running {
    child: Child,
    tier: usize,
    /// Graphics memory the server took when it loaded (free before minus free after), if measurable.
    vram_mb: Option<u64>,
    /// The instructions (see [`Brain::prime`]) that the server has read, if nothing replaced them since.
    primed: Option<String>,
}

pub struct Brain {
    config: BrainConfig,
    running: Option<Running>,
    last_used: Instant,
    /// A game is running (as of the last [`Brain::game_check`]).
    gaming: bool,
    http: ureq::Agent,
}

impl Brain {
    pub fn new(config: BrainConfig) -> Brain {
        let http = ureq::Agent::config_builder()
            .timeout_connect(Some(Duration::from_secs(5)))
            // Covers a whole streamed reply: up to 1,500 tokens, minutes on a CPU tier.
            .timeout_recv_body(Some(Duration::from_secs(600)))
            .http_status_as_error(false)
            .build()
            .into();
        Brain { config, running: None, last_used: Instant::now(), gaming: false, http }
    }

    /// Whether there is anything to run (a server URL or at least one tier).
    pub fn configured(&self) -> bool {
        self.config.url.is_some() || !self.config.tiers.is_empty()
    }

    fn base_url(&self) -> String {
        match &self.config.url {
            Some(u) => u.trim_end_matches('/').to_string(),
            None => format!("http://127.0.0.1:{}", self.config.port),
        }
    }

    /// The tier that is loaded now, if this brain started one.
    pub fn loaded(&self) -> Option<&BrainTier> {
        self.running.as_ref().map(|r| &self.config.tiers[r.tier])
    }

    /// A line for status displays: what runs where.
    pub fn describe(&self) -> String {
        if let Some(url) = &self.config.url {
            return format!("using the server at {url}");
        }
        match self.loaded() {
            Some(t) => format!(
                "{} loaded ({}{})",
                t.name,
                t.model.display(),
                self.running.as_ref().and_then(|r| r.vram_mb).map_or_else(String::new, |m| format!(", using about {m} MB of graphics memory"))
            ),
            None if self.config.tiers.is_empty() => "no brain configured ([brain] tiers in config.toml)".into(),
            None => format!("not loaded; tiers: {}", self.config.tiers.iter().map(|t| t.name.as_str()).collect::<Vec<_>>().join(", ")),
        }
    }

    /// Whether Qwen3-style thinking is wanted for the loaded tier.
    fn thinking(&self) -> bool {
        self.loaded().is_some_and(|t| t.thinking)
    }

    /// Make sure a server is up, starting one if needed; `notice` hears what is happening.
    pub fn ensure(&mut self, notice: &mut dyn FnMut(String)) -> Result<()> {
        self.last_used = Instant::now();
        if self.config.url.is_some() {
            return Ok(());
        }
        if let Some(r) = &mut self.running {
            match r.child.try_wait() {
                Ok(None) => {
                    // On the processor because the card was busy: go back to the card once it isn't.
                    let (now, best) = (r.tier, pick_tier(&self.config.tiers, self.room()));
                    let better = best.filter(|b| *b < now && self.config.tiers[now].gpu_layers == 0 && self.config.tiers[*b].gpu_layers != 0);
                    if better.is_none() {
                        return Ok(());
                    }
                    notice("the graphics card is free again".into());
                    self.unload();
                }
                _ => {
                    notice("the model server had stopped; starting it again".into());
                    self.running = None;
                }
            }
        }
        let room = self.room();
        let Some(mut index) = pick_tier(&self.config.tiers, room) else {
            bail!("no brain is configured: add [brain] tiers (or a url) to config.toml");
        };
        loop {
            let Some(why) = self.start(index, notice)? else { return Ok(()) };
            // Crashed while loading: most often a game (or something else) took the graphics memory it
            // was counting on. A smaller tier still gets the request answered.
            let rest = &self.config.tiers[index + 1..];
            let Some(next) = pick_tier(rest, self.room()).map(|i| i + index + 1) else {
                bail!("{why}");
            };
            notice(format!("{why}; trying the {} model instead", self.config.tiers[next].name));
            index = next;
        }
    }

    /// Start one tier's server and wait for it. `Ok(Some(why))` when it crashed while loading.
    fn start(&mut self, index: usize, notice: &mut dyn FnMut(String)) -> Result<Option<String>> {
        let free = free_vram_mb();
        let tier = self.config.tiers[index].clone();
        if !tier.model.exists() {
            bail!("the {} model isn't there: {}", tier.name, tier.model.display());
        }
        notice(format!(
            "loading the {} model{}",
            tier.name,
            free.map_or_else(String::new, |f| format!(" ({f} MB of graphics memory free)"))
        ));
        if std::net::TcpStream::connect_timeout(&std::net::SocketAddr::from(([127, 0, 0, 1], self.config.port)), Duration::from_millis(300)).is_ok() {
            bail!("port {} is already used by another program (another ojpd or llama-server?); stop it or set a different [brain] port", self.config.port);
        }
        let log_from = std::fs::metadata(log_path()).map_or(0, |m| m.len());
        let child = self.spawn(&tier)?;
        self.running = Some(Running { child, tier: index, vram_mb: None, primed: None });
        let started = Instant::now();
        loop {
            if self.healthy() {
                if let (Some(before), Some(after), Some(r)) = (free, free_vram_mb(), self.running.as_mut()) {
                    r.vram_mb = Some(before.saturating_sub(after));
                }
                notice(format!("{} ready in {:.1} s", tier.name, started.elapsed().as_secs_f32()));
                return Ok(None);
            }
            if let Some(r) = &mut self.running
                && let Ok(Some(status)) = r.child.try_wait()
            {
                self.running = None;
                let said = std::fs::read(log_path()).map(|all| crash_lines(&String::from_utf8_lossy(all.get(log_from as usize..).unwrap_or_default()))).unwrap_or_default();
                let said = if said.is_empty() { String::new() } else { format!(": {said}") };
                return Ok(Some(format!("the {} model server stopped while loading ({status}{said}); see {}", tier.name, log_path().display())));
            }
            if started.elapsed() > Duration::from_secs(180) {
                self.unload();
                bail!("the model server didn't get ready within 3 minutes");
            }
            std::thread::sleep(Duration::from_millis(250));
        }
    }

    fn room(&self) -> Room {
        Room { vram: free_vram_mb(), ram: free_ram_mb(), gaming: self.gaming }
    }

    fn spawn(&self, tier: &BrainTier) -> Result<Child> {
        let mut cmd = Command::new(&self.config.server);
        cmd.arg("-m").arg(&tier.model);
        // One slot: one conversation at a time, so each request reuses the previous one's cached prompt
        // (with several slots the next request can land in an empty one and re-read everything).
        cmd.args(["--jinja", "-np", "1", "--host", "127.0.0.1", "--port", &self.config.port.to_string()]);
        cmd.args(["-c", &tier.context.to_string(), "-ngl", &tier.gpu_layers.to_string()]);
        if tier.gpu_layers > 0 {
            // Flash attention and an 8-bit cache: measured on an RX 580, they keep an 8B model inside the card's
            // memory at long contexts (without them it spilled out and slowed to a third).
            cmd.args(["-fa", "on", "-ctk", "q8_0", "-ctv", "q8_0"]);
        } else {
            cmd.args(["--device", "none"]);
        }
        // Its cache of earlier prompts in system memory may grow to 8 GB otherwise, which a game may need.
        // (As a variable: servers too old to know it ignore it. `extra_args` still win.)
        cmd.env("LLAMA_ARG_CACHE_RAM", "512");
        if let Some(dir) = cache_dir() {
            cmd.arg("--slot-save-path").arg(dir);
        }
        if tier.threads > 0 {
            cmd.args(["-t", &tier.threads.to_string()]);
        }
        cmd.args(&tier.extra_args);
        let log = std::fs::OpenOptions::new().create(true).append(true).open(log_path()).context("opening the server log")?;
        cmd.stdin(Stdio::null()).stdout(log.try_clone()?).stderr(log);
        spawn_tied(cmd).with_context(|| format!("starting {} (is llama.cpp's llama-server installed? set [brain] server)", self.config.server))
    }

    fn healthy(&self) -> bool {
        self.http.get(format!("{}/health", self.base_url())).call().is_ok_and(|r| r.status() == 200)
    }

    /// Stop the server this brain started (if any), freeing the graphics card.
    pub fn unload(&mut self) {
        if let Some(mut r) = self.running.take() {
            let before = r.vram_mb.filter(|mb| *mb > 0).and_then(|mb| Some((free_vram_mb()?, mb)));
            let _ = r.child.kill();
            let _ = r.child.wait();
            // The driver takes a moment to give the memory back. A request right after this would see a full
            // card and load a smaller model than fits.
            if let Some((free, took)) = before {
                let until = Instant::now() + Duration::from_secs(3);
                while Instant::now() < until && free_vram_mb().is_some_and(|now| now < free + took * 8 / 10) {
                    std::thread::sleep(Duration::from_millis(50));
                }
            }
        }
    }

    /// Whether the loaded model sits on the graphics card.
    pub fn on_gpu(&self) -> bool {
        self.loaded().is_some_and(|t| t.gpu_layers != 0)
    }

    /// Game mode, called every few seconds with the running game (if any) and whether it has just
    /// started. Frees the graphics card when a game starts, and when a game is short of graphics memory
    /// with the model loaded beside it. Returns what it did, for the user to hear.
    pub fn game_check(&mut self, game: Option<&str>, just_started: bool) -> Option<String> {
        if !self.config.game_mode || self.config.url.is_some() {
            return None;
        }
        self.gaming = game.is_some();
        let game = game?;
        let tier = self.loaded()?;
        let name = tier.name.clone();
        if !tier.while_gaming {
            self.unload();
            return Some(format!("{game} started: unloaded the {name} model, which isn't used beside games"));
        }
        if !self.on_gpu() {
            return None;
        }
        if just_started {
            self.unload();
            return Some(format!("{game} started: unloaded the {name} model to free the graphics card (the next request loads one that fits beside it)"));
        }
        let free = free_vram_mb()?;
        if free < self.config.game_low_vram_mb {
            self.unload();
            return Some(format!("{game} needs the graphics memory ({free} MB left): unloaded the {name} model"));
        }
        None
    }

    /// Unload if nothing has used the model for the configured time. Returns true if it unloaded.
    pub fn unload_if_idle(&mut self) -> bool {
        let limit = Duration::from_secs(self.config.idle_unload_minutes.max(1) * 60);
        if self.running.is_some() && self.last_used.elapsed() > limit {
            self.unload();
            return true;
        }
        false
    }

    /// Ask the model for the next message of `messages`, offering `tools`. Text is streamed to `on_text`
    /// as it arrives. Setting `stop` ends the reply early (what arrived so far is returned).
    pub fn chat(&mut self, messages: &[Value], tools: &[Value], stop: &AtomicBool, on_text: &mut dyn FnMut(&str)) -> Result<Reply> {
        self.prime(messages, tools, stop);
        // Stopped while the instructions were being read in: nothing more is wanted.
        if stop.load(Ordering::Relaxed) {
            return Ok(Reply::default());
        }
        let mut wrote = false;
        let first = self.chat_once(messages, tools, None, 1500, stop, &mut |t| {
            wrote = true;
            on_text(t);
        });
        let Err(e) = first else { return first };
        if self.config.url.is_some() || !lost_the_card(&e) {
            return Err(e);
        }
        // The graphics driver reset (another program can cause it). The server doesn't get over that by
        // itself, so it is started again, on whatever fits by now.
        eprintln!("ojpd: the model server lost the graphics card; starting it again");
        self.unload();
        if wrote || stop.load(Ordering::Relaxed) {
            return Err(e);
        }
        self.ensure(&mut |_| {})?;
        let second = self.chat_once(messages, tools, None, 1500, stop, on_text);
        if second.as_ref().is_err_and(lost_the_card) {
            self.unload();
        }
        second
    }

    /// Have the server read the instructions and the tool list, which every request starts with, from a copy
    /// on disk instead of working through them again after each load: 0.2 s instead of half a minute for a
    /// 4B beside a game. The first time, they are read and the copy is made. It holds nothing but them, no
    /// conversation. Failing only costs time.
    fn prime(&mut self, messages: &[Value], tools: &[Value], stop: &AtomicBool) {
        let (Some(system), Some(tier), Some(dir)) = (messages.first().filter(|m| m["role"] == "system"), self.loaded(), cache_dir()) else { return };
        if tools.is_empty() {
            return;
        }
        let key = prompt_key(&self.config.server, tier, system, tools);
        let primed = self.running.as_ref().and_then(|r| r.primed.as_ref());
        if primed == Some(&key) {
            return;
        }
        let file = dir.join(format!("{key}.bin"));
        if file.exists() {
            if self.slot("restore", &format!("{key}.bin")) {
                // The time says which copies are in use.
                let _ = std::fs::File::options().append(true).open(&file).and_then(|f| f.set_modified(std::time::SystemTime::now()));
                self.set_primed(key);
                return;
            }
            let _ = std::fs::remove_file(&file);
        }
        let hello = [system.clone(), json!({"role": "user", "content": "hi"})];
        if self.chat_once(&hello, tools, None, 1, stop, &mut |_| {}).is_err() || stop.load(Ordering::Relaxed) {
            return;
        }
        let new = dir.join(format!("{key}.new"));
        if !(self.slot("save", &format!("{key}.new")) && std::fs::rename(&new, &file).is_ok()) {
            let _ = std::fs::remove_file(&new);
        }
        keep_newest(&dir, 3);
        self.set_primed(key);
    }

    fn set_primed(&mut self, key: String) {
        if let Some(r) = &mut self.running {
            r.primed = Some(key);
        }
    }

    /// Save or restore what the server has read. False if it can't.
    fn slot(&self, action: &str, filename: &str) -> bool {
        let sent = self.http.post(format!("{}/slots/0?action={action}", self.base_url())).header("Content-Type", "application/json").send(json!({"filename": filename}).to_string());
        sent.is_ok_and(|r| r.status() == 200)
    }

    /// An answer that has to be JSON of this shape (the server holds the model to it).
    pub fn json(&mut self, messages: &[Value], schema: &Value, stop: &AtomicBool) -> Result<String> {
        let reply = self.chat_once(messages, &[], Some(schema), 1500, stop, &mut |_| {});
        if let Some(r) = &mut self.running {
            r.primed = None; // this prompt took the place of the instructions
        }
        if reply.as_ref().is_err_and(lost_the_card) {
            self.unload();
        }
        crate::learn::bare_json(&reply?.content)
    }

    /// Would the model be one on the graphics card (loaded, or fitting right now)? The small CPU model is
    /// only good for simple requests.
    pub fn good_model(&self) -> bool {
        if self.config.url.is_some() {
            return true;
        }
        let tier = self.loaded().or_else(|| pick_tier(&self.config.tiers, self.room()).map(|i| &self.config.tiers[i]));
        tier.is_some_and(|t| t.gpu_layers != 0)
    }

    fn chat_once(&mut self, messages: &[Value], tools: &[Value], schema: Option<&Value>, max_tokens: u32, stop: &AtomicBool, on_text: &mut dyn FnMut(&str)) -> Result<Reply> {
        self.last_used = Instant::now();
        let mut body = json!({
            "messages": messages,
            "stream": true,
            "temperature": 0.3,
            "max_tokens": max_tokens,
            "chat_template_kwargs": {"enable_thinking": self.thinking()},
        });
        if !tools.is_empty() {
            body["tools"] = Value::Array(tools.to_vec());
        }
        if let Some(schema) = schema {
            body["response_format"] = json!({"type": "json_schema", "json_schema": {"name": "answer", "schema": schema}});
            body["temperature"] = json!(0.0);
        }
        let post = |http: &ureq::Agent, url: String| http.post(url).header("Content-Type", "application/json").send(body.to_string());
        let response = match post(&self.http, format!("{}/v1/chat/completions", self.base_url())) {
            Ok(r) => r,
            // A server this brain manages went away (crashed, killed): start it again once.
            Err(_) if self.config.url.is_none() => {
                self.unload();
                self.ensure(&mut |_| {})?;
                post(&self.http, format!("{}/v1/chat/completions", self.base_url())).context("the model server didn't answer")?
            }
            Err(e) => return Err(anyhow::Error::new(e).context("the model server didn't answer")),
        };
        let status = response.status();
        let reader = BufReader::new(response.into_body().into_reader());
        if status != 200 {
            let text: String = reader.lines().map_while(Result::ok).collect::<Vec<_>>().join(" ");
            bail!("the model server said {status}: {}", text.chars().take(300).collect::<String>());
        }
        let reply = read_stream(reader, stop, on_text)?;
        self.last_used = Instant::now();
        Ok(reply)
    }
}

/// Where the copies of read instructions are kept (hundreds of MB each).
fn cache_dir() -> Option<std::path::PathBuf> {
    let dir = crate::config::desktop_paths().1.join("brain-cache");
    std::fs::create_dir_all(&dir).ok()?;
    Some(dir)
}

/// A name for what the server has read: different for anything that makes a copy unusable.
fn prompt_key(server: &str, tier: &BrainTier, system: &Value, tools: &[Value]) -> String {
    use std::hash::{Hash, Hasher};
    let mut h = std::collections::hash_map::DefaultHasher::new();
    for file in [Path::new(server), tier.model.as_path()] {
        file.hash(&mut h);
        if let Ok(m) = std::fs::metadata(file) {
            (m.len(), m.modified().ok()).hash(&mut h);
        }
    }
    (tier.context, tier.gpu_layers != 0, tier.thinking, &tier.extra_args).hash(&mut h);
    system.to_string().hash(&mut h);
    tools.iter().for_each(|t| t.to_string().hash(&mut h));
    format!("{:016x}", h.finish())
}

/// Delete all but the `keep` copies used last, and unfinished ones.
fn keep_newest(dir: &Path, keep: usize) {
    let Ok(entries) = std::fs::read_dir(dir) else { return };
    let mut copies = Vec::new();
    for path in entries.flatten().map(|e| e.path()) {
        match path.extension().and_then(|e| e.to_str()) {
            Some("bin") => copies.push((std::fs::metadata(&path).and_then(|m| m.modified()).ok(), path)),
            Some("new") => drop(std::fs::remove_file(path)),
            _ => {}
        }
    }
    copies.sort();
    let extra = copies.len().saturating_sub(keep);
    for (_, path) in copies.into_iter().take(extra) {
        let _ = std::fs::remove_file(path);
    }
}

/// Errors after which llama-server answers nothing but errors.
fn lost_the_card(e: &anyhow::Error) -> bool {
    let text = format!("{e:#}");
    ["DeviceLost", "decode() failed", "Invalid input batch"].iter().any(|t| text.contains(t))
}

impl Drop for Brain {
    fn drop(&mut self) {
        self.unload();
    }
}

/// Start `cmd` so that it dies with this process (killed or crashed), instead of holding the graphics card.
///
/// Linux delivers PR_SET_PDEATHSIG when the *thread* that started the child ends, not the process, so the
/// child is started from one thread that lives as long as the process (a client's session thread ends
/// when the client disconnects, and took the server with it).
fn spawn_tied(cmd: Command) -> std::io::Result<Child> {
    #[cfg(target_os = "linux")]
    {
        use std::sync::OnceLock;
        use std::sync::mpsc::{Sender, channel};
        type Job = (Command, Sender<std::io::Result<Child>>);
        static SPAWNER: OnceLock<std::sync::Mutex<Sender<Job>>> = OnceLock::new();
        let spawner = SPAWNER.get_or_init(|| {
            let (tx, rx) = channel::<Job>();
            std::thread::Builder::new()
                .name("ojp-spawner".into())
                .spawn(move || {
                    for (mut cmd, reply) in rx {
                        use std::os::unix::process::CommandExt;
                        unsafe {
                            cmd.pre_exec(|| {
                                // Not SIGTERM: llama-server can lock up while it tidies up after that, and keeps
                                // the graphics memory. It has nothing to save.
                                libc::prctl(libc::PR_SET_PDEATHSIG, libc::SIGKILL);
                                Ok(())
                            });
                        }
                        let _ = reply.send(cmd.spawn());
                    }
                })
                .expect("starting the spawner thread");
            std::sync::Mutex::new(tx)
        });
        let (reply, result) = channel();
        spawner.lock().unwrap_or_else(|e| e.into_inner()).send((cmd, reply)).map_err(|_| std::io::Error::other("spawner thread is gone"))?;
        result.recv().map_err(|_| std::io::Error::other("spawner thread is gone"))?
    }
    #[cfg(not(target_os = "linux"))]
    {
        let mut cmd = cmd;
        cmd.spawn()
    }
}

/// Where llama-server's own output goes.
/// What a server that crashed said about it: its last warnings and errors, and whatever it printed
/// outside its own log format (an assertion, an uncaught exception), not its ordinary progress lines.
fn crash_lines(log: &str) -> String {
    let worth = |l: &&str| {
        let l = l.trim();
        if l.is_empty() {
            return false;
        }
        // "0.13.387.802 I cmn  init: ..." : time, then the level.
        match l.split_once(' ') {
            Some((time, rest)) if time.bytes().all(|b| b.is_ascii_digit() || b == b'.') && time.contains('.') => rest.starts_with("E ") || (rest.starts_with("W ") && !rest.contains("control-looking token")),
            _ => true,
        }
    };
    let lines: Vec<&str> = log.lines().filter(worth).collect();
    let last: Vec<String> = lines[lines.len().saturating_sub(4)..].iter().map(|l| l.trim().chars().take(240).collect()).collect();
    last.join(" / ")
}

pub fn log_path() -> std::path::PathBuf {
    let (_, data) = crate::config::desktop_paths();
    let _ = std::fs::create_dir_all(&data);
    data.join("llama-server.log")
}

/// Read an OpenAI-style server-sent-event stream (`data: {...}` lines, ending with `data: [DONE]`) into one
/// reply. Tool calls arrive in pieces keyed by `index`: the name once, the arguments in fragments.
pub fn read_stream(reader: impl BufRead, stop: &AtomicBool, on_text: &mut dyn FnMut(&str)) -> Result<Reply> {
    let mut reply = Reply::default();
    let mut calls: Vec<(String, String, String)> = Vec::new();
    // Whether the reply came to its end, rather than the server dying in the middle of it.
    let mut finished = false;
    for line in reader.lines() {
        if stop.load(Ordering::Relaxed) {
            finished = true;
            break; // dropping the connection makes llama-server stop generating
        }
        let line = line.context("reading the model's reply")?;
        let Some(data) = line.strip_prefix("data:").map(str::trim) else { continue };
        if data == "[DONE]" {
            finished = true;
            break;
        }
        let Ok(chunk) = serde_json::from_str::<Value>(data) else { continue };
        if let Some(err) = chunk.get("error") {
            bail!("the model server reported an error: {}", err["message"].as_str().unwrap_or(&err.to_string()));
        }
        if let Some(t) = chunk.get("timings") {
            reply.tokens = t["predicted_n"].as_u64().or(reply.tokens);
            reply.tokens_per_second = t["predicted_per_second"].as_f64().or(reply.tokens_per_second);
        }
        if chunk["choices"].get(0).is_some_and(|c| c["finish_reason"].is_string()) {
            finished = true;
        }
        let Some(delta) = chunk["choices"].get(0).map(|c| &c["delta"]) else { continue };
        if let Some(text) = delta["content"].as_str()
            && !text.is_empty()
        {
            reply.content.push_str(text);
            on_text(text);
        }
        if let Some(parts) = delta["tool_calls"].as_array() {
            for part in parts {
                let index = part["index"].as_u64().unwrap_or(calls.len() as u64) as usize;
                while calls.len() <= index {
                    calls.push(Default::default());
                }
                let call = &mut calls[index];
                if let Some(id) = part["id"].as_str() {
                    call.0 = id.to_string();
                }
                if let Some(name) = part["function"]["name"].as_str() {
                    call.1.push_str(name);
                }
                if let Some(args) = part["function"]["arguments"].as_str() {
                    call.2.push_str(args);
                }
            }
        }
    }
    if !finished && !stop.load(Ordering::Relaxed) {
        bail!("the model server stopped in the middle of its reply (it may have crashed); ask again");
    }
    for (i, c) in calls.iter_mut().enumerate() {
        if c.0.is_empty() {
            c.0 = format!("call_{i}");
        }
    }
    reply.tool_calls = calls.into_iter().filter(|c| !c.1.is_empty()).collect();
    Ok(reply)
}

/// Whether `path` looks like a model file this brain could load (for status checks and tests).
pub fn is_model(path: &Path) -> bool {
    path.extension().is_some_and(|e| e == "gguf") && path.exists()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tier(name: &str, need: u64) -> BrainTier {
        BrainTier { name: name.into(), min_free_vram_mb: need, ..Default::default() }
    }

    #[test]
    fn a_crash_is_explained_by_what_the_server_said() {
        let log = "0.00.100.000 I main: loading\n0.01.054.706 W load: control-looking token: 128247 '</s>' was not control-type\n0.02.000.000 E ggml_vulkan: Device memory allocation of size 4000000000 failed.\n/src/ggml-vulkan.cpp:123: GGML_ASSERT(buf) failed\n\n0.02.100.000 I srv  still going\n";
        assert_eq!(crash_lines(log), "0.02.000.000 E ggml_vulkan: Device memory allocation of size 4000000000 failed. / /src/ggml-vulkan.cpp:123: GGML_ASSERT(buf) failed");
        assert_eq!(crash_lines("0.00.100.000 I main: loading\n"), "");
    }

    #[test]
    fn picks_the_biggest_tier_that_fits() {
        let tiers = [tier("8B", 5200), tier("4B", 3300), tier("CPU", 0)];
        let vram = |mb: u64| Room { vram: Some(mb), ..Default::default() };
        assert_eq!(pick_tier(&tiers, vram(6000)), Some(0));
        assert_eq!(pick_tier(&tiers, vram(4000)), Some(1));
        assert_eq!(pick_tier(&tiers, vram(500)), Some(2));
        // No card it can measure: only a tier that needs no graphics memory.
        assert_eq!(pick_tier(&tiers, Room::default()), Some(2));
        // Nothing fits and there is no CPU tier: the last (smallest) one is tried anyway.
        assert_eq!(pick_tier(&tiers[..2], vram(100)), Some(1));
        assert_eq!(pick_tier(&[], vram(9999)), None);

        // A bigger model on the processor: only with the memory for it, and not beside a game.
        let on_cpu = BrainTier { min_free_ram_mb: 5000, while_gaming: false, gpu_layers: 0, ..tier("4B on the processor", 0) };
        let tiers = [tier("8B", 5200), on_cpu, tier("CPU", 0)];
        let room = Room { vram: Some(100), ram: Some(8000), gaming: false };
        assert_eq!(pick_tier(&tiers, room), Some(1));
        assert_eq!(pick_tier(&tiers, Room { ram: Some(3000), ..room }), Some(2));
        assert_eq!(pick_tier(&tiers, Room { gaming: true, ..room }), Some(2));
    }

    #[test]
    fn copies_of_the_instructions_are_told_apart_and_cleaned_up() {
        let (t, sys) = (tier("4B", 1), json!({"role": "system", "content": "a"}));
        let tools = [json!({"name": "mute"})];
        let key = prompt_key("llama-server", &t, &sys, &tools);
        assert_eq!(key, prompt_key("llama-server", &t, &sys, &tools));
        assert_ne!(key, prompt_key("llama-server", &t, &json!({"role": "system", "content": "b"}), &tools));
        assert_ne!(key, prompt_key("llama-server", &t, &sys, &[]));
        assert_ne!(key, prompt_key("llama-server", &BrainTier { context: 1, ..t.clone() }, &sys, &tools));

        let dir = std::env::temp_dir().join(format!("ojp-copies-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        for (i, name) in ["old.bin", "b.bin", "c.bin", "half.new", "other.txt"].iter().enumerate() {
            let f = std::fs::File::create(dir.join(name)).unwrap();
            f.set_modified(std::time::UNIX_EPOCH + Duration::from_secs(1000 + i as u64)).unwrap();
        }
        keep_newest(&dir, 2);
        let mut left: Vec<_> = std::fs::read_dir(&dir).unwrap().map(|e| e.unwrap().file_name().into_string().unwrap()).collect();
        left.sort();
        std::fs::remove_dir_all(&dir).unwrap();
        assert_eq!(left, ["b.bin", "c.bin", "other.txt"]);
    }

    #[test]
    fn a_reply_cut_off_in_the_middle_is_an_error() {
        let cut = "data: {\"choices\":[{\"delta\":{\"content\":\"Half an ans\"}}]}\n\n";
        let e = read_stream(cut.as_bytes(), &AtomicBool::new(false), &mut |_| {}).unwrap_err();
        assert!(e.to_string().contains("stopped in the middle"), "{e}");
        // A finish reason without [DONE] is a whole reply, and so is one the user stopped.
        let ended = format!("{cut}data: {{\"choices\":[{{\"delta\":{{}},\"finish_reason\":\"stop\"}}]}}\n\n");
        assert_eq!(read_stream(ended.as_bytes(), &AtomicBool::new(false), &mut |_| {}).unwrap().content, "Half an ans");
        assert!(read_stream(cut.as_bytes(), &AtomicBool::new(true), &mut |_| {}).is_ok());
    }

    #[test]
    fn stream_with_text_and_split_tool_calls() {
        let sse = concat!(
            "data: {\"choices\":[{\"delta\":{\"content\":\"Let me \"}}]}\n\n",
            "data: {\"choices\":[{\"delta\":{\"content\":\"check.\"}}]}\n\n",
            "data: {\"choices\":[{\"delta\":{\"tool_calls\":[{\"index\":0,\"id\":\"a1\",\"function\":{\"name\":\"set_timer\",\"arguments\":\"{\\\"min\"}}]}}]}\n\n",
            "data: {\"choices\":[{\"delta\":{\"tool_calls\":[{\"index\":0,\"function\":{\"arguments\":\"utes\\\": 5}\"}}]}}]}\n\n",
            "data: {\"choices\":[{\"delta\":{\"tool_calls\":[{\"index\":1,\"function\":{\"name\":\"get_time\",\"arguments\":\"{}\"}}]}}]}\n\n",
            "data: {\"choices\":[{\"delta\":{}}],\"timings\":{\"predicted_n\":12,\"predicted_per_second\":40.5}}\n\n",
            "data: [DONE]\n\n",
        );
        let mut streamed = String::new();
        let r = read_stream(sse.as_bytes(), &AtomicBool::new(false), &mut |t| streamed.push_str(t)).unwrap();
        assert_eq!(r.content, "Let me check.");
        assert_eq!(streamed, "Let me check.");
        assert_eq!(r.tool_calls, vec![
            ("a1".into(), "set_timer".into(), "{\"minutes\": 5}".into()),
            ("call_1".into(), "get_time".into(), "{}".into()),
        ]);
        assert_eq!((r.tokens, r.tokens_per_second), (Some(12), Some(40.5)));
        let m = r.to_message();
        assert_eq!(m["tool_calls"][0]["function"]["name"], "set_timer");
    }

    #[test]
    fn stream_errors_are_reported() {
        let sse = "data: {\"error\":{\"message\":\"context too long\"}}\n\n";
        let e = read_stream(sse.as_bytes(), &AtomicBool::new(false), &mut |_| {}).unwrap_err();
        assert!(format!("{e:#}").contains("context too long"));
    }

    #[test]
    fn stop_ends_the_reply_early() {
        let sse = "data: {\"choices\":[{\"delta\":{\"content\":\"a\"}}]}\n\ndata: {\"choices\":[{\"delta\":{\"content\":\"b\"}}]}\n\n";
        let stop = AtomicBool::new(true);
        let r = read_stream(sse.as_bytes(), &stop, &mut |_| {}).unwrap();
        assert_eq!(r.content, "");
    }
}
