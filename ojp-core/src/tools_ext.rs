//! The "hands" beyond simple desktop controls: files, the web and a terminal.
//! Everything here is built to be safe to hand to a small model that can be
//! fooled by text it reads (a web page or a file can contain instructions):
//!
//! - Reading is limited to your home folder (and `[tools] folders`), with secrets (keys, browser
//!   profiles, password stores, .env files) always off limits.
//! - Anything that changes something (writing a file, running a command)
//!   is never done directly: the engine asks you first (see `Risk`).
//! - The web is off until you turn it on in the config (`[tools] internet`),
//!   and even then pages on your own network or machine are refused.
use std::path::{Path, PathBuf};
use std::sync::RwLock;
use std::time::{Duration, Instant};

use anyhow::{Context, Result, bail};

/// Switches the user controls (config `[tools]`).
#[derive(Debug, Clone, Copy)]
pub struct Policy {
    /// Allow web_search and web_fetch.
    pub internet: bool,
}

static POLICY: RwLock<Policy> = RwLock::new(Policy { internet: false });

pub fn set_policy(policy: Policy) {
    *POLICY.write().unwrap_or_else(|e| e.into_inner()) = policy;
}

/// Whether the web tools may be used (they are left out of the tool list when not, so the model doesn't pick them).
pub fn internet_on() -> bool {
    policy().internet
}

fn policy() -> Policy {
    *POLICY.read().unwrap_or_else(|e| e.into_inner())
}

/// Folders outside home the user has opened to the assistant (config `[tools] folders`).
static FOLDERS: RwLock<Vec<PathBuf>> = RwLock::new(Vec::new());

pub fn set_folders(folders: &[PathBuf]) {
    *FOLDERS.write().unwrap_or_else(|e| e.into_inner()) = folders.iter().filter_map(|f| f.canonicalize().ok()).filter(|f| f.is_dir()).collect();
}

/// The folders the assistant may look in: home, then the configured ones.
pub fn roots() -> Result<Vec<PathBuf>> {
    let mut roots = vec![home()?.canonicalize().context("home folder")?];
    roots.extend(FOLDERS.read().unwrap_or_else(|e| e.into_inner()).iter().cloned());
    Ok(roots)
}

/// The same in words: "your home folder, /mnt/data".
pub fn roots_text() -> String {
    let more = FOLDERS.read().unwrap_or_else(|e| e.into_inner()).iter().map(|f| f.display().to_string()).collect::<Vec<_>>();
    std::iter::once("your home folder".to_string()).chain(more).collect::<Vec<_>>().join(", ")
}

pub(crate) fn home() -> Result<PathBuf> {
    std::env::var_os("HOME").map(PathBuf::from).filter(|h| h.is_absolute()).context("no home folder")
}

/// Folders and files that are never read or written, relative to home.
pub(crate) const SECRET_PATHS: &[&str] = &[
    ".ssh", ".gnupg", ".aws", ".azure", ".kube", ".docker", ".password-store", ".local/share/keyrings",
    ".mozilla", ".config/BraveSoftware", ".config/google-chrome", ".config/chromium", ".config/Code",
    ".config/ojp", ".local/share/ojp/chats", ".claude", ".netrc", ".git-credentials", ".npmrc", ".pypirc",
];

/// `root`: the folder (home or a configured one) the path was reached through. Outside home the secret
/// folders count at any depth: a mounted disk may hold an old home folder.
pub(crate) fn is_secret(path: &Path, root: &Path) -> bool {
    let Ok(rel) = path.strip_prefix(root) else { return true };
    if SECRET_PATHS.iter().any(|s| rel.starts_with(s)) {
        return true;
    }
    let is_home = home().ok().and_then(|h| h.canonicalize().ok()).is_some_and(|h| h == root);
    if !is_home {
        let whole = format!("{}/", path.display());
        if SECRET_PATHS.iter().any(|s| whole.contains(&format!("/{s}/"))) {
            return true;
        }
    }
    let name = path.file_name().map(|n| n.to_string_lossy().to_lowercase()).unwrap_or_default();
    name == ".env"
        || name.starts_with(".env.")
        || name.ends_with(".pem")
        || name.ends_with(".key")
        || name.starts_with("id_rsa")
        || name.starts_with("id_ed25519")
        || name.contains("credentials")
        || name.contains("password")
}

/// Resolve a user-supplied path ("~/Documents/a.txt", "Documents/a.txt") to a
/// real path inside the home folder that is not a secret.
/// Folders written slightly wrong ("~/documents", "~/.Documents"): the one that is really there, if only one
/// fits. File names are left alone.
fn near_miss(path: PathBuf) -> PathBuf {
    let parts: Vec<_> = path.components().collect();
    let mut found = PathBuf::new();
    for part in parts {
        let next = found.join(part);
        if next.exists() || !found.is_dir() {
            found = next;
            continue;
        }
        let plain = |n: &std::ffi::OsStr| n.to_string_lossy().trim_start_matches('.').to_lowercase();
        let wanted = plain(part.as_os_str());
        let mut fits = std::fs::read_dir(&found).into_iter().flatten().flatten().filter(|e| plain(&e.file_name()) == wanted && e.path().is_dir());
        found = match (fits.next(), fits.next()) {
            (Some(one), None) => one.path(),
            _ => next,
        };
    }
    found
}

pub fn resolve(input: &str) -> Result<PathBuf> {
    let home = home()?.canonicalize().context("home folder")?;
    let input = input.trim();
    // "~Documents" is a slip for "~/Documents".
    let raw = if let Some(rest) = input.strip_prefix("~/").or_else(|| input.strip_prefix('~').filter(|r| !r.is_empty())) {
        home.join(rest)
    } else if input == "~" {
        home.clone()
    } else if Path::new(input).is_absolute() {
        PathBuf::from(input)
    } else {
        home.join(input)
    };
    let raw = near_miss(raw);
    // Resolve symlinks and ".." on the part that exists, so a link can't lead out.
    let mut existing = raw.clone();
    let mut tail = Vec::new();
    while !existing.exists() {
        match existing.file_name() {
            Some(n) => tail.push(n.to_os_string()),
            None => bail!("{input:?} isn't a valid path"),
        }
        existing.pop();
    }
    let mut resolved = existing.canonicalize()?;
    for part in tail.into_iter().rev() {
        if part == ".." {
            bail!("{input:?} isn't a valid path");
        }
        resolved.push(part);
    }
    let Some(root) = roots()?.into_iter().find(|r| resolved.starts_with(r)) else {
        bail!("{input:?} is outside the folders I may use ({}); more can be added with `folders` under [tools] in the config.", roots_text());
    };
    if is_secret(&resolved, &root) {
        bail!("{input:?} looks like a private file or folder (keys, passwords, browser data), so I won't open it.");
    }
    Ok(resolved)
}

pub fn shorten(path: &Path) -> String {
    match home().ok().and_then(|h| path.strip_prefix(h).ok().map(|p| p.to_path_buf())) {
        Some(rel) => format!("~/{}", rel.display()),
        None => path.display().to_string(),
    }
}

/// First `max` characters of `text`, with a note if cut.
pub(crate) fn clip(text: &str, max: usize) -> String {
    if text.chars().count() <= max {
        return text.to_string();
    }
    format!("{}… (cut off, {} characters in all)", text.chars().take(max).collect::<String>(), text.chars().count())
}

/// "~/list.txt" becomes "~/list.txt (3 lines)", for small text files.
pub fn with_line_count(shown: &str) -> String {
    let lines = resolve(shown).ok().filter(|p| std::fs::metadata(p).is_ok_and(|m| m.is_file() && m.len() < 100_000)).and_then(|p| std::fs::read_to_string(p).ok());
    lines.map_or_else(|| shown.to_string(), |t| format!("{shown} ({} lines)", t.trim().lines().count()))
}

pub fn read_file(path: &str) -> Result<String> {
    let path = resolve(path)?;
    let Ok(meta) = std::fs::metadata(&path) else { bail!("{} doesn't exist.{}", shorten(&path), perhaps(&path.to_string_lossy())) };
    if meta.is_dir() {
        bail!("{} is a folder; list it instead", shorten(&path));
    }
    if meta.len() > 2_000_000 {
        bail!("{} is too big to read ({} MB)", shorten(&path), meta.len() / 1_000_000);
    }
    let bytes = std::fs::read(&path)?;
    if bytes.contains(&0) {
        bail!("{} isn't a text file", shorten(&path));
    }
    let text = String::from_utf8_lossy(&bytes);
    Ok(format!("{} ({} lines):\n{}", shorten(&path), text.trim().lines().count(), clip(text.trim(), 3000)))
}

pub fn list_dir(path: &str) -> Result<String> {
    let path = resolve(if path.trim().is_empty() { "~" } else { path })?;
    let read = std::fs::read_dir(&path).with_context(|| format!("{} isn't a folder I can open", shorten(&path)))?;
    let root = roots()?.into_iter().find(|r| path.starts_with(r)).context("not a folder I may use")?;
    let mut entries: Vec<(bool, String)> = read
        .flatten()
        .filter(|e| !e.file_name().to_string_lossy().starts_with('.') && !is_secret(&e.path(), &root))
        .map(|e| (e.path().is_dir(), e.file_name().to_string_lossy().into_owned()))
        .collect();
    entries.sort_by(|a, b| b.0.cmp(&a.0).then(a.1.to_lowercase().cmp(&b.1.to_lowercase())));
    if entries.is_empty() {
        return Ok(format!("{} is empty.", shorten(&path)));
    }
    let total = entries.len();
    let shown: Vec<String> = entries.iter().take(40).map(|(dir, n)| if *dir { format!("{n}/") } else { n.clone() }).collect();
    Ok(format!("{} ({total} items{}):\n{}", shorten(&path), if total > 40 { ", first 40" } else { "" }, shown.join("\n")))
}

/// How many of the words a file has, and the lines (with their numbers) that show them: up to three, each
/// with a word the ones before don't have. A file named after one of the words also shows how it begins.
fn best_lines(name: &str, text: &str, words: &[&str]) -> Option<(usize, Vec<(usize, String)>)> {
    let lines: Vec<(usize, String, String)> = text.lines().enumerate().filter(|(_, l)| !l.trim().is_empty()).map(|(n, l)| (n + 1, l.trim().to_string(), l.to_lowercase())).collect();
    let stem = name.to_lowercase();
    let named: Vec<&str> = words.iter().filter(|w| stem.contains(**w)).copied().collect();
    let mut left: Vec<&str> = words.to_vec();
    let mut shown: Vec<(usize, String)> = Vec::new();
    while shown.len() < 3 {
        let count = |l: &str| left.iter().filter(|w| l.contains(**w)).count();
        // A heading says less than a line under it.
        let best = lines.iter().map(|l| (count(&l.2), !l.1.starts_with('#'), l)).filter(|(c, _, _)| *c > 0).max_by_key(|(c, body, l)| (*c, *body, std::cmp::Reverse(l.0)));
        let Some((_, _, line)) = best else { break };
        shown.push((line.0, line.1.clone()));
        left.retain(|w| !line.2.contains(*w));
    }
    let score = words.iter().filter(|w| named.contains(w) || !left.contains(w)).count();
    if shown.is_empty() && !named.is_empty() && !lines.is_empty() {
        let start: Vec<&str> = lines.iter().take(12).map(|l| l.1.as_str()).collect();
        shown.push((1, start.join(" / ")));
    }
    shown.sort();
    (!shown.is_empty()).then_some((score, shown))
}

/// Search inside text files in the home folder for `query` (case-insensitive);
/// returns up to 8 matching lines with their file names.
pub fn search_text(query: &str) -> Result<String> {
    let query = query.trim().to_lowercase();
    if query.chars().count() < 2 {
        bail!("give me at least two letters to search for");
    }
    // Lines are ranked by how many of the words they contain, so "rent amount"
    // still finds the line "Rent 1200".
    let words: Vec<&str> = query.split_whitespace().filter(|w| w.chars().count() >= 3 || query.split_whitespace().count() == 1).collect();
    let words = if words.is_empty() { vec![query.as_str()] } else { words };
    let started = Instant::now();
    let mut hits: Vec<(usize, String)> = Vec::new();
    let mut files_seen = 0usize;
    // Home is searched first (the last one pushed).
    let mut stack: Vec<(PathBuf, PathBuf, usize)> = roots()?.into_iter().rev().map(|r| (r.clone(), r, 0)).collect();
    'walk: while let Some((root, dir, depth)) = stack.pop() {
        let Ok(read) = std::fs::read_dir(&dir) else { continue };
        let mut entries: Vec<_> = read.flatten().collect();
        entries.sort_by_key(|e| e.file_name());
        for entry in entries {
            let path = entry.path();
            let name = entry.file_name().to_string_lossy().into_owned();
            if name.starts_with('.') || is_secret(&path, &root) || matches!(name.as_str(), "node_modules" | "target" | "__pycache__" | "venv" | "SteamLibrary" | "steamapps") {
                continue;
            }
            let Ok(meta) = entry.metadata() else { continue };
            if meta.file_type().is_symlink() {
                continue;
            }
            if meta.is_dir() {
                if depth < 6 {
                    stack.push((root.clone(), path, depth + 1));
                }
            } else if meta.len() <= 1_000_000 {
                files_seen += 1;
                if files_seen > 20_000 || started.elapsed() > Duration::from_secs(8) {
                    break 'walk;
                }
                let Ok(bytes) = std::fs::read(&path) else { continue };
                if bytes.contains(&0) {
                    continue;
                }
                let text = String::from_utf8_lossy(&bytes);
                if let Some((score, found)) = best_lines(&name, &text, &words) {
                    let found: Vec<String> = found.iter().map(|(n, line)| format!("{}:{n}: {}", shorten(&path), clip(line, 160))).collect();
                    hits.push((score, found.join("\n")));
                    if hits.len() >= 40 {
                        break 'walk;
                    }
                }
            }
        }
    }
    if hits.is_empty() {
        return Ok(format!("No text file in {} mentions {query:?}.", roots_text()));
    }
    hits.sort_by(|a, b| b.0.cmp(&a.0));
    let lines: Vec<String> = hits.into_iter().take(8).map(|(_, h)| h).collect();
    Ok(format!("Found in {} file(s):\n{}", lines.len(), lines.join("\n")))
}

/// The git projects in the folders the assistant may use, most recently used first.
pub fn git_projects() -> Result<String> {
    // Each folder on its own thread with its own time, so a big home folder doesn't use up a disk's share.
    let scans: Vec<_> = roots()?.into_iter().map(|r| std::thread::spawn(move || find_projects(&r, Duration::from_secs(8)))).collect();
    let mut found = Vec::new();
    let mut cut_short = false;
    for scan in scans {
        let (projects, cut) = scan.join().unwrap_or_default();
        found.extend(projects);
        cut_short |= cut;
    }
    found.sort_by(|a, b| b.0.cmp(&a.0));
    // A project reached through two folders (one inside the other) is listed once.
    let mut seen = std::collections::HashSet::new();
    found.retain(|f| seen.insert(f.1.clone()));
    let note = if cut_short { " (the search was stopped after 8 seconds, so there may be more)" } else { "" };
    if found.is_empty() {
        return Ok(format!("No git projects in {}{note}. Other places can be added with `folders` under [tools] in the config.", roots_text()));
    }
    let lines: Vec<&str> = found.iter().take(40).map(|f| f.1.as_str()).collect();
    Ok(format!("{} git project(s) in {}{}{note}:\n{}", found.len(), roots_text(), if found.len() > 40 { ", first 40" } else { "" }, lines.join("\n")))
}

/// (last used, path and branch) of each project under `root`, nearest the top first, and whether time ran out.
fn find_projects(root: &Path, limit: Duration) -> (Vec<(std::time::SystemTime, String)>, bool) {
    let started = Instant::now();
    let mut found = Vec::new();
    let mut queue = std::collections::VecDeque::from([(root.to_path_buf(), 0usize)]);
    while let Some((dir, depth)) = queue.pop_front() {
        if started.elapsed() > limit {
            return (found, true);
        }
        let git = dir.join(".git");
        if git.exists() {
            // These change with commits, checkouts and staging.
            let used = ["index", "HEAD", "logs/HEAD"].iter().filter_map(|f| git.join(f).metadata().ok()?.modified().ok()).max();
            let branch = std::fs::read_to_string(git.join("HEAD")).ok().and_then(|h| h.trim().strip_prefix("ref: refs/heads/").map(|b| format!(" (branch {b})"))).unwrap_or_default();
            found.push((used.unwrap_or(std::time::UNIX_EPOCH), format!("{}{branch}", shorten(&dir))));
            continue; // not the projects inside a project (submodules, vendored code)
        }
        if depth >= 6 {
            continue;
        }
        let Ok(read) = std::fs::read_dir(&dir) else { continue };
        for entry in read.flatten() {
            let name = entry.file_name().to_string_lossy().into_owned();
            let skip = name.starts_with('.') || matches!(name.as_str(), "node_modules" | "target" | "__pycache__" | "venv" | "SteamLibrary" | "steamapps");
            if !skip && entry.file_type().is_ok_and(|t| t.is_dir()) && !is_secret(&entry.path(), root) {
                queue.push_back((entry.path(), depth + 1));
            }
        }
    }
    (found, false)
}

/// Describe what writing would do (shown to the user before they agree).
/// For a file that isn't there: the ones whose names share a word with it.
fn perhaps(path: &str) -> String {
    let name = Path::new(path).file_stem().map(|n| n.to_string_lossy().to_lowercase()).unwrap_or_default();
    let mut found: Vec<String> = Vec::new();
    for word in name.split(|c: char| !c.is_alphanumeric()).filter(|w| w.len() > 3) {
        let Ok(list) = crate::tools::find_files(word) else { continue };
        for line in list.lines().map(str::trim).filter(|l| l.starts_with("~/") || l.starts_with('/')) {
            if found.len() < 5 && !found.iter().any(|f| f == line) {
                found.push(line.to_string());
            }
        }
    }
    if found.is_empty() { String::new() } else { format!(" Files with a similar name: {}. Use one of these if it's clearly the one meant (read it if unsure).", found.join(", ")) }
}

/// The file or folder that is to go to the trash. Not a folder the user lives in.
fn trashable(path: &str) -> Result<PathBuf> {
    let file = resolve(path)?;
    if !file.exists() {
        bail!("{path:?} doesn't exist.{}", perhaps(path));
    }
    if file.components().any(|c| c.as_os_str().to_string_lossy().starts_with('.')) {
        bail!("{path:?} is a hidden file or folder (settings), so I won't delete it.");
    }
    let home = home()?.canonicalize()?;
    let top = file.parent() == Some(home.as_path()) && file.is_dir();
    if top || home.starts_with(&file) || roots()?.iter().any(|r| r.starts_with(&file)) {
        bail!("{} is one of your main folders, so I won't delete it", shorten(&file));
    }
    Ok(file)
}

pub fn trash_plan(path: &str) -> Result<String> {
    let file = trashable(path)?;
    let what = if file.is_dir() { format!("the folder {} and the {} item(s) in it", shorten(&file), std::fs::read_dir(&file)?.count()) } else { shorten(&file) };
    Ok(format!("move {what} to the trash"))
}

/// Move a file to the desktop's trash (freedesktop.org trash specification), so file managers can restore it.
pub fn trash_file(path: &str) -> Result<String> {
    let file = trashable(path)?;
    let data = std::env::var_os("XDG_DATA_HOME").map(PathBuf::from).filter(|d| d.is_absolute()).map_or_else(|| home().map(|h| h.join(".local/share")), Ok)?;
    let now = crate::reminders::now();
    let at = crate::when::local(now);
    let (y, m, d) = crate::when::date(at.day);
    let when = format!("{y:04}-{m:02}-{d:02}T{:02}:{:02}:{:02}", at.minute / 60, at.minute % 60, now % 60);
    trash_into(&data.join("Trash"), &file, &when)?;
    Ok(format!("Moved {} to the trash.", shorten(&file)))
}

fn trash_into(trash: &Path, file: &Path, when: &str) -> Result<()> {
    let (files, info) = (trash.join("files"), trash.join("info"));
    std::fs::create_dir_all(&files)?;
    std::fs::create_dir_all(&info)?;
    let name = file.file_name().context("no file name")?.to_string_lossy().into_owned();
    let encoded: String = file.to_string_lossy().bytes().map(|b| if b.is_ascii_alphanumeric() || b"/-_.~".contains(&b) { (b as char).to_string() } else { format!("%{b:02X}") }).collect();
    for n in 1..1000 {
        let as_name = if n == 1 { name.clone() } else { format!("{name}.{n}") };
        // Creating the note is what claims the name.
        let note = info.join(format!("{as_name}.trashinfo"));
        let Ok(mut f) = std::fs::OpenOptions::new().write(true).create_new(true).open(&note) else { continue };
        let target = files.join(&as_name);
        let moved = if target.exists() {
            Err(anyhow::anyhow!("the trash already has a {as_name}"))
        } else {
            use std::io::Write;
            write!(f, "[Trash Info]\nPath={encoded}\nDeletionDate={when}\n").map_err(Into::into).and_then(|()| std::fs::rename(file, &target).context("it can't be moved to the trash (is it on another disk?)"))
        };
        if moved.is_err() {
            let _ = std::fs::remove_file(&note);
        }
        return moved;
    }
    bail!("the trash is full of files called {name}")
}

/// "[Insert summary here]": the model writes before it has read what it should write about.
fn has_placeholder(text: &str) -> bool {
    let text = text.to_lowercase();
    ["[insert", "[your ", "[add ", "[summary", "[content", "<insert", "{insert", "lorem ipsum"].iter().any(|p| text.contains(p))
}

pub fn write_plan(path: &str, text: &str) -> Result<String> {
    if has_placeholder(text) {
        bail!("that text has a placeholder in it. First get what belongs there (search_text, read_file), then write the real text");
    }
    let resolved = resolve(path)?;
    let root = roots()?.into_iter().find(|r| resolved.starts_with(r)).context("not a folder I may use")?;
    let script = crate::commands::is_own_script(&resolved);
    let hidden = resolved.strip_prefix(root).ok().is_some_and(|r| {
        r.components().any(|c| c.as_os_str().to_string_lossy().starts_with('.'))
    });
    if script {
        // Agreeing to it means it may run later without asking, so the user sees all of it.
        return Ok(format!("save this script, which I may then run without asking again until it changes ({}):\n\n{}\n", shorten(&resolved), text.trim_end()));
    }
    if hidden {
        bail!("{path:?} is a hidden file or folder (settings), so I won't write there.");
    }
    let what = if resolved.exists() { "replace the existing file" } else { "create a new file" };
    Ok(format!("write {} characters to {} ({what})", text.chars().count(), shorten(&resolved)))
}

pub fn write_file(path: &str, text: &str) -> Result<String> {
    write_plan(path, text)?; // the same checks, again, right before writing
    let resolved = resolve(path)?;
    if let Some(dir) = resolved.parent() {
        std::fs::create_dir_all(dir)?;
    }
    std::fs::write(&resolved, text)?;
    if crate::commands::is_own_script(&resolved) {
        crate::commands::approve_script(&resolved)?;
        return Ok(format!("Saved {}. The user saw and agreed to it: run it with run_command (\"bash {}\") without asking again.", shorten(&resolved), resolved.display()));
    }
    Ok(format!("Wrote {}.", shorten(&resolved)))
}

/// Run a shell command in the home folder (only ever after the user agreed).
pub fn run_command(command: &str) -> Result<String> {
    crate::commands::run(command)
}

// --- the web ---------------------------------------------------------------

pub(crate) fn require_internet() -> Result<()> {
    if !policy().internet {
        bail!("internet access is off. Turn it on with `internet = true` under [tools] in your config if you want me to use the web.");
    }
    Ok(())
}

/// Refuse addresses that point at this machine or your own network.
pub fn check_public_url(url: &str) -> Result<()> {
    let rest = url.strip_prefix("https://").or_else(|| url.strip_prefix("http://")).context("only http(s) addresses")?;
    let host_port = rest.split(['/', '?', '#']).next().unwrap_or("");
    if host_port.contains('@') {
        bail!("addresses with a login in them aren't allowed");
    }
    let host = host_port.rsplit_once(':').map_or(host_port, |(h, p)| if p.chars().all(|c| c.is_ascii_digit()) { h } else { host_port });
    let host = host.trim_matches(['[', ']']).to_lowercase();
    if host.is_empty() {
        bail!("no host in that address");
    }
    let private_name = host == "localhost" || host.ends_with(".local") || host.ends_with(".internal") || host.ends_with(".lan") || !host.contains('.') && !host.contains(':');
    let private_ip = host.parse::<std::net::IpAddr>().is_ok_and(|ip| match ip {
        std::net::IpAddr::V4(v) => v.is_private() || v.is_loopback() || v.is_link_local() || v.is_unspecified() || v.octets()[0] == 100 && (64..128).contains(&v.octets()[1]),
        std::net::IpAddr::V6(v) => v.is_loopback() || v.is_unspecified() || (v.segments()[0] & 0xfe00) == 0xfc00 || (v.segments()[0] & 0xffc0) == 0xfe80,
    });
    if private_name || private_ip {
        bail!("{host} is on this computer or your own network, so I won't fetch it");
    }
    Ok(())
}

fn http_get(url: &str) -> Result<String> {
    http_get_within(url, Duration::from_secs(12))
}

/// Redirects are followed by hand, so that a page can't send us on to an address on the user's own network.
pub(crate) fn http_get_within(url: &str, limit: Duration) -> Result<String> {
    let started = Instant::now();
    let mut url = url.to_string();
    for _ in 0..6 {
        check_public_url(&url)?;
        let left = limit.checked_sub(started.elapsed()).filter(|d| !d.is_zero()).context("that page took too long")?;
        let agent: ureq::Agent = ureq::Agent::config_builder().timeout_global(Some(left)).max_redirects(0).max_redirects_will_error(false).build().into();
        let mut response = agent.get(&url).header("User-Agent", USER_AGENT).call().map_err(|e| anyhow::anyhow!("couldn't reach that page: {}", why_unreachable(&e)))?;
        if response.status().is_redirection() {
            let to = response.headers().get("location").and_then(|l| l.to_str().ok()).context("that page moved without saying where")?;
            url = join_url(&url, to);
            continue;
        }
        let kind = response.headers().get("content-type").and_then(|t| t.to_str().ok()).unwrap_or("text/html").to_lowercase();
        if !["text/", "json", "xml"].iter().any(|t| kind.contains(t)) {
            bail!("that address is a file ({kind}), not a page I can read");
        }
        return response.body_mut().with_config().limit(3_000_000).read_to_string().context("couldn't read that page");
    }
    bail!("that page keeps redirecting")
}

/// Where a redirect to `to` from the page `from` leads.
pub(crate) fn join_url(from: &str, to: &str) -> String {
    let (scheme, rest) = from.split_once("://").unwrap_or(("https", from));
    let path_end = rest.find(['?', '#']).unwrap_or(rest.len());
    let (host, path) = rest[..path_end].split_once('/').unwrap_or((&rest[..path_end], ""));
    if to.contains("://") && !to.starts_with(['/', '?']) {
        to.to_string()
    } else if let Some(other) = to.strip_prefix("//") {
        format!("{scheme}://{other}")
    } else if to.starts_with('/') {
        format!("{scheme}://{host}{to}")
    } else if to.starts_with('?') {
        format!("{scheme}://{host}/{path}{to}")
    } else {
        let dir = path.rsplit_once('/').map_or(String::new(), |(d, _)| format!("{d}/"));
        format!("{scheme}://{host}/{dir}{to}")
    }
}

pub(crate) const USER_AGENT: &str = "OpenJarvis/0.1 (+https://github.com/OpenJarvisProject/ojp)";

/// For addresses from the config or written here; anything else goes through `http_get`.
fn get_page(url: &str) -> Result<String> {
    let agent: ureq::Agent = ureq::Agent::config_builder().timeout_global(Some(Duration::from_secs(12))).build().into();
    let mut response = agent.get(url).header("User-Agent", USER_AGENT).call().context("couldn't reach that page")?;
    let body = response.body_mut().with_config().limit(1_500_000).read_to_string().context("couldn't read that page")?;
    Ok(body)
}

/// What went wrong when a site couldn't be reached, in words the model can pass on.
pub(crate) fn why_unreachable(e: &ureq::Error) -> String {
    use std::io::ErrorKind;
    let hung_up = "the site hung up while the secure (HTTPS) connection was being set up. Its server or reverse proxy \
        isn't set up to serve this address, or it turns away programs";
    match e {
        ureq::Error::StatusCode(code) => {
            let meaning = match code {
                401 | 403 => "it needs a login or refuses this visitor",
                404 | 410 => "there is no such page",
                429 => "too many visits; try later",
                502 | 504 => "the site's reverse proxy couldn't reach the program behind it",
                503 => "the site is down or overloaded for now",
                500..=599 => "the site itself failed",
                _ => "the site refused",
            };
            format!("the site answered with error {code}: {meaning}")
        }
        ureq::Error::HostNotFound => "no site has that name (it isn't in DNS)".into(),
        ureq::Error::Timeout(_) => "the site didn't answer in time".into(),
        ureq::Error::ConnectionFailed => "nothing answered at that address (refused or unreachable)".into(),
        ureq::Error::Io(io) => match io.kind() {
            ErrorKind::ConnectionRefused => "the site's computer refused the connection (nothing listens there)".into(),
            ErrorKind::UnexpectedEof | ErrorKind::ConnectionReset | ErrorKind::ConnectionAborted => hung_up.into(),
            ErrorKind::TimedOut => "the site didn't answer in time".into(),
            ErrorKind::NetworkUnreachable | ErrorKind::HostUnreachable => "this computer has no route to that site".into(),
            _ => {
                let text = io.to_string();
                let lower = text.to_lowercase();
                if lower.contains("lookup address") || lower.contains("name or service not known") || lower.contains("no address associated") {
                    "no site has that name (it isn't in DNS)".into()
                } else if lower.contains("certificate") {
                    let reason = ["expired", "not valid for name", "unknown issuer", "self-signed", "revoked"].iter().find(|r| lower.contains(*r));
                    format!("the site's security certificate isn't valid{}", reason.map_or(String::new(), |r| format!(" ({r})")))
                } else {
                    format!("network error: {text}")
                }
            }
        },
        ureq::Error::Rustls(tls) => {
            let tls = tls.to_string();
            if tls.to_lowercase().contains("certificate") {
                format!("the site's security certificate isn't valid ({tls})")
            } else {
                format!("the secure (HTTPS) connection failed: {tls}")
            }
        }
        other => other.to_string(),
    }
}

/// The text of `<title>` and the description meta tag, for pages with no text of their own.
fn page_title(html: &str) -> (Option<String>, Option<String>) {
    let lower = html.to_lowercase();
    let title = lower.find("<title").and_then(|at| {
        let start = at + lower[at..].find('>')? + 1;
        let end = start + lower[start..].find("</title")?;
        Some(html_to_text(&html[start..end])).filter(|t| !t.is_empty())
    });
    let description = lower.match_indices("<meta").find_map(|(at, _)| {
        let end = at + lower[at..].find('>')?;
        let tag = &lower[at..end];
        if !tag.contains("name=\"description\"") && !tag.contains("property=\"og:description\"") {
            return None;
        }
        let from = at + tag.find("content=\"")? + 9;
        let to = from + html[from..].find('"')?;
        Some(html_to_text(&html[from..to])).filter(|t| !t.is_empty())
    });
    (title, description)
}

pub fn web_fetch(url: &str) -> Result<String> {
    require_internet()?;
    let body = http_get(url.trim())?;
    let text = html_to_text(&body);
    if text.is_empty() {
        let (title, description) = page_title(&body);
        let scripted = body.to_lowercase().contains("<script");
        if title.is_none() && description.is_none() && !scripted {
            bail!("that page is empty: the site sent nothing to read");
        }
        let mut found = String::new();
        if let Some(title) = title {
            found.push_str(&format!("Its title is \"{title}\". "));
        }
        if let Some(description) = description {
            found.push_str(&format!("It describes itself as: {description}. "));
        }
        if scripted {
            found.push_str("The rest of the page is drawn by JavaScript in a browser (it is a web app), so fetching it gives only an empty frame: what it shows can't be read this way.");
        } else {
            found.push_str("It has no other text.");
        }
        return Ok(format!("{url}:\n{found}\n\n{}", crate::site::page_facts(&body, url.trim())));
    }
    Ok(format!("{url}:\n{}\n\n{}", clip(&text, 3000), crate::site::page_facts(&body, url.trim())))
}

/// The user's own search server (config `[tools] search_url`), a SearXNG with its JSON output on.
static SEARCH_URL: RwLock<Option<String>> = RwLock::new(None);

pub fn set_search_url(url: Option<&str>) {
    *SEARCH_URL.write().unwrap_or_else(|e| e.into_inner()) = url.map(|u| u.trim_end_matches('/').to_string()).filter(|u| !u.is_empty());
}

pub fn web_search(query: &str) -> Result<String> {
    require_internet()?;
    // A web address isn't something to search for: what is there is read instead.
    let words: Vec<&str> = query.split_whitespace().collect();
    if let [address] = words[..] && crate::site::is_address(address) {
        let url = if address.contains("://") { address.to_string() } else { format!("https://{address}") };
        return Ok(format!("That is a web address, so I read the page instead of searching for it. For how the site is hosted, its DNS or its certificate, use site_info.\n{}", web_fetch(&url)?));
    }
    let q = percent_encode(query.trim());
    if let Some(server) = SEARCH_URL.read().unwrap_or_else(|e| e.into_inner()).clone() {
        // The user's own setting, so it may well be on their network (no check_public_url).
        let body = get_page(&format!("{server}/search?format=json&q={q}")).with_context(|| format!("the search server {server} (is its JSON format turned on?)"))?;
        return Ok(results_with_pages(query, &parse_searxng(&body).context("the search server's answer isn't SearXNG JSON")?));
    }
    // Mwmbl is a non-profit search engine whose API is open to programs without a key (1,000 searches a
    // month for each internet connection). Its index is small, so Wikipedia fills in when it has nothing.
    let mwmbl = get_page(&format!("https://api.mwmbl.org/api/v2/search/?q={q}"));
    let missing = match mwmbl.as_deref().map(parse_searxng) {
        Ok(Some(results)) if !results.is_empty() => {
            return Ok(format!("{}\n(From Mwmbl, a small search engine: some of these may be old or off-topic.)", results_with_pages(query, &results)));
        }
        Ok(Some(_)) => "The web search (Mwmbl) found nothing",
        Ok(None) => "The web search's (Mwmbl's) answer wasn't understood",
        Err(e) if matches!(e.downcast_ref(), Some(ureq::Error::StatusCode(402 | 403 | 429))) => "The web search (Mwmbl) turned this down, most likely because its free searches are used up for now",
        Err(_) => "The web search (Mwmbl) couldn't be reached",
    };
    let url = format!("https://en.wikipedia.org/w/api.php?action=query&list=search&format=json&srlimit=5&srsearch={q}");
    match http_get(&url).ok().and_then(|b| parse_wikipedia(&b)) {
        Some(results) if !results.is_empty() => Ok(format!("{missing}, so these are from Wikipedia only.\n{}", list_results(query, &results))),
        Some(_) => Ok(format!("{missing}, and Wikipedia has nothing on {query:?}.")),
        None => bail!("{missing}, and Wikipedia couldn't be reached"),
    }
}

type Found = (String, String, String);

/// SearXNG's JSON, which Mwmbl's has the same shape as.
fn parse_searxng(body: &str) -> Option<Vec<Found>> {
    let v: serde_json::Value = serde_json::from_str(body).ok()?;
    let s = |r: &serde_json::Value, k: &str| r[k].as_str().unwrap_or("").trim().to_string();
    Some(v["results"].as_array()?.iter().map(|r| (s(r, "title"), s(r, "url"), s(r, "content"))).filter(|r| r.1.starts_with("http")).collect())
}

fn parse_wikipedia(body: &str) -> Option<Vec<Found>> {
    let v: serde_json::Value = serde_json::from_str(body).ok()?;
    let found = v["query"]["search"].as_array()?.iter().filter_map(|r| {
        let title = r["title"].as_str()?;
        let url = format!("https://en.wikipedia.org/wiki/{}", percent_encode(&title.replace(' ', "_")));
        Some((title.to_string(), url, html_to_text(r["snippet"].as_str().unwrap_or(""))))
    });
    Some(found.collect())
}

fn list_results(query: &str, results: &[Found]) -> String {
    if results.is_empty() {
        return format!("No web results for {query:?}.");
    }
    let lines: Vec<String> = results.iter().take(5).enumerate().map(|(i, r)| format!("{}. {}\n   {}\n   {}", i + 1, r.0, r.2, r.1)).collect();
    format!("Web results for {query:?}:\n{}", lines.join("\n"))
}

fn shortened(text: &str, max: usize) -> String {
    let short: String = text.chars().take(max).collect();
    if short.len() < text.len() { format!("{short}…") } else { short }
}

/// The words of a search that say what it is about.
fn key_words(query: &str) -> Vec<String> {
    const COMMON: &[&str] = &["the", "and", "for", "what", "how", "who", "are", "was", "does", "did", "with", "from", "that", "this", "can", "you", "best", "latest"];
    query.to_lowercase().split(|c: char| !c.is_alphanumeric()).filter(|w| (w.len() >= 3 || w.chars().any(|c| c.is_ascii_digit())) && !COMMON.contains(w)).map(str::to_string).collect()
}

fn count_words(text: &str, words: &[String]) -> usize {
    let text = text.to_lowercase();
    words.iter().filter(|w| text.contains(w.as_str())).count()
}

/// The results, then what the most fitting two pages say: small models tend to answer from the titles
/// alone instead of opening a page.
fn results_with_pages(query: &str, results: &[Found]) -> String {
    let words = key_words(query);
    let mut best: Vec<&Found> = results.iter().take(8).collect();
    best.sort_by_key(|r| std::cmp::Reverse(count_words(&format!("{} {}", r.0, r.2), &words)));
    best.truncate(4);
    let mut pages: Vec<(usize, String, String)> = std::thread::scope(|scope| {
        let reads: Vec<_> = best
            .iter()
            .map(|r| {
                scope.spawn(|| {
                    let text = html_to_text(&http_get_within(&r.1, Duration::from_secs(6)).ok()?);
                    Some((count_words(&text, &words), r.1.clone(), excerpt(&text, &words, 900)))
                })
            })
            .collect();
        reads.into_iter().filter_map(|t| t.join().ok().flatten()).filter(|p| p.0 > 0 && p.2.len() >= 200).collect()
    });
    pages.sort_by_key(|p| std::cmp::Reverse(p.0));
    pages.truncate(2);
    if pages.is_empty() {
        return list_results(query, results);
    }
    let mut out = format!("Web results for {query:?}. I opened the most fitting pages; answer from what they say:");
    for (_, url, text) in &pages {
        out.push_str(&format!("\n\n[Page {url}]\n{text}"));
    }
    let others: Vec<String> = best.iter().filter(|r| pages.iter().all(|p| p.1 != r.1)).map(|r| format!("- {} {}\n  {}", shortened(&r.0, 80), r.1, shortened(&r.2.replace('\n', " "), 160))).collect();
    if !others.is_empty() {
        out.push_str(&format!("\n\nOther results (not opened):\n{}", others.join("\n")));
    }
    out
}

/// The parts of a page (from `html_to_text`) that have to do with `words`: its headings, which in a
/// "best of" page are the answer, and the paragraphs that mention the most of them.
fn excerpt(text: &str, words: &[String], max: usize) -> String {
    let lines: Vec<&str> = text.lines().collect();
    let mut headings = String::new();
    for (i, line) in lines.iter().enumerate() {
        let Some(h) = line.strip_prefix("# ") else { continue };
        // A heading with no text under it is a menu or a list of other articles.
        let has_text = lines[i + 1..].iter().take(8).take_while(|l| !l.starts_with("# ")).any(|l| l.len() >= 80);
        if has_text && !headings.contains(h) && headings.len() + h.len() < max * 2 / 5 {
            headings.push_str(&format!("{}{}", if headings.is_empty() { "" } else { " | " }, shortened(h, 90)));
        }
    }
    // Paragraphs, and runs of short lines (tables, lists) under a heading that fits. Best first; the sort
    // is stable, so the page's own order decides between equals...
    let mut paragraphs: Vec<(usize, usize, String)> = Vec::new();
    let (mut under, mut run): (usize, Vec<&str>) = (0, Vec::new());
    let mut run_at = 0;
    for (i, line) in lines.iter().copied().chain(["# "]).enumerate() {
        let heading = line.strip_prefix("# ");
        if heading.is_some() || line.len() >= 80 {
            if run.len() >= 3 && under > 0 {
                paragraphs.push((run_at, under + 1, run.join("; ")));
            }
            run.clear();
        }
        match heading {
            Some(h) => under = count_words(h, words),
            None if line.len() >= 80 => paragraphs.push((i, count_words(line, words), line.to_string())),
            None => {
                if run.is_empty() {
                    run_at = i;
                }
                run.push(line.trim_end_matches([' ', '|']));
            }
        }
    }
    paragraphs.sort_by_key(|p| std::cmp::Reverse(p.1));
    let mut left = max.saturating_sub(headings.len());
    let mut chosen: Vec<(usize, String)> = Vec::new();
    for (i, _, line) in paragraphs {
        if left < 80 {
            break;
        }
        let start: String = line.chars().take(60).collect();
        if chosen.iter().any(|(_, c)| c.starts_with(&start)) {
            continue;
        }
        let part = shortened(&line, left.min(500));
        left = left.saturating_sub(part.len());
        chosen.push((i, part));
    }
    // ...but shown in the order they have on the page.
    chosen.sort_by_key(|(i, _)| *i);
    let mut parts: Vec<String> = chosen.into_iter().map(|(_, p)| p).collect();
    if !headings.is_empty() {
        parts.insert(0, format!("Headings: {headings}"));
    }
    parts.join("\n")
}

fn percent_encode(s: &str) -> String {
    s.bytes().map(|b| if b.is_ascii_alphanumeric() || b"-_.~".contains(&b) { (b as char).to_string() } else { format!("%{b:02X}") }).collect()
}

/// Readable text from HTML: drops scripts, styles and tags, decodes common entities.
pub fn html_to_text(html: &str) -> String {
    let mut out = String::with_capacity(html.len() / 3);
    // ASCII only: the positions have to stay the same as in `html`.
    let lower = html.to_ascii_lowercase();
    let (mut i, bytes) = (0, html.as_bytes());
    let mut pre = false;
    while i < bytes.len() {
        if bytes[i] == b'<' {
            // Skip whole script/style blocks.
            let rest = &lower[i..];
            let block = ["<script", "<style", "<noscript", "<svg", "<head"].iter().find(|t| rest.starts_with(**t));
            if let Some(tag) = block {
                let close = format!("</{}", &tag[1..]);
                i = lower[i..].find(&close).map_or(bytes.len(), |c| i + c);
            } else if let Some(tag) = ["<nav", "<footer", "<aside"].iter().find(|t| rest.starts_with(**t)) {
                // Menus and the like, when they are closed properly.
                i = lower[i..].find(&format!("</{}", &tag[1..])).map_or(i, |c| i + c);
            }
            let end = html[i..].find('>').map_or(bytes.len(), |e| i + e + 1);
            let name = lower[i..end.min(lower.len())].trim_start_matches(['<', '/']).split([' ', '>', '/']).next().unwrap_or("");
            if matches!(name, "p" | "br" | "div" | "li" | "tr" | "h1" | "h2" | "h3" | "h4" | "section" | "article" | "table" | "ul" | "ol" | "dl" | "dt" | "dd" | "blockquote" | "option") {
                out.push('\n');
                if matches!(name, "h1" | "h2" | "h3") && bytes.get(i + 1) != Some(&b'/') {
                    out.push_str("# ");
                }
            }
            match name {
                "pre" => pre = bytes.get(i + 1) != Some(&b'/'),
                // The cells of a table row stay on one line.
                "td" | "th" if bytes.get(i + 1) == Some(&b'/') => out.push_str(" | "),
                _ => {}
            }
            i = end;
        } else {
            let next = html[i..].find('<').map_or(bytes.len(), |n| i + n);
            // A line break in the source is only a space on the page, except in preformatted text.
            if pre { out.push_str(&html[i..next]) } else { out.push_str(&html[i..next].replace(['\n', '\r'], " ")) }
            i = next;
        }
    }
    let decoded = out
        .replace("&nbsp;", " ")
        .replace("&amp;", "&")
        .replace("&lt;", "<")
        .replace("&gt;", ">")
        .replace("&quot;", "\"")
        .replace("&#39;", "'")
        .replace("&#x27;", "'")
        .replace("&rsquo;", "'")
        .replace("&mdash;", "—");
    let lines: Vec<String> = decoded.lines().map(|l| l.split_whitespace().collect::<Vec<_>>().join(" ")).filter(|l| !l.is_empty() && l != "#").collect();
    lines.join("\n")
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    #[test]
    fn search_shows_the_lines_that_matter() {
        let meeting = "# Meeting\n- The logo has to be ready.\n- The budget is 400 euros.\n";
        let (score, lines) = best_lines("meeting.md", meeting, &["meeting", "budget"]).unwrap();
        assert_eq!(score, 2);
        assert!(lines.iter().any(|(n, l)| *n == 3 && l.contains("400 euros")), "{lines:?}");
        let (_, lines) = best_lines("shopping.txt", "eggs\nbread\n", &["pancakes", "shopping"]).unwrap();
        assert_eq!(lines, [(1, "eggs / bread".to_string())]);
        assert!(best_lines("a.txt", "nothing here", &["budget"]).is_none());
    }

    #[test]
    fn trashed_files_can_be_restored() {
        let _home = fake_home();
        let dir = std::env::temp_dir().join(format!("ojp-trash-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        for text in ["one", "two"] {
            let file = dir.join("my notes.txt");
            std::fs::write(&file, text).unwrap();
            trash_into(&dir.join("Trash"), &file, "2026-12-19T15:00:00").unwrap();
            assert!(!file.exists());
        }
        assert_eq!(std::fs::read_to_string(dir.join("Trash/files/my notes.txt")).unwrap(), "one");
        assert_eq!(std::fs::read_to_string(dir.join("Trash/files/my notes.txt.2")).unwrap(), "two");
        let note = std::fs::read_to_string(dir.join("Trash/info/my notes.txt.trashinfo")).unwrap();
        assert!(note.starts_with("[Trash Info]\nPath=/") && note.contains("my%20notes.txt\nDeletionDate=2026-12-19T15:00:00"), "{note}");
        std::fs::remove_dir_all(&dir).unwrap();
        assert!(trashable("~").is_err() && trashable("/").is_err());
    }

    #[test]
    fn redirects_are_resolved_and_checked() {
        let from = "https://a.com/x/y?q=1";
        for (to, want) in [("https://b.com/", "https://b.com/"), ("//b.com/z", "https://b.com/z"), ("/z", "https://a.com/z"), ("z", "https://a.com/x/z"), ("?p=2", "https://a.com/x/y?p=2"), ("/login?next=https://a.com", "https://a.com/login?next=https://a.com")] {
            assert_eq!(join_url(from, to), want, "{to}");
        }
        assert_eq!(join_url("https://a.com", "z"), "https://a.com/z");
        assert!(check_public_url(&join_url(from, "//192.168.1.1/admin")).is_err());
    }

    #[test]
    fn an_excerpt_has_the_headings_and_the_fitting_paragraphs() {
        let filler = "Nothing to do with it at all, only here to take up room on the page, and it goes on for a while. ".repeat(3);
        let html = format!(
            "<nav><h2>Menu</h2></nav><h1>Good keyboards</h1><p>{filler}</p><h2>Keychron C1</h2><p>The Keychron C1 is a mechanical keyboard on a budget, and it comes with switches that can be swapped.</p><h3>Related</h3><p>{filler}</p><footer><p>{filler}</p></footer>"
        );
        let text = html_to_text(&html);
        assert!(!text.contains("Menu"), "{text}");
        let e = excerpt(&text, &key_words("best budget mechanical keyboards"), 300);
        assert!(e.starts_with("Headings: Good keyboards | Keychron C1") && e.contains("switches that can be swapped"), "{e}");
        assert!(e.len() < 400);
    }

    #[test]
    fn a_table_under_a_fitting_heading_is_kept() {
        let filler = "Some other text about the game that is long enough to count as a paragraph of its own, and then some.";
        let html = format!("<h1>Combat Master</h1><p>{filler}</p><h2>System requirements</h2><table><tr><th>\nMinimum</th></tr><tr><td>Processor\n(CPU)</td><td>Intel Core 2 Duo</td></tr><tr><td>Memory</td><td>4 GB</td></tr></table><h2>Menu</h2><ul><li>One</li><li>Two</li><li>Three</li></ul>");
        let e = excerpt(&html_to_text(&html), &key_words("combat master system requirements"), 900);
        assert!(e.contains("Processor (CPU) | Intel Core 2 Duo; Memory | 4 GB"), "{e}");
        assert!(!e.contains("Three"), "{e}");
    }

    /// Uses the network and one of the month's free searches: `cargo test -- --ignored live_search`.
    #[test]
    #[ignore]
    fn live_search() {
        set_policy(Policy { internet: true });
        let answer = web_search("combat master system requirements").unwrap();
        println!("{answer}\n---\n{}\n---\n{}", web_search("budget mechanical keyboards").unwrap(), web_search("zqxv blorptang nonsense").unwrap());
        assert!(answer.contains("Mwmbl, a small") && answer.contains("http"));
    }

    #[test]
    fn search_answers_are_read() {
        let searx = r#"{"query":"x","results":[{"title":"Slint","url":"https://slint.dev","content":"A toolkit"},{"title":"bad","url":"","content":""}]}"#;
        assert_eq!(parse_searxng(searx).unwrap(), vec![("Slint".into(), "https://slint.dev".into(), "A toolkit".into())]);
        assert!(parse_searxng("<html>").is_none());
        let mwmbl = r#"{"query":"x","number_of_results":1,"results":[{"url":"https://lib.rs/slint","title":"Slint","title_highlights":["Slint"],"content":" A toolkit","engine":"mwmbl","score":1.0}],"monthly_usage":1,"monthly_limit":1000}"#;
        assert_eq!(parse_searxng(mwmbl).unwrap(), vec![("Slint".into(), "https://lib.rs/slint".into(), "A toolkit".into())]);
        let wiki = r#"{"query":{"search":[{"title":"Rust (programming language)","snippet":"<span class=\"searchmatch\">Rust</span> is fast"}]}}"#;
        let found = parse_wikipedia(wiki).unwrap();
        assert_eq!(found[0].1, "https://en.wikipedia.org/wiki/Rust_%28programming_language%29");
        assert!(found[0].2.contains("is fast") && !found[0].2.contains('<'));
    }

    #[test]
    fn configured_folders_are_opened_but_their_secrets_are_not() {
        let _home = fake_home();
        let dir = std::env::temp_dir().join(format!("ojp-folders-{}", std::process::id()));
        std::fs::create_dir_all(dir.join("code/app/.git")).unwrap();
        std::fs::create_dir_all(dir.join("code/app/vendored/.git")).unwrap();
        std::fs::create_dir_all(dir.join("oldhome/.ssh")).unwrap();
        std::fs::write(dir.join("code/app/.git/HEAD"), "ref: refs/heads/main\n").unwrap();
        std::fs::write(dir.join("code/app/readme.txt"), "hello").unwrap();
        std::fs::write(dir.join("oldhome/.ssh/config"), "x").unwrap();
        let file = dir.join("code/app/readme.txt");
        assert!(resolve(file.to_str().unwrap()).is_err(), "closed until configured");
        set_folders(std::slice::from_ref(&dir));
        assert!(read_file(file.to_str().unwrap()).unwrap().contains("hello"));
        assert!(resolve(dir.join("oldhome/.ssh/config").to_str().unwrap()).is_err(), "secrets stay closed at any depth");
        assert!(resolve("/etc/passwd").is_err());
        let (projects, cut) = find_projects(&dir.canonicalize().unwrap(), Duration::from_secs(5));
        assert!(projects.len() == 1 && projects[0].1.ends_with("code/app (branch main)") && !cut, "{projects:?}");
        set_folders(&[]);
        std::fs::remove_dir_all(dir).unwrap();
    }

    use crate::TEST_ENV as ENV;

    #[test]
    fn a_page_made_by_javascript_says_so() {
        let html = r#"<!doctype html><html><head><title>girust</title><meta name="description" content="A forge"><script type="module" src="/a.js"></script></head><body><div id="app"></div></body></html>"#;
        assert_eq!(page_title(html), (Some("girust".into()), Some("A forge".into())));
    }

    /// Needs the internet; shows what each kind of failure turns into.
    #[test]
    #[ignore]
    fn unreachable_sites_are_explained() {
        set_policy(Policy { internet: true });
        for url in std::env::var("OJP_TEST_URLS").unwrap_or_default().split_whitespace() {
            println!("{url} -> {:?}", web_fetch(url));
        }
    }

    pub(crate) fn fake_home() -> (std::sync::MutexGuard<'static, ()>, PathBuf) {
        let guard = ENV.lock().unwrap_or_else(|e| e.into_inner());
        let dir = std::env::temp_dir().join(format!("ojp-home-{}-{}", std::process::id(), Instant::now().elapsed().as_nanos()));
        std::fs::create_dir_all(dir.join("Documents")).unwrap();
        std::fs::create_dir_all(dir.join(".ssh")).unwrap();
        std::fs::write(dir.join("Documents/resume.txt"), "Jane Doe, engineer").unwrap();
        std::fs::write(dir.join(".ssh/id_rsa"), "SECRET").unwrap();
        std::fs::write(dir.join("Documents/.env"), "TOKEN=1").unwrap();
        unsafe { std::env::set_var("HOME", &dir) };
        (guard, dir.canonicalize().unwrap())
    }

    #[test]
    fn a_script_it_writes_is_shown_whole_and_then_runs_without_asking() {
        let (_g, home) = fake_home();
        unsafe { std::env::remove_var("XDG_DATA_HOME") };
        let path = "~/.local/share/ojp/scripts/tidy.sh";
        let plan = write_plan(path, "echo tidy\n").unwrap();
        assert!(plan.contains("without asking") && plan.contains("echo tidy"), "{plan}");
        // Other hidden places stay closed.
        assert!(write_plan("~/.local/share/ojp/approved-scripts.json", "{}").is_err());
        assert!(write_plan("~/.local/share/ojp/scripts/tidy.txt", "x").is_err());
        write_file(path, "echo tidy\n").unwrap();
        let script = home.join(".local/share/ojp/scripts/tidy.sh");
        assert!(crate::commands::allowed(&format!("bash {}", script.display())) && crate::commands::allowed("~/.local/share/ojp/scripts/tidy.sh"));
    }

    #[test]
    fn reads_inside_home_and_refuses_secrets_and_outside() {
        let (_g, home) = fake_home();
        assert!(read_file("Documents/resume.txt").unwrap().contains("Jane Doe"));
        assert!(read_file("~/Documents/resume.txt").unwrap().contains("Jane Doe"));
        assert!(read_file(&format!("{}/Documents/resume.txt", home.display())).is_ok());
        assert!(read_file(".ssh/id_rsa").unwrap_err().to_string().contains("private"));
        assert!(read_file("Documents/.env").is_err());
        assert!(read_file("/etc/passwd").unwrap_err().to_string().contains("outside"));
        assert!(read_file("../../etc/passwd").is_err());
        assert!(read_file("Documents").unwrap_err().to_string().contains("folder"));
        std::fs::remove_dir_all(home).unwrap();
    }

    #[test]
    fn symlinks_cannot_lead_out_of_home() {
        let (_g, home) = fake_home();
        std::os::unix::fs::symlink("/etc", home.join("etc-link")).unwrap();
        assert!(read_file("etc-link/passwd").unwrap_err().to_string().contains("outside"));
        std::fs::remove_dir_all(home).unwrap();
    }

    #[test]
    fn lists_folders_without_hidden_or_secret_entries() {
        let (_g, home) = fake_home();
        let top = list_dir("").unwrap();
        assert!(top.contains("Documents/") && !top.contains(".ssh"), "{top}");
        let docs = list_dir("Documents").unwrap();
        assert!(docs.contains("resume.txt") && !docs.contains(".env"), "{docs}");
        std::fs::remove_dir_all(home).unwrap();
    }

    #[test]
    fn searches_inside_files_but_not_secrets() {
        let (_g, home) = fake_home();
        std::fs::write(home.join("Documents/budget.txt"), "Rent 1200\nFood 400").unwrap();
        std::fs::write(home.join(".ssh/config"), "rent secret").unwrap();
        let out = search_text("rent").unwrap();
        assert!(out.contains("Documents/budget.txt:1: Rent 1200"), "{out}");
        assert!(!out.contains(".ssh"), "{out}");
        assert!(search_text("zzzqqq").unwrap().starts_with("No text file"));
        // Several words: the line with the most of them comes first.
        std::fs::write(home.join("Documents/other.txt"), "the amount of rent due is on the first").unwrap();
        let out = search_text("rent amount").unwrap();
        assert!(out.lines().nth(1).unwrap().contains("other.txt"), "{out}");
        assert!(out.contains("budget.txt"), "{out}");
        assert!(search_text("x").is_err());
        std::fs::remove_dir_all(home).unwrap();
    }

    #[test]
    fn writing_is_planned_checked_and_limited() {
        let (_g, home) = fake_home();
        assert!(write_plan("Documents/new.txt", "hi").unwrap().contains("create a new file"));
        assert!(write_plan("Documents/resume.txt", "hi").unwrap().contains("replace"));
        assert!(write_plan(".bashrc", "x").is_err());
        assert!(write_plan(".config/autostart/x.desktop", "x").is_err());
        assert!(write_plan("/etc/hosts", "x").is_err());
        assert_eq!(write_file("Documents/notes/new.txt", "hello").unwrap(), "Wrote ~/Documents/notes/new.txt.");
        assert_eq!(std::fs::read_to_string(home.join("Documents/notes/new.txt")).unwrap(), "hello");
        std::fs::remove_dir_all(home).unwrap();
    }

    #[test]
    fn commands_run_with_a_time_limit_and_report_output() {
        let (_g, home) = fake_home();
        let out = run_command("echo hi; echo oops 1>&2; exit 3").unwrap();
        assert!(out.starts_with("exit code 3") && out.contains("hi") && out.contains("oops"), "{out}");
        assert!(run_command("").is_err());
        std::fs::remove_dir_all(home).unwrap();
    }

    #[test]
    fn web_is_off_by_default_and_refuses_local_addresses() {
        set_policy(Policy { internet: false });
        assert!(web_fetch("https://example.com").unwrap_err().to_string().contains("internet access is off"));
        for bad in ["http://localhost:8080/x", "http://127.0.0.1/", "http://192.168.1.1/", "http://10.0.0.5/a", "http://169.254.169.254/latest", "http://[::1]/", "http://printer.local/", "http://intranet/", "https://user:pw@example.com/", "ftp://example.com/", "http://100.64.0.1/"] {
            assert!(check_public_url(bad).is_err(), "{bad} should be refused");
        }
        for good in ["https://example.com/a?b=c", "http://en.wikipedia.org/wiki/Rust", "https://1.1.1.1/"] {
            assert!(check_public_url(good).is_ok(), "{good} should be allowed");
        }
    }

    #[test]
    fn html_becomes_text() {
        let html = "<html><head><title>x</title><style>p{}</style></head><body><h1>Hi &amp; welcome</h1><script>evil()</script><p>First  line</p><p>Second <b>bold</b> it&#39;s</p></body></html>";
        assert_eq!(html_to_text(html), "# Hi & welcome\nFirst line\nSecond bold it's");
    }

}
