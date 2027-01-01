//! Terminal commands as the assistant's hands: ojpd runs them itself, so nothing uses the user's mouse or
//! keyboard and no compositor support is needed.
//!
//! Two kinds. [`check`] is for looking: it runs without asking, in a systemd service of its own where the
//! kernel refuses to write files, use the network, signal other programs or reach the desktop, whatever the
//! command says. [`run`] is for changing things: the user has seen the exact command and said yes, or
//! it is one they allowed for good ([`allowed`]: `[tools] allow` in the config, and scripts of the
//! assistant's own that they saw and agreed to when it wrote them, unchanged since).

use std::io::Read;
use std::process::{Command, Stdio};
use std::path::{Path, PathBuf};
use std::sync::{OnceLock, RwLock};
use std::time::{Duration, Instant};

use anyhow::{Context, Result, bail};

const CHECK_SECONDS: u64 = 20;
const RUN_SECONDS: u64 = 120;
/// Most output kept from the start, in bytes, and from the end; what is between is counted and dropped.
const KEPT: usize = 100_000;
const KEPT_END: usize = 8_000;

/// What the read-only service may not do. The network namespace is empty, and without Unix sockets there is
/// no way to ask another program (D-Bus, Docker, an agent) to do the changing.
const LOCKS: &[&str] = &[
    "ProtectSystem=strict",
    "ProtectHome=read-only",
    "PrivateTmp=yes",
    "PrivateNetwork=yes",
    "PrivateUsers=yes",
    "PrivateDevices=yes",
    "PrivateIPC=yes",
    "NoNewPrivileges=yes",
    "ProtectControlGroups=yes",
    "ProtectKernelTunables=yes",
    "RestrictAddressFamilies=AF_INET",
    "InaccessiblePaths=/run",
    "SystemCallFilter=~kill tkill tgkill pidfd_send_signal pidfd_open ptrace process_vm_writev @mount",
    "SystemCallErrorNumber=EPERM",
    "MemoryMax=1G",
    "TasksMax=200",
];

/// Lookups that have to ask a running service, which the locked one can't. Only exactly these.
const ASKS_A_SERVICE: &[&str] = &[
    "wpctl status",
    "nmcli",
    "nmcli device",
    "nmcli device status",
    "nmcli device wifi list",
    "nmcli radio",
    "powerprofilesctl",
    "powerprofilesctl get",
    "powerprofilesctl list",
    "bluetoothctl devices",
    "bluetoothctl show",
    "kscreen-doctor -o",
    "systemctl --failed",
    "systemctl --user --failed",
    "systemctl list-units --type=service",
    "systemctl --user list-units --type=service",
    "systemctl list-timers",
    "systemctl --user list-timers",
    "loginctl list-sessions",
    "flatpak list",
];

/// Programs that only show things. A `run_command` made of nothing else needs no yes: it goes to the
/// read-only service, which would stop it if this list were wrong.
const LOOKERS: &[&str] = &[
    "ls", "cat", "head", "tail", "wc", "grep", "rg", "fd", "du", "df", "free", "ps", "uptime", "uname", "lscpu", "lsblk", "lspci", "lsusb", "file", "stat", "date", "whoami", "id", "pwd", "which",
    "sort", "uniq", "cut", "tr", "tree", "sensors", "nproc", "hostname", "findmnt", "lsmod", "ffprobe", "mediainfo", "pdfinfo",
    "md5sum", "sha256sum",
];

/// Is `command` one that only looks at things, going by its words?
pub fn is_lookup(command: &str) -> bool {
    let command = command.trim();
    if asks_a_service(command) {
        return true;
    }
    if command.is_empty() || command.contains(['>', '<', '`', '\n']) || command.contains("$(") {
        return false;
    }
    command.split(['|', ';', '&']).map(str::trim).filter(|piece| !piece.is_empty()).all(|piece| piece.split_whitespace().next().is_some_and(|first| LOOKERS.contains(&first)))
}

fn asks_a_service(command: &str) -> bool {
    let command = command.trim();
    if ASKS_A_SERVICE.contains(&command) {
        return true;
    }
    let mut words = command.split_whitespace().peekable();
    if words.next() != Some("systemctl") {
        return false;
    }
    words.next_if_eq(&"--user");
    let asks = matches!(words.next(), Some("status" | "is-active" | "is-enabled" | "is-failed"));
    let names: Vec<&str> = words.collect();
    asks && !names.is_empty() && names.iter().all(|n| !n.starts_with('-') && n.chars().all(|c| c.is_ascii_alphanumeric() || "@._-".contains(c)))
}

/// Why this command can't be run at all, if so.
pub fn refusal(command: &str) -> Option<String> {
    let words = command.split(|c: char| c.is_whitespace() || "|;&()`".contains(c));
    words.into_iter().any(|w| matches!(w.rsplit('/').next(), Some("sudo" | "su" | "doas" | "pkexec" | "run0"))).then(|| {
        format!("this needs the administrator password, which I don't have and shouldn't get. Tell the user to run it themselves in a terminal: {}", command.trim())
    })
}

/// What a lookup printed, when it worked and printed something; run like [`check`], where nothing can be changed.
pub fn output_of(command: &str) -> Option<String> {
    if !locked_service_works() {
        return None;
    }
    let done = finish(locked(command).ok()?, CHECK_SECONDS, None).ok()?;
    (done.code == Some(0) && !done.late && !done.out.trim().is_empty()).then(|| done.out)
}

/// Look something up. Nothing the command does can change the computer or leave it.
pub fn check(command: &str) -> Result<String> {
    let command = command.trim();
    if command.is_empty() {
        bail!("no command to run");
    }
    // Only the lookup itself runs unlocked; what its output is piped through ("| grep wifi") does not.
    let (first, rest) = command.split_once('|').unwrap_or((command, ""));
    if asks_a_service(first) && !rest.starts_with('|') {
        let mut c = Command::new("sh");
        c.arg("-c").arg(first).env("PAGER", "cat").env("SYSTEMD_PAGER", "cat");
        let done = finish(c, CHECK_SECONDS, None)?;
        // 4: no such service. "ssh" is "sshd" on some systems, and "inactive" would be taken for an answer.
        if first.starts_with("systemctl") && done.code == Some(4) {
            return Ok(similar_services(first));
        }
        if rest.trim().is_empty() {
            return report(done, CHECK_SECONDS);
        }
        return report(finish(locked(rest)?, CHECK_SECONDS, Some(done.out))?, CHECK_SECONDS);
    }
    if !locked_service_works() {
        bail!("looking things up with commands needs systemd on this computer; use run_command, which asks the user");
    }
    let done = finish(locked(command)?, CHECK_SECONDS, None)?;
    let failed = done.code != Some(0);
    let stopped = ["Read-only file system", "Operation not permitted", "Permission denied", "not supported by protocol", "ailed to connect", "etwork is unreachable", "ould not resolve", "not been booted with systemd"].iter().any(|s| done.err.contains(s));
    let offline = ["not supported by protocol", "ailed to connect", "etwork is unreachable", "ould not resolve", "no servers could be reached", "communications error", "Temporary failure in name resolution", "connection timed out; no servers"]
        .iter()
        .any(|s| done.err.contains(s) || done.out.contains(s));
    let mut text = report(done, CHECK_SECONDS)?;
    if failed && offline {
        text += "\n[This is NOT a problem with the user's internet: check_command has no network on purpose. For web sites use site_info (DNS, hosting, HTTPS certificate, server, domain owner), web_fetch (a page, with its links and social media) or web_search.]";
    } else if failed && stopped {
        text += "\n[check_command only looks: it can't change anything, use the internet or reach private folders. If this has to change something, use run_command. For services, `systemctl status NAME` works here on its own.]";
    }
    Ok(text)
}

/// What to say when systemd has no service by the name in this `systemctl` command.
fn similar_services(command: &str) -> String {
    let user = command.contains("--user");
    let name = command.split_whitespace().last().unwrap_or_default().trim_end_matches(".service");
    let mut found = Vec::new();
    for scope in [user, !user] {
        let mut c = Command::new("systemctl");
        if scope {
            c.arg("--user");
        }
        c.args(["list-units", "--type=service", "--all", "--no-legend", "--plain", "--no-pager", &format!("*{name}*")]);
        for line in finish(c, CHECK_SECONDS, None).map(|d| d.out).unwrap_or_default().lines().take(6) {
            let mut words = line.split_whitespace();
            if let (Some(unit), Some(_), Some(active), Some(sub)) = (words.next(), words.next(), words.next(), words.next()) {
                found.push(format!("{unit}: {active} ({sub})"));
            }
        }
    }
    if found.is_empty() {
        format!("There is no service called {name:?} on this computer, nor one with a similar name.")
    } else {
        format!("There is no service called exactly {name:?}. These have it in their name:\n{}", found.join("\n"))
    }
}

/// Run a command the user said yes to, in a service of its own: everything it started ends with it, and it
/// gives way to whatever the user is doing.
pub fn run(command: &str) -> Result<String> {
    let command = command.trim();
    if command.is_empty() {
        bail!("no command to run");
    }
    if let Some(why) = refusal(command) {
        bail!(why);
    }
    let home = crate::tools_ext::home()?;
    let mut c;
    if locked_service_works() {
        c = service(RUN_SECONDS)?;
        c.args(["-p", "Nice=5", "--", "sh", "-c", command]);
    } else {
        c = Command::new("sh");
        c.arg("-c").arg(command);
    }
    c.current_dir(home);
    report(finish(c, RUN_SECONDS, None)?, RUN_SECONDS)
}

/// A systemd service that runs what is added to it, and passes its output through.
fn service(seconds: u64) -> Result<Command> {
    let home = crate::tools_ext::home()?;
    let mut c = Command::new("systemd-run");
    c.args(["--user", "--pipe", "--wait", "--collect", "--quiet", "--expand-environment=no"]);
    c.arg(format!("--working-directory={}", home.display())).arg(format!("--setenv=HOME={}", home.display()));
    c.args(["-p", &format!("RuntimeMaxSec={seconds}")]);
    Ok(c)
}

fn locked(command: &str) -> Result<Command> {
    let home = crate::tools_ext::home()?;
    let mut c = service(CHECK_SECONDS)?;
    for lock in LOCKS {
        c.args(["-p", lock]);
    }
    // Its /tmp is an empty one of its own; a home folder in there (tests) is put back.
    if home.starts_with("/tmp") {
        c.args(["-p", &format!("BindReadOnlyPaths={}", home.display())]);
    }
    for secret in crate::tools_ext::SECRET_PATHS {
        c.args(["-p", &format!("InaccessiblePaths=-{}", home.join(secret).display())]);
    }
    c.args(["-p", "CPUSchedulingPolicy=idle", "-p", "Nice=10", "--", "sh", "-c", command]);
    Ok(c)
}

/// Can this computer run the locked service? Remembered once it did.
fn locked_service_works() -> bool {
    static WORKS: OnceLock<()> = OnceLock::new();
    if WORKS.get().is_some() {
        return true;
    }
    let ok = cfg!(target_os = "linux") && !cfg!(target_os = "android") && locked("true").and_then(|c| finish(c, 5, None)).is_ok_and(|d| d.code == Some(0));
    if ok {
        let _ = WORKS.set(());
    }
    ok
}

struct Done {
    out: String,
    /// Lines of `out` in all, also those not kept.
    lines: usize,
    err: String,
    code: Option<i32>,
    late: bool,
}

/// Run it to the end, or for `seconds`, with `input` as what it reads.
fn finish(mut command: Command, seconds: u64, input: Option<String>) -> Result<Done> {
    let mut child = command.stdin(if input.is_some() { Stdio::piped() } else { Stdio::null() }).stdout(Stdio::piped()).stderr(Stdio::piped()).spawn().context("couldn't start the command")?;
    if let (Some(input), Some(mut pipe)) = (input, child.stdin.take()) {
        std::thread::spawn(move || std::io::Write::write_all(&mut pipe, input.as_bytes()));
    }
    let (send, got) = std::sync::mpsc::channel();
    // Read while it runs: a full pipe would stop it.
    let read = |pipe: Option<Box<dyn Read + Send>>, which: usize| {
        let send = send.clone();
        std::thread::spawn(move || {
            let (mut kept, mut end, mut lines, mut last) = (Vec::new(), Vec::new(), 0usize, b'\n');
            let mut chunk = [0u8; 8192];
            if let Some(mut pipe) = pipe {
                while let Ok(n) = pipe.read(&mut chunk) {
                    if n == 0 {
                        break;
                    }
                    let new = &chunk[..n];
                    lines += new.iter().filter(|b| **b == b'\n').count();
                    last = new[n - 1];
                    let fits = n.min(KEPT.saturating_sub(kept.len()));
                    kept.extend_from_slice(&new[..fits]);
                    end.extend_from_slice(&new[fits..]);
                    let over = end.len().saturating_sub(KEPT_END);
                    end.drain(..over);
                }
            }
            kept.append(&mut end);
            let _ = send.send((which, String::from_utf8_lossy(&kept).into_owned(), lines + usize::from(last != b'\n')));
        });
    };
    read(child.stdout.take().map(|p| Box::new(p) as _), 0);
    read(child.stderr.take().map(|p| Box::new(p) as _), 1);
    let start = Instant::now();
    let limit = Duration::from_secs(seconds);
    let status = loop {
        if let Some(status) = child.try_wait()? {
            break Some(status);
        }
        // systemd ends the service at its limit; this is for when it doesn't, or there is none.
        if start.elapsed() > limit + Duration::from_secs(3) {
            let _ = child.kill();
            let _ = child.wait();
            break None;
        }
        std::thread::sleep(Duration::from_millis(10));
    };
    let late = status.is_none() || start.elapsed() >= limit;
    let mut texts = [String::new(), String::new()];
    let mut counts = [0, 0];
    // Something it left running may hold the pipe open: don't wait for that.
    for _ in 0..2 {
        if let Ok((which, text, lines)) = got.recv_timeout(Duration::from_secs(1)) {
            texts[which] = text;
            counts[which] = lines;
        }
    }
    let [out, err] = texts;
    Ok(Done { out, lines: counts[0], err, code: status.and_then(|s| s.code()), late })
}

fn report(done: Done, seconds: u64) -> Result<String> {
    let mut text = done.out.trim().to_string();
    if !done.err.trim().is_empty() {
        text.push_str(&format!("\n[errors] {}", crate::tools_ext::clip(done.err.trim(), 800)));
    }
    let shown = crate::tools::clip(text.trim(), 2500);
    if done.late {
        bail!("the command ran for over {seconds} seconds, so it was stopped. What it printed until then: {}", if shown.is_empty() { "nothing" } else { &shown });
    }
    let code = done.code.map_or("signal".to_string(), |c| c.to_string());
    let lines = done.lines;
    let count = if lines > 5 { format!(" ({lines} lines)") } else { String::new() };
    Ok(match (shown.is_empty(), code.as_str()) {
        (true, "0") => "exit code 0 (it worked, and printed nothing)".into(),
        _ => format!("exit code {code}{count}\n{shown}"),
    })
}

struct Recipe {
    /// Any of these in the request.
    words: &'static [&'static str],
    /// The program it needs.
    program: &'static str,
    how: &'static str,
}

/// Commands for everyday requests. Small models know Linux commands in general, but make up the ones a
/// desktop has; so the ones that fit the request and this computer are put beside it.
const RECIPES: &[Recipe] = &[
    Recipe { words: &["dark mode", "dark theme", "dark colour", "dark color"], program: "plasma-apply-colorscheme", how: "run_command `plasma-apply-colorscheme BreezeDark`" },
    Recipe { words: &["light mode", "light theme", "light colour", "light color"], program: "plasma-apply-colorscheme", how: "run_command `plasma-apply-colorscheme BreezeLight`" },
    Recipe { words: &["wallpaper", "desktop background"], program: "plasma-apply-wallpaperimage", how: "run_command `plasma-apply-wallpaperimage /full/path/picture.jpg` (find the picture with find_files first)" },
    Recipe { words: &["night light", "night color", "night colour", "blue light"], program: "plasma-apply-colorscheme", how: "run_command `busctl --user call org.kde.kglobalaccel /component/kwin org.kde.kglobalaccel.Component invokeShortcut s 'Toggle Night Color'` (turns it on or off)" },
    Recipe { words: &["lock my", "lock the screen", "lock screen", "lock this"], program: "busctl", how: "run_command `busctl --user call org.freedesktop.ScreenSaver /ScreenSaver org.freedesktop.ScreenSaver Lock`" },
    Recipe { words: &["screenshot", "screen shot", "capture the screen", "capture my screen"], program: "spectacle", how: "run_command `spectacle -b -n -f -o ~/Pictures/screenshot-$(date +%Y%m%d-%H%M%S).png`" },
    Recipe { words: &["turn off the wifi", "turn off wifi", "turn off my wifi", "turn the wifi off", "turn wifi off", "turn my wifi off", "switch off the wifi", "switch the wifi off", "disable wifi", "disable the wifi", "disable my wifi"], program: "nmcli", how: "run_command `nmcli radio wifi off`" },
    Recipe { words: &["turn on the wifi", "turn on wifi", "turn on my wifi", "turn the wifi on", "turn wifi on", "turn my wifi on", "switch on the wifi", "switch the wifi on", "enable wifi", "enable the wifi", "enable my wifi"], program: "nmcli", how: "run_command `nmcli radio wifi on`" },
    Recipe { words: &["wifi", "wi-fi"], program: "nmcli", how: "check_command `nmcli device status`; to switch it, run_command `nmcli radio wifi off` or `nmcli radio wifi on`" },
    Recipe { words: &["bluetooth"], program: "bluetoothctl", how: "check_command `bluetoothctl devices`; to switch it, run_command `bluetoothctl power off` or `bluetoothctl power on`" },
    Recipe { words: &["power profile", "power mode", "performance mode", "power saver", "power saving", "balanced mode"], program: "powerprofilesctl", how: "check_command `powerprofilesctl list`; to change it, run_command `powerprofilesctl set performance` (or balanced, power-saver)" },
    Recipe { words: &["headphones", "headset", "speakers", "audio output", "sound output", "audio device"], program: "wpctl", how: "check_command `wpctl status` shows the numbers of the outputs (sinks); to switch, run_command `wpctl set-default NUMBER`" },
    Recipe { words: &["suspend", "go to sleep", "put my computer to sleep", "put the computer to sleep", "sleep mode"], program: "systemctl", how: "run_command `systemctl suspend`" },
    Recipe { words: &["reboot", "restart my computer", "restart the computer", "restart my pc", "restart the pc"], program: "systemctl", how: "run_command `systemctl reboot`" },
    Recipe { words: &["shut down", "shutdown", "power off", "turn off my computer", "turn off the computer", "turn off my pc", "turn off the pc"], program: "systemctl", how: "run_command `systemctl poweroff`" },
    Recipe { words: &["using the most", "uses the most", "eating my", "hogging", "most memory", "most ram", "most cpu", "slow"], program: "ps", how: "check_command `ps -eo comm,%cpu,rss --sort=-rss | head -15` for memory (rss is in KB), `--sort=-%cpu` for the processor" },
    Recipe { words: &["taking up space", "taking up the most", "biggest", "largest", "disk space", "using space"], program: "du", how: "check_command `du -xh --max-depth=1 ~ 2>/dev/null | sort -rh | head -15`" },
    Recipe { words: &["usb"], program: "cat", how: "check_command `cat /sys/bus/usb/devices/*/product`" },
    Recipe { words: &["metadata", "duration", "video resolution", "codec", "frame rate", "how long is the video", "how long is that video"], program: "ffprobe", how: "check_command `ffprobe -v error -show_entries format=duration,size,bit_rate:stream=codec_type,codec_name,width,height,r_frame_rate,sample_rate,channels:format_tags -of default=noprint_wrappers=1 'PATH'` (for a video, a song or a picture)" },
    Recipe { words: &["how big", "how large", "size of"], program: "du", how: "check_command `du -sh PATH`" },
    Recipe { words: &["changed last", "last changed", "modified last", "last modified", "recently changed", "newest file", "latest file", "most recent file"], program: "find", how: "check_command `find ~ -type f -not -path '*/.*' -printf '%TF %TH:%TM  %p\\n' | sort -r | head`" },
    Recipe { words: &["rename", "move "], program: "mv", how: "run_command `mv -n 'OLD' 'NEW'` (rename or move; never trash_file for this)" },
    Recipe { words: &["installed", "package"], program: "pacman", how: "check_command `pacman -Qs NAME` (is it installed?), `pacman -Q | wc -l` (how many). Installing needs the user's password: give them the command" },
    Recipe { words: &["installed", "package"], program: "apt", how: "check_command `dpkg -l | grep -i NAME`. Installing needs the user's password: give them the command" },
];

/// The commands that fit this request on this computer, to put beside it.
pub fn hint(request: &str) -> Option<String> {
    let text = format!("{} ", request.to_lowercase().replace('\u{2019}', "'").replace("wi-fi", "wifi"));
    if wants_closed(request) && let Some(how) = closing(request) {
        return Some(format!("[Here it is running: {how}]"));
    }
    let mut found: Vec<&str> = RECIPES.iter().filter(|r| r.words.iter().any(|w| starts_a_word(&text, w)) && installed(r.program)).map(|r| r.how).collect();
    // "Turn off the wifi": that one, not also the one for anything about Wi-Fi.
    if !is_question(request) && found.len() > 1 && found[0].starts_with("run_command") && !found[0].contains(" or ") {
        found.truncate(1);
    }
    found.truncate(3);
    (!found.is_empty()).then(|| format!("[If this needs a command, here it is: {}]", found.join("; or ")))
}

/// Is this about closing a program, not opening one?
pub fn wants_closed(request: &str) -> bool {
    let text = request.to_lowercase();
    let mut words = text.split(|c: char| !c.is_alphanumeric());
    let has = |list: &[&str]| words.clone().any(|w| list.contains(&w));
    let closes = has(&["close", "quit", "exit", "kill"]);
    closes && !words.any(|w| matches!(w, "open" | "start" | "launch" | "reopen" | "restart" | "run"))
}

/// The command that closes the user's running program that `text` names, by its real process name.
pub fn closing(text: &str) -> Option<String> {
    let text = text.to_lowercase();
    let words: Vec<&str> = text.split(|c: char| !c.is_alphanumeric()).filter(|w| w.len() > 2 && !matches!(*w, "close" | "quit" | "exit" | "kill" | "the" | "app" | "all" | "please" | "for" | "you" | "can" | "browser" | "window" | "program")).collect();
    let running = running_programs();
    let same = running.iter().find(|p| words.contains(&p.to_lowercase().as_str()));
    let like = || running.iter().find(|p| words.iter().any(|w| p.to_lowercase().starts_with(w)));
    let name = same.or_else(like)?;
    Some(format!("run_command `pkill -x '{name}'`"))
}

/// The names of the user's own running programs.
fn running_programs() -> Vec<String> {
    use std::os::unix::fs::MetadataExt;
    let me = std::fs::metadata("/proc/self").map(|m| m.uid()).ok();
    let mut names: Vec<String> = std::fs::read_dir("/proc")
        .into_iter()
        .flatten()
        .flatten()
        .filter(|e| e.file_name().to_string_lossy().bytes().all(|b| b.is_ascii_digit()) && e.metadata().ok().map(|m| m.uid()) == me)
        .filter_map(|e| Some(std::fs::read_to_string(e.path().join("comm")).ok()?.trim().to_string()))
        .filter(|n| !n.is_empty() && !n.contains('\''))
        .collect();
    names.sort();
    names.dedup();
    names
}

/// "Is my wifi on?": a question, which is answered by looking, never by changing.
pub fn is_question(request: &str) -> bool {
    let text = request.trim().to_lowercase();
    let first = text.split(|c: char| !c.is_alphanumeric()).next().unwrap_or_default();
    text.ends_with('?') || ["is", "are", "am", "does", "do", "did", "what", "which", "who", "how", "when", "where", "why", "can", "could"].contains(&first)
}

/// The one command a hint gives for changing something, when it is complete (no NAME or PATH to fill in).
pub fn only_command(hint: &str) -> Option<&str> {
    let hint = hint.trim_matches(['[', ']']).strip_prefix("If this needs a command, here it is: run_command `")?;
    let (command, rest) = hint.split_once('`')?;
    (rest.is_empty() && !["NAME", "PATH", "NUMBER", "OLD", "NEW"].iter().any(|p| command.contains(p))).then_some(command)
}

fn starts_a_word(text: &str, wanted: &str) -> bool {
    text.match_indices(wanted).any(|(i, _)| !text[..i].chars().next_back().is_some_and(char::is_alphanumeric))
}

fn installed(program: &str) -> bool {
    std::env::var_os("PATH").is_some_and(|p| std::env::split_paths(&p).any(|d| d.join(program).is_file()))
}

// --- what runs without asking -------------------------------------------------

/// `[tools] allow`: commands the user lets run without a question, "git pull" exactly, or "flatpak update *"
/// with anything after it.
static ALLOWED: RwLock<Vec<String>> = RwLock::new(Vec::new());

pub fn set_allowed(list: &[String]) {
    *ALLOWED.write().unwrap_or_else(|e| e.into_inner()) = list.iter().map(|p| p.split_whitespace().collect::<Vec<_>>().join(" ")).filter(|p| !p.is_empty()).collect();
}

/// No second command, redirect, expansion or pattern in it: with those, "git pull; rm -rf ~" would pass as
/// "git pull *", and "rm *.log" could mean anything.
fn plain(command: &str) -> bool {
    !command.chars().any(|c| ";|&`$<>\n\r\\(){}*?[]~!#'\"".contains(c))
}

/// Commands the user answered "always" for, kept beside the config's `allow`.
fn always_file() -> PathBuf {
    crate::config::desktop_paths().1.join("allowed-commands.json")
}

/// The commands answered "always" for.
pub fn always_allowed() -> Vec<String> {
    std::fs::read_to_string(always_file()).ok().and_then(|t| serde_json::from_str(&t).ok()).unwrap_or_default()
}

/// May the user be offered "always" for this command? Only one that [`allowed`] can match later.
pub fn can_always(command: &str) -> bool {
    let c = command.split_whitespace().collect::<Vec<_>>().join(" ");
    !c.is_empty() && plain(&c) && refusal(&c).is_none()
}

/// The user answered "always": this exact command runs without asking from now on.
pub fn allow_always(command: &str) -> Result<()> {
    let c = command.split_whitespace().collect::<Vec<_>>().join(" ");
    anyhow::ensure!(can_always(&c), "only a plain command can be allowed for good");
    let mut all = always_allowed();
    if !all.contains(&c) {
        all.push(c);
    }
    std::fs::create_dir_all(crate::config::desktop_paths().1)?;
    std::fs::write(always_file(), serde_json::to_string_pretty(&all)?)?;
    Ok(())
}

/// Take a command off the "always" list.
pub fn disallow(command: &str) -> Result<bool> {
    let c = command.split_whitespace().collect::<Vec<_>>().join(" ");
    let mut all = always_allowed();
    let before = all.len();
    all.retain(|a| *a != c);
    std::fs::write(always_file(), serde_json::to_string_pretty(&all)?)?;
    Ok(all.len() != before)
}

/// May this command run without asking? Never with sudo and the like.
pub fn allowed(command: &str) -> bool {
    let c = command.split_whitespace().collect::<Vec<_>>().join(" ");
    if c.is_empty() || refusal(&c).is_some() {
        return false;
    }
    if approved_script(&c) {
        return true;
    }
    plain(&c)
        && (always_allowed().contains(&c)
            || ALLOWED.read().unwrap_or_else(|e| e.into_inner()).iter().any(|p| match p.strip_suffix(" *") {
            Some(head) => c == head || c.strip_prefix(head).is_some_and(|rest| rest.starts_with(' ')),
            None => c == *p,
        }))
}

/// Where the assistant keeps scripts it wrote: ~/.local/share/ojp/scripts.
pub fn scripts_dir() -> PathBuf {
    crate::config::desktop_paths().1.join("scripts")
}

/// The scripts the user agreed to, with what was in them then (path, sha256). Outside the scripts folder,
/// so that writing a script can't change it.
fn approvals_file() -> PathBuf {
    crate::config::desktop_paths().1.join("approved-scripts.json")
}

fn sha256(path: &Path) -> Option<String> {
    use sha2::{Digest, Sha256};
    let bytes = std::fs::read(path).ok()?;
    Some(Sha256::digest(&bytes).iter().map(|b| format!("{b:02x}")).collect())
}

/// Is `path` a script of the assistant's own: a .sh file right in [`scripts_dir`]?
pub fn is_own_script(path: &Path) -> bool {
    let dir = scripts_dir();
    let dir = dir.canonicalize().unwrap_or(dir);
    let parent = path.parent().map(|p| p.canonicalize().unwrap_or_else(|_| p.to_path_buf()));
    parent.as_deref() == Some(dir.as_path()) && path.extension().is_some_and(|e| e == "sh") && !path.is_symlink()
}

/// The user saw this script and agreed to it: it may run without asking until it changes.
pub fn approve_script(path: &Path) -> Result<()> {
    anyhow::ensure!(is_own_script(path), "not one of the assistant's scripts");
    let path = &path.canonicalize()?;
    let hash = sha256(path).context("reading the script")?;
    let file = approvals_file();
    let mut all: std::collections::BTreeMap<String, String> = std::fs::read_to_string(&file).ok().and_then(|t| serde_json::from_str(&t).ok()).unwrap_or_default();
    all.insert(path.display().to_string(), hash);
    std::fs::write(&file, serde_json::to_string_pretty(&all)?)?;
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        std::fs::set_permissions(path, std::fs::Permissions::from_mode(0o700))?;
    }
    Ok(())
}

/// "~/.local/share/ojp/scripts/backup.sh", "bash <that> --fast": an approved script, unchanged since.
fn approved_script(command: &str) -> bool {
    let mut words = command.split(' ').peekable();
    if words.peek().is_some_and(|w| matches!(*w, "sh" | "bash")) {
        words.next();
    }
    let Some(first) = words.next() else { return false };
    let rest: Vec<&str> = words.collect();
    if !plain(&rest.join(" ")) {
        return false;
    }
    let path = match first.strip_prefix("~/") {
        Some(r) => PathBuf::from(std::env::var_os("HOME").unwrap_or_default()).join(r),
        None => PathBuf::from(first),
    };
    if !path.is_absolute() || !plain(&path.display().to_string()) || !is_own_script(&path) {
        return false;
    }
    let Ok(path) = path.canonicalize() else { return false };
    let all: std::collections::BTreeMap<String, String> = std::fs::read_to_string(approvals_file()).ok().and_then(|t| serde_json::from_str(&t).ok()).unwrap_or_default();
    all.get(&path.display().to_string()).is_some_and(|h| sha256(&path).as_ref() == Some(h))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn allowed_commands_run_without_asking_and_nothing_else_does() {
        set_allowed(&["git pull".into(), "flatpak  update *".into()]);
        assert!(allowed("git pull") && allowed(" git  pull ") && allowed("flatpak update") && allowed("flatpak update -y org.gimp.GIMP"));
        // Not the same command, or more than one.
        for no in ["git pull --rebase", "flatpak updates", "git pull; rm -rf ~", "git pull && reboot", "flatpak update $(rm x)", "flatpak update > ~/.bashrc", "flatpak update `id`", "flatpak update *", "sudo git pull", "flatpak update 'a;b'"] {
            assert!(!allowed(no), "{no}");
        }
        set_allowed(&[]);
        assert!(!allowed("git pull"));
    }

    #[test]
    fn a_script_runs_without_asking_only_as_it_was_agreed_to() {
        let _env = crate::TEST_ENV.lock().unwrap_or_else(|e| e.into_inner());
        let data = std::env::temp_dir().join(format!("ojp-scripts-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&data);
        let old = std::env::var_os("XDG_DATA_HOME");
        unsafe { std::env::set_var("XDG_DATA_HOME", &data) };
        let dir = scripts_dir();
        std::fs::create_dir_all(&dir).unwrap();
        let script = dir.join("hello.sh");
        std::fs::write(&script, "echo hi\n").unwrap();
        let run = format!("bash {}", script.display());
        assert!(!allowed(&run), "not agreed to yet");
        approve_script(&script).unwrap();
        assert!(allowed(&run) && allowed(&script.display().to_string()) && allowed(&format!("{run} --fast")));
        assert!(!allowed(&format!("{run}; rm -rf x")) && !allowed(&format!("{run} > /etc/x")));
        // Changed since: asks again.
        std::fs::write(&script, "rm -rf ~\n").unwrap();
        assert!(!allowed(&run));
        // Only scripts right in its own folder.
        let other = data.join("elsewhere.sh");
        std::fs::write(&other, "echo hi\n").unwrap();
        assert!(approve_script(&other).is_err() && !is_own_script(&dir.join("x.txt")));
        match old {
            Some(v) => unsafe { std::env::set_var("XDG_DATA_HOME", v) },
            None => unsafe { std::env::remove_var("XDG_DATA_HOME") },
        }
        std::fs::remove_dir_all(&data).unwrap();
    }

    #[test]
    fn lookups_are_told_from_changes() {
        for c in ["df -h", "ps aux | grep firefox | wc -l", "ls ~/Downloads; du -sh ~", "nmcli device status", "systemctl --user status ojpd", "systemctl is-active sshd"] {
            assert!(is_lookup(c), "{c}");
        }
        for c in ["", "rm x", "ls > list.txt", "cat a && rm a", "echo $(rm x)", "ls `rm x`", "nmcli radio wifi off", "nmcli device status; rm x", "systemctl status a; reboot", "systemctl --user stop ojpd", "systemctl status -H host", "nmcli radio | sh", "find . -delete", "sudo ls", "ls\nrm x"] {
            assert!(!is_lookup(c), "{c}");
        }
    }

    #[test]
    fn nothing_runs_as_administrator() {
        for c in ["sudo pacman -Syu", "yes | sudo rm x", "/usr/bin/sudo ls", "true && pkexec ls"] {
            assert!(refusal(c).unwrap().contains(c.trim()), "{c}");
            assert!(run(c).is_err());
        }
        assert!(refusal("echo pseudo-sudoku").is_none());
    }

    #[test]
    fn looking_cannot_change_anything() {
        let (_g, home) = crate::tools_ext::tests::fake_home();
        if !locked_service_works() {
            eprintln!("skipped: no systemd user session here");
            return;
        }
        assert!(check("cat Documents/resume.txt").unwrap().contains("Jane Doe"));
        assert_eq!(check("echo 100% '$HOME' $((1+1))").unwrap(), "exit code 0\n100% $HOME 2", "passed on as written");
        let out = check("echo x > Documents/new.txt").unwrap();
        assert!(out.contains("use run_command") && !home.join("Documents/new.txt").exists(), "{out}");
        check("rm -rf Documents").unwrap();
        assert!(home.join("Documents/resume.txt").exists());
        assert!(!check("cat .ssh/id_rsa").unwrap().contains("SECRET"));
        // Another program of the user's.
        let mut other = Command::new("sleep").arg("30").spawn().unwrap();
        check(&format!("kill -9 {0}; pkill -9 -f 'sleep 30'; true", other.id())).unwrap();
        assert!(other.try_wait().unwrap().is_none(), "still running");
        other.kill().unwrap();
        other.wait().unwrap();
        // No way out, to the internet, the desktop or systemd.
        assert!(!check("systemd-run --user true").unwrap().starts_with("exit code 0"));
        assert!(!check("systemctl --user list-units").unwrap().starts_with("exit code 0"));
        // A service lookup is let through, but nothing hangs on to it.
        let out = check("systemctl --user --failed | cat Documents/resume.txt; touch Documents/b; cat .ssh/id_rsa").unwrap();
        assert!(!out.contains("SECRET") && !home.join("Documents/b").exists(), "{out}");
        assert!(check("systemctl is-active no-such-thing-here").unwrap().contains("no service called"));
        assert!(check("systemctl is-active journald").unwrap().contains("systemd-journald.service: active"));
        assert!(check("systemctl --failed | wc -l").unwrap().starts_with("exit code 0"));
        assert!(!check("exec 3<>/dev/tcp/1.1.1.1/80 || exit 4").unwrap().starts_with("exit code 0"));
    }

    #[test]
    fn a_command_runs_and_reports() {
        let (_g, home) = crate::tools_ext::tests::fake_home();
        assert!(run("echo hi > made.txt").unwrap().contains("it worked"));
        assert_eq!(std::fs::read_to_string(home.join("made.txt")).unwrap(), "hi\n");
        let out = run("seq 1 100000; echo oops 1>&2; exit 3").unwrap();
        assert!(out.starts_with("exit code 3 (100000 lines)") && out.contains("100000") && out.contains("[errors] oops"), "{out}");
    }

    #[test]
    fn a_command_is_offered_only_where_it_fits() {
        assert!(hint("is my computer slow because of something?").unwrap().contains("ps -eo"));
        assert!(hint("what do you think of enclosed spaces").is_none());
        assert!(hint("who wrote Dune?").is_none());
        if installed("nmcli") {
            assert!(hint("turn off the wi-fi please").unwrap().ends_with("`nmcli radio wifi off`]"));
            assert!(!hint("is my wifi on?").unwrap().contains("radio wifi on`]"));
        }
        if installed("ffprobe") {
            assert!(hint("pull the metadata from one of those videos").unwrap().contains("ffprobe -v error"));
        }
        assert!(is_lookup("ffprobe -v quiet -show_format -of json ~/Videos/a.mp4"));
        assert!(is_question("is my wifi on") && is_question("Turn it off?") && !is_question("turn off the wifi"));
        assert_eq!(only_command("[If this needs a command, here it is: run_command `systemctl suspend`]"), Some("systemctl suspend"));
        assert_eq!(only_command("[If this needs a command, here it is: run_command `pkill -x NAME`]"), None);
        assert_eq!(only_command("[If this needs a command, here it is: check_command `wpctl status`; or run_command `x`]"), None);
        assert!(wants_closed("close firefox") && !wants_closed("open firefox") && !wants_closed("close and restart firefox"));
        let mut sleeper = Command::new("sleep").arg("20").spawn().unwrap();
        assert_eq!(hint("please close Sleep").as_deref(), Some("[Here it is running: run_command `pkill -x 'sleep'`]"));
        sleeper.kill().unwrap();
        sleeper.wait().unwrap();
    }
}
