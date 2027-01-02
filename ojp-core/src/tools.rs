//! Tools the assistant can use on this computer. The model never writes free
//! text here: a GBNF grammar built from the registry below forces its output
//! into one of the call shapes, so the JSON always parses and only these
//! tools and argument types can appear. Tools act through standard desktop
//! commands (wpctl, playerctl, xdg-open, notify-send, ...), never through a
//! shell, and every text argument is validated again before use.
//!
//! Two kinds: *Read* tools look something up and their result goes back to
//! the model to phrase the answer; *Act* tools do something and answer with
//! their own short confirmation.
//!
//! OJP_TOOLS_DRY_RUN=1 prints each action instead of running it (read-only
//! lookups still run).
use std::path::{Path, PathBuf};
use std::process::Command;

use anyhow::{Context, Result, bail};
use crate::template::Template;
use llama_crab::{ChatMessage, LlamaSampler, Role};
use serde_json::Value;

use crate::model::{Model, Seq};
use crate::tools_ext as ext;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Kind {
    /// Looks something up; the result is phrased into an answer by the model.
    Read,
    /// Does something; the tool's own confirmation is the answer.
    Act,
}

/// Whether a tool may run on the model's say-so.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Risk {
    /// Fine to run directly.
    Safe,
    /// Changes something that matters: the user is asked first.
    Confirm,
}

enum ArgKind {
    Int { max: u32 },
    Text { max: u32 },
    Choice(&'static [&'static str]),
}

struct Arg {
    name: &'static str,
    kind: ArgKind,
}

struct Tool {
    name: &'static str,
    doc: &'static str,
    args: &'static [Arg],
    kind: Kind,
    risk: Risk,
    /// Explores (lists, searches, reads): what it finds may call for another step.
    explore: bool,
    run: fn(&Value) -> Result<String>,
}

const REGISTRY: &[Tool] = &[
    Tool { name: "set_timer", doc: "start a countdown timer that rings after some minutes", args: &[Arg { name: "minutes", kind: ArgKind::Int { max: 999 } }], kind: Kind::Act, risk: Risk::Safe, explore: false, run: |a| set_timer(int(a, "minutes")?) },
    Tool { name: "remind", doc: "remind the user about something after some minutes", args: &[Arg { name: "minutes", kind: ArgKind::Int { max: 999 } }, Arg { name: "text", kind: ArgKind::Text { max: 100 } }], kind: Kind::Act, risk: Risk::Safe, explore: false, run: |a| remind(int(a, "minutes")?, text(a, "text")?) },
    Tool { name: "volume", doc: "set the speaker volume, 0-100", args: &[Arg { name: "level", kind: ArgKind::Int { max: 100 } }], kind: Kind::Act, risk: Risk::Safe, explore: false, run: |a| volume(int(a, "level")?) },
    Tool { name: "mute", doc: "turn the speaker sound off or on (muting)", args: &[Arg { name: "state", kind: ArgKind::Choice(&["on", "off"]) }], kind: Kind::Act, risk: Risk::Safe, explore: false, run: |a| mute(text(a, "state")?) },
    Tool { name: "media", doc: "play, pause or skip the music or video player (not the volume)", args: &[Arg { name: "action", kind: ArgKind::Choice(&["play_pause", "next", "previous"]) }], kind: Kind::Act, risk: Risk::Safe, explore: false, run: |a| media(text(a, "action")?) },
    Tool { name: "open_app", doc: "launch an installed application by name (not settings pages)", args: &[Arg { name: "name", kind: ArgKind::Text { max: 40 } }], kind: Kind::Act, risk: Risk::Safe, explore: false, run: |a| open_app(text(a, "name")?) },
    Tool { name: "open_url", doc: "show the user a web page in their browser (to read a page yourself, use web_fetch)", args: &[Arg { name: "url", kind: ArgKind::Text { max: 200 } }], kind: Kind::Act, risk: Risk::Safe, explore: false, run: |a| open_url(text(a, "url")?) },
    Tool { name: "note_add", doc: "save a short note", args: &[Arg { name: "text", kind: ArgKind::Text { max: 200 } }], kind: Kind::Act, risk: Risk::Safe, explore: false, run: |a| note_add(text(a, "text")?) },
    Tool { name: "calculate", doc: "exact arithmetic, e.g. 7^3+4*7*2-3 (use * / ^ sqrt() sin() ln() pi)", args: &[Arg { name: "expression", kind: ArgKind::Text { max: 120 } }], kind: Kind::Read, risk: Risk::Safe, explore: false, run: |a| calculate(text(a, "expression")?) },
    Tool { name: "get_time", doc: "the current time, date or day of the week", args: &[], kind: Kind::Read, risk: Risk::Safe, explore: false, run: |_| get_time() },
    Tool { name: "system_status", doc: "battery, memory, disk space, load and uptime", args: &[], kind: Kind::Read, risk: Risk::Safe, explore: false, run: |_| system_status() },
    Tool { name: "now_playing", doc: "which song or video is playing (not the time)", args: &[], kind: Kind::Read, risk: Risk::Safe, explore: false, run: |_| now_playing() },
    Tool { name: "clipboard", doc: "read the text on the clipboard", args: &[], kind: Kind::Read, risk: Risk::Safe, explore: false, run: |_| clipboard() },
    Tool { name: "find_files", doc: "find files by part of their NAME (not what is inside them)", args: &[Arg { name: "query", kind: ArgKind::Text { max: 60 } }], kind: Kind::Read, risk: Risk::Safe, explore: true, run: |a| find_files_or_inside(text(a, "query")?) },
    Tool { name: "reminders_list", doc: "show the pending timers and reminders", args: &[], kind: Kind::Read, risk: Risk::Safe, explore: false, run: |_| reminders_list() },
    Tool { name: "list_dir", doc: "list the files in a folder (~ is the home folder)", args: &[Arg { name: "path", kind: ArgKind::Text { max: 150 } }], kind: Kind::Read, risk: Risk::Safe, explore: true, run: |a| ext::list_dir(text(a, "path")?) },
    Tool { name: "search_text", doc: "search INSIDE the user's files for words, when they mention their files, notes or documents (money, plans, passwords, dates); for what the user told you, use recall", args: &[Arg { name: "query", kind: ArgKind::Text { max: 80 } }], kind: Kind::Read, risk: Risk::Safe, explore: true, run: |a| ext::search_text(text(a, "query")?) },
    Tool { name: "read_file", doc: "read a text file", args: &[Arg { name: "path", kind: ArgKind::Text { max: 150 } }], kind: Kind::Read, risk: Risk::Safe, explore: true, run: |a| ext::read_file(text(a, "path")?) },
    Tool { name: "write_file", doc: "create or replace a text file (asks the user first). A .sh script saved in ~/.local/share/ojp/scripts/ can then be run with run_command without asking again", args: &[Arg { name: "path", kind: ArgKind::Text { max: 150 } }, Arg { name: "text", kind: ArgKind::Text { max: 1500 } }], kind: Kind::Act, risk: Risk::Confirm, explore: false, run: |a| ext::write_file(text(a, "path")?, text(a, "text")?) },
    Tool { name: "run_command", doc: "run a terminal command (asks the user first, unless they allowed it for good)", args: &[Arg { name: "command", kind: ArgKind::Text { max: 250 } }], kind: Kind::Act, risk: Risk::Confirm, explore: false, run: |a| ext::run_command(text(a, "command")?) },
    Tool { name: "web_search", doc: "search the web (needs internet access to be on)", args: &[Arg { name: "query", kind: ArgKind::Text { max: 120 } }], kind: Kind::Read, risk: Risk::Safe, explore: true, run: |a| ext::web_search(text(a, "query")?) },
    Tool { name: "web_fetch", doc: "read the text of a web page so you can tell the user what it says (needs internet access)", args: &[Arg { name: "url", kind: ArgKind::Text { max: 300 } }], kind: Kind::Read, risk: Risk::Safe, explore: true, run: |a| ext::web_fetch(text(a, "url")?) },
    Tool { name: "remember", doc: "save a lasting fact about the user so it is remembered in later chats", args: &[Arg { name: "text", kind: ArgKind::Text { max: 250 } }], kind: Kind::Act, risk: Risk::Safe, explore: false, run: |a| remember(text(a, "text")?) },
    Tool { name: "recall", doc: "look up what is remembered about the user on a topic", args: &[Arg { name: "query", kind: ArgKind::Text { max: 80 } }], kind: Kind::Read, risk: Risk::Safe, explore: false, run: |a| recall(text(a, "query")?) },
    Tool { name: "memories_list", doc: "show everything that is remembered about the user", args: &[], kind: Kind::Read, risk: Risk::Safe, explore: false, run: |_| memories_list() },
    Tool { name: "tags_list", doc: "show the tags that memories are filed under", args: &[], kind: Kind::Read, risk: Risk::Safe, explore: false, run: |_| tags_list() },
    Tool { name: "tag_add", doc: "add a memory tag, or more words for one; words are separated by commas", args: &[Arg { name: "name", kind: ArgKind::Text { max: 24 } }, Arg { name: "words", kind: ArgKind::Text { max: 120 } }], kind: Kind::Act, risk: Risk::Safe, explore: false, run: |a| tag_add(text(a, "name")?, text(a, "words")?) },
    Tool { name: "forget", doc: "remove something that is remembered about the user (asks first)", args: &[Arg { name: "query", kind: ArgKind::Text { max: 80 } }], kind: Kind::Act, risk: Risk::Confirm, explore: false, run: |a| forget(text(a, "query")?) },
    Tool { name: "list_windows", doc: "list the windows that are open (number, app, title)", args: &[], kind: Kind::Read, risk: Risk::Safe, explore: true, run: |_| desk_windows() },
    Tool { name: "click_window", doc: "click inside a window at x,y pixels from its top-left corner, with the assistant's own mouse (asks first)", args: &[Arg { name: "window", kind: ArgKind::Text { max: 40 } }, Arg { name: "x", kind: ArgKind::Int { max: 8000 } }, Arg { name: "y", kind: ArgKind::Int { max: 8000 } }], kind: Kind::Act, risk: Risk::Confirm, explore: false, run: |a| desk_click(text(a, "window")?, int(a, "x")?, int(a, "y")?) },
    Tool { name: "type_text", doc: "type text with the assistant's own keyboard into the window it clicked last (asks first)", args: &[Arg { name: "text", kind: ArgKind::Text { max: 300 } }], kind: Kind::Act, risk: Risk::Confirm, explore: false, run: |a| desk_type(text(a, "text")?) },
    Tool { name: "press_keys", doc: "press keys such as ctrl+s or Return in the window it clicked last (asks first)", args: &[Arg { name: "keys", kind: ArgKind::Text { max: 30 } }], kind: Kind::Act, risk: Risk::Confirm, explore: false, run: |a| desk_keys(text(a, "keys")?) },
    Tool { name: "scroll_window", doc: "scroll a window down or up", args: &[Arg { name: "window", kind: ArgKind::Text { max: 40 } }, Arg { name: "direction", kind: ArgKind::Choice(&["down", "up"]) }], kind: Kind::Act, risk: Risk::Safe, explore: false, run: |a| desk_scroll(text(a, "window")?, text(a, "direction")? == "down") },
    Tool { name: "notes_list", doc: "show the saved notes", args: &[], kind: Kind::Read, risk: Risk::Safe, explore: false, run: |_| notes_list() },
];

/// Tools only the daemon's larger model is offered (see [`schemas`]). They stay out of the small models'
/// prompt, which is close to filling their context, and whose tool probe is fitted to the list above.
const BRAIN_ONLY: &[Tool] = &[
    Tool { name: "program_help", doc: "how to use a program (tldr, man page, --help or the web), noted for next time", args: &[Arg { name: "program", kind: ArgKind::Text { max: 40 } }], kind: Kind::Read, risk: Risk::Safe, explore: true, run: |a| crate::manual::program_help(text(a, "program")?) },
    Tool { name: "root_command", doc: "run a command as root (system updates, installing packages, services, system settings, reboot). A snapshot is taken first so it can be undone; what can't be undone asks for the user's PIN. why: what it is for. check: how to tell it worked, like \"installed: ffmpeg; active: sshd\". There is no terminal, so nothing can answer questions: give --noconfirm (pacman) or -y (apt, dnf). pacman -Sc removes only versions no longer installed; to empty its cache completely: yes | pacman -Scc (with --noconfirm it keeps everything)", args: &[Arg { name: "command", kind: ArgKind::Text { max: 300 } }, Arg { name: "why", kind: ArgKind::Text { max: 150 } }, Arg { name: "check", kind: ArgKind::Text { max: 200 } }], kind: Kind::Act, risk: Risk::Confirm, explore: false, run: |a| crate::root::run_tool(text(a, "command")?, a["why"].as_str().unwrap_or_default()) },
    Tool { name: "check_command", doc: "look something up on this computer with a terminal command (programs running, disk use, hardware, installed packages, logs, counting or searching files). It runs at once and can't change anything or use the internet; to change something use run_command", args: &[Arg { name: "command", kind: ArgKind::Text { max: 400 } }], kind: Kind::Read, risk: Risk::Safe, explore: true, run: |a| crate::commands::check(text(a, "command")?) },
    Tool { name: "site_info", doc: "find out how a web site is set up and hosted, from outside: its addresses and name servers (DNS), who owns the server it runs on, its HTTPS certificate (who issued it, until when), what its web server says and who the domain is registered with. Give the site's address or domain. Never use terminal commands like dig, curl or whois for this", args: &[Arg { name: "address", kind: ArgKind::Text { max: 300 } }], kind: Kind::Read, risk: Risk::Safe, explore: true, run: |a| crate::site::site_info(text(a, "address")?) },
    Tool { name: "reminder_add", doc: "remind the user of something at a time. Give the time in the user's own words (\"tomorrow at 9am\", \"in 2 hours\", \"friday 18:30\", \"every weekday at 7:30\"); it is worked out for you", args: &[Arg { name: "text", kind: ArgKind::Text { max: 200 } }, Arg { name: "when", kind: ArgKind::Text { max: 60 } }], kind: Kind::Act, risk: Risk::Safe, explore: false, run: |a| reminder_add(text(a, "text")?, text(a, "when")?) },
    Tool { name: "reminder_cancel", doc: "cancel a pending reminder or timer; item is words from it, or \"timer\"", args: &[Arg { name: "item", kind: ArgKind::Text { max: 200 } }], kind: Kind::Act, risk: Risk::Safe, explore: false, run: |a| crate::reminders::remove(text(a, "item")?).map(|r| format!("Cancelled: {}{}", r.text, r.repeats().map_or_else(String::new, |e| format!(" ({e})")))) },
    Tool { name: "days_until", doc: "how many days it is until a date, and its weekday; date like \"december 25\", \"friday\" or \"2027-03-01\"; for the days between two dates give both: \"march 1 to april 15\"", args: &[Arg { name: "date", kind: ArgKind::Text { max: 60 } }], kind: Kind::Read, risk: Risk::Safe, explore: false, run: |a| crate::when::days_until(text(a, "date")?, crate::when::now()) },
    Tool { name: "task_add", doc: "leave a longer job to do later on your own, when the computer is free (the user says later, in the background, overnight, while I'm away). Give the whole job in the user's words", args: &[Arg { name: "text", kind: ArgKind::Text { max: 1000 } }], kind: Kind::Act, risk: Risk::Safe, explore: false, run: |a| task_add(text(a, "text")?) },
    Tool { name: "tasks_list", doc: "the jobs left for later, how they're going, and what waits for the user's OK", args: &[], kind: Kind::Read, risk: Risk::Safe, explore: false, run: |_| Ok(crate::tasks::list().iter().rev().take(10).map(|t| t.details()).collect::<Vec<_>>().join("\n\n")).map(|s| if s.is_empty() { "No tasks.".to_string() } else { s }) },
    Tool { name: "convert", doc: "convert between units: temperature, length, weight, volume, speed, area, data, time, energy", args: &[Arg { name: "value", kind: ArgKind::Text { max: 30 } }, Arg { name: "from", kind: ArgKind::Text { max: 30 } }, Arg { name: "to", kind: ArgKind::Text { max: 30 } }], kind: Kind::Read, risk: Risk::Safe, explore: false, run: |a| crate::units::convert(text(a, "value")?, text(a, "from")?, text(a, "to")?) },
    Tool { name: "todo_add", doc: "add a task to the user's todo list", args: &[Arg { name: "text", kind: ArgKind::Text { max: 200 } }], kind: Kind::Act, risk: Risk::Safe, explore: false, run: |a| crate::todo::add(text(a, "text")?) },
    Tool { name: "todo_list", doc: "show the user's todo list (tasks), with each item's number", args: &[], kind: Kind::Read, risk: Risk::Safe, explore: false, run: |_| crate::todo::show() },
    Tool { name: "todo_done", doc: "check off a todo item the user has finished", args: &[Arg { name: "item", kind: ArgKind::Text { max: 200 } }], kind: Kind::Act, risk: Risk::Safe, explore: false, run: |a| crate::todo::done(text(a, "item")?) },
    Tool { name: "todo_remove", doc: "delete an item from the todo list without it being done; item is its number or words from it", args: &[Arg { name: "item", kind: ArgKind::Text { max: 200 } }], kind: Kind::Act, risk: Risk::Safe, explore: false, run: |a| crate::todo::remove(text(a, "item")?) },
    Tool { name: "trash_file", doc: "delete a file or folder: moves it to the trash, where the user can get it back (asks the user first). Look up its path with find_files if you only know what it's about", args: &[Arg { name: "path", kind: ArgKind::Text { max: 150 } }], kind: Kind::Act, risk: Risk::Confirm, explore: false, run: |a| ext::trash_file(text(a, "path")?) },
    Tool { name: "index_folder", doc: "make an index of everything in a folder and the folders inside it (the user says index, catalog, inventory, what's all in there): counts, sizes, kinds of files, biggest ones. It only looks, changes nothing, and saves the full list to search later", args: &[Arg { name: "path", kind: ArgKind::Text { max: 300 } }], kind: Kind::Read, risk: Risk::Safe, explore: false, run: |a| crate::index::index_folder(text(a, "path")?) },
    Tool { name: "git_projects", doc: "list the git projects (repositories, code projects) on this computer, most recently used first", args: &[], kind: Kind::Read, risk: Risk::Safe, explore: true, run: |_| ext::git_projects() },
];

/// Every tool the daemon's model has.
fn brain_tools() -> Vec<&'static Tool> {
    let more = BRAIN_ONLY.iter().filter(|t| !phone_mode() || !matches!(t.name, "git_projects" | "check_command" | "index_folder" | "program_help" | "root_command")).filter(|t| t.name != "site_info" || crate::tools_ext::internet_on());
    // Only offered once the root helper is installed: otherwise it would only ever fail.
    let more = more.filter(|t| t.name != "root_command" || crate::root::available());
    active().into_iter().chain(more).collect()
}

/// Works on windows, with the assistant's own mouse and keyboard.
fn needs_hands(tool: &Tool) -> bool {
    matches!(tool.name, "list_windows" | "click_window" | "type_text" | "press_keys" | "scroll_window")
}

#[cfg(target_os = "linux")]
fn has_hands() -> bool {
    crate::desktop::available()
}
#[cfg(not(target_os = "linux"))]
fn has_hands() -> bool {
    false
}

/// Does this tool change something (rather than only look)?
pub fn changes(name: &str) -> bool {
    brain_tools().iter().any(|t| t.name == name && t.kind == Kind::Act)
}

/// Would the user notice this at once: sound, or something opening on their screen? Not to be done on its
/// own while they're away or busy.
pub fn disturbs(call: &Value) -> bool {
    matches!(call["tool"].as_str(), Some("volume" | "mute" | "media" | "open_app" | "open_url"))
}

/// Tools only a phone has (see `tools_android`). Wi-Fi, Bluetooth and airplane mode are flipped with Shizuku and
/// otherwise open their settings page; screenshots and raw shell commands need Shizuku and say so when it isn't there.
const ANDROID_ONLY: &[Tool] = &[
    Tool { name: "wifi", doc: "turn the phone's Wi-Fi on or off", args: &[Arg { name: "state", kind: ArgKind::Choice(&["on", "off"]) }], kind: Kind::Act, risk: Risk::Safe, explore: false, run: |a| crate::tools_android::wifi(text(a, "state")? == "on") },
    Tool { name: "bluetooth", doc: "turn the phone's Bluetooth on or off", args: &[Arg { name: "state", kind: ArgKind::Choice(&["on", "off"]) }], kind: Kind::Act, risk: Risk::Safe, explore: false, run: |a| crate::tools_android::bluetooth(text(a, "state")? == "on") },
    Tool { name: "airplane", doc: "turn airplane mode on or off", args: &[Arg { name: "state", kind: ArgKind::Choice(&["on", "off"]) }], kind: Kind::Act, risk: Risk::Safe, explore: false, run: |a| crate::tools_android::airplane(text(a, "state")? == "on") },
    Tool { name: "brightness", doc: "set the screen brightness: 0-100, or \"auto\" for adaptive (automatic) brightness. The result says what it was before, to set it back later", args: &[Arg { name: "level", kind: ArgKind::Text { max: 8 } }], kind: Kind::Act, risk: Risk::Safe, explore: false, run: |a| crate::tools_android::brightness(&level_arg(a)?) },
    Tool { name: "phone_read", doc: "look something up on the phone by running a read-only shell command (it changes nothing, so it runs without asking). You may look up more than once. Useful commands: `cmd wifi status` (the Wi-Fi: network name, 2.4 or 5 GHz band, signal, speed), `ip -o addr` (every network interface with its address: wlan0 is Wi-Fi, rmnet is mobile data, tun or wg are VPN and WireGuard), `ip route`, `dumpsys connectivity | grep -i vpn` (VPNs), `wg show`, `dumpsys battery`, `getprop ro.build.version.release` (Android version), `settings get system screen_brightness`, `pm list packages -3` (installed apps), `df -h /sdcard` (storage), `uptime`", args: &[Arg { name: "command", kind: ArgKind::Text { max: 250 } }], kind: Kind::Read, risk: Risk::Safe, explore: true, run: |a| crate::tools_android::phone_read(text(a, "command")?) },
    Tool { name: "flashlight", doc: "flashlight (torch) on or off", args: &[Arg { name: "state", kind: ArgKind::Choice(&["on", "off"]) }], kind: Kind::Act, risk: Risk::Safe, explore: false, run: |a| crate::tools_android::flashlight(text(a, "state")? == "on") },
    Tool { name: "alarm", doc: "set an alarm for a time of day (24-hour)", args: &[Arg { name: "hour", kind: ArgKind::Int { max: 23 } }, Arg { name: "minute", kind: ArgKind::Int { max: 59 } }], kind: Kind::Act, risk: Risk::Safe, explore: false, run: |a| crate::tools_android::alarm(int(a, "hour")?, int(a, "minute")?) },
    Tool { name: "call", doc: "phone call to a number or contact name (opens the dialer)", args: &[Arg { name: "who", kind: ArgKind::Text { max: 40 } }], kind: Kind::Act, risk: Risk::Safe, explore: false, run: |a| crate::tools_android::dial(text(a, "who")?) },
    Tool { name: "text_message", doc: "write a text message (SMS) to a number or contact", args: &[Arg { name: "to", kind: ArgKind::Text { max: 40 } }, Arg { name: "message", kind: ArgKind::Text { max: 300 } }], kind: Kind::Act, risk: Risk::Safe, explore: false, run: |a| crate::tools_android::text_message(text(a, "to")?, text(a, "message")?) },
    Tool { name: "open_settings", doc: "open a page of the phone's settings", args: &[Arg { name: "page", kind: ArgKind::Choice(&["wifi", "bluetooth", "display", "sound", "battery", "storage", "apps", "location", "notifications", "accessibility", "about"]) }], kind: Kind::Act, risk: Risk::Safe, explore: false, run: |a| crate::tools_android::open_settings(text(a, "page")?) },
    Tool { name: "diagnose_internet", doc: "find out why the internet doesn't work or won't load (tests the connection step by step and names the likely cause)", args: &[], kind: Kind::Act, risk: Risk::Safe, explore: false, run: |_| crate::tools_android::diagnose_internet() },
    Tool { name: "screenshot", doc: "take a screenshot of the screen", args: &[], kind: Kind::Act, risk: Risk::Safe, explore: false, run: |_| crate::tools_android::screenshot() },
    Tool { name: "adb_shell", doc: "run any other shell command on the phone with adb permissions, for things that change something (asks the user first)", args: &[Arg { name: "command", kind: ArgKind::Text { max: 250 } }], kind: Kind::Act, risk: Risk::Confirm, explore: false, run: |a| crate::tools_android::adb_shell(text(a, "command")?) },
];

/// The tools of the desktop registry that also work on a phone.
const ANDROID_COMMON: &[&str] = &[
    "set_timer", "remind", "volume", "mute", "media", "open_app", "open_url", "note_add", "calculate", "get_time", "system_status",
    "reminders_list", "web_search", "web_fetch", "remember", "recall", "memories_list", "tags_list", "tag_add", "forget", "notes_list",
];

/// Whether the phone's tool set is in use: on a phone, or (to try the phone's tools from a computer, with
/// `ojp-cli plan`) when OJP_PHONE_TOOLS is set.
pub fn phone_mode() -> bool {
    cfg!(target_os = "android") || std::env::var_os("OJP_PHONE_TOOLS").is_some()
}

/// The tools this device has: all of the registry on a computer; on a phone, the ones that work there plus its own.
fn active() -> Vec<&'static Tool> {
    let all: Vec<&'static Tool> = if phone_mode() {
        REGISTRY.iter().filter(|t| ANDROID_COMMON.contains(&t.name)).chain(ANDROID_ONLY.iter()).collect()
    } else {
        REGISTRY.iter().collect()
    };
    // With internet access off the web tools are not offered: the small model picked them for anything it
    // didn't recognise ("tell me more") and the answer was "internet access is off".
    if crate::tools_ext::internet_on() { all } else { all.into_iter().filter(|t| !matches!(t.name, "web_search" | "web_fetch")).collect() }
}

/// The tools this device has, in the OpenAI function-calling format that larger models
/// (and llama-server) understand natively: `[{"type": "function", "function": {...}}]`.
/// The small models' tools plus the daemon's own ([`BRAIN_ONLY`]).
pub fn schemas() -> Vec<Value> {
    // reminder_add takes the place of the small models' remind, which only counts minutes.
    // Those for windows only where the assistant can have a mouse and keyboard of its own (fht-compositor's
    // transient seats); elsewhere it uses commands.
    let hands = has_hands();
    schemas_of(brain_tools().into_iter().filter(|t| t.name != "remind" && (hands || !needs_hands(t))).collect())
}

/// What a phone offers to the assistant daemon it talks to (see `daemon::ClientMsg::Tools`): the tools that
/// do something on the phone itself, named `phone_...`. Not raw shell commands.
pub fn phone_schemas() -> Vec<Value> {
    const ALSO: &[&str] = &["volume", "media", "open_app", "set_timer", "system_status"];
    let offered = ANDROID_ONLY.iter().filter(|t| t.name != "adb_shell").chain(REGISTRY.iter().filter(|t| ALSO.contains(&t.name)));
    let mut schemas = schemas_of(offered.collect());
    for s in &mut schemas {
        let f = &mut s["function"];
        let name = f["name"].as_str().unwrap_or_default().to_string();
        f["name"] = format!("phone_{}", name.trim_start_matches("phone_")).into();
        f["description"] = match name.as_str() {
            "system_status" => "the phone's battery level, storage and memory".into(),
            // Its own description is long, and all of this is read by the model for every request.
            "phone_read" => "look up something about the phone, such as its Wi-Fi network, band (2.4 or 5 GHz) and signal, with a read-only shell command run on the phone; `cmd wifi status` for the Wi-Fi, `ip -o addr` for its addresses, `getprop ro.product.model` for the model".into(),
            _ => format!("on the user's phone: {}", f["description"].as_str().unwrap_or_default()).into(),
        };
    }
    schemas
}

/// The call on this phone that a `phone_...` tool stands for, if it is one that was offered.
pub fn phone_call(tool: &str, args: &Value) -> Option<Value> {
    if !phone_schemas().iter().any(|s| s["function"]["name"] == tool) {
        return None;
    }
    let name = if tool == "phone_read" { tool } else { tool.strip_prefix("phone_")? };
    // Not through `normalize`-style guessing: a lookup that isn't one is refused by the tool itself.
    Some(serde_json::json!({"tool": name, "args": args}))
}

fn schemas_of(tools: Vec<&'static Tool>) -> Vec<Value> {
    tools
        .into_iter()
        .map(|t| {
            let mut properties = serde_json::Map::new();
            for a in t.args {
                let schema = match &a.kind {
                    ArgKind::Int { max } => serde_json::json!({"type": "integer", "minimum": 0, "maximum": max}),
                    ArgKind::Text { max } => serde_json::json!({"type": "string", "maxLength": max}),
                    ArgKind::Choice(c) => serde_json::json!({"type": "string", "enum": c}),
                };
                properties.insert(a.name.to_string(), schema);
            }
            let required: Vec<&str> = t.args.iter().map(|a| a.name).collect();
            serde_json::json!({
                "type": "function",
                "function": {
                    "name": t.name,
                    "description": if t.name == "note_add" { "save a short note (not a task: those go on the todo list with todo_add)" } else { t.doc },
                    "parameters": {"type": "object", "properties": properties, "required": required},
                },
            })
        })
        .collect()
}

/// Whether this device has a tool of that name.
pub fn exists(name: &str) -> bool {
    brain_tools().iter().any(|t| t.name == name)
}

/// The one argument of a tool that takes exactly one, as text (`note_add`: "text").
pub fn only_text_arg(name: &str) -> Option<&'static str> {
    brain_tools().into_iter().find(|t| t.name == name).and_then(|t| match t.args {
        [Arg { name, kind: ArgKind::Text { .. } }] => Some(*name),
        _ => None,
    })
}

/// Is there a tool of this name that takes no arguments (`notes_list`)?
pub fn takes_nothing(name: &str) -> bool {
    brain_tools().iter().any(|t| t.name == name && t.args.is_empty())
}

/// Shorten a tool result to at most `max` characters, keeping the start and the end (where errors and
/// totals usually are) and saying how much was left out.
pub fn clip(text: &str, max: usize) -> String {
    let n = text.chars().count();
    if n <= max {
        return text.to_string();
    }
    let head: String = text.chars().take(max * 2 / 3).collect();
    let tail: String = text.chars().skip(n - max / 3).collect();
    format!("{head}\n[... {} characters left out ...]\n{tail}", n - head.chars().count() - tail.chars().count())
}

/// The tool-use instructions given to the model, generated from the registry.
pub fn system_prompt() -> String {
    system_prompt_for(false)
}

fn system_prompt_for(with_done: bool) -> String {
    let mut s = String::from(if phone_mode() { "You control this phone through tools. Available tools:\n" } else { "You control this computer through tools. Available tools:\n" });
    for t in active() {
        let args: Vec<String> = t
            .args
            .iter()
            .map(|a| match &a.kind {
                ArgKind::Int { max } => format!("{}: int 0-{max}", a.name),
                ArgKind::Text { .. } => format!("{}: str", a.name),
                ArgKind::Choice(c) => format!("{}: {}", a.name, c.join("|")),
            })
            .collect();
        s.push_str(&format!("- {}({})  // {}\n", t.name, args.join(", "), t.doc));
    }
    // `done` is deliberately not in this list in any round: the later rounds' own message explains it and
    // their grammar allows it, and a system prompt that differs between rounds would make the model re-read
    // the whole tool list (about 2,300 tokens, 30 seconds on a phone-class CPU) for every second round.
    let _ = with_done;
    s.push_str(
        "Respond with ONLY a JSON array of 1 to 3 tool calls, in the order to do them, like \
         [{\"tool\": \"<name>\", \"args\": {...}}], and nothing else. Use more than one call only when the \
         request asks for more than one thing.",
    );
    s
}

/// The GBNF grammar accepting exactly the registry's call shapes.
fn grammar(with_done: bool) -> String {
    grammar_for(with_done, None)
}

/// The same, restricted to one tool when `only` is given (a single call, no `done`).
fn grammar_for(with_done: bool, only: Option<&str>) -> String {
    let mut alternatives: Vec<String> = active()
        .into_iter()
        .filter(|t| only.is_none_or(|n| t.name == n))
        .map(|t| {
            let args: Vec<String> = t
                .args
                .iter()
                .map(|a| {
                    let value = match &a.kind {
                        ArgKind::Int { .. } => "int".to_string(),
                        ArgKind::Text { max } => format!("\"\\\"\" [^\"\\\\\\n]{{1,{max}}} \"\\\"\""),
                        ArgKind::Choice(c) => {
                            let options: Vec<String> = c.iter().map(|o| format!("\"{o}\"")).collect();
                            format!("\"\\\"\" ( {} ) \"\\\"\"", options.join(" | "))
                        }
                    };
                    format!("\"\\\"{}\\\": \" {value}", a.name)
                })
                .collect();
            let body = if args.is_empty() { String::new() } else { args.join(" \", \" ") };
            format!("\"{}\\\", \\\"args\\\": {{\" {}", t.name, body)
        })
        .collect();
    if with_done {
        alternatives.push("\"done\\\", \\\"args\\\": {\"".to_string());
    }
    let repeat = if only.is_some() { "" } else { " ( \", \" one ){0,2}" };
    format!(
        "root ::= \"[\" one{repeat} \"]\"\none ::= \"{{\\\"tool\\\": \\\"\" call \"}}}}\"\ncall ::= ( {} )\nint ::= [0-9] | [1-9] [0-9] | [1-9] [0-9] [0-9]\n",
        alternatives.join("\n         | ")
    )
}

/// Worked examples shown to the model as earlier turns, one or two per tool.
/// Kept apart from the phrasings in `ojp-cli tool-eval`, which only reports.
const EXAMPLES: &[(&str, &str)] = &[
    ("Set a timer for 20 minutes.", r#"[{"tool": "set_timer", "args": {"minutes": 20}}]"#),
    ("Turn the sound up to 65.", r#"[{"tool": "volume", "args": {"level": 65}}]"#),
    ("Silence the speakers.", r#"[{"tool": "mute", "args": {"state": "on"}}]"#),
    ("Bring the sound back.", r#"[{"tool": "mute", "args": {"state": "off"}}]"#),
    ("Play the next song.", r#"[{"tool": "media", "args": {"action": "next"}}]"#),
    ("Hit pause on the video.", r#"[{"tool": "media", "args": {"action": "play_pause"}}]"#),
    ("Open the file manager.", r#"[{"tool": "open_app", "args": {"name": "file manager"}}]"#),
    ("Take me to wikipedia.org.", r#"[{"tool": "open_url", "args": {"url": "https://wikipedia.org"}}]"#),
    ("Note to self: call mom on Sunday.", r#"[{"tool": "note_add", "args": {"text": "call mom on Sunday"}}]"#),
    ("What is 45 plus 38?", r#"[{"tool": "calculate", "args": {"expression": "45+38"}}]"#),
    ("What's the current time?", r#"[{"tool": "get_time", "args": {}}]"#),
    ("Is my laptop charged?", r#"[{"tool": "system_status", "args": {}}]"#),
    ("Which track is on?", r#"[{"tool": "now_playing", "args": {}}]"#),
    ("What did I copy?", r#"[{"tool": "clipboard", "args": {}}]"#),
    ("Click at 200, 120 in the browser window.", r#"[{"tool": "click_window", "args": {"window": "browser", "x": 200, "y": 120}}]"#),
    ("Type hello world.", r#"[{"tool": "type_text", "args": {"text": "hello world"}}]"#),
    ("Press control S.", r#"[{"tool": "press_keys", "args": {"keys": "ctrl+s"}}]"#),
    ("Press Ctrl+C.", r#"[{"tool": "press_keys", "args": {"keys": "ctrl+c"}}]"#),
    ("Hit alt tab.", r#"[{"tool": "press_keys", "args": {"keys": "alt+tab"}}]"#),
    ("Which windows do I have open?", r#"[{"tool": "list_windows", "args": {}}]"#),
    ("Scroll down in the browser.", r#"[{"tool": "scroll_window", "args": {"window": "browser", "direction": "down"}}]"#),
    ("Locate my vacation photos.", r#"[{"tool": "find_files", "args": {"query": "vacation"}}]"#),
    ("Remind me to stretch in 30 minutes.", r#"[{"tool": "remind", "args": {"minutes": 30, "text": "stretch"}}]"#),
    ("What reminders do I have?", r#"[{"tool": "reminders_list", "args": {}}]"#),
    ("Open the browser and set a timer for 5 minutes.", r#"[{"tool": "open_app", "args": {"name": "browser"}}, {"tool": "set_timer", "args": {"minutes": 5}}]"#),
    ("Mute the sound and tell me the time.", r#"[{"tool": "mute", "args": {"state": "on"}}, {"tool": "get_time", "args": {}}]"#),
    ("What files are in my Documents folder?", r#"[{"tool": "list_dir", "args": {"path": "~/Documents"}}]"#),
    ("Show me what's inside notes.txt in my Documents.", r#"[{"tool": "read_file", "args": {"path": "~/Documents/notes.txt"}}]"#),
    ("Save the text hello into hi.txt in my Documents folder.", r#"[{"tool": "write_file", "args": {"path": "~/Documents/hi.txt", "text": "hello"}}]"#),
    ("Run ls in my Downloads folder.", r#"[{"tool": "run_command", "args": {"command": "ls ~/Downloads"}}]"#),
    ("Check my files and tell me what my wifi password is.", r#"[{"tool": "search_text", "args": {"query": "wifi password"}}]"#),
    ("Which of my files mentions the passport number?", r#"[{"tool": "search_text", "args": {"query": "passport number"}}]"#),
    ("Search the web for rust tutorials.", r#"[{"tool": "web_search", "args": {"query": "rust tutorials"}}]"#),
    ("Read the page at https://example.org.", r#"[{"tool": "web_fetch", "args": {"url": "https://example.org"}}]"#),
    ("Remember that my sister is called Mia.", r#"[{"tool": "remember", "args": {"text": "my sister is called Mia"}}]"#),
    ("Look up what I told you about my allergies.", r#"[{"tool": "recall", "args": {"query": "allergies"}}]"#),
    ("What do I like to drink?", r#"[{"tool": "recall", "args": {"query": "drink"}}]"#),
    ("What is my dog called?", r#"[{"tool": "recall", "args": {"query": "dog"}}]"#),
    ("What do you remember about me?", r#"[{"tool": "memories_list", "args": {}}]"#),
    ("Which tags do you use for my memories?", r#"[{"tool": "tags_list", "args": {}}]"#),
    ("Add a tag called gardening for plants and flowers.", r#"[{"tool": "tag_add", "args": {"name": "gardening", "words": "plants, flowers"}}]"#),
    ("Forget that I work on Tuesdays.", r#"[{"tool": "forget", "args": {"query": "work on Tuesdays"}}]"#),
    ("Show me what I wrote down.", r#"[{"tool": "notes_list", "args": {}}]"#),
];

/// Worked examples for the phone-only tools.
const ANDROID_EXAMPLES: &[(&str, &str)] = &[
    ("Switch off the Wi-Fi.", r#"[{"tool": "wifi", "args": {"state": "off"}}]"#),
    ("Turn Bluetooth back on.", r#"[{"tool": "bluetooth", "args": {"state": "on"}}]"#),
    ("Put the phone in airplane mode.", r#"[{"tool": "airplane", "args": {"state": "on"}}]"#),
    ("Make the screen dimmer, around 20%.", r#"[{"tool": "brightness", "args": {"level": "20"}}]"#),
    ("Put the brightness back on automatic.", r#"[{"tool": "brightness", "args": {"level": "auto"}}]"#),
    ("Grab a screenshot.", r#"[{"tool": "screenshot", "args": {}}]"#),
    ("What Wi-Fi network am I connected to?", r#"[{"tool": "phone_read", "args": {"command": "cmd wifi status"}}]"#),
    ("What is my IP address?", r#"[{"tool": "phone_read", "args": {"command": "ip -o addr"}}]"#),
    ("Tell me about my internet connection.", r#"[{"tool": "phone_read", "args": {"command": "ip -o addr"}}, {"tool": "phone_read", "args": {"command": "ip route"}}]"#),
    ("Do I have a VPN or WireGuard connection?", r#"[{"tool": "phone_read", "args": {"command": "ip -o addr"}}, {"tool": "phone_read", "args": {"command": "wg show"}}]"#),
    ("Turn on the flashlight.", r#"[{"tool": "flashlight", "args": {"state": "on"}}]"#),
    ("Wake me up at 7:30.", r#"[{"tool": "alarm", "args": {"hour": 7, "minute": 30}}]"#),
    ("Call Mum.", r#"[{"tool": "call", "args": {"who": "Mum"}}]"#),
    ("Phone 020 7946 0000.", r#"[{"tool": "call", "args": {"who": "020 7946 0000"}}]"#),
    ("Text Sam that I'm running late.", r#"[{"tool": "text_message", "args": {"to": "Sam", "message": "I'm running late"}}]"#),
    ("Open the Wi-Fi settings.", r#"[{"tool": "open_settings", "args": {"page": "wifi"}}]"#),
    ("Why won't the internet load even though I'm on Wi-Fi?", r#"[{"tool": "diagnose_internet", "args": {}}]"#),
    ("My connection is connected but nothing opens, find out why.", r#"[{"tool": "diagnose_internet", "args": {}}]"#),
    ("Using Shizuku, see why the internet won't load.", r#"[{"tool": "diagnose_internet", "args": {}}]"#),
    ("Using Shizuku, how many apps do I have installed?", r#"[{"tool": "phone_read", "args": {"command": "pm list packages -3"}}]"#),
    ("Which Android version is this?", r#"[{"tool": "phone_read", "args": {"command": "getprop ro.build.version.release"}}]"#),
    ("How much storage do I have left?", r#"[{"tool": "phone_read", "args": {"command": "df -h /sdcard"}}]"#),
    ("What is the screen brightness set to?", r#"[{"tool": "phone_read", "args": {"command": "settings get system screen_brightness"}}]"#),
    ("Set the screen timeout to one minute.", r#"[{"tool": "adb_shell", "args": {"command": "settings put system screen_off_timeout 60000"}}]"#),
    ("What apps do I have installed?", r#"[{"tool": "phone_read", "args": {"command": "pm list packages -3"}}]"#),
    ("Is my Bluetooth on?", r#"[{"tool": "phone_read", "args": {"command": "settings get global bluetooth_on"}}]"#),
    ("What phone model is this?", r#"[{"tool": "phone_read", "args": {"command": "getprop ro.product.model"}}]"#),
    ("Is auto brightness on?", r#"[{"tool": "phone_read", "args": {"command": "settings get system screen_brightness_mode"}}]"#),
    ("Is my Wi-Fi turned on?", r#"[{"tool": "phone_read", "args": {"command": "settings get global wifi_on"}}]"#),
    ("How much battery is left?", r#"[{"tool": "phone_read", "args": {"command": "dumpsys battery"}}]"#),
];

/// Extra instructions for Qwen3.5-based models only (their planner guessed file names and mixed
/// up the user's files with remembered facts).
const QWEN35_RULES: &str = "\nThe user's own files and documents (a resume, budget, recipes, taxes, notes files) are on this computer: use find_files, search_text or read_file for them, never recall. recall is only for facts the user told you in chat. Call read_file only with an exact path the user gave or find_files returned; when you only know a loose file name (resume, recipes, budget), call find_files first; use search_text to look for words inside files.";

const QWEN35_EXAMPLES: &[(&str, &str)] = &[
    ("What does my lease say about pets?", r#"[{"tool": "find_files", "args": {"query": "lease"}}]"#),
    ("What is the deductible in my insurance paperwork?", r#"[{"tool": "find_files", "args": {"query": "insurance"}}]"#),
    ("Summarize my cover letter.", r#"[{"tool": "find_files", "args": {"query": "cover letter"}}]"#),
];

/// What a tool call did.
pub struct Outcome {
    pub tool: &'static str,
    pub kind: Kind,
    /// The parsed call, for display and tests.
    pub call: Value,
    /// The tool's output: a confirmation (Act) or the looked-up facts (Read).
    pub text: String,
}

/// The result of running the calls for one request.
pub struct Run {
    /// Calls that ran, in order.
    pub outcomes: Vec<Outcome>,
    /// The first call that failed, after which nothing more was run.
    pub error: Option<anyhow::Error>,
}

/// One round of an agent task: the calls the model made and what came back.
pub struct Step {
    pub calls: Vec<Value>,
    pub results: Vec<String>,
}

/// Ask the model for the first one to three tool calls (grammar-constrained).
pub fn ask(model: &mut Model, template: Template, request: &str) -> Result<Vec<Value>> {
    plan(model, template, request, &[])
}

/// Ask the model what to do next, given what earlier steps found. After the
/// first step it may also answer `done`.
/// The planner's chat prompt: tool list, worked examples, the request and what earlier steps found.
fn planner_messages(template: Template, request: &str, steps: &[Step], with_done: bool) -> Vec<ChatMessage> {
    let mut system = system_prompt_for(with_done);
    let qwen35 = template.qwen35_tuned();
    if qwen35 {
        system.push_str(QWEN35_RULES);
    }
    let mut messages = vec![ChatMessage::new(Role::System, system)];
    let extra: &[(&str, &str)] = if qwen35 { QWEN35_EXAMPLES } else { &[] };
    let phone = phone_mode();
    let have = active();
    // Examples that use a tool this device doesn't have would only mislead the model.
    let usable = |calls: &str| have.iter().any(|t| calls.contains(&format!("\"tool\": \"{}\"", t.name))) && {
        serde_json::from_str::<Vec<Value>>(calls).is_ok_and(|v| v.iter().all(|c| have.iter().any(|t| c["tool"] == t.name)))
    };
    let phone_examples: &[(&str, &str)] = if phone { ANDROID_EXAMPLES } else { &[] };
    for (user, calls) in EXAMPLES.iter().chain(extra).chain(phone_examples) {
        if usable(calls) {
            messages.push(ChatMessage::new(Role::User, *user));
            messages.push(ChatMessage::new(Role::Assistant, *calls));
        }
    }
    // One worked example of a task that takes several rounds.
    const NEXT: &str = "If the request needs another step, give the next call; otherwise answer [{\"tool\": \"done\", \"args\": {}}].";
    let multi_round: Vec<(Role, String)> = if phone { Vec::new() } else { vec![
        (Role::User, "Find my groceries list and read it to me.".to_string()),
        (Role::Assistant, r#"[{"tool": "find_files", "args": {"query": "groceries"}}]"#.to_string()),
        (Role::User, format!("Results:\n1 match(es):\n~/Documents/groceries.txt\n{NEXT}")),
        (Role::Assistant, r#"[{"tool": "read_file", "args": {"path": "~/Documents/groceries.txt"}}]"#.to_string()),
        (Role::User, format!("Results:\n~/Documents/groceries.txt:\nmilk, eggs, bread\n{NEXT}")),
        (Role::Assistant, r#"[{"tool": "done", "args": {}}]"#.to_string()),
    ] };
    for (role, text) in multi_round {
        messages.push(ChatMessage::new(role, text));
    }
    messages.push(ChatMessage::new(Role::User, request));
    for step in steps {
        messages.push(ChatMessage::new(Role::Assistant, Value::Array(step.calls.clone()).to_string()));
        let results: Vec<String> = step.results.iter().map(|r| clip_result(r)).collect();
        messages.push(ChatMessage::new(
            Role::User,
            format!("Results:\n{}\n{NEXT}", results.join("\n")),
        ));
    }
    messages
}

/// What every first-step planner prompt shares (see `Model::set_prefix_hint`).
fn hint_planner_prefix(model: &mut Model, template: Template) {
    let render = |request: &str| template.render(&planner_messages(template, request, &[], false), true);
    model.set_prefix_hint(Seq::Tool, &[&render("hello"), &render("what time is it")]);
}

pub fn plan(model: &mut Model, template: Template, request: &str, steps: &[Step]) -> Result<Vec<Value>> {
    let with_done = !steps.is_empty();
    if !with_done {
        hint_planner_prefix(model, template);
    }
    let messages = planner_messages(template, request, steps, with_done);
    let prompt = template.render(&messages, true);
    // SAFETY: llama_sampler_init_grammar parses the grammar during the call.
    let grammar = unsafe { LlamaSampler::grammar(model.llama().model(), &grammar(with_done), "root") }.context("tool grammar rejected")?;
    let greedy = LlamaSampler::greedy().context("greedy sampler")?;
    let mut sampler = LlamaSampler::chain(vec![grammar, greedy], true).context("sampler chain")?;
    let text = model.complete(Seq::Tool, &prompt, &mut sampler, 200, &mut |_| {})?;
    match serde_json::from_str::<Value>(text.trim()) {
        Ok(Value::Array(calls)) if !calls.is_empty() => Ok(calls),
        _ => bail!("tool calls didn't parse: {text:?}"),
    }
}


/// A linear classifier over tool names (plus "multi") on the router model's hidden
/// state at the router prompt (scripts/make-tool-probe.sh). When it is confident the
/// request needs exactly one known tool, only that tool's call is generated, from a
/// short prompt, instead of choosing among every tool with a 2,000-token prompt.
pub struct ToolProbe {
    labels: Vec<String>,
    weights: Vec<Vec<f32>>,
    bias: Vec<f32>,
}

/// Below this probability the full planner decides instead.
const TOOL_PROBE_MIN_CONFIDENCE: f32 = 0.6;

impl ToolProbe {
    pub fn load(path: &std::path::Path) -> Result<ToolProbe> {
        let v: Value = serde_json::from_slice(&std::fs::read(path)?)?;
        let labels: Vec<String> = serde_json::from_value(v["labels"].clone())?;
        let weights: Vec<Vec<f32>> = serde_json::from_value(v["weights"].clone())?;
        let bias: Vec<f32> = serde_json::from_value(v["bias"].clone())?;
        if labels.is_empty() || weights.len() != labels.len() || bias.len() != labels.len() || weights.iter().any(|w| w.len() != weights[0].len()) {
            bail!("tool probe has the wrong shape");
        }
        Ok(ToolProbe { labels, weights, bias })
    }

    /// `<router file>.tools.json`, when it exists.
    pub fn find(router: &std::path::Path) -> Option<ToolProbe> {
        let mut name = router.as_os_str().to_owned();
        name.push(".tools.json");
        ToolProbe::load(std::path::Path::new(&name)).ok()
    }

    /// The most likely tool and its probability, if it is a single real tool.
    fn predict(&self, hidden: &[f32]) -> Option<(&str, f32)> {
        if hidden.len() != self.weights[0].len() {
            return None;
        }
        let scores: Vec<f32> = self.weights.iter().zip(&self.bias).map(|(w, b)| b + w.iter().zip(hidden).map(|(w, h)| w * h).sum::<f32>()).collect();
        let max = scores.iter().cloned().fold(f32::MIN, f32::max);
        let total: f32 = scores.iter().map(|s| (s - max).exp()).sum();
        let (i, best) = scores.iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1))?;
        let label = self.labels[i].as_str();
        (label != "multi" && active().iter().any(|t| t.name == label)).then(|| (label, 1.0 / total * (best - max).exp()))
    }
}

/// `ask`, taking the fast path when a tool probe is confident. `hidden` is the
/// router model's state for this request (see `Router::hidden`).
pub fn ask_fast(model: &mut Model, template: Template, probe: Option<&ToolProbe>, hidden: Option<&[f32]>, request: &str) -> Result<Vec<Value>> {
    // On a phone the tool probe knows nothing about the phone's own tools (it was fitted before they existed), so
    // the planner decides there, from its examples.
    if phone_mode() {
        return ask(model, template, request);
    }
    if let (Some(probe), Some(hidden)) = (probe, hidden)
        && let Some((tool, p)) = probe.predict(hidden)
        && p >= TOOL_PROBE_MIN_CONFIDENCE
        && (tool != "read_file" || has_path(request))
        && let Ok(calls) = plan_forced(model, template, request, tool)
    {
        return Ok(calls);
    }
    ask(model, template, request)
}

/// Whether the request names a file path or a file with an extension (read_file needs an exact path;
/// with only a loose name the full planner should find the file first).
fn has_path(request: &str) -> bool {
    request.split_whitespace().any(|w| {
        let w = w.trim_matches(|c: char| !c.is_alphanumeric() && c != '/' && c != '.' && c != '~' && c != '_' && c != '-');
        w.contains('/') || w.rsplit_once('.').is_some_and(|(stem, ext)| !stem.is_empty() && (2..=4).contains(&ext.len()) && ext.chars().all(|c| c.is_ascii_alphanumeric()))
    })
}

/// Generate the call for one known tool. The prompt is the planner's own (fixed tool
/// list and examples, so its cache is reused), but the grammar allows only that tool:
/// the probe has chosen the tool, the model only writes the arguments.
fn plan_forced(model: &mut Model, template: Template, request: &str, tool: &str) -> Result<Vec<Value>> {
    hint_planner_prefix(model, template);
    let messages = planner_messages(template, request, &[], false);
    let prompt = template.render(&messages, true);
    // SAFETY: llama_sampler_init_grammar parses the grammar during the call.
    let grammar = unsafe { LlamaSampler::grammar(model.llama().model(), &grammar_for(false, Some(tool)), "root") }.context("tool grammar rejected")?;
    let greedy = LlamaSampler::greedy().context("greedy sampler")?;
    let mut sampler = LlamaSampler::chain(vec![grammar, greedy], true).context("sampler chain")?;
    let text = model.complete(Seq::Tool, &prompt, &mut sampler, 150, &mut |_| {})?;
    match serde_json::from_str::<Value>(text.trim()) {
        Ok(Value::Array(calls)) if calls.len() == 1 => Ok(calls),
        _ => bail!("forced tool call didn't parse: {text:?}"),
    }
}

/// Ask the model to file a memory: up to three tags from the vocabulary and a
/// summary of at most 90 characters (grammar-constrained, so it can only pick
/// existing tags and never invents new ones).
pub fn file_memory(model: &mut Model, template: Template, text: &str) -> Result<(Vec<String>, String)> {
    let mut tags: Vec<String> = crate::memory::vocabulary().into_iter().map(|(t, _)| t).collect();
    tags.push(crate::memory::OTHER.into());
    let options: Vec<String> = tags.iter().map(|t| format!("\"\\\"{t}\\\"\"")).collect();
    let grammar = format!(
        "root ::= \"{{\\\"tags\\\": [\" tag ( \", \" tag ){{0,2}} \"], \\\"summary\\\": \\\"\" [^\"\\\\\\n]{{1,90}} \"\\\"}}\"\ntag ::= {}\n",
        options.join(" | ")
    );
    let messages = [
        ChatMessage::new(
            Role::System,
            format!(
                "You file notes about a user. Pick the 1 to 3 tags that fit best from: {}. Then write a summary of at most 90 characters that keeps the key facts (names, dates, numbers). Reply with JSON only.",
                tags.join(", ")
            ),
        ),
        ChatMessage::new(Role::User, text),
    ];
    let prompt = template.render(&messages, true);
    // SAFETY: llama_sampler_init_grammar parses the grammar during the call.
    let g = unsafe { LlamaSampler::grammar(model.llama().model(), &grammar, "root") }.context("filing grammar rejected")?;
    let greedy = LlamaSampler::greedy().context("greedy sampler")?;
    let mut sampler = LlamaSampler::chain(vec![g, greedy], true).context("sampler chain")?;
    let out = model.complete(Seq::Route, &prompt, &mut sampler, 120, &mut |_| {})?;
    let v: Value = serde_json::from_str(out.trim()).with_context(|| format!("filing didn't parse: {out:?}"))?;
    let picked: Vec<String> = v["tags"].as_array().map(|a| a.iter().filter_map(|t| t.as_str()).map(String::from).collect()).unwrap_or_default();
    let mut unique: Vec<String> = Vec::new();
    for t in picked {
        if tags.contains(&t) && !unique.contains(&t) {
            unique.push(t);
        }
    }
    let summary = v["summary"].as_str().unwrap_or("").trim().to_string();
    if unique.is_empty() || summary.is_empty() {
        bail!("the filing was empty");
    }
    Ok((unique, summary))
}

/// A result trimmed to what fits in the next prompt.
fn clip_result(text: &str) -> String {
    let t: String = text.chars().take(1200).collect();
    if text.chars().count() > 1200 { format!("{t}…") } else { t }
}

/// Is this the "nothing more to do" call?
pub fn is_done(call: &Value) -> bool {
    call["tool"] == "done"
}

fn find(call: &Value) -> Option<&'static Tool> {
    let name = call["tool"].as_str()?;
    brain_tools().into_iter().find(|t| t.name == name)
}

/// Does this call bring in text that someone else wrote (a web page, a file, the
/// clipboard, command output)? Such text can contain instructions meant to trick the assistant.
pub fn reads_untrusted(call: &Value) -> bool {
    matches!(call["tool"].as_str(), Some("web_search" | "web_fetch" | "site_info" | "read_file" | "search_text" | "clipboard" | "run_command" | "check_command" | "adb_shell" | "find_files"))
}

/// Does this call bring the user's private content (files and their names, lists, clipboard, command output)
/// into the conversation?
pub fn reads_private(call: &Value) -> bool {
    matches!(call["tool"].as_str(), Some("read_file" | "search_text" | "clipboard" | "run_command" | "check_command" | "adb_shell" | "recall" | "memories_list" | "notes_list"
        | "find_files" | "list_dir" | "index_folder" | "git_projects" | "trash_file" | "todo_list" | "todo_done" | "todo_remove" | "reminders_list" | "reminder_cancel" | "tags_list" | "list_windows" | "tasks_list"))
}

/// What a call would send out to the internet, if it does.
pub fn sends_out(call: &Value) -> Option<&str> {
    match call["tool"].as_str()? {
        "web_search" => call["args"]["query"].as_str(),
        "web_fetch" | "open_url" => call["args"]["url"].as_str(),
        "site_info" => call["args"]["address"].as_str(),
        _ => None,
    }
}

/// Is this a call that saves something to long-term memory?
pub fn writes_memory(call: &Value) -> bool {
    call["tool"] == "remember"
}

/// Does this call explore (list, search, read), so its result may call for another step?
pub fn is_explore(call: &Value) -> bool {
    find(call).is_some_and(|t| t.explore)
}

/// A `phone_read` whose command isn't a read-only lookup is an `adb_shell` call (which asks the user first);
/// the model often picks the lookup tool for "turn it off".
pub fn normalize(call: &Value) -> Value {
    if call["tool"] == "phone_read" && !crate::tools_android::is_lookup(call["args"]["command"].as_str().unwrap_or("")) {
        let mut c = call.clone();
        c["tool"] = Value::String("adb_shell".into());
        return c;
    }
    // Commands for the internet (curl, dig, whois) can't reach it from check_command's service, and curl's
    // output is cut off before the useful part of a page: the web tools do these properly, and need no yes.
    if matches!(call["tool"].as_str(), Some("run_command" | "check_command")) && !phone_mode() && crate::tools_ext::internet_on()
        && let Some((tool, arg, value)) = crate::site::instead_of_command(call["args"]["command"].as_str().unwrap_or(""))
    {
        return serde_json::json!({"tool": tool, "args": {arg: value}});
    }
    // A command that only looks needs no yes: it runs where it can't do anything else.
    if call["tool"] == "run_command" && !phone_mode() && crate::commands::is_lookup(call["args"]["command"].as_str().unwrap_or("")) {
        let mut c = call.clone();
        c["tool"] = Value::String("check_command".into());
        return c;
    }
    call.clone()
}

/// If this call changes something that matters, a plain-words description of
/// what it would do, to show the user before asking. `Err` if it can't be done at all.
pub fn needs_confirmation(call: &Value) -> Option<Result<String>> {
    let tool = find(call)?;
    if tool.risk != Risk::Confirm {
        return None;
    }
    // A shell command that only looks at things needs no yes, even when the model chose the asking tool for it.
    if tool.name == "adb_shell" && crate::tools_android::is_lookup(call["args"]["command"].as_str().unwrap_or("")) {
        return None;
    }
    if pre_approved(call) {
        return None;
    }
    let args = &call["args"];
    Some(match tool.name {
        "write_file" => ext::write_plan(args["path"].as_str().unwrap_or(""), args["text"].as_str().unwrap_or("")),
        "trash_file" => ext::trash_plan(args["path"].as_str().unwrap_or("")),
        "run_command" => {
            let command = args["command"].as_str().unwrap_or("");
            match crate::commands::refusal(command) {
                Some(why) => Err(anyhow::anyhow!(why)),
                None => Ok(format!("run this command: {command}")),
            }
        }
        "adb_shell" => Ok(format!("run this on the phone with adb permissions: {}", args["command"].as_str().unwrap_or(""))),
        "root_command" => Ok(format!("run this as root: {}", args["command"].as_str().unwrap_or(""))),
        "click_window" => Ok(format!("click at ({}, {}) in the window {:?} with my own mouse (yours doesn't move)", args["x"], args["y"], args["window"].as_str().unwrap_or(""))),
        "type_text" => Ok(format!("type {:?} with my own keyboard (yours isn't used)", args["text"].as_str().unwrap_or(""))),
        "press_keys" => Ok(format!("press {} with my own keyboard (yours isn't used)", args["keys"].as_str().unwrap_or(""))),
        "forget" => crate::memory::forget_matches(args["query"].as_str().unwrap_or("")).and_then(|m| {
            if m.len() > 5 {
                anyhow::bail!("that matches {} memories; be more specific", m.len());
            }
            Ok(format!("forget: {}", m.iter().map(|x| format!("\"{}\"", x.text)).collect::<Vec<_>>().join(", ")))
        }),
        other => Ok(format!("use {other}")),
    })
}

/// A command the user allowed for good: in `[tools] allow`, or a script of the assistant's own they agreed to.
fn pre_approved(call: &Value) -> bool {
    call["tool"] == "run_command" && crate::commands::allowed(call["args"]["command"].as_str().unwrap_or(""))
}

/// Run calls one after another; stops at the first that fails. Calls that
/// need the user's OK are refused here (see [`run_confirmed`]).
pub fn run_calls(calls: &[Value]) -> Run {
    let mut outcomes = Vec::new();
    for call in calls {
        match run_call(call) {
            Ok(o) => outcomes.push(o),
            Err(e) => return Run { outcomes, error: Some(e) },
        }
    }
    Run { outcomes, error: None }
}

/// Run a parsed call `{"tool": ..., "args": {...}}`. Calls that change
/// something that matters are refused: they go through the user first.
pub fn run_call(call: &Value) -> Result<Outcome> {
    if find(call).is_some_and(|t| t.risk == Risk::Confirm) && !pre_approved(call) {
        bail!("that needs your OK first");
    }
    run_trusted(call)
}

/// Run a call the user has agreed to (or typed themselves).
pub fn run_confirmed(call: &Value) -> Result<Outcome> {
    run_trusted(call)
}

/// Run calls the user typed as commands: they asked for exactly that, so no
/// second question is needed. Stops at the first failure.
pub fn run_typed(calls: &[Value]) -> Run {
    let mut outcomes = Vec::new();
    for call in calls {
        match run_trusted(call) {
            Ok(o) => outcomes.push(o),
            Err(e) => return Run { outcomes, error: Some(e) },
        }
    }
    Run { outcomes, error: None }
}

fn run_trusted(call: &Value) -> Result<Outcome> {
    // Off by default: calls carry what the user talks about, and ojpd's output is kept in the system log.
    if std::env::var_os("OJP_LOG_CALLS").is_some() {
        eprintln!("[tool call: {call}]");
    }
    let name = call["tool"].as_str().context("no tool name")?;
    let tool = find(call).with_context(|| format!("unknown tool {name:?}"))?;
    let text = match (tool.run)(&call["args"]) {
        Ok(t) => t,
        Err(e) if name == "read_file" && format!("{e:#}").contains("doesn't exist") => {
            // A guessed path ("recipe.txt" for recipes.txt): if exactly one file in the home folder
            // matches the name's stem, read that one instead of failing.
            let path = call["args"]["path"].as_str().unwrap_or("");
            let stem = Path::new(path).file_stem().and_then(|s| s.to_str()).unwrap_or("");
            let found = find_files(stem).ok().and_then(|r| {
                let mut lines = r.lines();
                (lines.next()? .starts_with("1 match")).then(|| lines.next().map(str::to_string)).flatten()
            });
            let Some(found) = found else { return Err(e) };
            let mut fixed = call.clone();
            fixed["args"]["path"] = Value::String(found.clone());
            let text = ext::read_file(&found).map_err(|_| e)?;
            return Ok(Outcome { tool: tool.name, kind: tool.kind, call: fixed, text });
        }
        Err(e) => return Err(e),
    };
    Ok(Outcome { tool: tool.name, kind: tool.kind, call: call.clone(), text })
}

/// A short readable form of a call, e.g. `volume(level=40)`.
pub fn describe_call(call: &Value) -> String {
    let name = call["tool"].as_str().unwrap_or("?");
    let args: Vec<String> = call["args"]
        .as_object()
        .map(|o| o.iter().map(|(k, v)| format!("{k}={}", v.as_str().map_or_else(|| v.to_string(), str::to_string))).collect())
        .unwrap_or_default();
    format!("{name}({})", args.join(", "))
}

// --- typed commands -------------------------------------------------------

/// Typed shortcuts: (command, tool, fixed argument value if any).
const COMMANDS: &[(&str, &str, Option<&str>)] = &[
    ("timer", "set_timer", None),
    ("remind", "remind", None),
    ("reminders", "reminders_list", None),
    ("volume", "volume", None),
    ("vol", "volume", None),
    ("mute", "mute", Some("on")),
    ("unmute", "mute", Some("off")),
    ("pause", "media", Some("play_pause")),
    ("play", "media", Some("play_pause")),
    ("next", "media", Some("next")),
    ("prev", "media", Some("previous")),
    ("previous", "media", Some("previous")),
    ("open", "open_app", None),
    ("url", "open_url", None),
    ("note", "note_add", None),
    ("notes", "notes_list", None),
    ("calc", "calculate", None),
    ("time", "get_time", None),
    ("date", "get_time", None),
    ("status", "system_status", None),
    ("playing", "now_playing", None),
    ("clipboard", "clipboard", None),
    ("find", "find_files", None),
    ("ls", "list_dir", None),
    ("read", "read_file", None),
    ("write", "write_file", None),
    ("run", "run_command", None),
    ("search", "web_search", None),
    ("grep", "search_text", None),
    ("remember", "remember", None),
    ("recall", "recall", None),
    ("memories", "memories_list", None),
    ("forget", "forget", None),
    ("tags", "tags_list", None),
    ("tag", "tag_add", None),
    ("fetch", "web_fetch", None),
    ("windows", "list_windows", None),
    ("click", "click_window", None),
    ("typetext", "type_text", None),
    ("keys", "press_keys", None),
    ("scroll", "scroll_window", None),
];

/// The list of typed commands, for `/help`.
pub fn help() -> String {
    let mut s = String::from("Type a request in plain words, or use a command:\n");
    for t in active() {
        let usage: Vec<String> = t.args.iter().map(|a| format!("<{}>", a.name)).collect();
        let commands: Vec<&str> = COMMANDS.iter().filter(|c| c.1 == t.name).map(|c| c.0).collect();
        let shown = commands.iter().map(|c| format!("/{c}")).collect::<Vec<_>>().join(" ");
        let fixed = COMMANDS.iter().any(|c| c.1 == t.name && c.2.is_some());
        let args = if fixed || usage.is_empty() { String::new() } else { format!(" {}", usage.join(" ")) };
        s.push_str(&format!("{shown}{args}: {}\n", t.doc));
    }
    s.push_str("/help: this list");
    s
}

/// Parse a typed command such as `/volume 40` into tool calls. `None` means
/// the line is not a command. `Some(Err(text))` is a message to show: a usage
/// hint, or the help text.
pub fn command(line: &str) -> Option<Result<Vec<Value>, String>> {
    let line = line.trim();
    let rest = line.strip_prefix('/')?;
    let (word, arg) = rest.split_once(char::is_whitespace).map_or((rest, ""), |(w, a)| (w, a.trim()));
    let word = word.to_lowercase();
    if word == "help" || word == "?" || word.is_empty() {
        return Some(Err(help()));
    }
    let Some(&(_, tool_name, fixed)) = COMMANDS.iter().find(|c| c.0 == word) else {
        return Some(Err(format!("I don't know the command /{word}. Type /help to see them.")));
    };
    let tool = active().into_iter().find(|t| t.name == tool_name)?;
    let arg = if tool_name == "list_dir" && arg.is_empty() { "~" } else { arg };
    // "/tag add gardening plants, flowers" reads naturally; the word "add" isn't part of the tag.
    let arg = if tool_name == "tag_add" { arg.strip_prefix("add ").map_or(arg, str::trim_start) } else { arg };
    let mut args = serde_json::Map::new();
    if let Some(value) = fixed {
        args.insert(tool.args[0].name.into(), Value::String(value.into()));
    } else if !tool.args.is_empty() {
        // The last argument takes the rest of the line; earlier integers come first.
        let mut remaining = arg;
        for (i, a) in tool.args.iter().enumerate() {
            let last = i + 1 == tool.args.len();
            let (piece, after) = if last { (remaining, "") } else { remaining.split_once(char::is_whitespace).unwrap_or((remaining, "")) };
            let piece = piece.trim();
            let usage = || format!("Usage: /{word} {}", tool.args.iter().map(|a| format!("<{}>", a.name)).collect::<Vec<_>>().join(" "));
            if piece.is_empty() {
                return Some(Err(usage()));
            }
            let value = match &a.kind {
                ArgKind::Int { max } => match piece.trim_end_matches(['m', '%']).parse::<u64>() {
                    Ok(n) if n <= u64::from(*max) => Value::from(n),
                    Ok(_) => return Some(Err(format!("{} must be at most {max}.", a.name))),
                    Err(_) => return Some(Err(usage())),
                },
                ArgKind::Text { .. } => Value::String(piece.to_string()),
                ArgKind::Choice(choices) => match choices.iter().find(|c| c.eq_ignore_ascii_case(piece)) {
                    Some(c) => Value::String((*c).into()),
                    None => return Some(Err(format!("{} must be one of: {}.", a.name, choices.join(", ")))),
                },
            };
            args.insert(a.name.into(), value);
            remaining = after;
        }
    }
    // "/open https://..." means the web address, not an app.
    let tool_name = if tool_name == "open_app" && (arg.starts_with("http://") || arg.starts_with("https://")) {
        args = serde_json::Map::from_iter([("url".to_string(), Value::String(arg.to_string()))]);
        "open_url"
    } else {
        tool_name
    };
    Some(Ok(vec![serde_json::json!({ "tool": tool_name, "args": args })]))
}

/// Names of all tools, for tests and `ojp-cli`.
pub fn names() -> Vec<&'static str> {
    active().into_iter().map(|t| t.name).collect()
}

// The assistant's hands on the desktop (see `desktop`); only on Linux.
#[cfg(target_os = "linux")]
fn desk_windows() -> Result<String> {
    crate::desktop::list_windows()
}
#[cfg(target_os = "linux")]
fn desk_click(window: &str, x: u64, y: u64) -> Result<String> {
    crate::desktop::click(window, x as i32, y as i32, crate::desktop::seat::Button::Left, 1)
}
#[cfg(target_os = "linux")]
fn desk_type(text: &str) -> Result<String> {
    crate::desktop::type_text(text)
}
#[cfg(target_os = "linux")]
fn desk_keys(keys: &str) -> Result<String> {
    crate::desktop::press_keys(keys)
}
#[cfg(target_os = "linux")]
fn desk_scroll(window: &str, down: bool) -> Result<String> {
    crate::desktop::scroll(window, if down { 5 } else { -5 })
}
#[cfg(not(target_os = "linux"))]
fn desk_windows() -> Result<String> {
    bail!("controlling the desktop needs Linux with fht-compositor")
}
#[cfg(not(target_os = "linux"))]
fn desk_click(_: &str, _: u64, _: u64) -> Result<String> {
    desk_windows()
}
#[cfg(not(target_os = "linux"))]
fn desk_type(_: &str) -> Result<String> {
    desk_windows()
}
#[cfg(not(target_os = "linux"))]
fn desk_keys(_: &str) -> Result<String> {
    desk_windows()
}
#[cfg(not(target_os = "linux"))]
fn desk_scroll(_: &str, _: bool) -> Result<String> {
    desk_windows()
}

fn int(args: &Value, key: &str) -> Result<u64> {
    args[key].as_u64().with_context(|| format!("missing integer {key}"))
}

/// A brightness: "auto", or a number (models send it as text or as a number).
fn level_arg(args: &Value) -> Result<String> {
    match &args["level"] {
        Value::Number(n) => Ok(n.to_string()),
        Value::String(s) => Ok(s.trim().trim_end_matches('%').to_lowercase()),
        _ => bail!("missing level (0-100 or auto)"),
    }
}

fn text<'a>(args: &'a Value, key: &str) -> Result<&'a str> {
    args[key].as_str().with_context(|| format!("missing {key}"))
}

fn dry_run() -> bool {
    std::env::var("OJP_TOOLS_DRY_RUN").is_ok_and(|v| v == "1")
}

/// Run an action command (skipped under dry run).
fn run(program: &str, args: &[&str]) -> Result<()> {
    if dry_run() {
        eprintln!("[dry run: {program} {}]", args.join(" "));
        return Ok(());
    }
    let status = Command::new(program).args(args).status().with_context(|| format!("couldn't run {program}"))?;
    if !status.success() {
        bail!("{program} exited with {status}");
    }
    Ok(())
}

/// Run a read-only command and return its trimmed output.
fn capture(program: &str, args: &[&str]) -> Result<String> {
    let out = Command::new(program).args(args).output().with_context(|| format!("couldn't run {program}"))?;
    if !out.status.success() {
        bail!("{program} exited with {}", out.status);
    }
    Ok(String::from_utf8_lossy(&out.stdout).trim().to_string())
}

fn volume(level: u64) -> Result<String> {
    if cfg!(target_os = "android") {
        return crate::tools_android::volume(level);
    }
    let level = level.min(100);
    run("wpctl", &["set-volume", "@DEFAULT_AUDIO_SINK@", &format!("{level}%")])?;
    Ok(format!("Volume set to {level}%."))
}

fn mute(state: &str) -> Result<String> {
    let on = state == "on";
    if cfg!(target_os = "android") {
        return crate::tools_android::mute(on);
    }
    run("wpctl", &["set-mute", "@DEFAULT_AUDIO_SINK@", if on { "1" } else { "0" }])?;
    Ok(if on { "Muted.".into() } else { "Unmuted.".into() })
}

fn media(action: &str) -> Result<String> {
    if cfg!(target_os = "android") {
        return crate::tools_android::media(action);
    }
    let (command, said) = match action {
        "play_pause" => ("play-pause", "Toggled play/pause."),
        "next" => ("next", "Skipped to the next track."),
        "previous" => ("previous", "Back to the previous track."),
        other => bail!("unknown media action {other:?}"),
    };
    #[cfg(target_os = "linux")]
    if let Some(player) = players()?.into_iter().next() {
        let method = match action {
            "next" => "Next",
            "previous" => "Previous",
            _ => "PlayPause",
        };
        run("busctl", &["--user", "--quiet", "call", &player.0, MPRIS_PATH, MPRIS_PLAYER, method])?;
        return Ok(said.into());
    }
    if cfg!(target_os = "linux") {
        bail!("no music or video player is open");
    }
    run("playerctl", &[command])?;
    Ok(said.into())
}

fn set_timer(minutes: u64) -> Result<String> {
    if minutes == 0 {
        bail!("a timer needs at least one minute");
    }
    schedule(minutes, &format!("Your {minutes}-minute timer is done."))?;
    Ok(format!("Timer set for {minutes} minute{}.", if minutes == 1 { "" } else { "s" }))
}

fn remind(minutes: u64, what: &str) -> Result<String> {
    if minutes == 0 {
        bail!("a reminder needs at least one minute");
    }
    let what = what.trim();
    if what.is_empty() {
        bail!("remind you about what?");
    }
    schedule(minutes, what)?;
    Ok(format!("I'll remind you to {what} in {minutes} minute{}.", if minutes == 1 { "" } else { "s" }))
}

thread_local! {
    /// Set while a background task runs on this thread: it may not leave more tasks.
    pub static IN_TASK: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

fn task_add(text: &str) -> Result<String> {
    if IN_TASK.with(std::cell::Cell::get) {
        bail!("this is already a background task; do the work now instead");
    }
    let t = crate::tasks::add(text)?;
    Ok(format!("Saved as task #{}. It is done when the computer is free (no game, nobody asking anything); the user sees how it's going with /tasks, and approves anything that needs their OK there.", t.id))
}

fn reminder_add(what: &str, when: &str) -> Result<String> {
    let what = what.trim();
    if what.is_empty() {
        bail!("remind you about what?");
    }
    let now = crate::when::now();
    let every = crate::when::Every::parse(when)?;
    let at = match &every {
        Some(e) => e.next(now, now),
        None => crate::when::parse(when, now)?,
    };
    if dry_run() {
        eprintln!("[dry run: reminder {}: {what}]", crate::when::say(at, now));
    } else {
        crate::reminders::add_at(crate::when::epoch(at), what, &every.as_ref().map(|e| e.store()).unwrap_or_default())?;
        crate::reminders::start_watcher();
    }
    Ok(match every {
        Some(e) => format!("Reminder set for {}, starting {}: {what}", e.say(), crate::when::say(at, now)),
        None => format!("Reminder set for {}: {what}", crate::when::say(at, now)),
    })
}

/// Store a timer or reminder (kept even if the app is closed) and make sure
/// the thread that announces them is running.
fn schedule(minutes: u64, text: &str) -> Result<()> {
    if dry_run() {
        eprintln!("[dry run: reminder in {minutes} min: {text}]");
        return Ok(());
    }
    crate::reminders::add(minutes, text)?;
    if cfg!(target_os = "android") {
        // The phone's alarm service notifies, even with the app closed.
        return crate::tools_android::schedule(crate::reminders::now() + minutes * 60, text);
    }
    crate::reminders::start_watcher();
    Ok(())
}

fn reminders_list() -> Result<String> {
    if cfg!(target_os = "android") {
        // Nothing here announces them; the phone's alarm service does, so drop the ones already rung.
        let _ = crate::reminders::take_due(crate::reminders::now());
    }
    let list = crate::reminders::list();
    if list.is_empty() {
        return Ok("There are no pending timers or reminders.".into());
    }
    let now = crate::reminders::now();
    let lines: Vec<String> = list
        .iter()
        .map(|r| {
            let repeats = r.repeats().map_or_else(String::new, |e| format!(" ({e})"));
            format!("{}, {}: {}{repeats}", crate::when::say(crate::when::local(r.due), crate::when::local(now)), crate::reminders::describe(r.due, now), r.text)
        })
        .collect();
    Ok(format!("{} pending:\n{}", list.len(), lines.join("\n")))
}

/// An app's name as asked for, without words that name no app: "the mail app" is "mail" ("app" would match
/// unrelated ones, such as "Application Style"). Desktop and phone both look apps up with it.
pub(crate) fn app_query(name: &str) -> Result<String> {
    const NOT_A_NAME: [&str; 7] = ["app", "apps", "application", "applications", "program", "the", "my"];
    let words: Vec<&str> = name.split_whitespace().filter(|w| !NOT_A_NAME.contains(&w.to_lowercase().as_str())).collect();
    if words.is_empty() {
        bail!("{name:?} isn't an app's name. Use the name shown in your app menu.");
    }
    Ok(words.join(" "))
}

/// The installed app `name` means: its menu name or .desktop file name, or the one app whose name holds it.
fn pick_app<'a>(entries: &'a [(PathBuf, String)], name: &str) -> Result<&'a (PathBuf, String)> {
    let wanted = app_query(name)?.to_lowercase();
    let exact = entries.iter().find(|(path, display)| {
        display.to_lowercase() == wanted
            || path.file_stem().is_some_and(|s| s.to_string_lossy().to_lowercase().ends_with(&wanted))
    });
    Ok(match exact {
        Some(e) => e,
        // A looser match: the name appears inside the app's name ("code" -> "Visual Studio Code").
        None => match entries.iter().filter(|(_, d)| d.to_lowercase().contains(&wanted)).collect::<Vec<_>>().as_slice() {
            [only] => only,
            [] => {
                let words: Vec<&str> = wanted.split_whitespace().collect();
                let mut near: Vec<&str> = entries
                    .iter()
                    .filter(|(_, d)| words.iter().any(|w| w.len() > 2 && d.to_lowercase().contains(w)))
                    .map(|(_, d)| d.as_str())
                    .collect();
                // Typos: app names within a couple of letters of what was typed.
                let slack = if wanted.len() > 7 { 3 } else { 2 };
                near.extend(entries.iter().map(|(_, d)| d.as_str()).filter(|d| edit_distance(&d.to_lowercase(), &wanted) <= slack));
                near.sort();
                near.dedup();
                near.truncate(5);
                if near.is_empty() {
                    bail!("I couldn't find an app called {name:?}. Use the name shown in your app menu.");
                }
                bail!("I couldn't find an app called {name:?}. Did you mean: {}?", near.join(", "));
            }
            many => {
                let mut names: Vec<&str> = many.iter().map(|(_, d)| d.as_str()).collect();
                names.sort();
                names.dedup();
                names.truncate(5);
                bail!("{name:?} matches several apps: {}. Which one?", names.join(", "));
            }
        },
    })
}

/// Launch an installed app by matching its .desktop entry's Name= (or file
/// name) case-insensitively, so only real installed applications can start.
fn open_app(name: &str) -> Result<String> {
    if cfg!(target_os = "android") {
        return crate::tools_android::open_app(name);
    }
    let entries = desktop_entries();
    let entry = pick_app(&entries, name)?;
    run("gio", &["launch", &entry.0.to_string_lossy()])?;
    Ok(format!("Opening {}.", entry.1))
}

/// Levenshtein distance between two short strings.
fn edit_distance(a: &str, b: &str) -> usize {
    let (a, b): (Vec<char>, Vec<char>) = (a.chars().collect(), b.chars().collect());
    let mut prev: Vec<usize> = (0..=b.len()).collect();
    for (i, ca) in a.iter().enumerate() {
        let mut cur = vec![i + 1];
        for (j, cb) in b.iter().enumerate() {
            cur.push((prev[j] + usize::from(ca != cb)).min(prev[j + 1] + 1).min(cur[j] + 1));
        }
        prev = cur;
    }
    prev[b.len()]
}

/// Open a web address; only plain http(s) links without spaces.
fn open_url(url: &str) -> Result<String> {
    if cfg!(target_os = "android") {
        return crate::tools_android::open_url(url);
    }
    let ok = (url.starts_with("https://") || url.starts_with("http://"))
        && !url.contains(char::is_whitespace)
        && !url.contains(['"', '\'', '`', '<', '>', '\\']);
    if !ok {
        bail!("{url:?} isn't a plain http(s) address");
    }
    run("xdg-open", &[url])?;
    Ok(format!("Opening {url}."))
}

pub(crate) fn data_dir() -> PathBuf {
    let home = PathBuf::from(std::env::var_os("HOME").unwrap_or_default());
    std::env::var_os("XDG_DATA_HOME").map(PathBuf::from).unwrap_or_else(|| home.join(".local/share")).join("ojp")
}

fn notes_path() -> PathBuf {
    std::env::var_os("OJP_NOTES_FILE").map(PathBuf::from).unwrap_or_else(|| data_dir().join("notes.md"))
}

fn note_add(note: &str) -> Result<String> {
    let note = note.trim();
    if note.is_empty() {
        bail!("nothing to note");
    }
    if dry_run() {
        eprintln!("[dry run: note {note:?}]");
        return Ok("Saved your note.".into());
    }
    let stamp = capture("date", &["+%F %R"]).unwrap_or_default();
    let path = notes_path();
    if let Some(dir) = path.parent() {
        std::fs::create_dir_all(dir)?;
    }
    use std::io::Write;
    let mut file = std::fs::OpenOptions::new().create(true).append(true).open(&path)?;
    writeln!(file, "- {stamp} {}", note.replace('\n', " "))?;
    Ok("Saved your note.".into())
}

fn notes_list() -> Result<String> {
    let text = std::fs::read_to_string(notes_path()).unwrap_or_default();
    let lines: Vec<&str> = text.lines().filter(|l| !l.trim().is_empty()).collect();
    if lines.is_empty() {
        return Ok("There are no saved notes.".into());
    }
    let recent = &lines[lines.len().saturating_sub(10)..];
    Ok(format!("{} note(s), newest last:\n{}", lines.len(), recent.join("\n")))
}

fn remember(what: &str) -> Result<String> {
    if dry_run() {
        eprintln!("[dry run: remember {what:?}]");
        return Ok("I'll remember that.".into());
    }
    let m = crate::memory::add(what)?;
    if let Some(old) = crate::memory::take_replaced() {
        if crate::memory::current(&m.text) != m.text {
            return Ok(format!("Updated what I remembered, with the old kept as what it used to be: {} (/undo takes it back).", m.text));
        }
        return Ok(format!("Updated what I remembered: \"{old}\" was a mistake and is gone; now: {} (/undo brings the old one back).", m.text));
    }
    Ok(format!("I'll remember that: {} (filed under {}; /forget #{} removes it).", m.text, m.tags.join(", "), m.id))
}

fn recall(query: &str) -> Result<String> {
    let query = query.trim();
    // "#3": the full text of one memory.
    if let Some(id) = query.strip_prefix('#').and_then(|n| n.trim().parse::<u64>().ok()) {
        let m = crate::memory::list().into_iter().find(|m| m.id == id).with_context(|| format!("I have no memory #{id}"))?;
        let quote = if m.quote.is_empty() { String::new() } else { format!("\nThe user's own words: \"{}\"", m.quote) };
        return Ok(format!("#{} [{}]: {}{quote}", m.id, m.tags.join(", "), m.text));
    }
    let found = crate::memory::find(query, 8);
    if found.is_empty() {
        return Ok(format!("I don't remember anything about {query:?}."));
    }
    let lines: Vec<String> = found.iter().map(|m| format!("#{} [{}]: {}", m.id, m.tags.join(", "), m.gist())).collect();
    Ok(format!("What I remember:\n{}\n(Ask for #number to see the full text.)", lines.join("\n")))
}

fn tags_list() -> Result<String> {
    let counts = crate::memory::tag_counts();
    let used: Vec<String> = counts.iter().filter(|(_, n)| *n > 0).map(|(t, n)| format!("{t} ({n})")).collect();
    let unused: Vec<&str> = counts.iter().filter(|(_, n)| *n == 0).map(|(t, _)| t.as_str()).collect();
    Ok(format!("Memory tags in use: {}.\nAvailable: {}.", if used.is_empty() { "none yet".to_string() } else { used.join(", ") }, unused.join(", ")))
}

fn tag_add(name: &str, words: &str) -> Result<String> {
    let words: Vec<String> = words.split([',', ' ']).filter(|w| !w.is_empty()).map(String::from).collect();
    crate::memory::add_vocabulary(name, &words)?;
    Ok(format!("Tag \"{}\" now covers: {}.", name.trim().to_lowercase(), if words.is_empty() { "(just its own name)".to_string() } else { words.join(", ") }))
}

fn memories_list() -> Result<String> {
    let all = crate::memory::list();
    if all.is_empty() {
        return Ok("I don't have anything saved about you yet.".into());
    }
    let recent = &all[all.len().saturating_sub(25)..];
    let lines: Vec<String> = recent.iter().map(|m| format!("#{} [{}]: {}", m.id, m.tags.join(", "), m.gist())).collect();
    Ok(format!("{} thing(s) remembered{}:\n{}", all.len(), if all.len() > 25 { ", newest 25" } else { "" }, lines.join("\n")))
}

fn forget(query: &str) -> Result<String> {
    let gone = crate::memory::forget(query)?;
    let lines: Vec<String> = gone.iter().map(|m| m.text.clone()).collect();
    Ok(format!("Forgotten: {}.", lines.join("; ")))
}

fn get_time() -> Result<String> {
    capture("date", &["+%A, %B %-d, %Y, %-I:%M %p"])
}

/// The current date and time in words, for a system prompt ("" if it can't be read).
pub fn now_text() -> String {
    get_time().map(|t| t.trim().to_string()).unwrap_or_default()
}

/// How much compressed-memory swap (zram) holds and what it costs, if there is any.
fn zram_status(block: &Path) -> Option<String> {
    let (mut stored, mut used) = (0.0, 0.0);
    for dev in std::fs::read_dir(block).ok()?.flatten() {
        if !dev.file_name().to_string_lossy().starts_with("zram") {
            continue;
        }
        // mm_stat: original size, compressed size, memory used in all, ... (bytes)
        let Ok(stat) = std::fs::read_to_string(dev.path().join("mm_stat")) else { continue };
        let n: Vec<f64> = stat.split_whitespace().filter_map(|v| v.parse().ok()).collect();
        if n.len() > 2 {
            stored += n[0];
            used += n[2];
        }
    }
    let gb = |b: f64| b / 1_073_741_824.0;
    (stored > 0.0).then(|| format!("zram (compressed swap in memory): holds {:.1} GB of data, squeezed into {:.1} GB of memory", gb(stored), gb(used)))
}

fn system_status() -> Result<String> {
    let mut parts = Vec::new();
    if phone_mode()
        && let Ok(battery) = crate::tools_android::battery()
    {
        parts.push(battery);
    }
    if let Ok(mem) = std::fs::read_to_string("/proc/meminfo") {
        let kb = |key: &str| -> Option<f64> {
            mem.lines().find(|l| l.starts_with(key))?.split_whitespace().nth(1)?.parse().ok()
        };
        if let (Some(total), Some(avail)) = (kb("MemTotal:"), kb("MemAvailable:")) {
            let gb = |kb: f64| kb / 1_048_576.0;
            parts.push(format!("memory: {:.1} GB in use, {:.1} GB available, {:.1} GB total", gb(total - avail), gb(avail), gb(total)));
            if let (Some(swap), Some(free)) = (kb("SwapTotal:"), kb("SwapFree:"))
                && swap > 0.0
            {
                parts.push(format!("swap: {:.1} GB in use of {:.1} GB", gb(swap - free), gb(swap)));
            }
            if let Some(zram) = zram_status(Path::new("/sys/block")) {
                parts.push(zram);
            }
        }
    }
    if let Ok(load) = std::fs::read_to_string("/proc/loadavg")
        && let Some(one) = load.split_whitespace().next()
    {
        parts.push(format!("CPU load average {one}"));
    }
    if let Ok(df) = capture("df", &["-h", "--output=avail,pcent", "/home"])
        && let Some(line) = df.lines().nth(1)
    {
        let mut f = line.split_whitespace();
        if let (Some(avail), Some(used)) = (f.next(), f.next()) {
            parts.push(format!("home disk: {avail} free, {used} full"));
        }
    }
    if let Ok(read) = std::fs::read_dir("/sys/class/power_supply") {
        for entry in read.flatten() {
            let p = entry.path();
            if p.file_name().is_some_and(|n| n.to_string_lossy().starts_with("BAT"))
                && let (Ok(cap), Ok(status)) =
                    (std::fs::read_to_string(p.join("capacity")), std::fs::read_to_string(p.join("status")))
            {
                parts.push(format!("battery {}% ({})", cap.trim(), status.trim().to_lowercase()));
            }
        }
    }
    if let Ok(up) = std::fs::read_to_string("/proc/uptime")
        && let Some(secs) = up.split_whitespace().next().and_then(|s| s.parse::<f64>().ok())
    {
        parts.push(format!("running for {:.1} hours since the last restart", secs / 3600.0));
    }
    if parts.is_empty() {
        bail!("couldn't read the system status");
    }
    Ok(parts.join("; "))
}

#[cfg(target_os = "linux")]
const MPRIS_PATH: &str = "/org/mpris/MediaPlayer2";
#[cfg(target_os = "linux")]
const MPRIS_PLAYER: &str = "org.mpris.MediaPlayer2.Player";

/// The open media players (a browser with a video counts) and what each is doing, the playing one first.
/// Asked over D-Bus, which every desktop has.
#[cfg(target_os = "linux")]
fn players() -> Result<Vec<(String, String)>> {
    let names = capture("busctl", &["--user", "--json=short", "call", "org.freedesktop.DBus", "/", "org.freedesktop.DBus", "ListNames"]).context("couldn't ask the desktop for its media players")?;
    let names: Value = serde_json::from_str(&names)?;
    let names = names["data"][0].as_array().into_iter().flatten().filter_map(Value::as_str).filter(|n| n.starts_with("org.mpris.MediaPlayer2."));
    let mut found: Vec<(String, String)> = names.filter_map(|n| Some((n.to_string(), player_property(n, "PlaybackStatus")?.as_str()?.to_string()))).collect();
    found.sort_by_key(|(_, status)| match status.as_str() {
        "Playing" => 0,
        "Paused" => 1,
        _ => 2,
    });
    Ok(found)
}

#[cfg(target_os = "linux")]
fn player_property(player: &str, property: &str) -> Option<Value> {
    let out = capture("busctl", &["--user", "--json=short", "get-property", player, MPRIS_PATH, MPRIS_PLAYER, property]).ok()?;
    Some(serde_json::from_str::<Value>(&out).ok()?["data"].take())
}

#[cfg(target_os = "linux")]
fn now_playing() -> Result<String> {
    let (player, status) = players()?.into_iter().next().context("no media player is open")?;
    let about = player_property(&player, "Metadata").unwrap_or_default();
    let title = about["xesam:title"]["data"].as_str().unwrap_or("(no title)");
    let artists: Vec<&str> = about["xesam:artist"]["data"].as_array().into_iter().flatten().filter_map(Value::as_str).filter(|a| !a.is_empty()).collect();
    Ok(if artists.is_empty() { format!("{status}: {title}") } else { format!("{status}: {} - {title}", artists.join(", ")) })
}

#[cfg(not(target_os = "linux"))]
fn now_playing() -> Result<String> {
    let status = capture("playerctl", &["status"]).context("no media player is running")?;
    let what = capture("playerctl", &["metadata", "--format", "{{artist}} - {{title}}"]).unwrap_or_default();
    Ok(format!("{status}: {what}"))
}

fn clipboard() -> Result<String> {
    let text = capture("wl-paste", &["-n"])
        .or_else(|_| capture("xclip", &["-selection", "clipboard", "-o"]))
        .context("couldn't read the clipboard (needs wl-paste or xclip)")?;
    if text.is_empty() {
        return Ok("The clipboard is empty.".into());
    }
    let shown: String = text.chars().take(500).collect();
    Ok(if text.chars().count() > 500 { format!("{shown}… (cut off)") } else { shown })
}

/// Models look for a file by what it is about: when no name fits, the files that speak of it.
fn find_files_or_inside(query: &str) -> Result<String> {
    let by_name = find_files(query)?;
    if !by_name.starts_with("No files matching") {
        return Ok(by_name);
    }
    Ok(match ext::search_text(query) {
        Ok(inside) if inside.starts_with("Found") => format!("No file is called {query:?}, but inside files: {inside}"),
        _ => by_name,
    })
}

pub(crate) fn find_files(query: &str) -> Result<String> {
    let query = query.trim();
    if query.is_empty() || !query.chars().all(|c| c.is_alphanumeric() || " ._-".contains(c)) {
        bail!("{query:?} isn't a simple file name to search for");
    }
    // "packing list" should find packing-list.txt and packing_list.txt: the words may be joined any way.
    let words: Vec<String> = query.split_whitespace().map(str::to_lowercase).collect();
    let roots = ext::roots()?;
    let found = find_named(&roots, &words, 6, std::time::Duration::from_secs(8));
    let out = found.join("\n");
    let hits: Vec<String> = out.lines().take(8).map(|l| ext::shorten(Path::new(l))).collect();
    if hits.is_empty() {
        return Ok(format!("No files matching {query:?} in {}.", ext::roots_text()));
    }
    let total = out.lines().count();
    Ok(format!("{total} match(es){}:\n{}", if total > 8 { ", first 8" } else { "" }, hits.join("\n")))
}

/// Paths under `roots` (at most `depth` levels down) whose name holds `words` in that order, ignoring case,
/// like `find -iname '*w1*w2*'`. Hidden entries, node_modules and target folders are skipped; symlinks aren't
/// followed; folders that can't be opened are passed over. Stops after `limit` with what it found.
fn find_named(roots: &[PathBuf], words: &[String], depth: usize, limit: std::time::Duration) -> Vec<String> {
    let matches = |name: &str| {
        let name = name.to_lowercase();
        let mut rest = name.as_str();
        words.iter().all(|w| rest.find(w.as_str()).map(|i| rest = &rest[i + w.len()..]).is_some())
    };
    let started = std::time::Instant::now();
    let mut found = Vec::new();
    let mut stack: Vec<(PathBuf, usize)> = roots.iter().rev().map(|r| (r.clone(), 0)).collect();
    while let Some((dir, level)) = stack.pop() {
        if started.elapsed() > limit {
            break;
        }
        let Ok(entries) = std::fs::read_dir(&dir) else { continue };
        let mut below = Vec::new();
        for entry in entries.flatten() {
            let name = entry.file_name();
            let name = name.to_string_lossy();
            if name.starts_with('.') || name == "node_modules" || name == "target" {
                continue;
            }
            if matches(&name) {
                found.push(entry.path().to_string_lossy().into_owned());
            }
            if level + 1 < depth && entry.file_type().is_ok_and(|t| t.is_dir()) {
                below.push((entry.path(), level + 1));
            }
        }
        stack.extend(below.into_iter().rev());
    }
    found
}

// --- calculator -----------------------------------------------------------

/// Evaluate an arithmetic expression exactly as a person would write it.
fn calculate(expression: &str) -> Result<String> {
    let value = Calc::new(expression)?.run()?;
    if !value.is_finite() {
        bail!("that isn't a finite number");
    }
    Ok(format!("{} = {}", expression.trim(), format_number(value)))
}

fn format_number(v: f64) -> String {
    if v == v.trunc() && v.abs() < 1e15 {
        return format!("{}", v as i64);
    }
    let s = format!("{v:.10}");
    s.trim_end_matches('0').trim_end_matches('.').to_string()
}

struct Calc {
    tokens: Vec<Token>,
    pos: usize,
}

#[derive(Debug, Clone, PartialEq)]
enum Token {
    Num(f64),
    Op(char),
    Ident(String),
}

impl Calc {
    fn new(src: &str) -> Result<Calc> {
        let chars: Vec<char> = src.chars().collect();
        let mut tokens = Vec::new();
        let mut i = 0;
        while i < chars.len() {
            let c = chars[i];
            if c.is_whitespace() || c == ',' {
                i += 1;
            } else if c.is_ascii_digit() || c == '.' {
                let start = i;
                while i < chars.len() && (chars[i].is_ascii_digit() || chars[i] == '.') {
                    i += 1;
                }
                let s: String = chars[start..i].iter().collect();
                tokens.push(Token::Num(s.parse().with_context(|| format!("bad number {s:?}"))?));
            } else if c.is_ascii_alphabetic() {
                let start = i;
                while i < chars.len() && chars[i].is_ascii_alphabetic() {
                    i += 1;
                }
                tokens.push(Token::Ident(chars[start..i].iter().collect::<String>().to_lowercase()));
            } else if "+-*/^()%".contains(c) {
                tokens.push(Token::Op(c));
                i += 1;
            } else if c == '×' || c == '·' {
                tokens.push(Token::Op('*'));
                i += 1;
            } else if c == '÷' {
                tokens.push(Token::Op('/'));
                i += 1;
            } else if c == '−' {
                tokens.push(Token::Op('-'));
                i += 1;
            } else {
                bail!("can't calculate with {c:?}");
            }
        }
        if tokens.is_empty() {
            bail!("nothing to calculate");
        }
        Ok(Calc { tokens, pos: 0 })
    }

    fn run(mut self) -> Result<f64> {
        let v = self.expr()?;
        if self.pos != self.tokens.len() {
            bail!("unexpected {:?}", self.tokens[self.pos]);
        }
        Ok(v)
    }

    fn peek(&self) -> Option<&Token> {
        self.tokens.get(self.pos)
    }

    fn eat(&mut self, op: char) -> bool {
        if self.peek() == Some(&Token::Op(op)) {
            self.pos += 1;
            true
        } else {
            false
        }
    }

    // expr := term (("+"|"-") term)*
    fn expr(&mut self) -> Result<f64> {
        let mut v = self.term()?;
        loop {
            let sign = if self.eat('+') {
                1.0
            } else if self.eat('-') {
                -1.0
            } else {
                return Ok(v);
            };
            let start = self.pos;
            let t = self.term()?;
            // "1500 - 23%" is 23% off 1500 (1155), as on a calculator; not 1500 - 0.23.
            if let [Token::Num(p), Token::Op('%')] = &self.tokens[start..self.pos] {
                v += sign * v * p / 100.0;
            } else {
                v += sign * t;
            }
        }
    }

    // term := power (("*"|"/"|"%") power | implicit multiplication)*
    fn term(&mut self) -> Result<f64> {
        let mut v = self.power()?;
        loop {
            if self.eat('*') {
                v *= self.power()?;
            } else if self.eat('/') {
                let d = self.power()?;
                if d == 0.0 {
                    bail!("division by zero");
                }
                v /= d;
            } else if self.eat('%') {
                // "15% of 240" and "50%" are percentages; "17 % 5" is a remainder.
                if self.peek() == Some(&Token::Ident("of".into())) {
                    self.pos += 1;
                    v = v / 100.0 * self.power()?;
                } else if matches!(self.peek(), Some(Token::Num(_)) | Some(Token::Op('(')) | Some(Token::Ident(_))) {
                    let d = self.power()?;
                    if d == 0.0 {
                        bail!("division by zero");
                    }
                    v %= d;
                } else {
                    v /= 100.0;
                }
            } else if matches!(self.peek(), Some(Token::Num(_)) | Some(Token::Ident(_)) | Some(Token::Op('('))) {
                v *= self.power()?; // "2(3+4)", "3 pi"
            } else {
                return Ok(v);
            }
        }
    }

    // power := unary ("^" power)?   (right associative)
    fn power(&mut self) -> Result<f64> {
        let base = self.unary()?;
        if self.eat('^') {
            let exp = self.power()?;
            return Ok(base.powf(exp));
        }
        Ok(base)
    }

    fn unary(&mut self) -> Result<f64> {
        if self.eat('-') {
            return Ok(-self.unary()?);
        }
        if self.eat('+') {
            return self.unary();
        }
        self.atom()
    }

    fn atom(&mut self) -> Result<f64> {
        match self.tokens.get(self.pos).cloned() {
            Some(Token::Num(n)) => {
                self.pos += 1;
                Ok(n)
            }
            Some(Token::Op('(')) => {
                self.pos += 1;
                let v = self.expr()?;
                if !self.eat(')') {
                    bail!("missing )");
                }
                Ok(v)
            }
            Some(Token::Ident(name)) => {
                self.pos += 1;
                match name.as_str() {
                    "pi" => Ok(std::f64::consts::PI),
                    "e" => Ok(std::f64::consts::E),
                    f @ ("sqrt" | "sin" | "cos" | "tan" | "ln" | "log" | "abs" | "exp" | "floor" | "ceil" | "round") => {
                        if !self.eat('(') {
                            bail!("{f} needs ( )");
                        }
                        let x = self.expr()?;
                        if !self.eat(')') {
                            bail!("missing )");
                        }
                        Ok(match f {
                            "sqrt" => x.sqrt(),
                            "sin" => x.sin(),
                            "cos" => x.cos(),
                            "tan" => x.tan(),
                            "ln" => x.ln(),
                            "log" => x.log10(),
                            "abs" => x.abs(),
                            "exp" => x.exp(),
                            "floor" => x.floor(),
                            "ceil" => x.ceil(),
                            _ => x.round(),
                        })
                    }
                    other => bail!("don't know {other:?}"),
                }
            }
            Some(t) => bail!("unexpected {t:?}"),
            None => bail!("the expression ends too early"),
        }
    }
}

fn desktop_entries() -> Vec<(PathBuf, String)> {
    let mut dirs: Vec<PathBuf> = std::env::var("XDG_DATA_DIRS")
        .unwrap_or_else(|_| "/usr/local/share:/usr/share".into())
        .split(':')
        .map(PathBuf::from)
        .collect();
    if let Some(home) = std::env::var_os("HOME") {
        dirs.insert(0, PathBuf::from(home).join(".local/share"));
    }
    let mut entries = Vec::new();
    for dir in dirs {
        let Ok(read) = std::fs::read_dir(dir.join("applications")) else { continue };
        for path in read.flatten().map(|e| e.path()) {
            if path.extension().is_none_or(|e| e != "desktop") {
                continue;
            }
            let Ok(text) = std::fs::read_to_string(&path) else { continue };
            if let Some(display) = text.lines().find_map(|l| l.strip_prefix("Name=")) {
                entries.push((path.clone(), display.to_string()));
            }
        }
    }
    entries
}

#[cfg(test)]
mod tests {
    #[test]
    fn every_desktop_example_is_still_shown_to_the_planner() {
        // The phone filter must not silently drop a desktop example (that would change the prompt).
        let _g = crate::TEST_ENV.lock().unwrap_or_else(|e| e.into_inner());
        crate::tools_ext::set_policy(crate::tools_ext::Policy { internet: true });
        let have = active();
        for (user, calls) in EXAMPLES.iter().chain(QWEN35_EXAMPLES) {
            let parsed: Vec<Value> = serde_json::from_str(calls).unwrap_or_else(|e| panic!("{user}: {e}"));
            assert!(parsed.iter().all(|c| have.iter().any(|t| c["tool"] == t.name)), "{user}");
        }
        for (user, calls) in ANDROID_EXAMPLES {
            let parsed: Vec<Value> = serde_json::from_str(calls).unwrap_or_else(|e| panic!("{user}: {e}"));
            assert!(parsed.iter().all(|c| ANDROID_ONLY.iter().any(|t| c["tool"] == t.name)), "{user}");
        }
        crate::tools_ext::set_policy(crate::tools_ext::Policy { internet: false });
        assert!(active().iter().all(|t| !matches!(t.name, "web_search" | "web_fetch")), "no web tools offered while internet is off");
    }

    use super::*;
    use serde_json::json;

    /// Tests that change environment variables run one at a time.
    use crate::TEST_ENV as ENV;

    fn calc(s: &str) -> String {
        calculate(s).unwrap()
    }

    #[test]
    fn arithmetic() {
        assert_eq!(calc("7^3+4*7*2-3"), "7^3+4*7*2-3 = 396");
        assert_eq!(calc("2+3*4"), "2+3*4 = 14");
        assert_eq!(calc("(2+3)*4"), "(2+3)*4 = 20");
        assert_eq!(calc("2^3^2"), "2^3^2 = 512");
        assert_eq!(calc("10/4"), "10/4 = 2.5");
        assert_eq!(calc("0.15*240"), "0.15*240 = 36");
        assert_eq!(calc("sqrt(144)+abs(-3)"), "sqrt(144)+abs(-3) = 15");
        assert_eq!(calc("2(3+4)"), "2(3+4) = 14");
        assert_eq!(calc("12 × 13"), "12 × 13 = 156");
        assert_eq!(calc("1/3"), "1/3 = 0.3333333333");
        assert_eq!(calc("17 % 5"), "17 % 5 = 2");
        assert_eq!(calc("15% of 240"), "15% of 240 = 36");
        assert_eq!(calc("15 % of 240 + 4"), "15 % of 240 + 4 = 40");
        assert_eq!(calc("50%"), "50% = 0.5");
        assert_eq!(calc("200 * 15%"), "200 * 15% = 30");
        // Plus or minus a percentage: of what is before it, as on a calculator.
        assert_eq!(calc("1500 - 23%"), "1500 - 23% = 1155");
        assert_eq!(calc("80 + 10%"), "80 + 10% = 88");
        assert_eq!(calc("100 - 17 % 5"), "100 - 17 % 5 = 98");
    }

    #[test]
    fn calculator_rejects_nonsense() {
        assert!(calculate("1/0").is_err());
        assert!(calculate("2+").is_err());
        assert!(calculate("foo(2)").is_err());
        assert!(calculate("2; rm -rf /").is_err());
        assert!(calculate("").is_err());
        assert!(calculate("(1+2").is_err());
    }

    #[test]
    fn every_tool_is_in_the_prompt_and_grammar() {
        let (prompt, grammar) = (system_prompt(), grammar(false));
        for name in names() {
            assert!(prompt.contains(&format!("- {name}(")), "{name} missing from the prompt");
            assert!(grammar.contains(&format!("\"{name}\\\", \\\"args\\\"")), "{name} missing from the grammar");
        }
        assert!(grammar.starts_with("root ::="));
    }

    #[test]
    fn examples_are_valid_calls() {
        for (request, calls) in EXAMPLES {
            let calls: Value = serde_json::from_str(calls).unwrap_or_else(|e| panic!("{request}: {e}"));
            let calls = calls.as_array().unwrap_or_else(|| panic!("{request}: not an array"));
            assert!(!calls.is_empty() && calls.len() <= 3, "{request}");
            for call in calls {
                let tool = REGISTRY.iter().find(|t| t.name == call["tool"]).unwrap_or_else(|| panic!("{request}: unknown tool"));
                assert_eq!(call["args"].as_object().unwrap().len(), tool.args.len(), "{request}");
            }
        }
        for t in REGISTRY {
            assert!(EXAMPLES.iter().any(|(_, c)| c.contains(&format!("\"tool\": \"{}\"", t.name))), "{} needs an example", t.name);
        }
    }

    #[test]
    fn urls_are_checked() {
        let _env = ENV.lock().unwrap_or_else(|e| e.into_inner());
        assert!(open_url("file:///etc/passwd").is_err());
        assert!(open_url("https://example.com/a b").is_err());
        assert!(open_url("javascript:alert(1)").is_err());
        unsafe { std::env::set_var("OJP_TOOLS_DRY_RUN", "1") };
        assert!(open_url("https://example.com/path?x=1").is_ok());
    }

    #[test]
    fn read_file_with_a_guessed_name_finds_the_one_match() {
        let _env = ENV.lock().unwrap_or_else(|e| e.into_inner());
        let home = std::env::temp_dir().join(format!("ojp-didyoumean-{}", std::process::id()));
        std::fs::create_dir_all(home.join("Documents")).unwrap();
        std::fs::write(home.join("Documents/recipes.txt"), "Soup: simmer 30 minutes.").unwrap();
        let old_home = std::env::var("HOME").ok();
        unsafe { std::env::set_var("HOME", &home) };
        let out = run_call(&json!({"tool": "read_file", "args": {"path": "~/Documents/recipe.txt"}}));
        let none = run_call(&json!({"tool": "read_file", "args": {"path": "~/Documents/zzz-nothing.txt"}}));
        match old_home {
            Some(h) => unsafe { std::env::set_var("HOME", h) },
            None => unsafe { std::env::remove_var("HOME") },
        }
        let _ = std::fs::remove_dir_all(&home);
        assert!(out.unwrap().text.contains("simmer 30 minutes"));
        assert!(none.is_err());
    }

    #[test]
    fn has_path_spots_paths_and_extensions_only() {
        assert!(has_path("Show me notes.txt in my Documents."));
        assert!(has_path("read ~/Documents/a"));
        assert!(!has_path("Check my recipes file: how long does the soup simmer?"));
        assert!(!has_path("What's in my budget."));
    }

    #[test]
    fn app_names_ignore_words_like_app() {
        let entries: Vec<(PathBuf, String)> = ["Firefox", "Application Style", "Thunderbird Mail", "Files"]
            .iter()
            .map(|n| (PathBuf::from(format!("/usr/share/applications/{}.desktop", n.to_lowercase().replace(' ', "-"))), n.to_string()))
            .collect();
        assert_eq!(pick_app(&entries, "firefox app").unwrap().1, "Firefox");
        assert_eq!(pick_app(&entries, "the mail app").unwrap().1, "Thunderbird Mail");
        // Nothing called "email": no unrelated app is offered for the word "app".
        let err = pick_app(&entries, "email app").unwrap_err().to_string();
        assert!(!err.contains("Application Style"), "{err}");
        assert!(pick_app(&entries, "app").is_err());
    }

    #[test]
    fn find_named_matches_words_in_order_and_skips_hidden() {
        let dir = std::env::temp_dir().join(format!("ojp-find-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        for f in ["a/Packing-List.txt", "a/b/c/d/e/f/packing list deep.txt", "a/list packing.txt", ".hidden/packing_list.txt", "node_modules/packing.txt", "a/Packing_list_2/x"] {
            let p = dir.join(f);
            std::fs::create_dir_all(p.parent().unwrap()).unwrap();
            std::fs::write(&p, "").unwrap();
        }
        let words = vec!["packing".to_string(), "list".to_string()];
        let mut got: Vec<String> = find_named(&[dir.clone()], &words, 6, std::time::Duration::from_secs(5))
            .iter()
            .map(|p| p.strip_prefix(&*dir.to_string_lossy()).unwrap().to_string())
            .collect();
        got.sort();
        // Six levels down is too deep, the words must come in order, hidden and node_modules are skipped.
        assert_eq!(got, ["/a/Packing-List.txt", "/a/Packing_list_2"]);
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn find_files_rejects_odd_queries() {
        assert!(find_files("a; ls").is_err());
        assert!(find_files("").is_err());
        assert!(find_files("*").is_err());
    }

    #[test]
    fn network_commands_go_to_the_web_tools() {
        let _guard = crate::TEST_ENV.lock().unwrap_or_else(|e| e.into_inner());
        crate::tools_ext::set_policy(crate::tools_ext::Policy { internet: true });
        let call = normalize(&serde_json::json!({"tool": "check_command", "args": {"command": "dig https://example.org/"}}));
        assert_eq!(call, serde_json::json!({"tool": "site_info", "args": {"address": "https://example.org/"}}));
        let call = normalize(&serde_json::json!({"tool": "run_command", "args": {"command": "curl -s https://example.org/"}}));
        assert_eq!(call["tool"], "web_fetch");
        assert!(needs_confirmation(&call).is_none(), "reading a page needs no yes");
        assert_eq!(sends_out(&serde_json::json!({"tool": "site_info", "args": {"address": "example.org"}})), Some("example.org"));
        crate::tools_ext::set_policy(crate::tools_ext::Policy { internet: false });
        let call = normalize(&serde_json::json!({"tool": "check_command", "args": {"command": "dig example.org"}}));
        assert_eq!(call["tool"], "check_command", "with the internet off nothing goes out");
    }

    #[test]
    fn calls_dispatch_and_unknown_tools_fail() {
        let _env = ENV.lock().unwrap_or_else(|e| e.into_inner());
        unsafe { std::env::set_var("OJP_TOOLS_DRY_RUN", "1") };
        let out = run_call(&json!({"tool": "calculate", "args": {"expression": "6*7"}})).unwrap();
        assert_eq!((out.tool, out.kind, out.text.as_str()), ("calculate", Kind::Read, "6*7 = 42"));
        let out = run_call(&json!({"tool": "volume", "args": {"level": 30}})).unwrap();
        assert_eq!((out.kind, out.text.as_str()), (Kind::Act, "Volume set to 30%."));
        let run = run_calls(&[json!({"tool": "calculate", "args": {"expression": "2+2"}}), json!({"tool": "nope", "args": {}}), json!({"tool": "get_time", "args": {}})]);
        assert_eq!(run.outcomes.len(), 1, "stops at the first failure");
        assert!(run.error.is_some());
        assert!(run_call(&json!({"tool": "format_disk", "args": {}})).is_err());
    }

    #[test]
    fn notes_round_trip() {
        let _env = ENV.lock().unwrap_or_else(|e| e.into_inner());
        let dir = std::env::temp_dir().join(format!("ojp-notes-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        unsafe {
            std::env::set_var("OJP_NOTES_FILE", dir.join("notes.md"));
            std::env::remove_var("OJP_TOOLS_DRY_RUN");
        }
        assert_eq!(notes_list().unwrap(), "There are no saved notes.");
        note_add("buy oat milk").unwrap();
        note_add("call the dentist").unwrap();
        let list = notes_list().unwrap();
        assert!(list.starts_with("2 note(s)") && list.contains("buy oat milk") && list.contains("call the dentist"), "{list}");
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn typed_commands() {
        let call = |line: &str| command(line).unwrap().unwrap()[0].clone();
        assert_eq!(call("/volume 40"), json!({"tool": "volume", "args": {"level": 40}}));
        assert_eq!(call("/vol 15%"), json!({"tool": "volume", "args": {"level": 15}}));
        assert_eq!(call("/timer 10"), json!({"tool": "set_timer", "args": {"minutes": 10}}));
        assert_eq!(call("/mute"), json!({"tool": "mute", "args": {"state": "on"}}));
        assert_eq!(call("/unmute"), json!({"tool": "mute", "args": {"state": "off"}}));
        assert_eq!(call("/pause"), json!({"tool": "media", "args": {"action": "play_pause"}}));
        assert_eq!(call("/next"), json!({"tool": "media", "args": {"action": "next"}}));
        assert_eq!(call("/calc 17 * 23"), json!({"tool": "calculate", "args": {"expression": "17 * 23"}}));
        assert_eq!(call("/remind 30 stretch your legs"), json!({"tool": "remind", "args": {"minutes": 30, "text": "stretch your legs"}}));
        assert_eq!(call("/open Visual Studio Code"), json!({"tool": "open_app", "args": {"name": "Visual Studio Code"}}));
        assert_eq!(call("/open https://example.com"), json!({"tool": "open_url", "args": {"url": "https://example.com"}}));
        assert_eq!(call("/time"), json!({"tool": "get_time", "args": {}}));
        assert_eq!(call("/tag add gardening plants, flowers"), json!({"tool": "tag_add", "args": {"name": "gardening", "words": "plants, flowers"}}));
        assert_eq!(call("/note buy oat milk"), json!({"tool": "note_add", "args": {"text": "buy oat milk"}}));
        assert!(command("hello").is_none());
        assert!(command("/volume").unwrap().unwrap_err().starts_with("Usage: /volume"));
        assert!(command("/volume 500").unwrap().unwrap_err().contains("at most 100"));
        assert!(command("/volume loud").unwrap().unwrap_err().starts_with("Usage"));
        assert!(command("/frobnicate").unwrap().unwrap_err().contains("/help"));
        assert!(command("/help").unwrap().unwrap_err().contains("/volume"));
    }

    #[test]
    fn typos_are_measured() {
        assert_eq!(edit_distance("firefox", "fierfox"), 2);
        assert_eq!(edit_distance("brave", "brave"), 0);
        assert_eq!(edit_distance("", "abc"), 3);
    }

    #[test]
    fn desktop_input_asks_first_and_says_what_it_will_do() {
        let click = json!({"tool": "click_window", "args": {"window": "notes", "x": 10, "y": 20}});
        let said = needs_confirmation(&click).expect("clicking needs a yes").unwrap();
        assert!(said.contains("(10, 20)") && said.contains("notes") && said.contains("my own mouse"), "{said}");
        let typed = needs_confirmation(&json!({"tool": "type_text", "args": {"text": "hi"}})).expect("typing needs a yes").unwrap();
        assert!(typed.contains("\"hi\"") && typed.contains("own keyboard"), "{typed}");
        assert!(needs_confirmation(&json!({"tool": "list_windows", "args": {}})).is_none());
        assert!(needs_confirmation(&json!({"tool": "scroll_window", "args": {"window": "x", "direction": "down"}})).is_none());
    }

    #[test]
    fn schemas_describe_every_tool_with_typed_arguments() {
        // Other tests switch web access on and off meanwhile: count both at one moment.
        let left_out = 1 + if has_hands() { 0 } else { 5 };
        let (schemas, all) = (0..50).map(|_| (schemas(), brain_tools().len())).find(|(s, n)| s.len() + left_out == *n).expect("remind is left out, and the window tools without a compositor for them");
        assert!(all > 30);
        assert!(!system_prompt().contains("todo_add"), "the small models' prompt must not grow");
        let timer = schemas.iter().find(|s| s["function"]["name"] == "set_timer").unwrap();
        assert_eq!(timer["function"]["parameters"]["properties"]["minutes"]["type"], "integer");
        assert_eq!(timer["function"]["parameters"]["required"][0], "minutes");
        let mute = schemas.iter().find(|s| s["function"]["name"] == "mute").unwrap();
        assert_eq!(mute["function"]["parameters"]["properties"]["state"]["enum"][1], "off");
        assert!(exists("get_time") && !exists("launch_rockets"));
    }

    #[test]
    fn zram_is_added_up() {
        let dir = std::env::temp_dir().join(format!("ojp-zram-{}", std::process::id()));
        std::fs::create_dir_all(dir.join("zram0")).unwrap();
        std::fs::create_dir_all(dir.join("sda")).unwrap();
        assert_eq!(zram_status(&dir), None);
        std::fs::write(dir.join("zram0/mm_stat"), "9143881728 4407263510 4531838976 0 5056835584 15705 511460 577372\n").unwrap();
        assert!(zram_status(&dir).unwrap().contains("holds 8.5 GB of data, squeezed into 4.2 GB"));
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn clip_keeps_both_ends() {
        let text = format!("{}END", "a".repeat(100));
        let c = clip(&text, 30);
        assert!(c.starts_with("aaaa") && c.ends_with("END") && c.contains("left out"));
        assert_eq!(clip("short", 30), "short");
    }

    #[test]
    fn every_tool_has_a_typed_command() {
        for name in names() {
            assert!(COMMANDS.iter().any(|c| c.1 == name), "{name} has no /command");
        }
    }
}

#[cfg(all(test, target_os = "linux"))]
mod player_test {
    /// Needs a player on the session bus: `player.py` stand-ins, or a real one. Run by hand.
    #[test]
    #[ignore]
    fn the_playing_player_is_controlled() {
        println!("{}", super::now_playing().unwrap());
        for action in ["play_pause", "next", "previous"] {
            println!("{}", super::media(action).unwrap());
        }
    }
}
