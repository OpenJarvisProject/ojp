//! The phone's versions of the tools, and the tools only a phone has. Plain things (volume, media
//! keys, opening apps and links and settings pages, reminders, alarms, the flashlight, calls and texts,
//! battery, Wi-Fi/IP/storage/version lookups, brightness after one permission) go through Android's own APIs and need
//! nothing extra. With Shizuku (see `platform`) the assistant can also flip Wi-Fi, Bluetooth and airplane mode itself,
//! take screenshots and run shell commands; without it those open the right settings page instead.
//! Everything is a short string in, a short sentence out.
use anyhow::{Result, bail};

use crate::platform::{self, call, quote, shell};

pub fn volume(level: u64) -> Result<String> {
    let level = level.min(100);
    call("volume", &level.to_string())?;
    Ok(format!("Volume set to {level}%."))
}

pub fn mute(on: bool) -> Result<String> {
    call("mute", if on { "on" } else { "off" })?;
    Ok(if on { "Muted.".into() } else { "Unmuted.".into() })
}

pub fn media(action: &str) -> Result<String> {
    let said = match action {
        "play_pause" => "Toggled play/pause.",
        "next" => "Skipped to the next track.",
        "previous" => "Back to the previous track.",
        other => bail!("unknown media action {other:?}"),
    };
    call("media", action)?;
    Ok(said.into())
}

pub fn open_app(name: &str) -> Result<String> {
    let opened = call("open_app", &crate::tools::app_query(name)?)?;
    Ok(format!("Opened {opened}."))
}

pub fn open_url(url: &str) -> Result<String> {
    if !(url.starts_with("https://") || url.starts_with("http://")) {
        bail!("only web links (http or https) can be opened");
    }
    call("open_url", url)?;
    Ok(format!("Opened {url}."))
}

/// Make the phone notify at `due` (seconds since 1970), even if the app is closed.
pub fn schedule(due: u64, text: &str) -> Result<()> {
    let text = text.replace(['\t', '\n'], " ");
    call("remind", &format!("{}\t{text}", due * 1000))?;
    Ok(())
}

pub fn battery() -> Result<String> {
    call("battery", "")
}

fn has_shizuku() -> bool {
    platform::shizuku() == platform::Shizuku::Ready
}

/// "auto" (adaptive brightness) or a level, 0-100. Says what it was before, so it can be set back.
pub fn brightness(setting: &str) -> Result<String> {
    let auto = matches!(setting, "auto" | "automatic" | "adaptive");
    let level: Option<u64> = if auto { None } else { Some(setting.parse::<f64>().map_err(|_| anyhow::anyhow!("brightness is 0-100 or auto, not {setting:?}"))?.clamp(0.0, 100.0).round() as u64) };
    if !has_shizuku() {
        let Some(level) = level else { bail!("turning adaptive brightness on needs Shizuku") };
        call("brightness", &level.to_string())?;
        return Ok(format!("Brightness set to {level}%."));
    }
    let percent = |v: u64| (v * 100 + 127) / 255;
    let was_auto = shell("settings get system screen_brightness_mode").is_ok_and(|m| m.trim() == "1");
    let was = shell("settings get system screen_brightness").ok().and_then(|v| v.trim().parse::<u64>().ok());
    let before = match (was_auto, was) {
        (true, _) => " (before: adaptive brightness)".to_string(),
        (false, Some(v)) => format!(" (before: {}%)", percent(v)),
        _ => String::new(),
    };
    let Some(level) = level else {
        shell("settings put system screen_brightness_mode 1")?;
        return Ok(format!("Adaptive brightness turned on{before}."));
    };
    // Adaptive brightness would undo it at once: 0 = manual. Then the display itself (the setting alone
    // doesn't change the screen on some phones), or the setting (0-255) where the command is missing.
    shell(&format!(
        "settings put system screen_brightness_mode 0; cmd display set-brightness {:.2} 2>/dev/null || settings put system screen_brightness {}",
        level as f64 / 100.0,
        (level * 255).div_ceil(100)
    ))?;
    let now = shell("settings get system screen_brightness").ok().and_then(|v| v.trim().parse::<u64>().ok());
    let read = now.filter(|&v| percent(v) != level).map_or(String::new(), |v| format!(", the phone reads {}%", percent(v)));
    Ok(format!("Brightness set to {level}%{read}{before}."))
}

/// Android lets only system apps flip these switches; with Shizuku we do, otherwise open the page with the switch.
fn switch(on: bool, what: &str, command: &str, page: &str) -> Result<String> {
    let state = if on { "on" } else { "off" };
    if has_shizuku() {
        shell(command)?;
        return Ok(format!("{what} turned {state}."));
    }
    call("settings_page", page)?;
    Ok(format!("Android doesn't let apps flip {what} by themselves, so I opened its settings: tap the switch to turn it {state}. (With Shizuku I could do it for you.)"))
}

pub fn wifi(on: bool) -> Result<String> {
    switch(on, "Wi-Fi", &format!("svc wifi {}", if on { "enable" } else { "disable" }), "wifi")
}

pub fn bluetooth(on: bool) -> Result<String> {
    switch(on, "Bluetooth", &format!("svc bluetooth {}", if on { "enable" } else { "disable" }), "bluetooth")
}

pub fn airplane(on: bool) -> Result<String> {
    switch(on, "airplane mode", &format!("cmd connectivity airplane-mode {}", if on { "enable" } else { "disable" }), "airplane")
}

pub fn flashlight(on: bool) -> Result<String> {
    call("flashlight", if on { "on" } else { "off" })?;
    Ok(format!("Flashlight turned {}.", if on { "on" } else { "off" }))
}

pub fn alarm(hour: u64, minute: u64) -> Result<String> {
    if hour > 23 || minute > 59 {
        bail!("that isn't a time of day");
    }
    call("alarm", &format!("{hour}\t{minute}\t"))?;
    Ok(format!("Alarm set for {hour:02}:{minute:02}."))
}

/// A number, or a contact's name (the phone asks once for permission to read contacts).
fn who(text: &str) -> Result<String> {
    let text = text.trim().replace(['\t', '\n'], " ");
    if text.is_empty() {
        bail!("who should I contact?");
    }
    Ok(text)
}

pub fn dial(person: &str) -> Result<String> {
    let number = call("dial", &who(person)?)?;
    Ok(format!("Opened the dialer with {number}; press call to ring."))
}

pub fn text_message(person: &str, message: &str) -> Result<String> {
    let number = call("sms", &format!("{}\t{}", who(person)?, message.replace(['\t', '\n'], " ")))?;
    Ok(format!("Opened a text to {number} with your message written; press send to send it."))
}

pub fn open_settings(page: &str) -> Result<String> {
    let page = call("settings_page", page)?;
    Ok(format!("Opened the {page} settings."))
}

pub fn screenshot() -> Result<String> {
    let path = format!("/sdcard/Pictures/jarvis-{}.png", crate::reminders::now());
    shell(&format!("screencap -p {}", quote(&path)))?;
    Ok(format!("Saved a screenshot to {path}."))
}

/// Any shell command with adb-level rights (the caller has already asked the user).
pub fn adb_shell(command: &str) -> Result<String> {
    let out = shell(command)?;
    Ok(if out.trim().is_empty() { "Done (no output).".into() } else { shorten(&out) })
}

/// Commands the assistant may run on its own, because they only look at things and change nothing.
const LOOKUPS: &[&str] = &[
    "ip", "ifconfig", "netstat", "ss", "getprop", "uptime", "date", "id", "whoami", "uname", "df", "du", "free", "ls", "cat", "head", "tail", "wc",
    "grep", "sort", "uniq", "cut", "tr", "ps", "pidof", "which", "getenforce", "hostname", "dumpsys", "settings", "pm", "cmd", "wm", "find", "stat",
    "service", "lsmod", "mount", "printenv", "nslookup", "ping", "arp", "wg", "iw", "route",
];

/// Words that turn a lookup into a change, wherever they appear in the command.
const CHANGERS: &[&str] = &[
    " add ", " del ", " delete ", " flush ", " set ", " put ", " change ", " replace ", " reset ", " unplug ", " enable ", " disable ", " install ",
    " uninstall ", " clear ", " grant ", " revoke ", " kill ", " start ", " stop ", " remove ", " rm ", " mv ", " cp ", " write ", " reboot ", " -exec", " -delete",
    " -ok", " -fprint", "svc ",
];

/// Whether `command` only looks at things (see [`LOOKUPS`]): no redirects, no chaining, no substitutions, every
/// piece of a pipeline a lookup, and `settings`/`pm`/`cmd`/`wm` used only in their reading forms.
pub fn is_lookup(command: &str) -> bool {
    let c = command.trim();
    if c.is_empty() || c.len() > 250 || c.contains(['>', '<', '`', ';', '\n', '&', '\\']) || c.contains("$(") || c.contains("${") {
        return false;
    }
    let padded = format!(" {} ", c.to_lowercase());
    if CHANGERS.iter().any(|w| padded.contains(w)) {
        return false;
    }
    c.split('|').all(|piece| {
        let mut words = piece.split_whitespace();
        let Some(first) = words.next() else { return false };
        let rest: Vec<&str> = words.collect();
        if !LOOKUPS.contains(&first) {
            return false;
        }
        match first {
            // Only the reading forms of these.
            "settings" => rest.first().is_some_and(|w| matches!(*w, "get" | "list")),
            "pm" => rest.first().is_some_and(|w| matches!(*w, "list" | "path" | "dump" | "resolve-activity" | "get-install-location")),
            "cmd" => matches!(rest.as_slice(), ["wifi", "status" | "list-scan-results" | "list-networks"] | ["package", "list", ..]),
            "wm" => matches!(rest.as_slice(), ["size"] | ["density"]),
            "service" => rest.first() == Some(&"list"),
            // `wg show` only reads; `wg set` and the rest change keys and peers.
            "wg" => rest.first().is_none_or(|w| *w == "show"),
            "mount" => rest.is_empty(),
            "ping" => rest.iter().any(|w| *w == "-c"),
            _ => true,
        }
    })
}

/// Long output made short for the model: the first lines, and how many there are in all (it can't count 167 lines of
/// package names by itself, and reading them all costs minutes on a phone).
fn shorten(out: &str) -> String {
    const SHOWN: usize = 25;
    let total = out.lines().count();
    let head: String = out.lines().take(SHOWN).collect::<Vec<_>>().join("\n");
    let head: String = head.chars().take(1500).collect();
    match total {
        0..=1 => head,
        2..=SHOWN => format!("{head}\n[{total} lines in total]"),
        _ => format!("{head}\n[{total} lines in total; only the first {SHOWN} are shown. Use the total to count.]"),
    }
}

/// Look something up on the phone with a read-only command: through Shizuku when it's on, otherwise by
/// answering the common ones from what Android tells any app.
pub fn phone_read(command: &str) -> Result<String> {
    // A 4B sometimes leaves the "cmd" out.
    let command = if command.trim() == "wifi status" { "cmd wifi status" } else { command };
    if !is_lookup(command) {
        bail!("that isn't a read-only lookup, so I won't run it on my own; adb_shell can run it after asking you");
    }
    let command = command.trim();
    let out = if has_shizuku() {
        match shell(command) {
            Ok(t) => t,
            // The command itself failed (e.g. a tool that isn't on this phone): that is a finding, not a reason to stop
            // the other lookups of the same request.
            Err(e) if format!("{e:#}").starts_with("the command failed") => return Ok(format!("(`{command}` gave: {e:#})")),
            Err(e) => return Err(e),
        }
    } else {
        match without_shizuku(command) {
            Some(topic) => call("info", &topic)?,
            None => bail!(
                "that lookup needs Shizuku. Without it I can look up Wi-Fi, IP address, battery, storage, Android version, phone model, settings values and installed apps"
            ),
        }
    };
    Ok(if out.trim().is_empty() { "(the command printed nothing)".into() } else { shorten(&out) })
}

/// Find out why the internet doesn't work: real tests through the active network (see `PhoneActions.netCheck`), then
/// plain rules say which step fails. The answer is the findings and the most likely cause, not a model's guess.
pub fn diagnose_internet() -> Result<String> {
    let raw = call("info", "net_check")?;
    Ok(explain_internet(&raw))
}

/// Turn the `key=value` lines of the network check into findings and a likely cause.
pub fn explain_internet(raw: &str) -> String {
    let f: std::collections::HashMap<&str, &str> = raw.lines().filter_map(|l| l.split_once('=')).collect();
    let get = |k: &str| f.get(k).copied().unwrap_or("?");
    let ok = |k: &str| get(k) == "ok";
    let mut out = Vec::new();
    let transport = get("transport");
    if transport == "none" {
        let why = if get("airplane") == "1" { "Airplane mode is on." } else { "The phone isn't connected to any network (Wi-Fi or mobile data)." };
        return format!("No network is active. {why}");
    }
    out.push(format!("Connection: {transport}, address {}, gateway {}", get("address"), get("gateway")));
    out.push(format!("Android's own internet test: {}", match (get("validated"), get("captive"), get("partial")) {
        ("true", ..) => "passed".to_string(),
        (_, "true", _) => "FAILED (a login page is required)".to_string(),
        (_, _, "true") => "FAILED (only partly connected)".to_string(),
        _ => "FAILED (no internet detected)".to_string(),
    }));
    out.push(format!("Name lookup (example.com): {}", if ok("dns_resolve") { "works".to_string() } else { format!("FAILS ({})", get("dns_resolve")) }));
    out.push(format!("Reaching the internet by address (1.1.1.1): {}", if ok("tcp_ip") { "works".to_string() } else { format!("FAILS ({})", get("tcp_ip")) }));
    let code = get("http_204");
    // A sign-in page that takes over secure connections shows up as a certificate or handshake error.
    let intercepted = code.starts_with("fail") && ["SSL", "Certificate", "CertPath", "Handshake"].iter().any(|w| code.contains(w));
    out.push(format!("Web check (secure): {}", match code {
        "204" => "works".to_string(),
        "301" | "302" | "303" | "307" | "200" => format!("got a web page instead of the expected answer (code {code})"),
        _ if intercepted => "the connection is being intercepted (certificate error)".to_string(),
        other => format!("FAILS ({other})"),
    }));
    let dns_mode = get("private_dns_mode");
    let dns_shown = if dns_mode == "null" || dns_mode == "?" { "automatic" } else { dns_mode };
    out.push(format!("Private DNS: {dns_shown}{}", if get("private_dns_name") != "null" && get("private_dns_name") != "?" { format!(" ({})", get("private_dns_name")) } else { String::new() }));
    if get("proxy") != "none" && get("proxy") != "?" {
        out.push(format!("Proxy: {}", get("proxy")));
    }
    if get("vpn") == "true" {
        out.push("A VPN is active".into());
    }
    let web_page = matches!(code, "301" | "302" | "303" | "307" | "200") || intercepted;
    let web_ok = code == "204";
    let cause = if get("captive") == "true" || web_page {
        "A sign-in page (captive portal) probably has to be passed first: open the browser and load any plain http page to get it, or accept the network's terms."
    } else if get("proxy") != "none" && get("proxy") != "?" {
        "A proxy is set for this network and may be wrong or unreachable: remove it in the Wi-Fi network's settings."
    } else if ok("tcp_ip") && !ok("dns_resolve") && dns_mode == "hostname" {
        "Names don't resolve although the internet is reachable by address, and Private DNS is set to a fixed server. Work and public networks often block it: set Private DNS to Off or Automatic (Settings > Network & internet > Private DNS)."
    } else if ok("tcp_ip") && !ok("dns_resolve") {
        "Names don't resolve although the internet is reachable by address: the network's DNS server isn't answering. Try another DNS (Private DNS), or ask the network's owner."
    } else if !ok("tcp_ip") && ok("dns_resolve") {
        "Names resolve but connections are refused or time out: a firewall on the network is probably blocking them."
    } else if !ok("tcp_ip") && !ok("dns_resolve") && get("gateway") == "none" {
        "The phone has no gateway: it joined the network but got no usable address (DHCP). Forget the network and join again, or try another network."
    } else if !ok("tcp_ip") && !ok("dns_resolve") {
        "The network is joined but passes nothing to the internet: the router's own connection may be down, or the network needs a login or allows only registered devices."
    } else if !web_ok {
        "The address and name tests pass but the secure web test fails: a proxy, filter or firewall on the network is probably stopping web traffic, or the connection is very slow."
    } else if get("validated") != "true" {
        "The tests pass but Android hasn't marked the network as working yet: turn Wi-Fi off and on, or wait a moment."
    } else {
        "Everything works from here, so the problem is probably one app or website, not the connection."
    };
    out.push(format!("Most likely cause: {cause}"));
    out.join("\n")
}

/// Whether the request asks why the internet doesn't work ("see why the internet refuses to load"). Answered by
/// `diagnose_internet` directly, without the model choosing: the 2B model picked `ping wikipedia` for it.
pub fn wants_internet_diagnosis(request: &str) -> bool {
    let r = request.to_lowercase();
    let has = |words: &[&str]| words.iter().any(|w| r.contains(w));
    let about = has(&["internet", "wifi", "wi-fi", "website", "online", "connection", "network"]);
    let asks = has(&["why", "find out", "diagnos", "troubleshoot", "figure out", "what's wrong", "whats wrong", "what is wrong"]);
    let broken = has(&["won't", "wont", "refuse", "not work", "doesn't", "doesnt", "isn't", "isnt", "no internet", "can't", "cant", "cannot", "fail", "broken", "nothing", "stuck", "not load", "slow", "wrong"]);
    about && asks && broken
}

/// Whether a request is plainly about this phone (so it is done with the phone's tools, not answered from general
/// knowledge). The small model's router sent "using shizuku, see why the internet refuses to load" to the coding route.
pub fn phone_task(request: &str) -> bool {
    let r = request.to_lowercase();
    let has = |words: &[&str]| words.iter().any(|w| r.contains(w));
    if has(&["shizuku", "adb "]) {
        return true;
    }
    let thing = has(&["wifi", "wi-fi", "bluetooth", "airplane mode", "mobile data", "my internet", "internet connection", "the internet", "brightness", "flashlight", "battery", "storage", "my ip", "vpn", "wireguard", "installed apps", "my phone", "this phone"]);
    let ask = has(&["my ", "this phone", "see why", "find out why", "diagnos", "fix", "turn ", "check", "tell me", "is it", "am i", "why is", "why does", "why won't", "refuses", "doesn't", "not work"]);
    thing && ask
}

/// Which `PhoneActions.info` topic answers a lookup command, for when Shizuku isn't there.
fn without_shizuku(command: &str) -> Option<String> {
    let words: Vec<&str> = command.split_whitespace().collect();
    let first = *words.first()?;
    let has = |w: &str| words.iter().any(|x| x.contains(w));
    Some(match first {
        "cmd" if has("wifi") => "wifi".into(),
        "dumpsys" if has("wifi") => "wifi".into(),
        "dumpsys" if has("battery") => "battery".into(),
        "ip" | "ifconfig" => "ip".into(),
        "df" | "du" => "storage".into(),
        "uptime" => "uptime".into(),
        "pm" if has("packages") => "packages".into(),
        "getprop" => match words.get(1).copied().unwrap_or("") {
            "ro.build.version.release" | "ro.build.version.sdk" | "ro.build.version.security_patch" => "version".into(),
            "ro.product.model" | "ro.product.manufacturer" | "ro.product.brand" | "ro.product.name" | "ro.product.device" => "model".into(),
            _ => return None,
        },
        "settings" if words.len() >= 4 && words[1] == "get" && matches!(words[2], "system" | "global" | "secure") => {
            format!("setting\t{}\t{}", words[2], words[3])
        }
        _ => return None,
    })
}

/// Whether a typed request is asking for the phone check ("test everything", "run a phone check") rather than one
/// action: the small model can't carry out a many-part test reliably (it did a few steps and reported as if all were
/// done), so this is answered by [`self_check`]. `Some(true)` when the request also names switching things on and off.
pub fn phone_check_request(request: &str) -> Option<bool> {
    let r = request.to_lowercase();
    let has = |words: &[&str]| words.iter().any(|w| r.contains(w));
    let test = r.contains("test");
    let check = test || r.contains("check") || r.contains("diagnos");
    let broad = has(&["everything", "system access", "phone control", "phone check", "what works", "what you can do", "all your abilities", "all the tools", "all of it"]);
    // "Run tests on controlling the phone via Shizuku" names the thing being tested instead of saying "everything".
    let subject = has(&["shizuku", "controlling", "control the phone", "control phone", "adb"]);
    if !(check && broad || test && subject) {
        return None;
    }
    Some(has(&["everything", "full", "literally", "airplane", "bluetooth", "wifi", "wi-fi", "switch"]) || test && subject)
}

/// Whether the request limits the check to what uses Shizuku ("only things done via Shizuku").
pub fn shizuku_only(request: &str) -> bool {
    let r = request.to_lowercase();
    r.contains("shizuku") && !r.contains("without") && ["only", "just", "via", "using", "through", "that use", "use shizuku"].iter().any(|w| r.contains(w))
}

/// Try the phone's abilities one by one and say plainly what worked, what failed and what was not tried.
/// `switches` also flips Wi-Fi, Bluetooth and airplane mode off and back on (Shizuku only), restoring each.
pub fn self_check(switches: bool, shizuku_only: bool) -> String {
    use std::{thread::sleep, time::Duration};
    let mut out = vec![format!("Phone check ({}{}):", if switches { "full, with switches" } else { "basic" }, if shizuku_only { ", only what uses Shizuku" } else { "" })];
    let mut line = |ok: Option<bool>, name: &str, what: String| {
        let mark = match ok {
            Some(true) => "**OK** ",
            Some(false) => "**FAILED** ",
            None => "skipped ",
        };
        // Paragraphs, not a list: a long list item doesn't wrap in the chat.
        // Long unbroken words (the groups of `id`, paths) can't wrap and would make the chat wider than the screen.
        let text: String = what.trim().replace('\n', " | ").replace(',', ", ").chars().take(240).collect();
        out.push(format!("{mark}{name}: {text}"));
    };
    let info = |name: &str, topic: &str| match call("info", topic) {
        Ok(t) => Some((name.to_string(), true, t)),
        Err(e) => Some((name.to_string(), false, format!("{e:#}"))),
    };
    let mut results = Vec::new();
    // Everything that needs no Shizuku (skipped when only the Shizuku part was asked for).
    let plain: &[(&str, &str)] = if shizuku_only {
        &[]
    } else {
        &[
            ("Wi-Fi", "wifi"), ("IP address", "ip"), ("storage", "storage"), ("Android version", "version"), ("phone model", "model"),
            ("uptime", "uptime"), ("permissions", "permissions"), ("installed apps", "packages"), ("brightness setting", "setting\tsystem\tscreen_brightness"),
        ]
    };
    for (name, topic) in plain {
        results.extend(info(name, topic));
    }
    line(Some(true), "Shizuku", shizuku_text());
    if !shizuku_only {
        match call("battery", "") {
            Ok(t) => line(Some(true), "battery", t),
            Err(e) => line(Some(false), "battery", format!("{e:#}")),
        }
    }
    for (name, ok, text) in results {
        let text = if name == "installed apps" { format!("{} launchable apps found", text.lines().count()) } else { text };
        line(Some(ok), &name, text);
    }
    // Volume: read it and set the same value back (nothing audibly changes).
    if !shizuku_only { match call("info", "volume").and_then(|v| call("volume", v.trim())) {
        Ok(_) => line(Some(true), "volume", "read the level and set it again".into()),
        Err(e) => line(Some(false), "volume", format!("{e:#}")),
    }
    match call("flashlight", "on").and_then(|_| {
        sleep(Duration::from_millis(if cfg!(test) { 0 } else { 700 }));
        call("flashlight", "off")
    }) {
        Ok(_) => line(Some(true), "flashlight", "turned on, then off".into()),
        Err(e) => {
            let _ = call("flashlight", "off");
            line(Some(false), "flashlight", format!("{e:#}"))
        }
    }
    line(None, "alarm, call, text, open app, open settings page, reminders", "not run by the check: they open other apps or set real alarms".into()); }
    if !has_shizuku() {
        line(Some(false), "Wi-Fi/Bluetooth/airplane switches, screenshot, shell, app details", format!("need Shizuku: {}", shizuku_text()));
    } else {
        match shell("id") {
            Ok(t) => line(Some(true), "shell (adb rights)", t),
            Err(e) => line(Some(false), "shell (adb rights)", format!("{e:#}")),
        }
        match shell("pm list packages -3").map(|t| t.lines().count()) {
            Ok(n) => line(Some(true), "other apps' info", format!("{n} user-installed apps listed")),
            Err(e) => line(Some(false), "other apps' info", format!("{e:#}")),
        }
        match shell("dumpsys package com.android.settings | grep -E 'versionName|versionCode'") {
            Ok(t) => line(Some(true), "one app's details (dumpsys package)", t),
            Err(e) => line(Some(false), "one app's details (dumpsys package)", format!("{e:#}")),
        }
        let shot = format!("/sdcard/Pictures/jarvis-check-{}.png", crate::reminders::now());
        match shell(&format!("screencap -p {} && ls -l {} && rm {}", quote(&shot), quote(&shot), quote(&shot))) {
            Ok(t) => line(Some(true), "screenshot", format!("took one and removed it ({t})")),
            Err(e) => line(Some(false), "screenshot", format!("{e:#}")),
        }
        if switches {
            // (name, key that says whether it is on, off command, on command, seconds to settle)
            for (name, key, off, on) in [
                ("Wi-Fi", "wifi_on", "svc wifi disable", "svc wifi enable"),
                ("Bluetooth", "bluetooth_on", "svc bluetooth disable", "svc bluetooth enable"),
                ("airplane mode", "airplane_mode_on", "cmd connectivity airplane-mode enable", "cmd connectivity airplane-mode disable"),
            ] {
                let read = || shell(&format!("settings get global {key}")).map(|t| t.trim().to_string());
                let before = read().unwrap_or_default();
                let went = shell(off).and_then(|_| {
                    sleep(Duration::from_secs(if cfg!(test) { 0 } else { 4 }));
                    read()
                });
                // Always put it back, whatever happened.
                let restore = if name == "airplane mode" { if before == "1" { off } else { on } } else if before == "1" { on } else { off };
                let back = shell(restore).and_then(|_| {
                    sleep(Duration::from_secs(if cfg!(test) { 0 } else { 5 }));
                    read()
                });
                match (went, back) {
                    (Ok(a), Ok(b)) => line(Some(true), name, format!("was {before}, after switching {a}, restored to {b}")),
                    (a, b) => line(Some(false), name, format!("switching: {}, restoring: {}", a.map_or_else(|e| format!("{e:#}"), |v| v), b.map_or_else(|e| format!("{e:#}"), |v| v))),
                }
            }
        } else {
            line(None, "Wi-Fi, Bluetooth, airplane mode switching", "not run in the basic check (use the full check)".into());
        }
    }
    out.join("\n\n")
}

/// What the button beside [`shizuku_text`] says; empty when there is nothing to do.
pub fn shizuku_button() -> &'static str {
    match platform::shizuku() {
        platform::Shizuku::Ready => "",
        platform::Shizuku::NeedsPermission => "Allow with Shizuku",
        platform::Shizuku::Unavailable if platform::shizuku_manager().is_none() => "",
        _ => "Open Shizuku",
    }
}

/// Words for the Shizuku state, shown in Settings.
pub fn shizuku_text() -> String {
    let manager = platform::shizuku_manager();
    let name = manager.as_ref().map_or("Shizuku".to_string(), |(label, _)| label.clone());
    match platform::shizuku() {
        platform::Shizuku::Ready => format!("{name} is on: Open Jarvis can change Wi-Fi, Bluetooth, brightness and run commands for you."),
        platform::Shizuku::NeedsPermission => format!("{name} is running. Tap the button to allow Open Jarvis."),
        platform::Shizuku::Denied => format!("{name} has Open Jarvis switched off, and it won't ask again. Tap the button to open it, then switch Open Jarvis on in its list of authorized apps."),
        platform::Shizuku::TooOld => format!("The installed {name} is too old; update it."),
        platform::Shizuku::Unavailable if manager.is_some() => format!("Found {name}, but it isn't running. Tap the button to open it and start it."),
        platform::Shizuku::Unavailable => "No Shizuku app found (optional; the original and its forks both work). Install one and start it to let the assistant change Wi-Fi, Bluetooth, brightness and run commands.".into(),
    }
}

/// Where the helper that keeps the phone reachable lives (see the ojp-agent program): a folder only adb
/// and root can read, since it holds a copy of the phone's pairing keys.
const AGENT_DIR: &str = "/data/local/tmp/ojp-agent";

/// Start the helper through Shizuku, so the paired computer can use the phone's tools while the app is
/// closed; it lives on until the phone restarts. Restarted only when the app was updated or the pairing
/// changed. Returns what it did ("running", "started").
pub fn start_agent() -> Result<String> {
    use base64::Engine;
    let lib = call("native_lib_dir", "")?;
    let link = crate::link::dir();
    let identity = std::fs::read(link.join("identity.json")).map_err(|_| anyhow::anyhow!("this phone isn't paired with a computer yet"))?;
    let peers_file = std::fs::read(link.join("peers.json")).unwrap_or_default();
    let peers = crate::link::Peers::load();
    if peers.peers.is_empty() {
        bail!("this phone isn't paired with a computer yet");
    }
    // What decides a restart: the app's version and who it is paired with (not the addresses the helper
    // saves as it finds the computer again).
    let key: String = format!("{} {}", env!("CARGO_PKG_VERSION"), peers.peers.iter().map(|p| format!("{}={}", p.name, p.public)).collect::<Vec<_>>().join(","));
    let b64 = |b: &[u8]| base64::engine::general_purpose::STANDARD.encode(b);
    let script = |lib: &str| format!(
        r#"D={dir}; umask 077; mkdir -p $D/link || exit 1
pid=$(cat $D/pid 2>/dev/null); alive=; [ -n "$pid" ] && kill -0 "$pid" 2>/dev/null && alive=1
if [ -n "$alive" ] && [ "$(cat $D/key 2>/dev/null)" = {key} ]; then echo running; exit 0; fi
[ -n "$alive" ] && kill "$pid" && sleep 0.3
echo {identity} | base64 -d > $D/link/identity.json
echo {peers} | base64 -d > $D/link/peers.json
cp {lib}/libojp_agent.so $D/ojp-agent && chmod 700 $D/ojp-agent || exit 1
printf %s {key} > $D/key; rm -f $D/status
setsid $D/ojp-agent $D > $D/log 2>&1 < /dev/null &
echo started"#,
        dir = AGENT_DIR,
        key = quote(&key),
        identity = b64(&identity),
        peers = b64(&peers_file),
        lib = quote(lib),
    );
    let started = shell(&script(&lib))?;
    // Kept for after a restart or an update: the app starts it again then through Shizuku, without being
    // opened (its libraries' folder is filled in at that time: it changes with each update).
    let _ = call("agent_boot", &script("@LIB@"));
    Ok(started)
}

/// Stop the helper and remove its copy of the pairing keys.
pub fn stop_agent() -> Result<()> {
    let _ = call("agent_boot", "");
    shell(&format!("D={AGENT_DIR}; pid=$(cat $D/pid 2>/dev/null); [ -n \"$pid\" ] && kill \"$pid\" 2>/dev/null; rm -rf $D; true"))?;
    Ok(())
}

/// A line for Settings: whether the helper runs and reaches the computer.
pub fn agent_status() -> String {
    let out = shell(&format!("D={AGENT_DIR}; pid=$(cat $D/pid 2>/dev/null); [ -n \"$pid\" ] && kill -0 \"$pid\" 2>/dev/null && echo alive; cat $D/status 2>/dev/null"));
    match out {
        Err(_) => "Needs Shizuku.".into(),
        Ok(out) if !out.starts_with("alive") => "Not running (after a restart it starts again once Shizuku is running; opening the app starts it too).".into(),
        Ok(out) => {
            let status = out.lines().nth(1).and_then(|l| l.split_once('\t')).map_or("starting", |(_, s)| s);
            format!("Running: {status}.")
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::platform::testing::{calls, fake, uninstall, REPLY, SHIZUKU};

    #[test]
    fn only_lookups_run_without_asking() {
        for ok in [
            "ip -f inet addr show wlan0",
            "ip -o addr",
            "ip route",
            "wg show",
            "dumpsys connectivity | grep -i vpn",
            "cmd wifi status",
            "dumpsys battery",
            "dumpsys wifi | grep SSID",
            "getprop ro.build.version.release",
            "settings get system screen_brightness",
            "pm list packages -3",
            "df -h /storage/emulated/0",
            "ls /sdcard/Download",
            "wm size",
        ] {
            assert!(is_lookup(ok), "{ok}");
        }
        for bad in [
            "rm -rf /sdcard/x",
            "settings put system screen_brightness 10",
            "svc wifi disable",
            "cmd wifi set-wifi-enabled disabled",
            "ip link set wlan0 down",
            "wg set wg0 peer x remove",
            "wg-quick up wg0",
            "dumpsys battery set level 5",
            "cat /sdcard/a > /sdcard/b",
            "ls; reboot",
            "ls && rm x",
            "echo $(reboot)",
            "pm uninstall com.x",
            "pm clear com.x",
            "find / -delete",
            "cmd connectivity airplane-mode enable",
            "wm size 100x100",
            "",
        ] {
            assert!(!is_lookup(bad), "{bad}");
        }
    }

    #[test]
    fn plain_actions_use_the_platform_layer() {
        let _g = crate::TEST_ENV.lock().unwrap_or_else(|e| e.into_inner());
        fake();
        assert_eq!(volume(250).unwrap(), "Volume set to 100%.");
        assert_eq!(media("next").unwrap(), "Skipped to the next track.");
        assert!(media("explode").is_err());
        *REPLY.lock().unwrap() = Some("Spotify".into());
        assert_eq!(open_app("spotify").unwrap(), "Opened Spotify.");
        assert!(open_url("file:///etc/passwd").is_err(), "only web links");
        schedule(1_700_000_000, "call\tmom\nnow").unwrap();
        let c = calls();
        assert_eq!(c[0], ("volume".into(), "100".into()));
        assert_eq!(c.last().unwrap(), &("remind".to_string(), "1700000000000\tcall mom now".to_string()));
        uninstall();
    }

    #[test]
    fn shizuku_actions_build_the_right_commands_and_report_failures() {
        let _g = crate::TEST_ENV.lock().unwrap_or_else(|e| e.into_inner());
        fake();
        assert_eq!(wifi(false).unwrap(), "Wi-Fi turned off.");
        brightness("50").unwrap();
        airplane(true).unwrap();
        let shells: Vec<String> = calls().into_iter().filter(|c| c.0 == "shell").map(|c| c.1).collect();
        assert_eq!(shells[0], "svc wifi disable");
        // Brightness: what it was (adaptive? level?), set the display (or the setting), read back what the phone has.
        assert_eq!(shells[1], "settings get system screen_brightness_mode");
        assert_eq!(shells[2], "settings get system screen_brightness");
        assert!(shells[3].contains("cmd display set-brightness 0.50") && shells[3].ends_with("screen_brightness 128"), "{}", shells[3]);
        assert_eq!(shells[4], "settings get system screen_brightness");
        assert_eq!(shells[5], "cmd connectivity airplane-mode enable");
        *REPLY.lock().unwrap() = Some("exit=1\nSecurity exception".into());
        let err = adb_shell("settings put global x 1").unwrap_err();
        assert!(format!("{err}").contains("exit 1") && format!("{err}").contains("Security exception"));
        *REPLY.lock().unwrap() = Some("exit=0\nline one\n".into());
        assert_eq!(adb_shell("echo hi").unwrap(), "line one");
        uninstall();
    }

    #[test]
    fn without_shizuku_the_common_things_still_work() {
        let _g = crate::TEST_ENV.lock().unwrap_or_else(|e| e.into_inner());
        fake();
        *SHIZUKU.lock().unwrap() = "none";
        *REPLY.lock().unwrap() = Some("Wi-Fi network X, 5 GHz".into());
        assert_eq!(phone_read("cmd wifi status").unwrap(), "Wi-Fi network X, 5 GHz");
        phone_read("ip -f inet addr show wlan0").unwrap();
        phone_read("dumpsys battery").unwrap();
        phone_read("getprop ro.product.model").unwrap();
        phone_read("settings get global bluetooth_on").unwrap();
        phone_read("pm list packages -3").unwrap();
        phone_read("df -h /sdcard").unwrap();
        let err = phone_read("getprop ro.some.thing").unwrap_err();
        assert!(format!("{err}").contains("needs Shizuku"), "{err}");
        let sent: Vec<(String, String)> = calls().into_iter().filter(|c| c.0 == "info").collect();
        let topics: Vec<&str> = sent.iter().map(|c| c.1.as_str()).collect();
        assert_eq!(topics, ["wifi", "ip", "battery", "model", "setting\tglobal\tbluetooth_on", "packages", "storage"]);
        // Switches open their page instead; brightness uses the system-settings permission.
        assert!(wifi(true).unwrap().contains("opened its settings"));
        brightness("40").unwrap();
        assert!(airplane(false).unwrap().contains("tap the switch"));
        let c = calls();
        assert!(c.contains(&("settings_page".into(), "wifi".into())) && c.contains(&("brightness".into(), "40".into())));
        assert!(!c.iter().any(|x| x.0 == "shell"), "no shell without Shizuku");
        // Calls, texts, alarms, flashlight.
        flashlight(true).unwrap();
        assert_eq!(alarm(7, 5).unwrap(), "Alarm set for 07:05.");
        assert!(alarm(25, 0).is_err());
        *REPLY.lock().unwrap() = Some("+441234".into());
        assert!(dial("Mum").unwrap().contains("+441234"));
        text_message("Sam", "late\nsorry").unwrap();
        assert!(dial("  ").is_err());
        let c = calls();
        assert!(c.contains(&("alarm".into(), "7\t5\t".into())) && c.contains(&("sms".into(), "Sam\tlate sorry".into())));
        uninstall();
    }

    #[test]
    fn the_phone_check_reports_each_thing_and_restores_switches() {
        let _g = crate::TEST_ENV.lock().unwrap_or_else(|e| e.into_inner());
        fake();
        *REPLY.lock().unwrap() = Some("exit=0\n1".into());
        let full = self_check(true, false);
        assert!(full.contains("**OK** Wi-Fi: was 1") && full.contains("restored to"), "{full}");
        assert!(full.contains("**OK** airplane mode") && full.contains("**OK** screenshot") && full.contains("skipped alarm"), "{full}");
        let shells: Vec<String> = calls().into_iter().filter(|c| c.0 == "shell").map(|c| c.1).collect();
        // Wi-Fi was on (1): switched off, then back on.
        let off = shells.iter().position(|c| c == "svc wifi disable").unwrap();
        assert!(shells[off..].iter().any(|c| c == "svc wifi enable"));
        let airplane_on = shells.iter().position(|c| c == "cmd connectivity airplane-mode enable").unwrap();
        assert!(shells[airplane_on..].iter().any(|c| c == "cmd connectivity airplane-mode disable") == false, "airplane was on, so it ends on: {shells:?}");
        // Without Shizuku the switch checks say so instead of pretending.
        *SHIZUKU.lock().unwrap() = "none";
        let basic = self_check(false, false);
        assert!(basic.contains("**FAILED** Wi-Fi/Bluetooth/airplane switches") && basic.contains("**OK** flashlight"), "{basic}");
        uninstall();
    }

    #[test]
    fn broad_test_requests_are_recognised() {
        assert_eq!(phone_check_request("Test system access, so I can make sure you are working properly"), Some(false));
        assert_eq!(phone_check_request("Test literally everything"), Some(true));
        assert_eq!(phone_check_request("run a phone check"), Some(false));
        assert_eq!(phone_check_request("Can you check what works without shizuku?"), Some(false));
        assert_eq!(phone_check_request("Run tests on controlling phone via shizuku"), Some(true));
        assert_eq!(phone_check_request("check the battery"), None);
        assert_eq!(phone_check_request("check my phone"), None);
        assert_eq!(phone_check_request("turn the wifi off"), None);
    }

    #[test]
    fn the_check_can_be_limited_to_shizuku() {
        let _g = crate::TEST_ENV.lock().unwrap_or_else(|e| e.into_inner());
        fake();
        assert!(shizuku_only("Run a phone check, only check things that use or are done via shizuku"));
        assert!(!shizuku_only("check what works without shizuku"));
        assert!(!shizuku_only("run a phone check"));
        let only = self_check(false, true);
        assert!(only.contains("**OK** shell") && !only.contains("battery") && !only.contains("flashlight"), "{only}");
        uninstall();
    }

    #[test]
    fn a_failing_lookup_is_a_finding_not_an_abort() {
        let _g = crate::TEST_ENV.lock().unwrap_or_else(|e| e.into_inner());
        fake();
        *REPLY.lock().unwrap() = Some("exit=127\nsh: wg: inaccessible or not found".into());
        let out = phone_read("wg show").unwrap();
        assert!(out.contains("wg show") && out.contains("not found"), "{out}");
        *SHIZUKU.lock().unwrap() = "permission";
        assert!(phone_read("wg show").is_err(), "without Shizuku an unanswerable lookup says it needs Shizuku");
        uninstall();
    }

    #[test]
    fn long_output_is_shortened_with_a_count() {
        let lines: Vec<String> = (0..167).map(|i| format!("package:com.example.app{i}")).collect();
        let short = shorten(&lines.join("\n"));
        assert!(short.contains("[167 lines in total") && short.lines().count() <= 27, "{short}");
        assert_eq!(shorten("one line"), "one line");
        assert_eq!(shorten("a\nb"), "a\nb\n[2 lines in total]");
    }

    #[test]
    fn the_internet_diagnosis_names_the_failing_step() {
        let base = "airplane=0\nprivate_dns_mode=off\ntransport=wifi\nvalidated=true\ncaptive=false\npartial=false\nvpn=false\naddress=10.0.0.5\ngateway=10.0.0.1\nproxy=none\nprivate_dns_name=null\ndns_resolve=ok\ntcp_ip=ok\nhttp_204=204\n";
        assert!(explain_internet(base).contains("Everything works from here"));
        let dns = base.replace("dns_resolve=ok", "dns_resolve=fail UnknownHostException").replace("private_dns_mode=off", "private_dns_mode=hostname").replace("validated=true", "validated=false");
        let said = explain_internet(&dns);
        assert!(said.contains("Private DNS is set to a fixed server") && said.contains("FAILED (no internet detected)"), "{said}");
        let intercepted = base.replace("http_204=204", "http_204=fail SSLHandshakeException");
        assert!(explain_internet(&intercepted).contains("captive portal") && explain_internet(&intercepted).contains("intercepted"));
        let blocked_web = base.replace("http_204=204", "http_204=fail SocketTimeoutException");
        assert!(explain_internet(&blocked_web).contains("secure web test fails"));
        let portal = base.replace("http_204=204", "http_204=302").replace("tcp_ip=ok", "tcp_ip=fail SocketTimeoutException");
        assert!(explain_internet(&portal).contains("captive portal"));
        let proxy = base.replace("proxy=none", "proxy=[10.0.0.9] 3128 ()");
        assert!(explain_internet(&proxy).contains("proxy"));
        let firewall = base.replace("tcp_ip=ok", "tcp_ip=fail SocketTimeoutException").replace("http_204=204", "http_204=fail SocketTimeoutException");
        assert!(explain_internet(&firewall).contains("firewall"));
        assert!(explain_internet("airplane=1\nprivate_dns_mode=off\ntransport=none\n").contains("Airplane mode is on"));
        let nogw = base.replace("gateway=10.0.0.1", "gateway=none").replace("tcp_ip=ok", "tcp_ip=fail X").replace("dns_resolve=ok", "dns_resolve=fail X").replace("http_204=204", "http_204=fail X");
        assert!(explain_internet(&nogw).contains("no gateway"));
    }

    #[test]
    fn internet_trouble_requests_are_recognised() {
        assert!(wants_internet_diagnosis("Using shizuku, even though it says I am connected to the internet via WiFi, see why the internet refuses to load stuff at all"));
        assert!(wants_internet_diagnosis("why won't my wifi work"));
        assert!(wants_internet_diagnosis("find out what is wrong with my connection"));
        assert!(!wants_internet_diagnosis("tell me about my internet connection"));
        assert!(!wants_internet_diagnosis("why is the sky blue"));
        assert!(!wants_internet_diagnosis("what wifi am i on"));
    }

    #[test]
    fn plainly_phone_requests_are_recognised() {
        assert!(phone_task("Using shizuku, even though it says I am connected to the internet via WiFi, see why the internet refuses to load stuff at all"));
        assert!(phone_task("why is my wifi not working"));
        assert!(phone_task("check my battery"));
        assert!(phone_task("tell me my ip address"));
        assert!(!phone_task("what is the capital of France"));
        assert!(!phone_task("write a poem about the internet"));
        assert!(!phone_task("what is wifi"));
    }

    #[test]
    fn without_a_platform_layer_nothing_is_available() {
        let _g = crate::TEST_ENV.lock().unwrap_or_else(|e| e.into_inner());
        uninstall();
        assert!(volume(10).is_err());
        assert!(wifi(true).is_err());
        let err = adb_shell("ls").unwrap_err();
        assert!(format!("{err}").contains("Shizuku"), "{err}");
        assert_eq!(quote("it's"), "'it'\\''s'");
    }
}
