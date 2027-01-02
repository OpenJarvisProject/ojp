//! ojpd: the OpenJarvisProject assistant daemon. Runs in the background and serves clients (ojpc, the
//! apps) over a private Unix socket, and paired devices over the network when `[daemon] remote` is on;
//! see ojp_core::daemon and docs/ojpd.md.
//!
//!   ojpd                  run the daemon
//!   ojpd --check          check the configuration: the model server and the model files
//!   ojpd --pair           let another device use it: shows a code to enter there with `ojpc --join`
//!   ojpd --devices        the devices that may use it
//!   ojpd --unpair NAME    take that away from a device
fn main() {
    if matches!(std::env::args().nth(1).as_deref(), Some("-V" | "--version")) {
        println!("ojpd {}", env!("CARGO_PKG_VERSION"));
        return;
    }
    let (config_path, data_dir) = ojp_core::config::desktop_paths();
    let (config, warning) = ojp_core::Config::load_or_default(&config_path, &data_dir);
    if let Some(w) = warning {
        eprintln!("ojpd: {w}");
        ojp_core::daemon::report_problem(format!("{w} (in {})", config_path.display()));
    }
    let args: Vec<String> = std::env::args().skip(1).collect();
    let result = match args.first().map(String::as_str) {
        None => {
            if config.brain.tiers.is_empty() && config.brain.url.is_none() {
                eprintln!("ojpd: no [brain] tiers in {}; requests will fail until one is set (see the comments there)", config_path.display());
            }
            ojp_core::daemon::serve(config)
        }
        Some("--check") => check(&config, &config_path),
        Some("--pair") => pair(&config, &config_path),
        Some("--devices") => {
            let peers = ojp_core::link::Peers::load().peers;
            let allowed: Vec<_> = peers.iter().filter(|p| p.perms.daemon).collect();
            if allowed.is_empty() {
                println!("no devices may use this daemon yet; add one with ojpd --pair");
            }
            let main_phone = allowed.iter().position(|p| p.kind == "phone");
            for (i, p) in allowed.iter().enumerate() {
                let main = if Some(i) == main_phone { ", the main phone" } else { "" };
                println!("{} ({}{main}), key {}", p.name, p.kind, p.fingerprint());
            }
            Ok(())
        }
        Some("--unpair") => (|| {
            let name = args.get(1).ok_or_else(|| anyhow::anyhow!("usage: ojpd --unpair NAME (see ojpd --devices)"))?;
            let mut peers = ojp_core::link::Peers::load();
            let p = peers.peers.iter_mut().find(|p| p.name.eq_ignore_ascii_case(name) && p.perms.daemon).ok_or_else(|| anyhow::anyhow!("no device called {name} may use this daemon"))?;
            p.perms.daemon = false;
            peers.save()?;
            println!("{name} can no longer use this daemon");
            Ok(())
        })(),
        Some("--rename") => (|| {
            let (Some(old), Some(new)) = (args.get(1), args.get(2)) else { anyhow::bail!("usage: ojpd --rename NAME NEW-NAME (see ojpd --devices)") };
            let new = new.trim();
            let mut peers = ojp_core::link::Peers::load();
            if new.is_empty() || peers.peers.iter().any(|p| p.name.eq_ignore_ascii_case(new) && !p.name.eq_ignore_ascii_case(old)) {
                anyhow::bail!("{new:?} is empty or already the name of another device");
            }
            let p = peers.peers.iter_mut().find(|p| p.name.eq_ignore_ascii_case(old)).ok_or_else(|| anyhow::anyhow!("no device called {old} (see ojpd --devices)"))?;
            p.name = new.to_string();
            peers.save()?;
            println!("{old} is now called {new}; it is used by that name once it connects again");
            Ok(())
        })(),
        Some("--main") => (|| {
            // The main phone is the one paired first: move this one to the front.
            let name = args.get(1).ok_or_else(|| anyhow::anyhow!("usage: ojpd --main NAME (see ojpd --devices)"))?;
            let mut peers = ojp_core::link::Peers::load();
            let at = peers.peers.iter().position(|p| p.name.eq_ignore_ascii_case(name)).ok_or_else(|| anyhow::anyhow!("no device called {name}"))?;
            let p = peers.peers.remove(at);
            peers.peers.insert(0, p);
            peers.save()?;
            println!("{name} is now the main phone: asked about \"my phone\", the assistant uses it");
            Ok(())
        })(),
        Some(_) => {
            println!("ojpd                 run the assistant daemon\nojpd --check         check the configuration\nojpd --pair          let another device use it\nojpd --devices       devices that may use it\nojpd --unpair NAME   take that away\nojpd --rename NAME NEW   call a device something else (\"work phone\")\nojpd --main NAME     the phone meant by \"my phone\" when several are connected");
            Ok(())
        }
    };
    if let Err(e) = result {
        eprintln!("ojpd: {e:#}");
        std::process::exit(1);
    }
}

/// Say what would run, and fail if something it needs isn't there.
fn check(config: &ojp_core::Config, config_path: &std::path::Path) -> anyhow::Result<()> {
    let brain = &config.brain;
    println!("config: {}", config_path.display());
    println!("web access: {}", if config.tools.internet { "on" } else { "off" });
    println!("may look in: home{}", config.tools.folders.iter().map(|f| format!(", {}", f.display())).collect::<String>());
    for f in config.tools.folders.iter().filter(|f| !f.is_dir()) {
        println!("  note: {} isn't there right now", f.display());
    }
    if let Some(url) = &brain.url {
        println!("model server: {url} (run by you)");
        return Ok(());
    }
    let mut problems = 0;
    match std::process::Command::new(&brain.server).arg("--version").output() {
        Ok(out) if out.status.success() => println!("model server: {} (ok)", brain.server),
        Ok(out) => {
            problems += 1;
            println!("model server: {} DOESN'T RUN: {}", brain.server, String::from_utf8_lossy(&out.stderr).trim());
        }
        Err(e) => {
            problems += 1;
            println!("model server: {} NOT FOUND: {e}", brain.server);
        }
    }
    for t in &brain.tiers {
        let there = ojp_core::brain::is_model(&t.model);
        problems += usize::from(!there);
        println!("model {}: {} ({})", t.name, t.model.display(), if there { "ok" } else { "NOT THERE" });
    }
    if brain.tiers.is_empty() {
        anyhow::bail!("no [[brain.tiers]] in the config, so there is no model to run");
    }
    if problems > 0 {
        anyhow::bail!("{problems} problem(s) above");
    }
    Ok(())
}

fn pair(config: &ojp_core::Config, config_path: &std::path::Path) -> anyhow::Result<()> {
    if !config.daemon.remote {
        // Pairing is saying that other devices may connect.
        ojp_core::storage::set_bool(config_path, "daemon", "remote", true)?;
        println!("Turned on use from paired devices (`[daemon] remote = true`).");
        let restarted = std::process::Command::new("systemctl").args(["--user", "try-restart", "ojpd"]).status().is_ok_and(|s| s.success());
        println!("{}\n", if restarted { "Restarted ojpd." } else { "Restart ojpd for that to count." });
    }
    let name = ojp_core::daemon::pair(config, &mut |code, me| {
        let ips: Vec<String> = ojp_core::link::net::local_ips().iter().map(ToString::to_string).collect();
        println!("Code:  {code}\n");
        println!("On a phone: OpenJarvis > Settings > Devices > enter the code of another device.");
        println!("On a computer: ojpc --join {code}\n");
        println!("(if it can't find this one by itself, add this device's address: ojpc --join {code} <ip>:47620,");
        println!(" where <ip> is one of {}; waiting up to 3 minutes)", ips.join(", "));
        println!("This device is called \"{}\".", me.name);
    })?;
    let me = ojp_core::link::Identity::load_or_create()?;
    println!("\nPaired with {name}. The phone app switches over by itself; on a computer, use:  ojpc --to {}", me.name);
    Ok(())
}
