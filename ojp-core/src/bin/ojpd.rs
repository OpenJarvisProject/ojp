//! ojpd: the OpenJarvisProject assistant daemon. Runs in the background and serves clients (ojpc, the
//! apps) over a private Unix socket, and paired devices over the network when `[daemon] remote` is on;
//! see ojp_core::daemon and docs/ojpd.md.
//!
//!   ojpd                  run the daemon
//!   ojpd --pair           let another device use it: shows a code to enter there with `ojpc --join`
//!   ojpd --devices        the devices that may use it
//!   ojpd --unpair NAME    take that away from a device
fn main() {
    let (config_path, data_dir) = ojp_core::config::desktop_paths();
    let (config, warning) = ojp_core::Config::load_or_default(&config_path, &data_dir);
    if let Some(w) = warning {
        eprintln!("ojpd: {w}");
    }
    let args: Vec<String> = std::env::args().skip(1).collect();
    let result = match args.first().map(String::as_str) {
        None => {
            if config.brain.tiers.is_empty() && config.brain.url.is_none() {
                eprintln!("ojpd: no [brain] tiers in {}; requests will fail until one is set (see the comments there)", config_path.display());
            }
            ojp_core::daemon::serve(config)
        }
        Some("--pair") => pair(&config, &config_path),
        Some("--devices") => {
            let peers = ojp_core::link::Peers::load().peers;
            let allowed: Vec<_> = peers.iter().filter(|p| p.perms.daemon).collect();
            if allowed.is_empty() {
                println!("no devices may use this daemon yet; add one with ojpd --pair");
            }
            for p in allowed {
                println!("{} ({}), key {}", p.name, p.kind, p.fingerprint());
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
        Some(_) => {
            println!("ojpd                 run the assistant daemon\nojpd --pair          let another device use it\nojpd --devices       devices that may use it\nojpd --unpair NAME   take that away");
            Ok(())
        }
    };
    if let Err(e) = result {
        eprintln!("ojpd: {e:#}");
        std::process::exit(1);
    }
}

fn pair(config: &ojp_core::Config, config_path: &std::path::Path) -> anyhow::Result<()> {
    let name = ojp_core::daemon::pair(config, &mut |code, me| {
        let ips: Vec<String> = ojp_core::link::net::local_ips().iter().map(ToString::to_string).collect();
        println!("On the other device run:\n\n    ojpc --join {code}\n");
        println!("(if it can't find this one by itself, add this device's address: ojpc --join {code} <ip>:47620,");
        println!(" where <ip> is one of {}; waiting up to 3 minutes)", ips.join(", "));
        println!("This device is called \"{}\".", me.name);
    })?;
    let me = ojp_core::link::Identity::load_or_create()?;
    println!("\nPaired with {name}. On it, talk to this assistant with:  ojpc --to {}", me.name);
    if !config.daemon.remote {
        println!("First turn on remote use here: set `remote = true` under [daemon] in {}, then restart ojpd.", config_path.display());
    }
    Ok(())
}
