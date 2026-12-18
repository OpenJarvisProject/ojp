//! ojpd: the OpenJarvisProject assistant daemon. Runs in the background and serves clients (ojpc, the
//! apps) over a private Unix socket; see ojp_core::daemon and docs/ojpd-protocol.md.
fn main() {
    let (config_path, data_dir) = ojp_core::config::desktop_paths();
    let (config, warning) = ojp_core::Config::load_or_default(&config_path, &data_dir);
    if let Some(w) = warning {
        eprintln!("ojpd: {w}");
    }
    if config.brain.tiers.is_empty() && config.brain.url.is_none() {
        eprintln!("ojpd: no [brain] tiers in {}; requests will fail until one is set (see the comments there)", config_path.display());
    }
    if let Err(e) = ojp_core::daemon::serve(config) {
        eprintln!("ojpd: {e:#}");
        std::process::exit(1);
    }
}
