//! The owner's rules, in a file only root can change (`/etc/ojp/root.toml`), and
//! where everything lives.

use std::path::PathBuf;

use serde::{Deserialize, Serialize};

use crate::retention::Keep;

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct Policy {
    /// The user id whose ojpd may ask the helper for things.
    pub owner: u32,
    /// Take a snapshot of the system before each command (and once a day).
    pub snapshots: bool,
    pub keep: Keep,
    /// A command running longer than this is stopped.
    pub timeout_minutes: u64,
    /// More programs (or paths) that need the PIN.
    pub review: Vec<String>,
    /// Programs (or paths) that are never run through the helper.
    pub refuse: Vec<String>,
}

impl Default for Policy {
    fn default() -> Self {
        Policy { owner: u32::MAX, snapshots: true, keep: Keep::default(), timeout_minutes: 30, review: Vec::new(), refuse: Vec::new() }
    }
}

pub const TEMPLATE: &str = "\
# OpenJarvisProject root helper. Only root can change this file; ojpd can't.
# After changing it: sudo systemctl restart ojp-root
# Turn the helper off at any time: sudo systemctl stop ojp-root

# The user whose ojpd may ask for root commands.
owner = {owner}

# Take a btrfs snapshot of the system before every command, so it can be undone.
snapshots = true

# Stop a command that runs longer than this.
timeout_minutes = 30

# More programs that need your PIN first, e.g. [\"docker\", \"ufw\"].
# Disks, the bootloader, firmware, accounts and sudo rules always do.
review = []

# Programs that are never run through the helper.
refuse = []

[keep]
# How many snapshots to keep: the last few, one a day, one a week.
recent = 10
daily = 7
weekly = 4
# Below this much free disk space (percent), the oldest snapshots are deleted first.
min_free_percent = 15
";

/// Where the helper keeps things; all of it can be pointed elsewhere for tests.
#[derive(Debug, Clone)]
pub struct Paths {
    pub policy: PathBuf,
    pub pin: PathBuf,
    pub socket: PathBuf,
    pub log: PathBuf,
    /// The system that is snapshotted.
    pub root: PathBuf,
    /// Where snapshots go (a subvolume of its own inside the system).
    pub snapshots: PathBuf,
    /// The fstab that says how the system is mounted at boot.
    pub fstab: PathBuf,
}

impl Paths {
    pub fn system() -> Self {
        Paths {
            policy: "/etc/ojp/root.toml".into(),
            pin: "/etc/ojp/pin".into(),
            socket: crate::proto::SOCKET.into(),
            log: "/var/log/ojp-root.log".into(),
            root: "/".into(),
            snapshots: "/.ojp-snapshots".into(),
            fstab: "/etc/fstab".into(),
        }
    }
}

pub fn load(path: &std::path::Path) -> Result<Policy, String> {
    match std::fs::read_to_string(path) {
        Ok(text) => toml::from_str(&text).map_err(|e| format!("{}: {e}", path.display())),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Err(format!("{} doesn't exist yet: run `sudo ojp-root init <user>`", path.display())),
        Err(e) => Err(format!("{}: {e}", path.display())),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_template_reads_back_as_the_defaults() {
        let p: Policy = toml::from_str(&TEMPLATE.replace("{owner}", "1000")).unwrap();
        assert_eq!(p, Policy { owner: 1000, ..Policy::default() });
    }
}
