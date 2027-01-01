//! The OpenJarvisProject root helper. ojpd runs as the user; this small service runs
//! as root and does system work for it on the owner's terms:
//!
//! - most commands run at once, after a btrfs snapshot, so they can be undone;
//! - what a snapshot can't undo (disks, the bootloader, firmware, accounts, sudo
//!   rules, files outside the system snapshot) waits for the owner's PIN;
//! - the helper's own policy, log, snapshots and service are never touched through it.
//!
//! Its rules live in `/etc/ojp/root.toml`, which only root can change. It answers
//! only root and the owner's user id on its socket. `sudo systemctl stop ojp-root`
//! turns it off.

pub mod classify;
pub mod mounts;
pub mod pin;
pub mod policy;
pub mod proto;
pub mod retention;
pub mod rollback;
pub mod server;
pub mod setup;
pub mod snap;
