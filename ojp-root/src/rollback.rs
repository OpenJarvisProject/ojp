//! Making the system as it was in a snapshot. The running system can't be swapped
//! out from under itself, so a rollback renames today's system subvolume aside
//! (kept, not deleted), puts a writable copy of the snapshot in its place, and the
//! next boot starts from that.

use std::fs;
use std::path::Path;

use crate::snap;

/// Places that are often subvolumes of their own inside the system. A snapshot
/// leaves them out (an empty folder in their place), so a rollback moves them over.
pub const NESTED: &[&str] = &[".ojp-snapshots", "var/tmp", "var/lib/flatpak", "var/lib/docker", "var/lib/machines", "var/lib/portables", "swap", ".snapshots"];

/// Is the system mounted at boot by subvolume name? A rollback only works then:
/// the new system takes over the old one's name.
pub fn boots_by_name(fstab: &str) -> Result<(), String> {
    let line = fstab
        .lines()
        .map(str::trim)
        .filter(|l| !l.starts_with('#'))
        .find(|l| l.split_whitespace().nth(1) == Some("/"))
        .ok_or("fstab has no line for / (the system)")?;
    let opts = line.split_whitespace().nth(3).unwrap_or("");
    if opts.split(',').any(|o| o.starts_with("subvol=")) {
        Ok(())
    } else if opts.split(',').any(|o| o.starts_with("subvolid=")) {
        Err("fstab mounts the system by subvolume number; the setup can change that to its name first".into())
    } else {
        Err("the system boots the filesystem's default subvolume, which a rollback can't swap yet".into())
    }
}

/// With the whole filesystem mounted at `top`: make `top/<sub>` a copy of the snapshot
/// at `<sub>/<snapshot>` (as it sits inside the running system). Returns the name the
/// current system was kept under.
pub fn swap(top: &Path, sub: &str, snapshot: &Path, stamp: &str) -> Result<String, String> {
    let sub = sub.trim_matches('/');
    if sub.is_empty() || sub.contains('/') {
        return Err("rollback only works when the system is a subvolume of its own at the top of the filesystem (like @)".into());
    }
    let current = top.join(sub);
    if !current.is_dir() {
        return Err(format!("{} isn't there", current.display()));
    }
    let kept = format!("{sub}-before-rollback-{stamp}");
    let old = top.join(&kept);
    let source = old.join(snapshot);
    if !current.join(snapshot).is_dir() {
        return Err(format!("the snapshot {} isn't there", snapshot.display()));
    }
    fs::rename(&current, &old).map_err(|e| format!("couldn't move the current system aside: {e}"))?;
    if let Err(e) = snap::take_writable(&source, &current) {
        let _ = fs::rename(&old, &current);
        return Err(format!("couldn't copy the snapshot into place (nothing was changed): {e}"));
    }
    // Carry over the subvolumes a snapshot leaves out, snapshots themselves first.
    let mut moved = Vec::new();
    for rel in NESTED {
        let from = old.join(rel);
        if !snap::is_subvolume(&from) {
            continue;
        }
        let to = current.join(rel);
        if to.is_dir() && fs::read_dir(&to).is_ok_and(|mut d| d.next().is_none()) {
            let _ = fs::remove_dir(&to);
        }
        if let Some(parent) = to.parent() {
            let _ = fs::create_dir_all(parent);
        }
        let mode = fs::metadata(&from).map(|m| std::os::unix::fs::PermissionsExt::mode(&m.permissions())).unwrap_or(0o755);
        match fs::rename(&from, &to) {
            Ok(()) => {
                // The running system still is the old one until the reboot: an empty stand-in keeps /var/tmp usable.
                if fs::create_dir(&from).is_ok() {
                    let _ = fs::set_permissions(&from, std::os::unix::fs::PermissionsExt::from_mode(mode));
                }
                moved.push(rel.to_string())
            }
            Err(e) => return Err(format!("the system was swapped, but /{rel} couldn't be moved into it ({e}); it is still in {kept}")),
        }
    }
    Ok(kept)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_name_mounted_systems_can_roll_back() {
        assert!(boots_by_name("UUID=x / btrfs subvol=/@,compress=zstd 0 0\nUUID=x /home btrfs subvol=/@home 0 0").is_ok());
        assert!(boots_by_name("# / btrfs subvol=/@\nUUID=x / btrfs subvolid=256 0 0").is_err());
        assert!(boots_by_name("UUID=x / btrfs defaults 0 0").is_err());
        assert!(boots_by_name("UUID=x /home btrfs subvol=@home 0 0").is_err());
    }

    /// A real swap on btrfs, as the normal user (snapshots and renames don't need root).
    #[test]
    fn a_rollback_puts_the_snapshot_in_place_and_keeps_everything() {
        let base = std::env::var_os("HOME").map(std::path::PathBuf::from).unwrap_or_default().join(".cache/ojp-root-test");
        let _ = fs::create_dir_all(&base);
        if !snap::is_btrfs(&base) {
            eprintln!("skipped: {} isn't on btrfs", base.display());
            return;
        }
        let top = base.join(format!("top-{}", std::process::id()));
        fs::create_dir_all(&top).unwrap();
        let sys = top.join("@");
        let mk = |p: &Path| assert!(std::process::Command::new("btrfs").args(["-q", "subvolume", "create"]).arg(p).status().unwrap().success());
        mk(&sys);
        mk(&sys.join(".ojp-snapshots"));
        fs::create_dir_all(sys.join("var")).unwrap();
        mk(&sys.join("var/tmp"));
        fs::write(sys.join("etc.conf"), "good").unwrap();
        fs::write(sys.join("var/tmp/download"), "big").unwrap();
        snap::take(&sys, &sys.join(".ojp-snapshots/s1")).unwrap();
        fs::write(sys.join("etc.conf"), "broken").unwrap();

        let kept = swap(&top, "@", Path::new(".ojp-snapshots/s1"), "t").unwrap();
        assert_eq!(fs::read_to_string(sys.join("etc.conf")).unwrap(), "good");
        assert_eq!(fs::read_to_string(top.join(&kept).join("etc.conf")).unwrap(), "broken");
        // Snapshots and /var/tmp came along.
        assert!(sys.join(".ojp-snapshots/s1/etc.conf").exists());
        assert_eq!(fs::read_to_string(sys.join("var/tmp/download")).unwrap(), "big");
        // The running (old) system keeps an empty /var/tmp until the reboot.
        assert!(top.join(&kept).join("var/tmp").is_dir() && !top.join(&kept).join("var/tmp/download").exists());
        assert!(swap(&top, "@", Path::new(".ojp-snapshots/nope"), "u").is_err());
        assert!(sys.join("etc.conf").exists(), "a failed swap changes nothing");

        // Clean up as the normal user.
        for p in [sys.join(".ojp-snapshots/s1"), sys.join(".ojp-snapshots"), sys.join("var/tmp"), top.join(&kept), sys.clone()] {
            let _ = snap::delete(&p);
        }
        let _ = fs::remove_dir_all(&top);
    }
}
