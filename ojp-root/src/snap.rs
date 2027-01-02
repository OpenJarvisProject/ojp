//! Taking, listing and deleting btrfs snapshots, through the `btrfs` program.

use std::fs;
use std::io::Write;
use std::os::unix::fs::MetadataExt;
use std::path::{Path, PathBuf};
use std::process::Command;

use crate::retention::{Kind, Snap};

const BTRFS_MAGIC: i64 = 0x9123_683E;

pub fn is_btrfs(path: &Path) -> bool {
    let Ok(c) = std::ffi::CString::new(path.as_os_str().as_encoded_bytes()) else { return false };
    let mut s: libc::statfs = unsafe { std::mem::zeroed() };
    (unsafe { libc::statfs(c.as_ptr(), &mut s) } == 0) && s.f_type as i64 == BTRFS_MAGIC
}

/// A subvolume's top directory always has inode 256.
pub fn is_subvolume(path: &Path) -> bool {
    fs::symlink_metadata(path).is_ok_and(|m| m.is_dir() && m.ino() == 256) && is_btrfs(path)
}

/// Free space on the filesystem holding `path`, in percent.
/// Bytes free for use on the filesystem of `path` (0 if that can't be told).
pub fn free_bytes(path: &Path) -> u64 {
    let Ok(c) = std::ffi::CString::new(path.as_os_str().as_encoded_bytes()) else { return 0 };
    let mut s: libc::statvfs = unsafe { std::mem::zeroed() };
    if unsafe { libc::statvfs(c.as_ptr(), &mut s) } != 0 {
        return 0;
    }
    s.f_bavail as u64 * s.f_frsize as u64
}

pub fn free_percent(path: &Path) -> u8 {
    let Ok(c) = std::ffi::CString::new(path.as_os_str().as_encoded_bytes()) else { return 100 };
    let mut s: libc::statvfs = unsafe { std::mem::zeroed() };
    if unsafe { libc::statvfs(c.as_ptr(), &mut s) } != 0 || s.f_blocks == 0 {
        return 100;
    }
    ((s.f_bavail as u128 * 100) / s.f_blocks as u128) as u8
}

fn btrfs(args: &[&str]) -> Result<String, String> {
    let out = Command::new("btrfs").args(args).output().map_err(|e| format!("couldn't run btrfs: {e}"))?;
    if out.status.success() {
        Ok(String::from_utf8_lossy(&out.stdout).into_owned())
    } else {
        Err(String::from_utf8_lossy(&out.stderr).trim().to_string())
    }
}

/// A read-only snapshot of `source` at `dest`.
pub fn take(source: &Path, dest: &Path) -> Result<(), String> {
    btrfs(&["subvolume", "snapshot", "-r", &source.to_string_lossy(), &dest.to_string_lossy()]).map(|_| ())
}

/// A writable snapshot (what a rollback boots into).
pub fn take_writable(source: &Path, dest: &Path) -> Result<(), String> {
    btrfs(&["subvolume", "snapshot", &source.to_string_lossy(), &dest.to_string_lossy()]).map(|_| ())
}

pub fn delete(path: &Path) -> Result<(), String> {
    match btrfs(&["subvolume", "delete", &path.to_string_lossy()]) {
        Ok(_) => Ok(()),
        Err(e) => {
            // Without root (tests), a snapshot the user made can still be made writable and removed.
            btrfs(&["property", "set", &path.to_string_lossy(), "ro", "false"]).map_err(|_| e.clone())?;
            fs::remove_dir_all(path).map_err(|_| e)
        }
    }
}

/// The filesystem's current generation for `path` (0 without root).
pub fn generation(path: &Path) -> u64 {
    btrfs(&["subvolume", "find-new", &path.to_string_lossy(), "99999999999"])
        .ok()
        .and_then(|o| o.lines().find_map(|l| l.strip_prefix("transid marker was ").and_then(|n| n.trim().parse().ok())))
        .unwrap_or(0)
}

/// Files whose contents changed in `path` since generation `since` (needs root).
/// Deleted files don't show up: btrfs only lists what was written.
pub fn changed_since(path: &Path, since: u64, max: usize) -> Result<Vec<String>, String> {
    if since == 0 {
        return Err("that snapshot didn't record where the filesystem was".into());
    }
    let out = btrfs(&["subvolume", "find-new", &path.to_string_lossy(), &since.to_string()])?;
    let mut files: Vec<String> = out.lines().filter_map(|l| l.split_once(" flags ").and_then(|(_, r)| r.split_once(' ')).map(|(_, p)| format!("/{}", p.trim_start_matches('/')))).collect();
    files.sort();
    files.dedup();
    let total = files.len();
    files.truncate(max);
    if total > max {
        files.push(format!("... and {} more", total - max));
    }
    Ok(files)
}

/// The list of snapshots, kept next to them; changed only while holding its lock.
pub struct Index {
    pub dir: PathBuf,
}

impl Index {
    fn file(&self) -> PathBuf {
        self.dir.join("index.json")
    }

    pub fn read(&self) -> Vec<Snap> {
        let mut snaps: Vec<Snap> = fs::read_to_string(self.file()).ok().and_then(|t| serde_json::from_str(&t).ok()).unwrap_or_default();
        // Only those still there.
        snaps.retain(|s| self.dir.join(&s.id).is_dir());
        snaps
    }

    /// Change the list under an exclusive lock (the package-manager hook runs separately).
    pub fn change<T>(&self, f: impl FnOnce(&mut Vec<Snap>) -> T) -> Result<T, String> {
        let lock = fs::OpenOptions::new().create(true).truncate(false).write(true).open(self.dir.join(".lock")).map_err(|e| format!("couldn't lock the snapshot list: {e}"))?;
        use std::os::fd::AsRawFd;
        unsafe { libc::flock(lock.as_raw_fd(), libc::LOCK_EX) };
        let mut snaps = self.read();
        let out = f(&mut snaps);
        let tmp = self.dir.join(".index.json.new");
        let text = serde_json::to_string_pretty(&snaps).map_err(|e| e.to_string())?;
        let mut file = fs::File::create(&tmp).map_err(|e| format!("couldn't save the snapshot list: {e}"))?;
        file.write_all(text.as_bytes()).and_then(|_| file.sync_all()).map_err(|e| e.to_string())?;
        fs::rename(&tmp, self.file()).map_err(|e| e.to_string())?;
        Ok(out)
    }
}

/// `2027-01-01_09-30-05` in UTC.
pub fn stamp(unix: u64) -> String {
    let (days, secs) = (unix / 86_400, unix % 86_400);
    // Howard Hinnant's civil-from-days.
    let z = days as i64 + 719_468;
    let era = z.div_euclid(146_097);
    let doe = z - era * 146_097;
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    let y = yoe + era * 400 + i64::from(m <= 2);
    format!("{y:04}-{m:02}-{d:02}_{:02}-{:02}-{:02}", secs / 3600, secs / 60 % 60, secs % 60)
}

pub fn now() -> u64 {
    std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map(|d| d.as_secs()).unwrap_or(0)
}

/// Take a snapshot of `root` into the index's directory and record it.
pub fn snapshot(index: &Index, root: &Path, kind: Kind, label: &str) -> Result<Snap, String> {
    let time = now();
    let generation = generation(root);
    index.change(|snaps| {
        let mut id = stamp(time);
        let mut n = 1;
        while index.dir.join(&id).exists() {
            n += 1;
            id = format!("{}-{n}", stamp(time));
        }
        take(root, &index.dir.join(&id))?;
        let label: String = label.chars().take(200).collect();
        let s = Snap { id, time, kind, label, pinned: false, generation };
        snaps.push(s.clone());
        Ok(s)
    })?
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn stamps_are_readable_dates() {
        assert_eq!(stamp(0), "1970-01-01_00-00-00");
        assert_eq!(stamp(1_798_761_600 + 3_723), "2027-01-01_01-02-03");
        assert_eq!(stamp(951_782_400), "2000-02-29_00-00-00");
    }
}
