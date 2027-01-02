//! What is mounted where, from /proc/self/mountinfo: which mount a path is on, and
//! which mounts a snapshot of the system doesn't cover.

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Mount {
    pub point: String,
    pub fstype: String,
    pub source: String,
    /// The btrfs subvolume (e.g. `/@home`), if any.
    pub subvol: Option<String>,
    /// Which part of the filesystem is mounted here (bind mounts).
    pub root: String,
}

/// `\040` and friends back into characters.
fn unescape(s: &str) -> String {
    let b = s.as_bytes();
    let mut out = Vec::with_capacity(b.len());
    let mut i = 0;
    while i < b.len() {
        if b[i] == b'\\' && i + 3 < b.len() && b[i + 1..i + 4].iter().all(|c| (b'0'..=b'7').contains(c)) {
            out.push((b[i + 1] - b'0') * 64 + (b[i + 2] - b'0') * 8 + (b[i + 3] - b'0'));
            i += 4;
        } else {
            out.push(b[i]);
            i += 1;
        }
    }
    String::from_utf8_lossy(&out).into_owned()
}

pub fn parse(text: &str) -> Vec<Mount> {
    text.lines()
        .filter_map(|line| {
            let (left, right) = line.split_once(" - ")?;
            let l: Vec<&str> = left.split(' ').collect();
            let r: Vec<&str> = right.split(' ').collect();
            let (root, point) = (l.get(3)?, l.get(4)?);
            let (fstype, source) = (r.first()?, r.get(1)?);
            let opts = r.get(2).copied().unwrap_or("");
            let subvol = opts.split(',').find_map(|o| o.strip_prefix("subvol=")).map(unescape);
            Some(Mount { point: unescape(point), fstype: fstype.to_string(), source: unescape(source), subvol, root: unescape(root) })
        })
        .collect()
}

pub fn read() -> Vec<Mount> {
    parse(&std::fs::read_to_string("/proc/self/mountinfo").unwrap_or_default())
}

fn under(path: &str, point: &str) -> bool {
    point == "/" || path == point || path.starts_with(point) && path[point.len()..].starts_with('/')
}

/// The mount `path` is on (the last, deepest one that holds it).
pub fn of<'a>(mounts: &'a [Mount], path: &str) -> Option<&'a Mount> {
    mounts.iter().filter(|m| under(path, &m.point)).max_by_key(|m| m.point.len())
}

const PSEUDO: &[&str] = &[
    "proc", "sysfs", "tmpfs", "devtmpfs", "devpts", "cgroup", "cgroup2", "pstore", "bpf", "securityfs", "debugfs", "tracefs",
    "configfs", "fusectl", "mqueue", "hugetlbfs", "autofs", "binfmt_misc", "rpc_pipefs", "nsfs", "ramfs", "squashfs",
    "fuse.portal", "fuse.gvfsd-fuse", "overlay", "efivarfs", "selinuxfs",
];

/// Places whose contents don't matter if a change there can't be undone.
// Not /var/tmp: what is kept there is meant to last (downloads, models), and it is often a subvolume of
// its own that snapshots don't hold.
const SCRATCH: &[&str] = &["/tmp", "/var/cache", "/var/log", "/dev", "/proc", "/sys", "/.ojp-snapshots"];

/// Mount points with real files that a snapshot of the system at `root` doesn't cover.
pub fn uncovered(mounts: &[Mount], root: &str) -> Vec<String> {
    let Some(sys) = of(mounts, root) else { return Vec::new() };
    let mut out: Vec<String> = mounts
        .iter()
        .filter(|m| m.point != sys.point && under(&m.point, root))
        .filter(|m| !PSEUDO.contains(&m.fstype.as_str()) && !m.fstype.starts_with("fuse."))
        .filter(|m| !SCRATCH.iter().any(|s| under(&m.point, s)))
        // A bind mount of part of the system itself is still the system.
        .filter(|m| !(m.source == sys.source && m.subvol == sys.subvol && m.fstype == sys.fstype))
        .map(|m| m.point.clone())
        .collect();
    out.sort();
    out.dedup();
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    const MANJARO: &str = "\
25 1 0:22 /@ / rw,relatime shared:1 - btrfs /dev/sda2 rw,compress=zstd:1,ssd,space_cache=v2,subvolid=256,subvol=/@
26 25 0:22 /@home /home rw,relatime shared:2 - btrfs /dev/sda2 rw,compress=zstd:1,ssd,space_cache=v2,subvolid=257,subvol=/@home
27 25 0:22 /@cache /var/cache rw,relatime shared:3 - btrfs /dev/sda2 rw,subvolid=258,subvol=/@cache
28 25 0:22 /@log /var/log rw,relatime shared:4 - btrfs /dev/sda2 rw,subvolid=259,subvol=/@log
29 25 8:17 / /media rw,noatime shared:5 - btrfs /dev/sdb1 rw,ssd,subvolid=5,subvol=/
30 25 8:1 / /boot/efi rw,relatime shared:6 - vfat /dev/sda1 rw,fmask=0077
31 25 0:5 / /proc rw - proc proc rw
32 25 0:30 / /tmp rw - tmpfs tmpfs rw
33 25 0:40 / /run/media/x/My\\040Disk rw - ext4 /dev/sdc1 rw
";

    #[test]
    fn what_a_system_snapshot_leaves_out() {
        let m = parse(MANJARO);
        assert_eq!(of(&m, "/etc/fstab").unwrap().subvol.as_deref(), Some("/@"));
        assert_eq!(of(&m, "/home/x/y").unwrap().point, "/home");
        assert_eq!(uncovered(&m, "/"), vec!["/boot/efi", "/home", "/media", "/run/media/x/My Disk"]);
    }
}
