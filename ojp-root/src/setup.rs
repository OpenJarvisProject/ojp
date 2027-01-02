//! The one-time setup a machine needs before snapshots protect it, worked out from
//! what is there, so nobody has to type it by hand. The owner sees every command
//! first and approves the whole plan with their PIN.

use std::path::Path;

use crate::mounts::{self, Mount};
use crate::proto::{Plan, Step};
use crate::snap;

#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct Facts {
    /// `arch`, `debian` or something else (from os-release ID and ID_LIKE).
    pub family: String,
    pub pretty_name: String,
    pub root_fstype: String,
    /// The system's subvolume, e.g. `/@`; `/` when the system is the whole filesystem.
    pub root_subvol: Option<String>,
    pub snapshots_dir_ready: bool,
    pub var_tmp_separate: bool,
    pub var_tmp_exists: bool,
    pub grub: bool,
    /// grub-btrfs watches our snapshot folder (its settings from this setup are there).
    pub grub_btrfs: bool,
    pub chromebook: bool,
    pub package_hook: bool,
    /// Why a whole-system rollback can't work with this fstab, if it can't.
    pub fstab_problem: Option<String>,
    pub uncovered: Vec<String>,
    pub helper_path: String,
}

pub fn gather(paths: &crate::policy::Paths) -> Facts {
    let os = std::fs::read_to_string("/etc/os-release").unwrap_or_default();
    let field = |k: &str| os.lines().find_map(|l| l.strip_prefix(&format!("{k}="))).unwrap_or("").trim_matches('"').to_string();
    let ids = format!("{} {}", field("ID"), field("ID_LIKE"));
    let family = if ids.split_whitespace().any(|w| w == "arch") {
        "arch"
    } else if ids.split_whitespace().any(|w| w == "debian" || w == "ubuntu") {
        "debian"
    } else {
        "other"
    };
    let mounts = mounts::read();
    let root = paths.root.to_string_lossy();
    let sys: Option<&Mount> = mounts::of(&mounts, &root);
    let var_tmp = paths.root.join("var/tmp");
    let var_tmp_mount = mounts::of(&mounts, &var_tmp.to_string_lossy()).map(|m| m.point.clone());
    let compatible = std::fs::read("/proc/device-tree/compatible").unwrap_or_default();
    Facts {
        family: family.into(),
        pretty_name: field("PRETTY_NAME"),
        root_fstype: sys.map(|m| m.fstype.clone()).unwrap_or_default(),
        root_subvol: sys.and_then(|m| m.subvol.clone()),
        snapshots_dir_ready: snap::is_subvolume(&paths.snapshots),
        var_tmp_separate: snap::is_subvolume(&var_tmp) || var_tmp_mount.is_some_and(|p| p.ends_with("/var/tmp")),
        var_tmp_exists: var_tmp.is_dir(),
        grub: Path::new("/boot/grub/grub.cfg").exists() || Path::new("/boot/grub2/grub.cfg").exists(),
        grub_btrfs: Path::new(GRUB_BTRFS_OVERRIDE).exists(),
        chromebook: String::from_utf8_lossy(&compatible).contains("google,"),
        package_hook: Path::new(PACMAN_HOOK).exists() || Path::new(APT_HOOK).exists(),
        fstab_problem: std::fs::read_to_string(&paths.fstab).map_err(|e| e.to_string()).and_then(|t| crate::rollback::boots_by_name(&t)).err(),
        uncovered: mounts::uncovered(&mounts, &root),
        // Where it is installed; a copy run from elsewhere (a preview) still plans for the installed one.
        helper_path: std::env::current_exe().ok().map(|p| p.to_string_lossy().into_owned()).filter(|p| p.starts_with("/usr/")).unwrap_or_else(|| "/usr/local/bin/ojp-root".into()),
    }
}

pub const PACMAN_HOOK: &str = "/etc/pacman.d/hooks/00-ojp-snapshot.hook";
pub const APT_HOOK: &str = "/etc/apt/apt.conf.d/80ojp-snapshot";
pub const GRUB_BTRFS_OVERRIDE: &str = "/etc/systemd/system/grub-btrfsd.service.d/ojp.conf";

/// The plan for these facts. Steps already done are left out.
pub fn plan(f: &Facts) -> Plan {
    let mut facts = Vec::new();
    let mut steps = Vec::new();
    facts.push(format!("System: {}.", if f.pretty_name.is_empty() { "unknown" } else { &f.pretty_name }));
    if f.root_fstype != "btrfs" {
        facts.push(format!("The system is on {}, not btrfs, so it can't take snapshots. Commands still run, but nothing can be undone.", if f.root_fstype.is_empty() { "an unknown filesystem" } else { &f.root_fstype }));
        return Plan { facts, steps };
    }
    match f.root_subvol.as_deref() {
        Some(s) if s != "/" => facts.push(format!("The system is the btrfs subvolume {s}: good for snapshots and rollbacks.")),
        _ => facts.push("The system is the whole btrfs filesystem, not a subvolume of its own: snapshots work, but a whole-system rollback doesn't (single files can still be put back).".into()),
    }
    if f.uncovered.is_empty() {
        facts.push("Everything with real files is on the system itself, so snapshots cover it all.".into());
    } else {
        facts.push(format!("Not covered by system snapshots (separate mounts): {}. Root commands that change files there need your PIN.", f.uncovered.join(", ")));
    }
    if f.chromebook {
        facts.push("This is a Chromebook: it boots with its own bootloader, so a snapshot can't be picked at boot. Rollbacks are started from the running system instead.".into());
    }

    if !f.snapshots_dir_ready {
        steps.push(Step {
            title: "Make a place for snapshots".into(),
            why: "Snapshots go in /.ojp-snapshots, a subvolume of its own so snapshots don't contain each other.".into(),
            commands: vec!["btrfs subvolume create /.ojp-snapshots".into(), "chmod 700 /.ojp-snapshots".into()],
            boot: false,
        });
    }
    if f.var_tmp_exists && !f.var_tmp_separate {
        steps.push(Step {
            title: "Keep /var/tmp out of snapshots".into(),
            why: "Big temporary files (like downloaded models) would otherwise stay on disk inside old snapshots. A subvolume of its own is left out of them. Programs using /var/tmp right now may need a restart, so this is best done right before a reboot.".into(),
            commands: vec![
                "mv /var/tmp /var/tmp.ojp-old".into(),
                "btrfs subvolume create /var/tmp".into(),
                "chmod 1777 /var/tmp".into(),
                "cp -a --reflink=auto /var/tmp.ojp-old/. /var/tmp/".into(),
                "rm -rf /var/tmp.ojp-old".into(),
            ],
            boot: false,
        });
    }
    if let Some(why) = &f.fstab_problem {
        if why.contains("subvolume number") {
            if let Some(sub) = f.root_subvol.as_deref().filter(|s| *s != "/") {
                steps.push(Step {
                    title: "Mount the system by name at boot".into(),
                    why: format!("fstab picks the system by its subvolume number; a rollback needs it picked by name ({sub}). A copy of fstab is kept as /etc/fstab.ojp-old."),
                    commands: vec![
                        "cp -a /etc/fstab /etc/fstab.ojp-old".into(),
                        format!(r"sed -i -E '/^[^#]\S*\s+\/\s/ s/subvolid=[0-9]+/subvol={}/' /etc/fstab", sub.replace('/', r"\/")),
                        "findmnt --verify --tab-file /etc/fstab".into(),
                    ],
                    boot: true,
                });
            }
        } else {
            facts.push(format!("Whole-system rollback isn't possible here: {why}."));
        }
    }
    if !f.package_hook {
        let helper = &f.helper_path;
        match f.family.as_str() {
            "arch" => steps.push(Step {
                title: "Snapshot before every package change".into(),
                why: "Updates and installs, by you or by me, get a snapshot first. If one was just taken, it isn't repeated.".into(),
                commands: vec![
                    "mkdir -p /etc/pacman.d/hooks".into(),
                    format!("printf '%s\\n' '[Trigger]' 'Operation = Upgrade' 'Operation = Install' 'Operation = Remove' 'Type = Package' 'Target = *' '' '[Action]' 'Description = Taking a snapshot first (ojp-root)...' 'When = PreTransaction' 'Exec = {helper} snapshot --package' > {PACMAN_HOOK}"),
                ],
                boot: false,
            }),
            "debian" => steps.push(Step {
                title: "Snapshot before every package change".into(),
                why: "Updates and installs, by you or by me, get a snapshot first. If one was just taken, it isn't repeated.".into(),
                // The lock timeout: wait for another package manager (an update checker) instead of failing.
                commands: vec![format!("printf '%s\\n' 'DPkg::Pre-Invoke {{ \"{helper} snapshot --package || true\"; }};' 'DPkg::Lock::Timeout \"300\";' > {APT_HOOK}")],
                boot: false,
            }),
            _ => facts.push("This system's package manager isn't known to me, so there's no automatic snapshot before package changes (snapshots before my own commands still happen).".into()),
        }
    }
    if f.grub && !f.chromebook && !f.grub_btrfs && f.root_subvol.as_deref().is_some_and(|s| s != "/") {
        match f.family.as_str() {
            "arch" => steps.push(Step {
                title: "Boot into a snapshot from the boot menu".into(),
                why: "If an update ever breaks booting, the boot menu lists the snapshots so you can start an older system and roll back from there. Snapshots are read-only, so the overlay hook lets them boot with changes kept in memory.".into(),
                commands: vec![
                    // A full upgrade with it: installing from an outdated package list fails (and -Sy alone half-upgrades).
                    "pacman -Syu --needed --noconfirm grub-btrfs inotify-tools".into(),
                    "mkdir -p /etc/systemd/system/grub-btrfsd.service.d".into(),
                    format!("printf '%s\\n' '[Service]' 'ExecStart=' 'ExecStart=/usr/bin/grub-btrfsd --syslog /.ojp-snapshots' > {GRUB_BTRFS_OVERRIDE}"),
                    "grep -q grub-btrfs-overlayfs /etc/mkinitcpio.conf || sed -i -E 's/^(HOOKS=\\(.*)\\)/\\1 grub-btrfs-overlayfs)/' /etc/mkinitcpio.conf".into(),
                    "mkinitcpio -P".into(),
                    "grub-mkconfig -o /boot/grub/grub.cfg".into(),
                    "systemctl daemon-reload".into(),
                    "systemctl enable --now grub-btrfsd".into(),
                ],
                boot: true,
            }),
            "debian" => steps.push(Step {
                title: "Boot into a snapshot from the boot menu".into(),
                why: "If an update ever breaks booting, the boot menu lists the snapshots so you can start an older system.".into(),
                commands: vec![
                    "apt-get -o DPkg::Lock::Timeout=300 install -y grub-btrfs inotify-tools".into(),
                    "mkdir -p /etc/systemd/system/grub-btrfsd.service.d".into(),
                    format!("printf '%s\\n' '[Service]' 'ExecStart=' 'ExecStart=/usr/bin/grub-btrfsd --syslog /.ojp-snapshots' > {GRUB_BTRFS_OVERRIDE}"),
                    "update-grub".into(),
                    "systemctl daemon-reload".into(),
                    "systemctl enable --now grub-btrfsd".into(),
                ],
                boot: true,
            }),
            _ => {}
        }
    }
    if steps.is_empty() {
        facts.push("Nothing left to set up.".into());
    }
    Plan { facts, steps }
}

/// The plan as text to show the owner.
pub fn describe(plan: &Plan) -> String {
    let mut out = String::new();
    for f in &plan.facts {
        out.push_str(&format!("- {f}\n"));
    }
    for (i, s) in plan.steps.iter().enumerate() {
        out.push_str(&format!("\n{}. {}{}\n   {}\n", i + 1, s.title, if s.boot { " (changes how the machine boots)" } else { "" }, s.why));
        for c in &s.commands {
            out.push_str(&format!("   $ {c}\n"));
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn manjaro() -> Facts {
        Facts {
            family: "arch".into(),
            pretty_name: "Manjaro Linux".into(),
            root_fstype: "btrfs".into(),
            root_subvol: Some("/@".into()),
            var_tmp_exists: true,
            grub: true,
            fstab_problem: None,
            uncovered: vec!["/home".into(), "/media".into()],
            helper_path: "/usr/local/bin/ojp-root".into(),
            ..Facts::default()
        }
    }

    #[test]
    fn a_fresh_manjaro_gets_every_step() {
        let p = plan(&manjaro());
        let titles: Vec<&str> = p.steps.iter().map(|s| s.title.as_str()).collect();
        assert_eq!(titles, ["Make a place for snapshots", "Keep /var/tmp out of snapshots", "Snapshot before every package change", "Boot into a snapshot from the boot menu"]);
        assert!(p.steps[3].boot && !p.steps[0].boot);
        assert!(p.steps[2].commands[1].contains("Exec = /usr/local/bin/ojp-root snapshot --package"));
        assert!(describe(&p).contains("/home, /media"));
    }

    #[test]
    fn a_chromebook_skips_the_boot_menu() {
        let f = Facts { family: "debian".into(), chromebook: true, grub: false, uncovered: vec![], ..manjaro() };
        let p = plan(&f);
        assert!(p.steps.iter().all(|s| !s.boot));
        assert!(p.steps.iter().any(|s| s.commands.iter().any(|c| c.contains("DPkg::Pre-Invoke"))));
        assert!(p.facts.iter().any(|f| f.contains("Chromebook")));
    }

    #[test]
    fn done_steps_are_left_out_and_fstab_by_number_is_fixed() {
        let f = Facts { snapshots_dir_ready: true, var_tmp_separate: true, package_hook: true, grub_btrfs: true, fstab_problem: Some("fstab mounts the system by subvolume number; x".into()), ..manjaro() };
        let p = plan(&f);
        assert_eq!(p.steps.len(), 1);
        assert!(p.steps[0].boot);
        assert!(p.steps[0].commands[1].contains(r"subvol=\/@"));
        let done = Facts { fstab_problem: None, ..f };
        assert!(plan(&done).steps.is_empty());
    }

    #[test]
    fn no_btrfs_no_steps() {
        let p = plan(&Facts { root_fstype: "ext4".into(), ..manjaro() });
        assert!(p.steps.is_empty());
        assert!(p.facts[1].contains("ext4"));
    }
}
