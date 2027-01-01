# The root helper (ojp-root)

ojpd runs as you, never as root. For system work (updates, installing
packages, services, system settings, reboot) it asks **ojp-root**, a small
separate service that runs as root and works by rules only root can change.

## What happens to a root command

| The command... | What happens |
|---|---|
| is everyday admin work | runs at once, after a btrfs snapshot of the system, so it can be undone |
| changes what a snapshot can't undo: disks and partitions, the bootloader, firmware (including Chromebook firmware tools), accounts and passwords, sudo rules, `/etc/fstab`, or files on another mount (like `/home` when it is a subvolume of its own) | waits for your PIN |
| hides what it runs (piped into a shell, `eval`, decoded) | waits for your PIN |
| touches the helper itself: its rules, log, snapshots or service | never runs through the helper |

On top of that, in ojpd:

- If it read web pages or files for the request, those may be what asked for
  the command. It then runs on its own only if trusted sources agree: at
  least 5 independent, recent ones (the Arch Wiki, Unix & Linux, Ask Ubuntu
  and Super User), 80% agreement by weight, and every long option it uses
  known to the program's help. Otherwise it asks you, with the score.
- Every command goes in the action log (`/actions`), with why, the output,
  the snapshot and the checks it said would show it worked (`installed:`,
  `active:`, `contains:`, `runs:`), tested by code right afterwards.
- Done while you're away: you get a notification afterwards.

The lists catch mistakes, not a determined attacker: a shell command can be
written in ways no list foresees. What protects you is the snapshot before
everything, the PIN for what a snapshot can't undo, and the review at night.

## Snapshots

- Before each command, before every package change (a pacman or apt hook, for
  your own updates too), and once a day.
- Kept: the last 10, one a day for a week, one a week for a month, and any you
  pin. When free space falls below 15%, the oldest go first (never the newest).
  These are in `/etc/ojp/root.toml`.
- `/snapshots` lists them, `/rollback <name>` (asks your PIN) makes the system
  as it was from the next boot on. Today's system is kept aside, not deleted.
- With grub, the setup also puts the snapshots in the boot menu, so you can
  start an older system if an update ever breaks booting.

## Installing

Once, with sudo, from the bundle:

    sudo ./install-ojp-root.sh

It copies the helper, writes its rules, asks you to choose a PIN, starts the
service, and shows the one-time setup this machine needs, without changing
anything. To see that setup at any time, without root: `ojp-root plan`.
To carry it out:

    sudo ojp-root setup

The setup works out the steps from what is there (Manjaro/Arch, Debian;
Chromebooks, which have no grub, skip the boot menu). Steps that change how the
machine boots are marked.

Turn it off at any time: `sudo systemctl stop ojp-root`.

## The night review

Once a night, on the graphics card, with no game running, ojpd reviews the
commands it ran: code checks first (did it fail, do its checks still pass,
which files changed since its snapshot), then the model, given only those
facts, asked two different ways. Anything doubtful goes on your list
(`/night`), explained in plain words, with the snapshot to undo it.

Each night it also reviews planted cases whose answer is known. A kind of
action (packages, services, files, ...) is reviewed without you only once at
least 100 planted mistakes of that kind were seen and at most one was missed.
Until then you see every action of that kind in the summary.

## On a laptop without the assistant

ojp-root also works alone, on a machine that only runs the apps (a Chromebook
with Debian, say): installed there, it takes a snapshot before every package
change and once a day, thins them out, and lets you roll back, with nothing
else running.

## Commands

    ojp-root status | snapshots | plan | check <command> | log
    sudo ojp-root setup | snapshot [label] | rollback <name> | restore <name> <path> | prune | set-pin
