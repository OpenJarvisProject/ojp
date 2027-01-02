#!/usr/bin/env bash
# Install the root helper (ojp-root), so your ojpd can do system work for you.
# Run it once, with sudo, at the machine:
#
#   sudo ./install-ojp-root.sh [--user NAME] [--bin DIR] [--no-pin]
#     --user NAME   whose ojpd may use it     (default: the user who ran sudo)
#     --bin DIR     where ojp-root is          (default: beside this script, else target/release)
#     --no-pin      don't ask for a PIN now (set one later: sudo ojp-root set-pin)
#
# What it does:
#   - copies ojp-root to /usr/local/bin
#   - writes its rules to /etc/ojp/root.toml (kept if already there); only root can change them
#   - asks you for a PIN: what a snapshot can't undo (disks, the bootloader, firmware,
#     accounts, sudo rules) only runs once you type it on your phone or computer
#   - starts the ojp-root system service
#   - shows the one-time snapshot setup this machine needs; nothing there runs until you
#     say so: sudo ojp-root setup
#
# Turn it off at any time: sudo systemctl stop ojp-root
# Remove it: sudo systemctl disable --now ojp-root
#            sudo rm -r /usr/local/bin/ojp-root /etc/systemd/system/ojp-root.service /etc/ojp
set -euo pipefail

# For tests: install under this folder instead of /, without systemctl.
dest=${OJP_ROOT_DEST:-}
user=${SUDO_USER:-} bin="" pin=1
here=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
while (($#)); do
    case $1 in
        --user) user=$2; shift 2 ;;
        --bin) bin=$2; shift 2 ;;
        --no-pin) pin=0; shift ;;
        -h|--help) sed -n '2,/^set /{/^set /!s/^# \{0,1\}//p}' "$0"; exit 0 ;;
        *) echo "unknown option $1 (see --help)"; exit 1 ;;
    esac
done
if [[ -z $bin ]]; then
    if [[ -x $here/ojp-root ]]; then bin=$here; else bin=$here/../target/release; fi
fi
[[ -x $bin/ojp-root ]] || { echo "ojp-root isn't in $bin (build it: cargo build --release -p ojp-root)"; exit 1; }
if [[ -z $dest && $EUID -ne 0 ]]; then
    echo "This needs root: sudo $0 $*"
    exit 1
fi
[[ -n $user && $user != root ]] || { echo "Whose ojpd should use it? Run it with sudo from your own account, or pass --user NAME."; exit 1; }
uid=$(id -u "$user") || { echo "there's no user $user"; exit 1; }

install -D -m755 "$bin/ojp-root" "$dest/usr/local/bin/ojp-root"
install -d -m700 "$dest/etc/ojp"
install -d "$dest/etc/systemd/system"
cat > "$dest/etc/systemd/system/ojp-root.service.new" <<'EOF'
[Unit]
Description=OpenJarvisProject root helper (snapshot first, your PIN for what can't be undone)
After=local-fs.target

[Service]
ExecStart=/usr/local/bin/ojp-root serve
Restart=on-failure
RuntimeDirectory=ojp-root
RuntimeDirectoryMode=0755
UMask=0022

[Install]
WantedBy=multi-user.target
EOF
mv "$dest/etc/systemd/system/ojp-root.service.new" "$dest/etc/systemd/system/ojp-root.service"

if [[ -z $dest ]]; then
    ojp-root init "$uid"
    if ((pin)) && [[ ! -s /etc/ojp/pin ]]; then
        echo
        echo "Choose a PIN (6-12 digits). You'll type it to approve things a snapshot can't undo."
        until ojp-root set-pin; do echo "Try again."; done
    fi
    systemctl daemon-reload
    systemctl enable ojp-root.service >/dev/null
    systemctl restart ojp-root.service
    sleep 1
    systemctl is-active --quiet ojp-root.service || { echo "ojp-root didn't start: journalctl -u ojp-root"; exit 1; }
    echo
    ojp-root status
    echo
    plan=$(ojp-root plan)
    if grep -q "Nothing left to set up" <<<"$plan"; then
        echo "The snapshot setup for this machine is done."
    else
        echo "The one-time snapshot setup for this machine (nothing has been changed yet):"
        echo
        echo "$plan"
        echo
        echo "To carry it out: sudo ojp-root setup"
    fi
fi
echo "Installed ojp-root for $user."
