#!/usr/bin/env bash
# Install only the apps (the desktop app and the terminal client), no assistant: for a laptop that talks to
# the assistant on your main computer. No root.
#
#   ./install-client.sh
#
# Then pair them (docs/devices.md): on the main computer, Settings > Devices > Show a pairing code (or
# `ojp-cli link-pair-host`); here, type that code in Settings > Devices. Set brain = "ojpd" under [link]
# in ~/.config/ojp/config.toml so the app always uses the main computer's assistant.
#
# Optional, with sudo: the root helper for snapshots before every package change on this machine too:
#   sudo ./install-ojp-root.sh
set -euo pipefail
here=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
case ${1:-} in -h|--help) sed -n '2,/^set /{/^set /!s/^# \{0,1\}//p}' "$0"; exit 0 ;; esac
for f in openjarvis ojpc; do
    [[ -x $here/$f ]] || { echo "$f isn't beside this script"; exit 1; }
    install -Dm755 "$here/$f" "$HOME/.local/bin/$f"
done
if [[ -f $here/openjarvis.svg ]]; then
    install -Dm644 "$here/openjarvis.svg" "$HOME/.local/share/icons/hicolor/scalable/apps/openjarvis.svg"
fi
printf '[Desktop Entry]\nType=Application\nName=OpenJarvis\nComment=Local AI assistant\nExec=%s/.local/bin/openjarvis\nIcon=openjarvis\nTerminal=false\nCategories=Utility;\n' "$HOME" | install -Dm644 /dev/stdin "$HOME/.local/share/applications/openjarvis.desktop"
echo "Installed openjarvis and ojpc in ~/.local/bin. Pair with your main computer next (see the top of this script)."
