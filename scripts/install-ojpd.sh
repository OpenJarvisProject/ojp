#!/usr/bin/env bash
# Install the assistant daemon (ojpd) and its terminal client (ojpc) for the current user, no root:
# binaries in ~/.local/bin, the [brain] settings in ~/.config/ojp/config.toml, and a systemd user
# service that starts with your session.
#
#   scripts/install-ojpd.sh [options]
#     --bin DIR        where ojpd and ojpc are          (default: target/release)
#     --server PATH    llama.cpp's llama-server         (default: llama-server from PATH)
#     --tiers FILE     [[brain.tiers]] entries to add to the config, if it has none yet
#     --models DIR     copy the .gguf files there to ~/.local/share/ojp/models
#     --internet       let it search the web
#     --folder DIR     let it look in DIR as well as your home folder (can be repeated)
#     --no-start       don't start the service now
#
# Safe to run again: an existing config is backed up, and its own settings are kept.
set -euo pipefail

bin=target/release server="" tiers="" models="" internet=0 start=1 folders=()
# Put together in one folder with the programs (tiers.toml, models/ and a file `server` holding the path of
# llama-server are optional), it uses what lies beside it.
here=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
if [[ -x $here/ojpd && -x $here/ojpc ]]; then
    bin=$here
    [[ ! -f $here/tiers.toml ]] || tiers=$here/tiers.toml
    [[ ! -d $here/models ]] || models=$here/models
    [[ ! -f $here/server ]] || server=$(<"$here/server")
fi
while (($#)); do
    case $1 in
        --bin) bin=$2; shift 2 ;;
        --server) server=$2; shift 2 ;;
        --tiers) tiers=$2; shift 2 ;;
        --models) models=$2; shift 2 ;;
        --folder) folders+=("$2"); shift 2 ;;
        --internet) internet=1; shift ;;
        --no-start) start=0; shift ;;
        -h|--help) sed -n '2,/^set /{/^set /!s/^# \{0,1\}//p}' "$0"; exit 0 ;;
        *) echo "unknown option $1 (see --help)"; exit 1 ;;
    esac
done
[[ $EUID -ne 0 ]] || { echo "run this as yourself, not root"; exit 1; }
[[ -x $bin/ojpd && -x $bin/ojpc ]] || { echo "no ojpd and ojpc in $bin (cargo build --release -p ojp-core --bin ojpd --bin ojpc)"; exit 1; }

data=${XDG_DATA_HOME:-$HOME/.local/share}/ojp
conf_dir=${XDG_CONFIG_HOME:-$HOME/.config}
conf=$conf_dir/ojp/config.toml
units=$conf_dir/systemd/user

install -Dm755 "$bin/ojpd" "$HOME/.local/bin/ojpd.new"
install -Dm755 "$bin/ojpc" "$HOME/.local/bin/ojpc.new"
mv -f "$HOME/.local/bin/ojpd.new" "$HOME/.local/bin/ojpd"
mv -f "$HOME/.local/bin/ojpc.new" "$HOME/.local/bin/ojpc"
# The desktop app too, when it was put beside them (it uses ojpd while that runs).
if [[ -x $bin/openjarvis && -f $bin/openjarvis.svg ]]; then
    install -Dm755 "$bin/openjarvis" "$HOME/.local/bin/openjarvis.new"
    mv -f "$HOME/.local/bin/openjarvis.new" "$HOME/.local/bin/openjarvis"
    install -Dm644 "$bin/openjarvis.svg" "$HOME/.local/share/icons/hicolor/scalable/apps/openjarvis.svg"
    printf '[Desktop Entry]\nType=Application\nName=OpenJarvis\nComment=Local AI assistant\nExec=%s/.local/bin/openjarvis\nIcon=openjarvis\nTerminal=false\nCategories=Utility;\n' "$HOME" | install -Dm644 /dev/stdin "$HOME/.local/share/applications/openjarvis.desktop"
fi

if [[ -n $models ]]; then
    mkdir -p "$data/models"
    for f in "$models"/*.gguf; do
        [[ -e $f ]] || continue   # an empty models folder
        to=$data/models/$(basename "$f")
        if [[ -e $to && $(stat -c %s "$to") == $(stat -c %s "$f") ]]; then continue; fi
        echo "copying $(basename "$f") ..."
        cp --reflink=auto "$f" "$to.part"
        mv "$to.part" "$to"
    done
fi

# --- config: only add what isn't set yet ---
mkdir -p "$(dirname "$conf")"
touch "$conf"
chmod 600 "$conf"
backup=$conf.before-ojpd-$(date +%Y%m%d-%H%M%S)
cp -p "$conf" "$backup"
quote() { local s=${1//\\/\\\\}; printf '"%s"' "${s//\"/\\\"}"; }
# set_key SECTION KEY VALUE: replace the key in the section, or add it (and the section).
set_key() {
    KEY_SECTION=$1 KEY_NAME=$2 KEY_VALUE=$3 awk '
        BEGIN { want = "[" ENVIRON["KEY_SECTION"] "]"; key = ENVIRON["KEY_NAME"]; line = key " = " ENVIRON["KEY_VALUE"] }
        /^[ \t]*\[/ { if (inside && !done) { print line; done = 1 }
                      s = $0; gsub(/^[ \t]+|[ \t]*(#.*)?$/, "", s); inside = (s == want) }
        inside && !done && $0 ~ "^[ \t]*" key "[ \t]*=" { print line; done = 1; next }
        { print }
        END { if (!done) { if (!inside) print "\n" want; print line } }' "$conf" > "$conf.tmp"
    chmod 600 "$conf.tmp"
    mv "$conf.tmp" "$conf"
}
[[ -z $server ]] || set_key brain server "$(quote "$server")"
((internet == 0)) || set_key tools internet true
if ((${#folders[@]})); then
    list=""
    for f in "${folders[@]}"; do list+="${list:+, }$(quote "$f")"; done
    set_key tools folders "[$list]"
fi
if [[ -n $tiers ]] && ! grep -q '^[[:space:]]*\[\[brain\.tiers\]\]' "$conf"; then
    { echo; cat "$tiers"; } >> "$conf"
fi
# Configs from 0.1.0-dev.8 and before gave the models 8192 tokens, of which the instructions and tool list
# take about 5000: the conversation itself was cut after a few messages. Raised where still the old values.
awk '
    function flush(   i) {
        if (n && model ~ /8B/ && gpu) { sub(/= 8192/, "= 16384", lines[ctx]); sub(/= 5000/, "= 5700", lines[vram]) }
        else if (n && model ~ /4B/) { sub(/= 8192/, "= 12288", lines[ctx]); if (gpu) sub(/= 3300/, "= 3600", lines[vram]) }
        for (i = 1; i <= n; i++) print lines[i]
        n = 0; model = ""; gpu = 1; ctx = 0; vram = 0
    }
    /^[[:space:]]*\[/ { flush(); intier = ($0 ~ /^[[:space:]]*\[\[brain\.tiers\]\]/) }
    !intier { print; next }
    {
        lines[++n] = $0
        if ($0 ~ /^[[:space:]]*model[[:space:]]*=/) model = $0
        if ($0 ~ /^[[:space:]]*gpu_layers[[:space:]]*=[[:space:]]*0[[:space:]]*(#.*)?$/) gpu = 0
        if ($0 ~ /^[[:space:]]*context[[:space:]]*=[[:space:]]*8192[[:space:]]*(#.*)?$/) ctx = n
        if ($0 ~ /^[[:space:]]*min_free_vram_mb[[:space:]]*=/) vram = n
    }
    END { flush() }
' "$conf" > "$conf.new" && if cmp -s "$conf" "$conf.new"; then rm "$conf.new"; else mv "$conf.new" "$conf"; echo "gave the models a larger context (16384 tokens for the 8B, 12288 for the 4B)"; fi
if cmp -s "$conf" "$backup"; then rm "$backup"; elif [[ -s $backup ]]; then echo "your old config is at $backup"; else rm "$backup"; fi

echo
"$HOME/.local/bin/ojpd" --check || { echo; echo "Fix that in $conf, then run this again."; exit 1; }

# --- service ---
# Desktops that run under systemd (KDE, GNOME, ...) have graphical-session.target; starting with it means
# ojpd can open apps and show notifications. Others get it at login.
target=default.target
if systemctl --user is-active -q graphical-session.target; then target=graphical-session.target; fi
{
    echo "[Unit]"
    echo "Description=OpenJarvisProject assistant daemon"
    if [[ $target == graphical-session.target ]]; then echo "PartOf=$target"; echo "After=$target"; fi
    echo
    echo "[Service]"
    echo "ExecStart=%h/.local/bin/ojpd"
    echo "Restart=on-failure"
    echo "RestartSec=5"
    # Only ojpd is asked to stop; the model server is ended with it (it can hang when asked).
    echo "KillMode=mixed"
    echo "TimeoutStopSec=10"
    echo
    echo "[Install]"
    echo "WantedBy=$target"
} | install -Dm644 /dev/stdin "$units/ojpd.service"
systemctl --user daemon-reload
systemctl --user reenable -q ojpd.service
echo
if ((start)); then
    systemctl --user restart ojpd.service
    sleep 1
    systemctl --user is-active -q ojpd.service || { echo "ojpd didn't start; see: journalctl --user -u ojpd -n 20"; exit 1; }
    echo "ojpd is running, and starts by itself when you log in."
else
    echo "Installed. Start it with: systemctl --user start ojpd"
fi
case ":$PATH:" in *":$HOME/.local/bin:"*) c=ojpc ;; *) c="~/.local/bin/ojpc" ;; esac
echo "Talk to it with:  $c"
