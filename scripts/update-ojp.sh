#!/usr/bin/env bash
# Update ojpd from the folder this script is in, and switch the brain to the uncensored (heretic) models.
# Can be started by the assistant itself ("run bash /var/tmp/ojpd-install/update-ojp.sh"): it carries on
# in the background and restarts ojpd at the end, so the answer to that still gets through first.
#
#   update-ojp.sh [--no-models]
#     --no-models   only update the programs, keep the models as they are
#
# What it does, logged to ~/.local/state/ojp-update.log:
#   1. installs ojpd, ojpc and openjarvis from this folder (install-ojpd.sh --internet --folder /mnt/a)
#   2. copies the two heretic models to ~/.local/share/ojp/models (the old ones are kept)
#   3. points the 8B and 4B tiers in ~/.config/ojp/config.toml at them (the old config is backed up)
#   4. restarts ojpd; if it doesn't come up, the old config is put back and it is restarted again
set -uo pipefail

here=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
models_from=${OJP_MODELS_FROM:-/var/tmp/ojp-models}
new8=Qwen3-8B-heretic.IQ4_XS.gguf
new4=p-e-w_Qwen3-4B-Instruct-2507-heretic-Q4_K_M.gguf
switch=1
[[ ${1:-} != --no-models ]] || switch=0
state=${XDG_STATE_HOME:-$HOME/.local/state}
log=$state/ojp-update.log
mkdir -p "$state"

# Started from the assistant: the rest runs as its own service, which restarting ojpd doesn't end.
if [[ -z ${OJP_UPDATE_DETACHED:-} ]]; then
    unit=ojp-update-$(date +%s)
    if systemd-run --user --quiet --collect --unit="$unit" --setenv=OJP_UPDATE_DETACHED=1 --setenv=HOME="$HOME" \
        bash "$here/update-ojp.sh" "$@"; then
        echo "The update started in the background. ojpd restarts in about half a minute, so this chat"
        echo "drops for a moment. How it went: $log"
    else
        echo "couldn't start it in the background; run it in a terminal with: OJP_UPDATE_DETACHED=1 bash $here/update-ojp.sh"
        exit 1
    fi
    exit 0
fi

exec >>"$log" 2>&1
started=$(date +%s)
echo
echo "=== $(date '+%F %T') update from $here ==="
fail() { echo "STOPPED: $*"; exit 1; }

conf=${XDG_CONFIG_HOME:-$HOME/.config}/ojp/config.toml
data=${XDG_DATA_HOME:-$HOME/.local/share}/ojp
backup=$conf.before-update-$(date +%Y%m%d-%H%M%S)
[[ -f $conf ]] && cp -p "$conf" "$backup" && echo "config backed up to $backup"

# 1. the programs (started again below, once)
"$here/install-ojpd.sh" --internet --folder /mnt/a --no-start || fail "install-ojpd.sh failed (nothing restarted; the old ojpd keeps running until the next restart)"

# 2 and 3. the models
if ((switch)); then
    for m in "$new8" "$new4"; do
        [[ -f $models_from/$m ]] || fail "$models_from/$m is missing"
    done
    need=$(( ($(stat -c %s "$models_from/$new8") + $(stat -c %s "$models_from/$new4")) / 1024 ))
    mkdir -p "$data/models"
    free=$(df -Pk "$data/models" | awk 'NR == 2 { print $4 }')
    for m in "$new8" "$new4"; do
        to=$data/models/$m
        if [[ -e $to && $(stat -c %s "$to") == $(stat -c %s "$models_from/$m") ]]; then continue; fi
        ((free > need)) || fail "not enough space in $data/models for the models"
        echo "copying $m ..."
        cp --reflink=auto "$models_from/$m" "$to.part" && mv "$to.part" "$to" || fail "copying $m failed"
    done
    # The model line of each GPU or processor tier: 8B ones get the 8B, 4B ones the 4B. Others (the 0.8B) stay.
    NEW8=$data/models/$new8 NEW4=$data/models/$new4 awk '
        /^[[:space:]]*\[/ { intier = ($0 ~ /^[[:space:]]*\[\[brain\.tiers\]\]/) }
        intier && /^[[:space:]]*model[[:space:]]*=/ {
            if ($0 ~ /(^|[^0-9.])8[Bb]/ && $0 !~ /heretic/) { print "model = \"" ENVIRON["NEW8"] "\""; changed++; next }
            if ($0 ~ /(^|[^0-9.])4[Bb]/ && $0 !~ /heretic/) { print "model = \"" ENVIRON["NEW4"] "\""; changed++; next }
        }
        { print }
        END { print changed + 0 > "/dev/stderr" }
    ' "$conf" > "$conf.new" 2> "$conf.count" || fail "couldn't read $conf"
    chmod 600 "$conf.new"
    echo "model lines changed: $(<"$conf.count")"
    rm -f "$conf.count"
    mv "$conf.new" "$conf"
fi

if ! "$HOME/.local/bin/ojpd" --check; then
    [[ -f $backup ]] && cp -p "$backup" "$conf"
    fail "the new config didn't pass ojpd --check, so the old one is back"
fi
grep -n '^[[:space:]]*model[[:space:]]*=' "$conf"

# 4. Give the assistant's answer time to reach the phone, then restart.
wait=$(( started + 30 - $(date +%s) ))
((wait <= 0)) || sleep "$wait"
echo "restarting ojpd ..."
systemctl --user restart ojpd.service
sleep 5
if systemctl --user is-active -q ojpd.service; then
    echo "DONE: the new ojpd is running"
else
    echo "ojpd didn't come up:"
    journalctl --user -u ojpd -n 20 --no-pager
    if [[ -f $backup ]]; then
        cp -p "$backup" "$conf"
        systemctl --user restart ojpd.service
        sleep 5
        systemctl --user is-active -q ojpd.service && echo "FAILED, but it runs again with the old config (new programs)" || echo "FAILED: ojpd is not running"
    fi
    exit 1
fi
