#!/usr/bin/env bash
# Pack the assistant service, its terminal client and the desktop app into
# ojpd-<version>-linux-<arch>.tar.gz, ready for scripts/install-ojpd.sh:
#
#   cargo build --release -p ojp-core --bins
#   cargo build --release -p ojp --no-default-features --bin openjarvis
#   scripts/build-ojpd-bundle.sh
#
# Nothing of the machine it is built on goes in: the tiers file is a generic
# example with model paths relative to the bundle's models/ folder.
set -euo pipefail
cd "$(dirname "$0")/.."
VERSION=$(grep -m1 '^version' Cargo.toml | cut -d'"' -f2)
ARCH=$(uname -m)
NAME=ojpd-$VERSION-linux-$ARCH
BIN=${BIN:-target/release}
OUT=target/bundle/$NAME
rm -rf "$OUT" && mkdir -p "$OUT/models"
for f in ojpd ojpc openjarvis ojp-root; do
    [[ -x $BIN/$f ]] || { echo "missing $BIN/$f: build it first (see the top of this script)"; exit 1; }
    install -m755 "$BIN/$f" "$OUT/$f"
done
install -m755 scripts/install-ojpd.sh "$OUT/"
install -m755 scripts/update-ojp.sh "$OUT/"
install -m755 scripts/install-ojp-root.sh "$OUT/"
install -m644 assets/openjarvis.svg "$OUT/"
cat > "$OUT/tiers.toml" <<'EOF'
# Which model to run, picked by how much graphics memory is free right now.
# The first tier whose needs are met is used; while a game runs, tiers with
# while_gaming = false are skipped. Paths are relative to ~/.local/share/ojp.

[[brain.tiers]]                      # most of the graphics card is free
name = "8B"
model = "models/Qwen3-8B-IQ4_XS.gguf"
min_free_vram_mb = 5700
context = 16384

[[brain.tiers]]                      # beside a game
name = "4B"
model = "models/Qwen3-4B-Instruct-2507-Q4_K_M.gguf"
min_free_vram_mb = 3600
context = 12288

[[brain.tiers]]                      # the card is busy: run on the processor
name = "4B on the processor"
model = "models/Qwen3-4B-Instruct-2507-Q4_K_M.gguf"
gpu_layers = 0
min_free_ram_mb = 5000
while_gaming = false
context = 12288
EOF
cat > "$OUT/README.txt" <<EOF
OpenJarvis $VERSION (development build of the ojpd line)

ojpd       the assistant, running in the background as a user service
ojpc       talk to it in a terminal
openjarvis the desktop app (a window onto ojpd)
ojp-root   the root helper: system work for ojpd, a snapshot first (optional)

Before installing:
1. Get llama.cpp's llama-server, built with Vulkan (or CUDA/ROCm) for your
   graphics card. Write its full path into a file named "server" here, or
   pass --server PATH to the installer.
2. Put the models named in tiers.toml into models/ here (GGUF files from
   Hugging Face: Qwen3-8B at IQ4_XS, Qwen3-4B-Instruct-2507 at Q4_K_M), or
   edit tiers.toml to name the ones you have.

Then, as yourself (no root):
  ./install-ojpd.sh --internet
(--internet lets it search the web; --folder DIR lets it look in DIR as well
as your home folder.) Run it again to update; your settings are kept.

Optional, once, with sudo: let ojpd do system work (updates, packages,
services, reboot) through the root helper. Each command gets a btrfs snapshot
first, so it can be undone; disks, the bootloader, firmware, accounts and sudo
rules wait for a PIN you choose; ojpd can never change the helper's rules.
  sudo ./install-ojp-root.sh
It shows the one-time snapshot setup for this machine without changing
anything; carry it out with: sudo ojp-root setup
Turn it off any time: sudo systemctl stop ojp-root

More: docs/ojpd.md and docs/root-helper.md in the repository.
EOF
tar -C target/bundle -czf "target/bundle/$NAME.tar.gz" "$NAME"
echo "target/bundle/$NAME.tar.gz"
