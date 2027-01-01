#!/usr/bin/env bash
# Pack the apps only (no assistant) for an arm64 Linux laptop, cross-built from x86_64 with the GNU
# cross compiler (apt install g++-aarch64-linux-gnu):
#
#   export CARGO_TARGET_AARCH64_UNKNOWN_LINUX_GNU_LINKER=aarch64-linux-gnu-gcc \
#       CC_aarch64_unknown_linux_gnu=aarch64-linux-gnu-gcc CXX_aarch64_unknown_linux_gnu=aarch64-linux-gnu-g++
#   cargo build --release --target aarch64-unknown-linux-gnu -p ojp-core --bin ojpc -p ojp-root
#   cargo build --release --target aarch64-unknown-linux-gnu -p ojp --no-default-features --bin openjarvis
#   scripts/build-client-bundle.sh
set -euo pipefail
cd "$(dirname "$0")/.."
VERSION=$(grep -m1 '^version' Cargo.toml | cut -d'"' -f2)
BIN=target/aarch64-unknown-linux-gnu/release
NAME=ojp-client-$VERSION-linux-aarch64
OUT=target/bundle/$NAME
rm -rf "$OUT" && mkdir -p "$OUT"
for f in openjarvis ojpc ojp-root; do
    [[ -x $BIN/$f ]] || { echo "missing $BIN/$f: build it first (see the top of this script)"; exit 1; }
    install -m755 "$BIN/$f" "$OUT/$f"
done
install -m755 scripts/install-client.sh scripts/install-ojp-root.sh "$OUT/"
install -m644 assets/openjarvis.svg "$OUT/"
need=$(aarch64-linux-gnu-objdump -T "$OUT/openjarvis" | grep -v ' w ' | grep -o 'GLIBC_[0-9.]*' | sort -V | tail -1)
cat > "$OUT/README.txt" <<TXT
OpenJarvis $VERSION apps for arm64 Linux (no assistant: they talk to ojpd on your main computer)

openjarvis  the desktop app
ojpc        the terminal client
ojp-root    optional root helper: snapshots before every package change and once a day

Needs glibc ${need#GLIBC_} or newer (check: ldd --version).

  ./install-client.sh            then pair with your main computer (see the top of that script)
  sudo ./install-ojp-root.sh     optional
TXT
tar -C target/bundle -czf "target/bundle/$NAME.tar.gz" "$NAME"
echo "target/bundle/$NAME.tar.gz"
