#!/usr/bin/env bash
# Build ojp.apk (arm64-v8a) with only the Android SDK command-line tools:
# no Gradle, no Google Maven downloads.
#
#   scripts/build-android.sh                     # -> ojp.apk
#   OJP_APP_LABEL=Zelia scripts/build-android.sh # launcher label
#   OJP_APP_ID=org.openjarvisproject.ojp.test scripts/... # installs beside the normal app
#   OJP_ABIS="arm64-v8a x86_64" scripts/...       # + x86_64 for the emulator
#
# Needs: Android SDK (platform 35, build-tools 35), NDK, JDK 17+,
# cargo-ndk, rustup target aarch64-linux-android.
# Signs with $OJP_KEYSTORE (default ~/.android/ojp-debug.keystore, created
# on first run, password "android"). Releases: OJP_KEYSTORE=<release key>
# OJP_KEYSTORE_PASS_FILE=<file holding its password>.
set -euo pipefail
cd "$(dirname "$0")/.."

SDK=${ANDROID_HOME:-$HOME/Android/Sdk}
NDK=${ANDROID_NDK_HOME:-$(ls -d "$SDK"/ndk/*/ | sort -V | tail -1)}
BT=$SDK/build-tools/35.0.0
export ANDROID_HOME=$SDK ANDROID_NDK_HOME=$NDK ANDROID_NDK_ROOT=$NDK
export ANDROID_JAR=$SDK/platforms/android-35/android.jar ANDROID_D8_JAR=$BT/lib/d8.jar
VERSION=$(grep -m1 '^version' Cargo.toml | cut -d'"' -f2)
# Android only installs an update with a higher versionCode. Since the
# 0.1.0 development builds (the ojpd line) it is (MAJ*10000 + MIN*100 + PAT)*100
# plus the dev number, or plus 99 for the release itself:
# 0.1.0-dev.1 -> 10001, 0.1.0-dev.2 -> 10002, 0.1.0 -> 10099. (The old 0.0.x
# builds used plain MAJ*10000 + MIN*100 + PAT, so 0.0.26 was 26.)
BASE=${VERSION%%-*}
IFS=. read -r V_MAJ V_MIN V_PAT <<< "$BASE"
case $VERSION in
    *-dev.*) V_DEV=${VERSION##*-dev.} ;;
    *-*) echo "unknown pre-release in version $VERSION"; exit 1 ;;
    *) V_DEV=99 ;;
esac
VERSION_CODE=$(( (V_MAJ * 10000 + V_MIN * 100 + V_PAT) * 100 + V_DEV ))
SRC=ojp-android/android
OUT=ojp-android/build

ABIS=${OJP_ABIS:-arm64-v8a}
targets=()
for abi in $ABIS; do targets+=(-t "$abi"); done
rm -rf "$OUT-jni"
cargo ndk "${targets[@]}" -P 26 -o "$OUT-jni" build --release -p ojp-android
# The helper Shizuku starts apart from the app (see ojp-agent): a program, shipped as a library so Android
# unpacks it next to the app's own and it can be run from there.
# The C++ runtime linked in (cc's default for Android is the shared one, which the APK doesn't carry).
CXXSTDLIB=c++_static cargo ndk "${targets[@]}" -P 26 build --release -p ojp-agent
for abi in $ABIS; do
    case $abi in
        arm64-v8a) triple=aarch64-linux-android ;;
        x86_64) triple=x86_64-linux-android ;;
        armeabi-v7a) triple=armv7-linux-androideabi ;;
        x86) triple=i686-linux-android ;;
    esac
    cp "target/$triple/release/ojp-agent" "$OUT-jni/$abi/libojp_agent.so"
done

rm -rf "$OUT" && mkdir -p "$OUT"/{classes,dex}
cp -r "$SRC/res" "$OUT/res"
if [[ -n "${OJP_APP_LABEL:-}" ]]; then
    sed -i "s|<string name=\"app_name\">[^<]*</string>|<string name=\"app_name\">$OJP_APP_LABEL</string>|" "$OUT/res/values/strings.xml"
fi

# Optional Shizuku support links against the Shizuku API (Apache-2.0), fetched once with pinned checksums.
scripts/fetch-shizuku-api.sh
LIBS=$(ls "$SRC"/libs/*.jar | tr '\n' ':')
javac --release 11 -Xlint:-options -classpath "$ANDROID_JAR:$LIBS" -d "$OUT/classes" $(find "$SRC/java" -name '*.java')
java -cp "$ANDROID_D8_JAR" com.android.tools.r8.D8 --release --min-api 26 --lib "$ANDROID_JAR" \
    --output "$OUT/dex" $(find "$OUT/classes" -name '*.class') "$SRC"/libs/*.jar

"$BT/aapt2" compile --dir "$OUT/res" -o "$OUT/res.zip"
# Another application id: the classes keep their names, only what Android knows the app by changes.
APP_ID=${OJP_APP_ID:-org.openjarvisproject.ojp}
sed "s|android:authorities=\"org.openjarvisproject.ojp\.|android:authorities=\"$APP_ID.|" "$SRC/AndroidManifest.xml" > "$OUT/AndroidManifest.xml"
"$BT/aapt2" link --rename-manifest-package "$APP_ID" -o "$OUT/unsigned.apk" -I "$ANDROID_JAR" --manifest "$OUT/AndroidManifest.xml" \
    --min-sdk-version 26 --target-sdk-version 35 --version-code "$VERSION_CODE" --version-name "$VERSION" "$OUT/res.zip"

cp -r "$OUT-jni" "$OUT/lib"
# aapt (v1) adds files under their path relative to the working dir.
(cd "$OUT/dex" && "$BT/aapt" add ../unsigned.apk classes.dex)
(cd "$OUT" && "$BT/aapt" add unsigned.apk $(find lib -name '*.so'))
"$BT/zipalign" -f -p 4 "$OUT/unsigned.apk" "$OUT/aligned.apk"

KS=${OJP_KEYSTORE:-$HOME/.android/ojp-debug.keystore}
if [[ ! -f "$KS" ]]; then
    mkdir -p "$(dirname "$KS")"
    keytool -genkeypair -keystore "$KS" -storepass android -keypass android -alias ojp \
        -keyalg RSA -keysize 2048 -validity 10000 -dname "CN=OJP debug" >/dev/null
fi
# A release key's password is read from a file ($OJP_KEYSTORE_PASS_FILE), never written here.
PASS=pass:android
[[ -z "${OJP_KEYSTORE_PASS_FILE:-}" ]] || PASS=file:$OJP_KEYSTORE_PASS_FILE
"$BT/apksigner" sign --ks "$KS" --ks-pass "$PASS" --out ojp.apk "$OUT/aligned.apk"
"$BT/apksigner" verify ojp.apk
echo "built $(du -h ojp.apk | cut -f1) ojp.apk"
