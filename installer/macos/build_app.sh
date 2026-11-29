#!/bin/sh
# Build the macOS "RGB Mo Cap.app" release bundle.
#
# The bundle is a bootstrap app: it ships the source, a self-contained FFmpeg
# (no Homebrew needed) and the prebuilt native motion-correction module. The
# pinned Python runtimes are installed on first launch into Application Support,
# so nothing is written inside the signed bundle.
#
# Usage:
#   installer/macos/build_app.sh [--version X.Y.Z] [--output DIR] [--bundle-id ID]
#                                [--sign IDENTITY] [--notary-profile NAME]
#
# Without --sign the bundle is ad-hoc signed (runs locally, Gatekeeper blocks it
# on other Macs). With --sign and --notary-profile it is signed with the hardened
# runtime, notarized and stapled, ready for public download.
#
# --bundle-id overrides CFBundleIdentifier. The shipped default,
# com.example.rgbmocap, is a placeholder reserved by RFC 2606: use it for local
# builds, and pass your own reverse-DNS identifier when publishing.
set -eu

ROOT=$(cd -- "$(dirname -- "$0")/../.." && pwd)
VERSION="1.0.0"
OUTPUT="$ROOT/build/macos"
IDENTITY=""
PROFILE=""
BUNDLE_ID=""

while [ $# -gt 0 ]; do
    case "$1" in
        --version) VERSION=$2; shift 2 ;;
        --output) OUTPUT=$2; shift 2 ;;
        --bundle-id) BUNDLE_ID=$2; shift 2 ;;
        --sign) IDENTITY=$2; shift 2 ;;
        --notary-profile) PROFILE=$2; shift 2 ;;
        -h|--help) sed -n '2,28p' "$0"; exit 0 ;;
        *) echo "Unknown option: $1" >&2; exit 2 ;;
    esac
done

APP_NAME="RGB Mo Cap"
APP="$OUTPUT/$APP_NAME.app"
PAYLOAD="$APP/Contents/Resources/payload"
PY="$ROOT/runtime/bin/python3.10"
[ -x "$PY" ] || PY=$(command -v python3)

say() { printf '\n== %s ==\n' "$*" >&2; }

say "Preparing $APP (version $VERSION)"
rm -rf "$APP"
mkdir -p "$APP/Contents/MacOS" "$APP/Contents/Resources"

# ---- main executable (a real Mach-O so notarization and the hardened runtime apply)
cc -O2 -Wall -o "$APP/Contents/MacOS/RGBMoCap" "$ROOT/installer/macos/main.c"
cp "$ROOT/installer/macos/launcher.sh" "$APP/Contents/Resources/launcher.sh"
chmod 755 "$APP/Contents/Resources/launcher.sh"

sed "s/__VERSION__/$VERSION/g" "$ROOT/installer/macos/Info.plist" > "$APP/Contents/Info.plist"
if [ -n "$BUNDLE_ID" ]; then
    /usr/libexec/PlistBuddy -c "Set :CFBundleIdentifier $BUNDLE_ID" "$APP/Contents/Info.plist"
fi
plutil -lint "$APP/Contents/Info.plist" >/dev/null

# The template's identifier is a placeholder; it is fine for a local build but
# should never be published, so say so plainly instead of shipping it silently.
BUILT_ID=$(/usr/libexec/PlistBuddy -c "Print :CFBundleIdentifier" "$APP/Contents/Info.plist")
case "$BUILT_ID" in
    com.example.*)
        echo "note: CFBundleIdentifier is the placeholder $BUILT_ID (use --bundle-id to set your own)" >&2 ;;
esac
printf 'APPL????' > "$APP/Contents/PkgInfo"

# ---- icon
say "Building icon"
ICON_SRC="$ROOT/assets/macos/rgbmocap-app-icon.png"
if [ -f "$ICON_SRC" ]; then
    TMP=$(mktemp -d)
    mkdir -p "$TMP/AppIcon.iconset"
    for spec in "16:icon_16x16" "32:icon_16x16@2x" "32:icon_32x32" "64:icon_32x32@2x" \
                "128:icon_128x128" "256:icon_128x128@2x" "256:icon_256x256" \
                "512:icon_256x256@2x" "512:icon_512x512" "1024:icon_512x512@2x"; do
        px=${spec%%:*}; name=${spec#*:}
        sips -z "$px" "$px" "$ICON_SRC" --out "$TMP/AppIcon.iconset/$name.png" >/dev/null 2>&1
    done
    iconutil -c icns "$TMP/AppIcon.iconset" -o "$APP/Contents/Resources/AppIcon.icns"
    rm -rf "$TMP"
fi

# ---- application payload (source only: no models, runtimes, projects or weights)
say "Copying application payload"
mkdir -p "$PAYLOAD"
rsync -a \
    --exclude '/.git' --exclude '/.gitignore' --exclude '.DS_Store' \
    --exclude '/models' --exclude '/projects' --exclude '/cache' --exclude '/character_scenes' \
    --exclude '/runtime' --exclude '/runtime_*' --exclude '/.setup' \
    --exclude '/build' --exclude '/releases' --exclude '__pycache__' --exclude '*.pyc' \
    --exclude 'inputs' --exclude 'checkpoints' --exclude 'ckpts' --exclude 'outputs' \
    --exclude '*.pt' --exclude '*.pth' --exclude '*.ckpt' --exclude '*.safetensors' --exclude '*.onnx' \
    --exclude '*.mp4' --exclude '*.mov' --exclude '*.avi' --exclude '*.fbx' --exclude '*.bvh' --exclude '*.blend' \
    --exclude '/AGENTS.md' \
    "$ROOT/" "$PAYLOAD/"

# Guard: these must never be dropped by an exclude (they are top-level in the repo,
# not the runtime directories above -- e.g. mocap/runtime_registry.py).
for required in mocap/runtime_registry.py mocap/runtime_limits.py tools/runtime_support.py tools/runtime_verification.py; do
    [ -f "$PAYLOAD/$required" ] || { echo "Payload is missing $required" >&2; exit 1; }
done

# ---- self-contained FFmpeg (this is what removes the Homebrew requirement)
say "Bundling FFmpeg"
FFMPEG=$(command -v ffmpeg || true)
FFPROBE=$(command -v ffprobe || true)
if [ -z "$FFMPEG" ] || [ -z "$FFPROBE" ]; then
    echo "ffmpeg/ffprobe must be on PATH on the build machine (Homebrew is fine here)." >&2
    exit 1
fi
"$PY" "$ROOT/tools/bundle_ffmpeg.py" "$PAYLOAD/tools/bin" --ffmpeg "$FFMPEG" --ffprobe "$FFPROBE" 2>&1 | grep -v '^/Applications/Xcode.*warning:' || true
"$PAYLOAD/tools/bin/ffmpeg" -hide_banner -version >/dev/null || { echo "Bundled ffmpeg does not run" >&2; exit 1; }

# ---- native module shipped prebuilt, so first-run setup needs no CMake
say "Verifying prebuilt native module"
NATIVE="$PAYLOAD/prebuilt/motion-correction/_motion_correction.cpython-310-darwin.so"
[ -f "$NATIVE" ] || { echo "Missing $NATIVE" >&2; exit 1; }

SIZE=$(du -sh "$APP" | cut -f1)
say "Bundle assembled ($SIZE)"

# ---- resolve the signing identity automatically
# The value codesign needs is exactly the quoted name from `security find-identity`,
# i.e. "Developer ID Application: <Name> (<TEAMID>)". Both parts come from the
# certificate itself, so there is nothing to look up by hand.
if [ -z "$IDENTITY" ]; then
    IDENTITY=$(security find-identity -v -p codesigning 2>/dev/null |
        sed -n 's/.*"\(Developer ID Application: [^"]*\)".*/\1/p' | head -1)
    if [ -n "$IDENTITY" ]; then
        say "Auto-detected signing identity: $IDENTITY"
    fi
fi
if [ -z "$PROFILE" ]; then
    # Use a stored notarization profile if one is already configured.
    for candidate in rgbmocap default; do
        if xcrun notarytool history --keychain-profile "$candidate" >/dev/null 2>&1; then
            PROFILE=$candidate
            say "Auto-detected notarization profile: $PROFILE"
            break
        fi
    done
fi

# ---- signing
if [ -n "$IDENTITY" ]; then
    TEAM=$(printf '%s' "$IDENTITY" | sed -n 's/.*(\([A-Za-z0-9]*\))$/\1/p')
    say "Signing with $IDENTITY (Team ID: $TEAM)"
    ENT="$ROOT/installer/macos/entitlements.plist"
    # Nested code first: every Mach-O inside the bundle must be signed before the app.
    find "$APP/Contents" -type f \( -name '*.so' -o -name '*.dylib' \) -print0 |
        while IFS= read -r -d '' f; do
            codesign --force --options runtime --timestamp --sign "$IDENTITY" "$f" >/dev/null 2>&1 || \
                { echo "Failed to sign $f" >&2; exit 1; }
        done
    for f in "$PAYLOAD/tools/bin/ffmpeg" "$PAYLOAD/tools/bin/ffprobe" "$APP/Contents/MacOS/RGBMoCap"; do
        [ -f "$f" ] || continue
        codesign --force --options runtime --timestamp --entitlements "$ENT" --sign "$IDENTITY" "$f" >/dev/null
    done

    # Signing the native module changes its bytes, so the pins copied from the repo
    # no longer describe the file that will actually ship. Refresh the *bundled*
    # copy of the lock to match the signed module, before sealing the app bundle.
    # The repository's lock keeps the unsigned pins used by source installs.
    NATIVE_SO="$PAYLOAD/prebuilt/motion-correction/_motion_correction.cpython-310-darwin.so"
    BUNDLED_LOCK="$PAYLOAD/installer/git-support-lock-macos.json"
    if [ -f "$NATIVE_SO" ] && [ -f "$BUNDLED_LOCK" ]; then
        "$PY" - "$NATIVE_SO" "$BUNDLED_LOCK" <<'PYEOF'
import hashlib, json, pathlib, sys
native, lock = pathlib.Path(sys.argv[1]), pathlib.Path(sys.argv[2])
data = json.loads(lock.read_text())
data['correction']['bytes'] = native.stat().st_size
data['correction']['sha256'] = hashlib.sha256(native.read_bytes()).hexdigest()
lock.write_text(json.dumps(data, indent=2) + "\n")
print("refreshed bundled lock for the signed native module", file=sys.stderr)
PYEOF
    fi

    codesign --force --options runtime --timestamp --entitlements "$ENT" --sign "$IDENTITY" "$APP"
    codesign --verify --deep --strict --verbose=2 "$APP"
else
    say "Ad-hoc signing (no Developer ID supplied)"
    codesign --force --deep --sign - "$APP" >/dev/null 2>&1 || true
fi

# ---- package (and notarize)
ZIP="$OUTPUT/RGB-Mo-Cap-$VERSION-macos-arm64.zip"
rm -f "$ZIP"
if [ -n "$PROFILE" ]; then
    say "Notarizing with profile $PROFILE (this can take several minutes)"
    ditto -c -k --keepParent "$APP" "$OUTPUT/notarize.zip"
    xcrun notarytool submit "$OUTPUT/notarize.zip" --keychain-profile "$PROFILE" --wait
    xcrun stapler staple "$APP"
    rm -f "$OUTPUT/notarize.zip"
    say "Verifying Gatekeeper acceptance"
    spctl -a -vvv -t exec "$APP" || { echo "Gatekeeper rejected the app" >&2; exit 1; }
fi

say "Creating $ZIP"
ditto -c -k --keepParent "$APP" "$ZIP"
echo
echo "BUNDLE: $APP"
echo "ZIP:    $ZIP"
echo "SIZE:   $(du -h "$ZIP" | cut -f1)"
echo "SHA256: $(shasum -a 256 "$ZIP" | cut -d' ' -f1)"
