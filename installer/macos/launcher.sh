#!/bin/sh
# RGB Mo Cap launcher for the signed macOS app bundle.
#
# The bundle ships the application source, a self-contained FFmpeg and the
# prebuilt native motion-correction module. On first run it seeds a writable
# copy under Application Support and installs the pinned Python runtimes there,
# so nothing is ever written inside the signed bundle. Later runs start at once.
set -u

APP_NAME="RGB Mo Cap"
DATA="$HOME/Library/Application Support/RGB Mo Cap"
APP="$DATA/app"
LOG="$HOME/Library/Logs/RGBMoCap.log"

# This script lives in Contents/Resources; the payload sits beside it.
RES="$(cd -- "$(dirname -- "$0")" && pwd)"
PAYLOAD="$RES/payload"

export PATH="/usr/bin:/bin:/usr/sbin:/sbin:/usr/local/bin"
mkdir -p "$(dirname "$LOG")" 2>/dev/null
log() { printf '%s %s\n' "$(date '+%Y-%m-%d %H:%M:%S')" "$*" >>"$LOG" 2>/dev/null; }

alert() {
    log "ALERT: $1"
    osascript -e "display alert \"$APP_NAME\" message \"$1\" as critical" >/dev/null 2>&1
}

if [ ! -x "$PAYLOAD/RGBMoCap.sh" ]; then
    alert "The application payload is missing from this bundle. Reinstall it."
    exit 1
fi

# ---- first run: seed a writable install and fetch the runtimes ----
if [ ! -x "$APP/RGBMoCap.sh" ]; then
    log "First run: seeding $APP"
    mkdir -p "$APP" || { alert "Cannot create $APP"; exit 1; }
    if ! cp -R "$PAYLOAD/." "$APP/" >>"$LOG" 2>&1; then
        alert "Could not copy the application files to $APP. See $(basename "$LOG")."
        exit 1
    fi

    osascript -e "display dialog \"$APP_NAME is downloading its Python runtimes (about 1 GB). This happens once and can take 10-20 minutes; the app opens when it finishes.\" buttons {\"Continue\"} default button 1 giving up after 45" >/dev/null 2>&1

    log "Running installer"
    if ! ( cd "$APP" && ./install.sh ) >>"$LOG" 2>&1; then
        alert "Setup failed. Open $LOG for the reason, then run install.sh in $APP."
        exit 1
    fi
    log "Installer finished"
fi

cd "$APP" || { alert "Cannot enter $APP"; exit 1; }

# Drop LaunchServices arguments such as -psn_0_12345; forward anything else.
filtered=""
for arg in "$@"; do
    case "$arg" in
        -psn_*) ;;
        *) filtered="$filtered $arg" ;;
    esac
done

log "Starting $APP_NAME"
# shellcheck disable=SC2086
exec ./RGBMoCap.sh $filtered >>"$LOG" 2>&1
