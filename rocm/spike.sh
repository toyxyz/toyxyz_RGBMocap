#!/usr/bin/env bash
# Throwaway ROCm spike for an AMD RX 9070 XT (gfx1201). Not part of the installer.
# Run from a linux_support checkout AFTER a normal ./install.sh has completed.
#   rocm/spike.sh preflight   host checks only, changes nothing
#   rocm/spike.sh swap a      shared runtime -> torch 2.7.1+rocm6.3 (exact upstream pin)
#   rocm/spike.sh swap b      shared runtime -> torch 2.9.0+rocm6.4 (first officially supported)
#   rocm/spike.sh smoke       GPU op checks in the shared runtime + the app's own runtime gate
#   rocm/spike.sh restore     undo the registry/state patch (see README for the CUDA wheels)
set -euo pipefail
root=$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)
cd -- "$root"
py="$root/runtime/bin/python3.10"
site="$root/runtime/lib/python3.10/site-packages"
uv="$root/.setup/bootstrap-git/uv"
state="$root/.setup/git-runtime-state.json"
registry="$root/mocap/runtime_registry.py"
work="$root/.setup/rocm-spike"
base=https://download-r2.pytorch.org/whl

say() { printf '%s\n' "$*"; }
die() { printf 'ERROR: %s\n' "$*" >&2; exit 1; }
need_install() {
    [ -x "$py" ] && [ -x "$uv" ] && [ -f "$state" ] || die "Run ./install.sh first (shared runtime, uv or state file missing)."
}

preflight() {
    status=0
    say "Kernel: $(uname -r)"
    found=0
    for vendor in /sys/class/drm/card*/device/vendor; do
        [ -f "$vendor" ] || continue
        if [ "$(cat "$vendor")" = 0x1002 ]; then
            found=1; say "AMD GPU: $(dirname "$vendor") device $(cat "$(dirname "$vendor")/device")"
        fi
    done
    [ "$found" = 1 ] || { say "FAIL: no AMD (0x1002) GPU under /sys/class/drm"; status=1; }
    if [ -e /dev/kfd ]; then
        if [ -r /dev/kfd ] && [ -w /dev/kfd ]; then say "/dev/kfd: accessible"
        else say "FAIL: /dev/kfd exists but is not read/writable for $(id -un) (groups: $(id -Gn)); usually needs the render group"; status=1; fi
    else say "FAIL: /dev/kfd missing (amdgpu compute interface not available)"; status=1; fi
    for tool in git curl cmake g++ ffmpeg ffprobe sha256sum tar; do
        command -v "$tool" >/dev/null 2>&1 || { say "FAIL: '$tool' not found in PATH"; status=1; }
    done
    if command -v cmake >/dev/null 2>&1; then
        version=$(cmake --version | sed -n '1s/[^0-9]*\([0-9][0-9.]*\).*/\1/p')
        major=${version%%.*}; rest=${version#*.}; minor=${rest%%.*}
        if [ "$major" -gt 3 ] || { [ "$major" -eq 3 ] && [ "$minor" -ge 24 ]; }; then say "cmake $version: ok"
        else say "FAIL: cmake $version is older than 3.24"; status=1; fi
    fi
    free_gib=$(( $(df -Pk "$root" | awk 'NR==2{print $4}') / 1048576 ))
    say "Free space on this filesystem: ${free_gib} GiB (upstream install checks for 32.3 GiB; each ROCm torch wheel is a further 4.5 GB download, unpacked size not measured)"
    [ "$free_gib" -ge 60 ] || say "WARN: under 60 GiB free; that margin is a guess, not a measured requirement"
    [ "$status" -eq 0 ] && say "Preflight passed." || say "Preflight found problems."
    return "$status"
}

swap() {
    need_install
    case "${1:-}" in
        a) pin=2.7.1+rocm6.3
           wheels="$base/rocm6.3/torch-2.7.1%2Brocm6.3-cp310-cp310-manylinux_2_28_x86_64.whl --hash=sha256:23890206702342b89bff0e022bc77b9d6c11522ed27a2c6b562cd81cbbb74cb6
$base/rocm6.3/torchvision-0.22.1%2Brocm6.3-cp310-cp310-manylinux_2_28_x86_64.whl --hash=sha256:35b6e1ba34b009042e9dc00ed3f82a2b1700b738bd942615e68cd5e41faadb99" ;;
        b) pin=2.9.0+rocm6.4
           wheels="$base/rocm6.4/torch-2.9.0%2Brocm6.4-cp310-cp310-manylinux_2_28_x86_64.whl --hash=sha256:400e63239a85e69c9c6dbae4c0e6c7bb01312f3ed5eef25f3b886ff73d7eb2ab
$base/rocm6.4/torchvision-0.24.0%2Brocm6.4-cp310-cp310-manylinux_2_28_x86_64.whl --hash=sha256:5c2d03f42e893937ef22b91d4003ba79e6d796a6318f41aeba2f80679566e33a" ;;
        *) die "Usage: rocm/spike.sh swap a|b" ;;
    esac
    mkdir -p "$work/tmp" "$work/uv-cache"
    if [ ! -f "$work/runtime_registry.py.orig" ]; then
        git diff --quiet -- mocap/runtime_registry.py || die "mocap/runtime_registry.py already has local changes; refusing to take it as the pristine copy."
        cp "$registry" "$work/runtime_registry.py.orig"
        cp "$state" "$work/git-runtime-state.json.orig"
    fi
    say "Removing the installed torch and torchvision from the shared runtime..."
    "$py" -I -X utf8 -B "$root/rocm/spike_helper.py" remove-dist "$site" torch torchvision
    printf '%s\n' "$wheels" > "$work/wheels-$1.txt"
    say "Installing torch $pin (about 4.5 GB download, hash-checked)..."
    # Scratch and cache stay on this filesystem: /tmp is RAM-backed on Fedora.
    TMPDIR="$work/tmp" UV_NO_CONFIG=1 "$uv" pip install --python "$py" --target "$site" --no-deps \
        --no-config --require-hashes --only-binary :all: --link-mode copy \
        --cache-dir "$work/uv-cache" -r "$work/wheels-$1.txt"
    # The app refuses any torch whose version string differs from the registry pin,
    # and refuses to launch if the registry hash differs from the recorded install state.
    sed "s/'torch':'2\.7\.1+cu128'/'torch':'$pin'/g" "$work/runtime_registry.py.orig" > "$registry"
    [ "$(grep -c "'torch':'$pin'" "$registry")" -eq 5 ] || die "Registry patch did not hit the five shared-runtime profiles."
    "$py" -I -X utf8 -B "$root/rocm/spike_helper.py" sync-state "$work/git-runtime-state.json.orig" "$state" "$registry"
    say "Shared runtime now pins torch $pin. Next: rocm/spike.sh smoke"
}

smoke() {
    need_install
    say "== App runtime gate (shared) =="
    "$py" -I -X utf8 -B "$root/worker_boot.py" --runtime-check shared
    say "== GPU op checks =="
    "$py" -I -X utf8 -B "$root/rocm/smoke.py"
}

restore() {
    [ -f "$work/runtime_registry.py.orig" ] || die "Nothing to restore."
    cp "$work/runtime_registry.py.orig" "$registry"
    cp "$work/git-runtime-state.json.orig" "$state"
    say "Registry and install state restored. The shared runtime still holds ROCm torch:"
    say "run ./install.sh --verify-all to put the pinned CUDA wheels back."
}

case "${1:-}" in
    preflight) preflight ;;
    swap) swap "${2:-}" ;;
    smoke) smoke ;;
    restore) restore ;;
    *) sed -n '2,9p' "$0"; exit 2 ;;
esac
