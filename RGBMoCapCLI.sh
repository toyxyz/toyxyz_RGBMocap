#!/bin/sh
# Linux counterpart of RGBMoCapCLI.cmd.
root=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
python="$root/runtime/bin/python3.10"
if [ ! -x "$python" ]; then
    echo "RGB MoCap is not installed. Run ./install.sh first." >&2
    exit 1
fi
# Same Qt backend choice as RGBMoCap.sh, for `preview` and `open`.
if [ -n "${DISPLAY:-}" ] && [ -z "${QT_QPA_PLATFORM:-}" ]; then
    export QT_QPA_PLATFORM=xcb
fi
exec "$python" -I -X utf8 -u -B "$root/cli_boot.py" "$@"
