#!/bin/sh
# POSIX counterpart of RGBMoCapCLI.cmd.
root=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
python="$root/runtime/bin/python3.10"
if [ ! -x "$python" ]; then
    echo "RGB MoCap is not installed. Run ./install.sh first." >&2
    exit 1
fi
exec "$python" -I -X utf8 -u -B "$root/cli_boot.py" "$@"
