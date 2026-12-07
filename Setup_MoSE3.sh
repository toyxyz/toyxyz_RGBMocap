#!/bin/sh
# POSIX counterpart of Setup_MoSE3.cmd.
cd "$(dirname -- "$0")" || exit 1
python=runtime_exmr/bin/python3.12
if [ ! -x "$python" ]; then
    echo "Run ./install.sh first." >&2
    exit 1
fi
echo "Optional MoSE3 source setup. Close RGB MoCap before continuing."
echo "This reuses ExMR Python. Download the MoSE3 model files from Model Manager."
exec "$python" -I -X utf8 -B tools/setup_mose3.py
