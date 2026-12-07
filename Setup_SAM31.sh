#!/bin/sh
# POSIX counterpart of Setup_SAM31.cmd.
cd "$(dirname -- "$0")" || exit 1
python=runtime_exmr/bin/python3.12
if [ ! -x "$python" ]; then
    echo "Run ./install.sh first." >&2
    exit 1
fi
echo "Optional SAM 3.1 setup. Close RGB MoCap before continuing."
echo "The setup reuses the existing ExMR Python and its GPU runtime."
echo "Review the SAM terms at https://github.com/facebookresearch/sam3/blob/f1647e8d0c1d280991f4d1b7d974c2704537fe66/LICENSE"
printf "I reviewed the upstream terms. Continue? [Y/N] "
read -r answer
case "$answer" in
    [Yy]) ;;
    *) exit 1 ;;
esac
exec "$python" -I -X utf8 -B tools/setup_sam31.py
