"""Start the RGB MoCap command line using the installed Python."""
from pathlib import Path
import sys

root = Path(__file__).resolve().parent
sys.path.insert(0, str(root))
from tools.source_launch import configure
configure(root)

import os
if os.name != 'nt':
    # Workers run in their own session: stop them when the terminal closes or the CLI is terminated.
    import signal

    def interrupt(*_):
        raise KeyboardInterrupt

    for number in (signal.SIGTERM, signal.SIGHUP):
        signal.signal(number, interrupt)

from mocap.cli import main
raise SystemExit(main())
