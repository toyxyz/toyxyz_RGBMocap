"""Launch object tracking with the pinned ExMR Python packages."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from mocap.runtime_registry import activate
from mocap.object_tracking_worker import main, runtime_root
from mocap.worker_progress import emit


if __name__ == '__main__':
    try:
        activate(runtime_root(), 'exmr')
    except (OSError, RuntimeError, ValueError) as error:
        emit('failed', message=str(error))
        raise SystemExit(1)
    if sys.platform == 'darwin':
        from mocap.sam31_runtime import use_mps
        use_mps()
    raise SystemExit(main(emit))
