"""Install the optional pinned MoSE3 source for the existing ExMR runtime."""

import importlib
import os
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from mocap.runtime_registry import activate
from tools.session_lock import app_lock
from tools.source_launch import verify

SOURCE_URL = 'https://github.com/mose3-tracker/MoSE3.git'
SOURCE_REVISION = 'bfd2ab3dbda6b2808473855567137d37cd6413d4'


def verify_source(source):
    if not (source / 'mose3' / 'models' / 'mose3.py').is_file():
        raise RuntimeError(f'MoSE3 source is incomplete at {source}. Move that folder aside and rerun setup.')
    sys.path.insert(0, str(source))
    try:
        module = importlib.import_module('mose3.models.mose3')
        if not Path(module.__file__).resolve().is_relative_to(source.resolve()):
            raise RuntimeError('ExMR Python resolved MoSE3 outside the source folder.')
        if not callable(getattr(getattr(module, 'MoSE3', None), 'from_pretrained', None)):
            raise RuntimeError('MoSE3 does not expose its checkpoint loader.')
    finally:
        sys.path.remove(str(source))


def install():
    verify(ROOT)
    activate(ROOT, 'exmr')
    destination = ROOT / 'third_party' / 'MoSE3'
    if os.path.lexists(destination):
        verify_source(destination)
        print('Existing MoSE3 source imports in ExMR Python and was retained.')
        return
    git_exe = shutil.which('git')
    if git_exe is None:
        raise RuntimeError('Git is required for MoSE3 setup. Install Git for Windows and reopen this command.')
    destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix='.mose3-', dir=ROOT / '.setup') as folder:
        checkout = Path(folder) / 'checkout'
        checkout.mkdir()
        git = [git_exe, '-C', str(checkout)]
        subprocess.run([*git, 'init', '-q'], check=True, timeout=30)
        subprocess.run([*git, 'fetch', '--depth=1', '--no-tags', SOURCE_URL, SOURCE_REVISION],
                       check=True, timeout=180)
        fetched = subprocess.check_output([*git, 'rev-parse', 'FETCH_HEAD'], text=True, timeout=30).strip()
        if fetched != SOURCE_REVISION:
            raise RuntimeError('Unexpected MoSE3 source revision.')
        entries = ('mose3', 'LICENSE', 'licenses')
        subprocess.run([*git, 'checkout', fetched, '--', *entries], check=True, timeout=60)
        verify_source(checkout)
        prepared = Path(folder) / 'source'
        prepared.mkdir()
        for name in entries:
            (checkout / name).rename(prepared / name)
        prepared.rename(destination)
    print('MoSE3 source ready. Get the optional model files in FlowHMR Model Manager.')


if __name__ == '__main__':
    try:
        with app_lock(ROOT):
            install()
    except (ImportError, OSError, RuntimeError, ValueError, subprocess.SubprocessError) as error:
        raise SystemExit(f'MoSE3 setup failed: {error}')
