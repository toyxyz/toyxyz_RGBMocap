"""Install the pinned WorldHMR-FastCam optimizer sources for PromptHMR."""
from pathlib import Path
import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
import uuid

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from mocap.prompthmr_fastcam import REVISION, SOURCE_HASHES, SOURCE_URL, source_files
from mocap.prompthmr_fastcam_install import managed_source_folder
from mocap.storage import atomic_json
from tools.session_lock import app_lock


def _install_source(root):
    target = managed_source_folder(root)
    target.parent.mkdir(exist_ok=True)
    if target.parent.resolve() != target.parent or target.resolve() != target:
        raise RuntimeError('FastCam runtime location must be a local directory inside RGB MoCap.')
    if target.is_dir():
        try:
            source_files(target)
        except ValueError:
            pass  # Keep the old copy until a verified replacement is available.
        else:
            print('FastCam source is already installed and verified.', flush=True)
            return target
    elif target.exists():
        raise RuntimeError(f'Expected a FastCam source directory at {target}.')

    git = shutil.which('git')
    if git is None:
        raise RuntimeError('Git is not on PATH. Install Git for Windows and rerun Setup_FastCam.cmd.')

    env = {key: value for key, value in os.environ.items() if key.upper() not in
           ('GIT_DIR', 'GIT_WORK_TREE', 'GIT_COMMON_DIR', 'GIT_INDEX_FILE', 'GIT_OBJECT_DIRECTORY',
            'GIT_ALTERNATE_OBJECT_DIRECTORIES')}
    env.update(GIT_TERMINAL_PROMPT='0', GCM_INTERACTIVE='Never')
    print(f'Downloading FastCam {REVISION[:7]} from {SOURCE_URL}...', flush=True)
    with tempfile.TemporaryDirectory(prefix='fastcam-setup-', dir=target.parent) as temp:
        stage = Path(temp)
        checkout = stage / 'git'
        checkout.mkdir()

        def run_git(*args):
            return subprocess.run([git, '-C', str(checkout), *args],
                                  env=env, timeout=120, check=True, stdout=subprocess.PIPE).stdout

        run_git('init', '--quiet')
        run_git('fetch', '--quiet', '--depth=1', '--no-tags', SOURCE_URL, REVISION)
        if run_git('rev-parse', 'FETCH_HEAD').decode('ascii').strip() != REVISION:
            raise RuntimeError('The downloaded FastCam revision differs from the supported revision.')
        source = stage / 'source'
        for name in SOURCE_HASHES:
            file = source / name
            file.parent.mkdir(parents=True, exist_ok=True)
            file.write_bytes(run_git('show', f'FETCH_HEAD:{name}'))
        verified = source_files(source)
        backup = None
        if target.exists():
            backup = target.with_name(f'{target.name}.previous-{uuid.uuid4().hex[:8]}')
            target.rename(backup)
        try:
            source.rename(target)
        except OSError:
            if backup is not None:
                backup.rename(target)
            raise
    source_bytes = sum(map(len, verified.values()))
    print(f'FastCam ready ({source_bytes / 1024:.1f} KiB). Enable it in PromptHMR Settings.', flush=True)
    if backup is not None:
        print(f'Previous FastCam files were kept at {backup}', flush=True)
    return target



def _preference(root):
    return root / '.setup/fastcam-source.json'


def _accepted_license():
    return {'version': 1, 'license_sha256': SOURCE_HASHES['LICENSE']}


def setup(root=ROOT):
    """Install or repair after explicit acceptance in either optional setup."""
    with app_lock(root):
        target = _install_source(root)
        atomic_json(_preference(root), _accepted_license())
        return target


def repair_if_configured(root):
    """Verify opted-in FastCam while the base installer owns the app lock."""
    record = _preference(root)
    if record.exists():
        try:
            saved = json.loads(record.read_text(encoding='utf8'))
        except (OSError, ValueError) as error:
            raise RuntimeError('Run Setup_FastCam.cmd to renew FastCam setup.') from error
        if saved != _accepted_license():
            raise RuntimeError('Review the FastCam license and rerun Setup_FastCam.cmd.')
    else:
        target = managed_source_folder(root)
        if not target.exists():
            return False
        # The earlier installer shipped without an acceptance receipt. Adopt
        # only a managed copy that matches every pinned file.
        try:
            source_files(target)
        except ValueError as error:
            raise RuntimeError('Run Setup_FastCam.cmd to verify or repair FastCam.') from error
    _install_source(root)
    if not record.exists():
        atomic_json(record, _accepted_license())
    return True


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--accept-license', action='store_true', required=True,
                        help='Confirm that you reviewed and agree to the upstream WorldHMR-FastCam license.')
    parser.parse_args()
    try:
        setup()
    except (OSError, ValueError, RuntimeError, subprocess.SubprocessError) as error:
        print(f'FastCam setup failed: {error}', file=sys.stderr)
        return 1
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
