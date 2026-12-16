"""Verify the reviewed calibration set before loading numeric data."""
from functools import lru_cache
import hashlib
from pathlib import Path

from ..paths import MODELS, ROOT

INSTALLED = MODELS / 'flow_soma' / 'calibration'
# ROOT is the application directory for both frozen GUI and Python workers.
# Keep existing imports intact and never combine files from two sets.
BUNDLED = ROOT / 'mocap' / 'flow_soma' / 'calibration'
BASE = INSTALLED if INSTALLED.exists() or not BUNDLED.is_dir() else BUNDLED
HASHES = {
    "common.npz": "b32113601312ca97235add6ea4259692146761cbd481c2bd2fbd266889fb27cb",
    "prior.npz": "a0b4365b99c37bea0c39cc959c39878bac3c8128aa3eeed3301cdcfa05b1333c",
    "review14.json": "96373fdfcc71e10a819b4f918b2b27f29adf955fe90a9cfde32664e4b26b7346",
    "soma.npz": "fe29d083a0b934bb2b6414a3870a00aaf09aca838ab6a82c5efa6733136d010c",
    "stride11.json": "656f38e54a65834afce07332842e3f3f1f3277877600939f2b66cb560682f821"
}


def required_models(camera, *, tracked=False):
    from ..models import STAGE_REQUIREMENTS
    keys = [] if tracked else list(STAGE_REQUIREMENTS['track'])
    keys.extend(('flowhmr', 'flow_config', *STAGE_REQUIREMENTS['flow_features'],
                 'gemx_soma_neutral', 'gemx_soma_rig'))
    if camera == 'vggt_omega':
        keys.append('flow_vggt')
    elif camera == 'vggt_commercial':
        keys.append('flow_vggt_commercial')
    elif camera != 'static':
        raise ValueError('Unsupported SOMA-X camera model')
    return tuple(keys)


def asset(name):
    path = BASE / name
    if not path.is_file():
        raise FileNotFoundError(f'Missing FlowHMR SOMA-X calibration file: {name}')
    if hashlib.sha256(path.read_bytes()).hexdigest() != HASHES[name]:
        raise ValueError(f'Invalid FlowHMR SOMA calibration file: {name}')
    return path


@lru_cache(maxsize=16)
def _matches(path, expected, stamp):
    # UI readiness runs frequently. Workers still verify each asset independently.
    return hashlib.sha256(path.read_bytes()).hexdigest() == expected


def calibration_issue():
    for name, expected in HASHES.items():
        path = BASE / name
        try:
            stat = path.stat()
            if not _matches(path, expected, (stat.st_size, stat.st_mtime_ns, stat.st_ino)):
                return f'Invalid SOMA-X calibration file ({name}). Restore the matching calibration set.'
        except FileNotFoundError:
            return f'SOMA-X calibration is missing ({name}). Import the matching calibration folder or select SMPL-H.'
        except OSError:
            return f'Cannot read SOMA-X calibration ({name}). Check file access.'
    return ''


def runtime_issue(*, correct_only=False, fast=True):
    required = ['runtime/python.exe', 'tools/flow_soma_job.py', 'tools/flow_soma_correct.py',
                'tools/flow_soma_static.py', 'runtime_flow',
                'third_party/KimodoMotionCorrection/bin/_motion_correction.cp310-win_amd64.pyd']
    if not correct_only:
        required.extend(('requirements-windows.txt', 'worker_boot.py',
                         'third_party/FlowHMR/assets/motion_stats.json',
                         'third_party/FlowHMR/flowhmr/core/framework/loaders.py',
                         'third_party/FlowHMR/third_party/dinov3/hubconf.py',
                         'third_party/FlowHMR/third_party/' + ('fast-' if fast else '') + 'sam-3d-body/sam_3d_body/__init__.py'))
    for name in required:
        path = ROOT / name
        if not (path.is_dir() if name == 'runtime_flow' else path.is_file()):
            return f'Missing SOMA-X runtime component ({name}). Repair the Windows installation.'
    return ''


def install_calibration(source):
    """Import a complete local set. Never merge or overwrite an existing installation."""
    import tempfile
    global BASE

    def verify(folder):
        for name, expected in HASHES.items():
            path = folder / name
            if (not path.is_file() or path.stat().st_size > 8 * 1024 * 1024
                    or hashlib.sha256(path.read_bytes()).hexdigest() != expected):
                raise ValueError(f'Missing or invalid SOMA-X calibration file ({name}).')

    if INSTALLED.exists():
        verify(INSTALLED)
    else:
        source = Path(source)
        verify(source)
        INSTALLED.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=INSTALLED.parent, prefix='.import-') as tmp:
            staged = Path(tmp) / 'calibration'
            staged.mkdir()
            for name in HASHES:
                (staged / name).write_bytes((source / name).read_bytes())
            verify(staged)
            if INSTALLED.exists():
                raise FileExistsError('Calibration destination changed. Check the installation.')
            staged.rename(INSTALLED)
    BASE = INSTALLED
    _matches.cache_clear()
    return INSTALLED
