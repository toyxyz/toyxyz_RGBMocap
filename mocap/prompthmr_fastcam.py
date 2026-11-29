"""Connect a local WorldHMR-FastCam checkout to PromptHMR world inference."""

import builtins
import hashlib
from pathlib import Path
from types import ModuleType, SimpleNamespace


REVISION = '9a51161def35034bd31e27e9e78105bdab0e3ff2'
SOURCE_URL = 'https://github.com/chien90190/worldhmr-fastcam'
SOURCE_HASHES = {
    'LICENSE': 'b88061ff2b3891a365bce9df2954ecab9b58166782be613b5564c2e672e459a5',
    'pipeline/config.yaml': 'c9c71ed178ea8a4277caa5086eeff8be08fac651745ad925d843dcd7aa272c90',
    'pipeline/drift.py': '9cbbc5cb2878c179f65a13a2fd94c33f71ed2d4fe881cc82558d90d009b68090',
    'pipeline/post_optimization.py': '058419bf4cbeb1950b13273f727a6cc0f5e91032c480e73fe199e5b1f472497e',
    'pipeline/joints.py': 'a1a631d757860f7bb29fa1c40707a74ca9c0add02f5410ec9216ca162d1033cd',
    'pipeline/log.py': '6442e717f2888742a7de0fe6b4a368a164a5029659a631fc0b158c2c3f167eb3',
}


def source_folder():
    from .resource_safety import path, read_settings

    value = read_settings(path()).get('prompthmr_fastcam_source')
    if not isinstance(value, str) or not Path(value).is_absolute():
        raise ValueError('Choose the official FastCam source folder in PromptHMR Settings.')
    return Path(value)


def source_files(folder):
    """Read only the exact reviewed sources, including their terms and defaults."""
    folder = Path(folder).resolve()
    files = {}
    for name, expected in SOURCE_HASHES.items():
        file = (folder / name).resolve()
        try:
            if not file.is_relative_to(folder):
                raise OSError('File is outside the source folder.')
            with file.open('rb') as stream:
                contents = stream.read(256 * 1024 + 1).replace(b'\r\n', b'\n')
        except OSError as error:
            raise ValueError(f'FastCam source is missing {name}. Use official revision {REVISION[:7]}.') from error
        if hashlib.sha256(contents).hexdigest() != expected:
            raise ValueError(f'FastCam {name} differs from official revision {REVISION[:7]}.')
        files[name] = contents
    return files


def save_source_folder(folder):
    from .resource_safety import path, read_settings
    from .storage import atomic_json

    folder = Path(folder).resolve()
    source_files(folder)
    target = path()
    settings = read_settings(target)
    settings['prompthmr_fastcam_source'] = str(folder)
    atomic_json(target, settings)


def load_optimizer(folder):
    from omegaconf import OmegaConf

    files = source_files(folder)
    modules = {}

    # Both projects name their top-level package "pipeline". Resolve FastCam's
    # two internal imports here while leaving the existing PromptHMR imports intact.
    def import_optimizer(name, globals=None, locals=None, fromlist=(), level=0):
        if name == 'pipeline' and fromlist == ('log',) and level == 0:
            return SimpleNamespace(log=modules['log'])
        if name == 'pipeline.joints' and fromlist and level == 0:
            return modules['joints']
        return builtins.__import__(name, globals, locals, fromlist, level)

    namespace = dict(vars(builtins), __import__=import_optimizer)
    for name in ('log', 'joints', 'drift', 'post_optimization'):
        relative = f'pipeline/{name}.py'
        module = ModuleType(f'_rgbmocap_fastcam_{name}')
        module.__file__ = str(folder / relative)
        module.__dict__['__builtins__'] = namespace
        exec(compile(files[relative], module.__file__, 'exec'), module.__dict__)
        modules[name] = module

    config = OmegaConf.create(files['pipeline/config.yaml'].decode('utf-8'))
    return config, modules['drift'].stabilize_world_drift, modules['post_optimization'].post_optimization


def optimize(results, images, smplx, folder):
    """Keep the inferred poses and replace only world translations and camera."""
    import numpy as np

    cfg, stabilize, post_optimize = load_optimizer(Path(folder))
    camera = dict(results['camera_world'])
    camera['Rcw'] = np.array(camera['Rcw'], np.float32, copy=True)
    camera['Rwc'] = camera['Rcw'].transpose(0, 2, 1).copy()
    camera['Tcw'] = np.array(camera['Tcw'], np.float32, copy=True).reshape(-1, 3)
    camera['Twc'] = -np.einsum('tij,tj->ti', camera['Rwc'], camera['Tcw'])
    people = {}
    for key, track in results['people'].items():
        frames = np.asarray(track['frames'], np.int32)
        keypoints = np.array(track['keypoints_2d'][:, :25], np.float32, copy=True)
        confidence = np.array(track['smplx_cam']['static_conf_logits'], np.float32, copy=True)
        if 'detected' in track:
            missing = ~np.asarray(track['detected'], bool).reshape(-1)
            keypoints[missing, :, 2] = 0.0
            confidence[missing] = -12.0
        people[key] = dict(
            frames=frames, gaps=np.zeros(len(frames), bool),
            bboxes=np.array(track['bboxes'], np.float32, copy=True), keypoints_2d=keypoints,
            smplx_cam=dict(trans=np.array(track['smplx_cam']['trans'], np.float32, copy=True),
                           static_conf_logits=confidence),
            smplx_world={field: np.array(track['smplx_world'][field], np.float32, copy=True)
                         for field in ('pose', 'shape', 'trans')},
        )

    data = stabilize(dict(camera=results['camera'], camera_world=camera, people=people), smplx, cfg)
    drift = data['camera_world']['drift']
    data = post_optimize(cfg, data, images, smplx, opt_drift=drift['mode'] != 'none')
    refined = data['camera_world']
    translations = {key: track['smplx_world']['trans'] for key, track in data['people'].items()}
    arrays = [refined[key] for key in ('Rcw', 'Tcw', 'Rwc', 'Twc')] + list(translations.values())
    if any(not np.isfinite(array).all() for array in arrays):
        raise ValueError('FastCam produced an invalid camera or trajectory. Previous motion was preserved.')

    for key, value in translations.items():
        results['people'][key]['smplx_world']['trans'] = value
    results['camera_world'] = refined
    results['has_post_opt'] = True
    final_scale = drift.get('postopt_total_scale')
    results['fastcam'] = dict(revision=REVISION, drift_mode=drift['mode'],
                              drift_samples=int(drift.get('num_samples', 0)),
                              initial_scale=float(drift['s_global']),
                              final_scale=None if final_scale is None else float(final_scale))
