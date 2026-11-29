"""Opt-in world placement for saved takes and shared camera scenes."""
import json
from pathlib import Path

import numpy as np

from .result_artifacts import file_stat
from .scene_camera import validate_transform
from .storage import atomic_json


FILENAME = 'camera_alignment.json'
MODELS = frozenset(('exmr', 'gvhmr', 'flowhmr'))
SOURCE = 'hmr4d_results.pt'
SCENE_FILENAME = 'scene_camera_alignment.json'


def read(project):
    """Return the saved transform only for its original inference generation."""
    project = Path(project)
    try:
        record = json.loads((project / FILENAME).read_text(encoding='utf-8'))
        if record.get('version') != 1 or record['source'] != file_stat(project / SOURCE):
            return None
    except FileNotFoundError:
        return None
    value = validate_transform(record['transform'])
    return None if np.allclose(value, np.eye(4), rtol=0, atol=1e-10) else value.tolist()


def save(project, transform, source, expected):
    project = Path(project)
    manifest = json.loads((project / 'project.json').read_text(encoding='utf-8'))
    if manifest.get('pipeline', {}).get('model') not in MODELS or manifest.get('people_root'):
        raise ValueError('Camera adjustment requires a supported single-person take.')
    if file_stat(project / SOURCE) != source or read(project) != expected:
        raise ValueError('The saved camera or motion changed. Reopen Adjust Camera.')
    value = validate_transform(transform)
    result = None if np.allclose(value, np.eye(4), rtol=0, atol=1e-10) else value.tolist()
    if result != expected:
        atomic_json(project / FILENAME, dict(version=1, source=source, transform=value.tolist()))
    return result != expected


def scene_source(root, reference):
    """Identify the unadjusted camera independently of derived previews and floors."""
    from .people_store import media_receipt, read_people_json, safe_child
    from .scene_camera import read_camera

    root = Path(root)
    model = read_people_json(root / 'project.json').get('pipeline', {}).get('model')
    if model not in MODELS:
        return None
    if reference['input'] != media_receipt(root):
        raise ValueError('Shared camera reference is out of date. Use Prepare Preview.')
    anchor = read_camera(safe_child(root, reference['anchor']))
    if (anchor is None or anchor['sources'] != reference['sources']
            or anchor['world_to_camera'] != reference['world_to_camera']
            or anchor['K'] != reference['K']):
        raise ValueError('Shared camera reference is out of date. Use Prepare Preview.')
    track = root / ('flow_camera.npz' if model == 'flowhmr' else 'exmr_camera.npy')
    return dict(model=model, input=reference['input'], anchor=reference['anchor'],
                motion=anchor['sources'][SOURCE], world_to_camera=reference['world_to_camera'],
                intrinsics=reference['K'], track=file_stat(track) if track.is_file() else None)


def read_scene(root, reference=None):
    from .people_store import read_people_json

    root = Path(root)
    try:
        record = read_people_json(root / SCENE_FILENAME)
    except FileNotFoundError:
        return None
    if reference is None:
        reference = read_people_json(root / 'people_scene.json')
    if record.get('version') != 1 or record['source'] != scene_source(root, reference):
        return None
    value = validate_transform(record['transform'])
    return None if np.allclose(value, np.eye(4), rtol=0, atol=1e-10) else value.tolist()


def save_scene(root, transform, source, expected):
    from .people_store import read_people_json

    root = Path(root)
    reference = read_people_json(root / 'people_scene.json')
    if source is None or scene_source(root, reference) != source or read_scene(root, reference) != expected:
        raise ValueError('The shared camera changed. Reopen Adjust Camera.')
    value = validate_transform(transform)
    result = None if np.allclose(value, np.eye(4), rtol=0, atol=1e-10) else value.tolist()
    if result != expected:
        atomic_json(root / SCENE_FILENAME, dict(version=1, source=source, transform=value.tolist()))
    return result != expected


def apply_smplx(params, body, alignment):
    """Transform the root about the shaped pelvis while retaining every local joint."""
    if alignment is None:
        return params
    import torch
    from scipy.spatial.transform import Rotation

    matrix = np.asarray(alignment)
    rotation, offset = matrix[:3, :3], matrix[:3, 3]
    data = getattr(body, 'bm', body)
    regressor = data.J_regressor[0]
    betas = params['betas']
    pivot = (regressor @ data.v_template + betas @ torch.einsum(
        'v,vck->kc', regressor, data.shapedirs[..., :betas.shape[-1]]
    )).numpy()
    root = params['transl']
    orient = params['global_orient']
    rotated = Rotation.from_matrix(rotation @ Rotation.from_rotvec(orient.numpy()).as_matrix()).as_rotvec()
    return dict(params, global_orient=torch.from_numpy(rotated).to(orient),
                transl=torch.from_numpy((root.numpy() + pivot) @ rotation.T + offset - pivot).to(root))
