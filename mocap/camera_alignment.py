"""Opt-in world placement for saved single-person motion."""
import json
from pathlib import Path

import numpy as np

from .result_artifacts import file_stat
from .scene_camera import validate_transform
from .storage import atomic_json


FILENAME = 'camera_alignment.json'
MODELS = frozenset(('exmr', 'gvhmr', 'flowhmr'))
SOURCE = 'hmr4d_results.pt'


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
