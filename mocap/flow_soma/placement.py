"""Single-actor placement in the immutable source camera frame."""
import numpy as np

from ..camera_tracks import record
from ..flow_camera import static_camera
from ..flow_placement import wv_rotation
from ..scene_camera import validate_transform
from ..storage import sha256
from . import session


def normalized(value):
    if value is None:
        return None
    t = validate_transform(value)
    if (not np.allclose(t[3], [0.,0.,0.,1.], atol=1e-12, rtol=0)
            or not np.allclose(t[:3,:3].T @ t[:3,:3], np.eye(3), atol=1e-8, rtol=0)):
        raise ValueError('SOMA-X placement must be rigid')
    return None if np.allclose(t, np.eye(4), atol=1e-10, rtol=0) else t.tolist()


def place(pose, alignment):
    alignment = normalized(alignment)
    if alignment is None:
        return pose
    t = np.asarray(alignment)
    return dict(pose, positions=pose['positions'] @ t[:3,:3].T + t[:3,3],
                rotations=t[:3,:3] @ pose['rotations'])


def camera_data(source, pair, info, start, *, group=None):
    path = source / 'receipt.json'
    if sha256(path) != pair['source_id']:
        raise ValueError('The original SOMA-X camera reference changed.')
    receipt = session.read(path)
    n = pair['frames']
    width, height = (info['stamp'][k] for k in ('width','height'))
    if receipt['camera'] not in ('static','vggt_omega','vggt_commercial'):
        raise ValueError('Unsupported SOMA-X camera reference')
    static = receipt['camera'] == 'static'
    shot = (receipt.get('camera_details') or {}).get('shot')
    full = group is not None and bool(shot)
    if full:
        manifest = session.read(group/'project.json')
        n, start = manifest['frames'], manifest['start']
        if abs(manifest['fps']-pair['fps']) > 1.e-5:
            raise ValueError('Group camera timing changed.')
    if static:
        data = static_camera(n, width, height)
        raw, k = data['camera_RT_yup'], data['K'][0]
        from ..manual_lens import matrix
        manual = matrix(info.get('flow_options', {}).get('manual_lens'), width, height)
        if manual is not None:
            k = manual
    else:
        path = source / 'flow_camera.npz'
        if full:
            path = session.folder(group, info['source'])/'flow_camera.npz'
        if sha256(path) != (shot if full else receipt['outputs'][path.name]):
            raise ValueError('The original SOMA-X camera track changed.')
        with np.load(path, allow_pickle=False) as data:
            raw = data['camera_RT_yup']
        k = receipt['camera_details']['intrinsics']
    if raw.shape != (n,4,4) or not np.isfinite(raw).all():
        raise ValueError('Invalid SOMA-X camera track')
    first = np.asarray((receipt.get('camera_details') or {}).get('first', raw[0]))
    basis = wv_rotation(first[:3,:3])
    rotations = raw[:,:3,:3] @ basis.T
    translation = None
    if not static:
        centers = -np.einsum('tji,tj->ti',raw[:,:3,:3],raw[:,:3,3])
        translation = (centers + first[:3,:3].T @ first[:3,3]) @ basis.T
    matrices = np.tile(np.eye(4),(n,1,1))
    matrices[:,:3,:3] = rotations
    camera_height = float(receipt.get('camera_height', 0.)) + pair.get('floor_shift', 0.)
    shared_paths = []
    if 'floor_shift' in pair or (receipt.get('camera_details') or {}).get('shot'):
        from .shared import median_height
        camera_height, shared_paths = median_height(source.parents[2], receipt, camera_height)
    matrices[:,:3,3] = -rotations[:,:,1] * camera_height
    alignment = normalized(pair.get('placement'))
    if alignment is not None:
        world = np.asarray(alignment)
        matrices = matrices @ np.linalg.inv(world)
        if translation is not None:
            translation = translation @ world[:3,:3].T
    note = 'SOMA-X reference camera. Estimated translation is for display only.'
    warning = '' if 'camera_height' in receipt else 'Legacy SOMA-X take. Using a ground-level pivot. Reconstruct to recover camera height.'
    item = record('Camera 1', k, [width,height], matrices, start, pair['fps'], note, translation)
    from ..result_artifacts import file_stat
    paths = [source / 'receipt.json', *shared_paths]
    if not static:
        paths.append(path)
    return dict(model='flowhmr', cameras=[item], note=note, warning=warning,
                camera_sources={str(path): file_stat(path) for path in paths},
                camera_alignment=alignment, generation=info['generation'], static_camera=static)
