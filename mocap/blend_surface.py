"""Bake the selected source preview in Blender coordinates without running inference."""
from pathlib import Path
import struct

import numpy as np

from .blend_support import disk_check, read
from .mesh_data import FRAME_FLOATS, MESH_VERSION, reference_vertices


def write_surface(path, frames, count, emit, *, packed=None, transform=None):
    """Stream Y-up vertices or compact SMPL-X frames. Return the Blender basis mesh."""
    n = len(frames)
    shape = (n, count, 3) if packed is None else (n, FRAME_FLOATS)
    if not n or frames.shape != shape or frames.dtype != np.float32:
        raise ValueError('Invalid body mesh frames. Use Prepare Preview first.')
    if transform is not None:
        from .scene_camera import validate_transform
        transform = validate_transform(transform)
    with path.open('xb') as output:
        output.write(struct.pack('<12siiffi', b'POINTCACHE2\0', 1, count, 0., 1., n))
        for start in range(0, n, 32):
            block = frames[start:start + 32]
            if packed is not None:
                block = np.stack([reference_vertices(packed, frame, count) for frame in block])
            if transform is not None:
                block = block @ transform[:3, :3].T + transform[:3, 3]
            points = np.ascontiguousarray(block[..., [0, 2, 1]], dtype='<f4')
            points[..., 1] *= -1
            if not np.isfinite(points).all():
                raise ValueError('Invalid vertex in body mesh cache.')
            if start == 0:
                first = points[0].copy()
            output.write(points.tobytes())
            emit('progress', stage='save_blend', current=start + len(points), total=n,
                 message='Baking body mesh')
    return first


def prepare_smpl(take, work, suffix, emit):
    from .paths import MODELS
    from .project_storage import resolve_reference

    project = take.project
    track = take.inputs.track
    info = read(track(project / (take.kind + '_mesh.json')))
    name = info['frames_file']
    if (info.get('version') != MESH_VERSION or Path(name).name != name
            or info.get('frames', take.frames) != take.frames):
        raise ValueError('Invalid source mesh preview. Use Prepare Preview first.')
    raw = info.get('representation') == 'smplh'
    if raw:
        # Use the local, committed pair even after copying the project.
        asset = take.rig_info['raw_asset']
        if Path(asset).name != asset or name != take.rig_info['raw_file']:
            raise ValueError('The SMPL-H mesh and selected animation differ.')
        asset = project / asset
    else:
        asset = resolve_reference(project, info['asset'])
        if not asset.is_file():
            asset = MODELS / 'body_models/smplx' / asset.name
    if not asset.is_file():
        raise ValueError('Missing body mesh asset. Use Prepare Preview first.')
    with np.load(track(asset), allow_pickle=False) as data:
        count = int(data['vertex_count'])
        faces = data['faces']
        if (count != (6890 if raw else 10475) or faces.ndim != 2 or faces.shape[1] != 3
                or not faces.size or faces.dtype.kind not in 'iu' or faces.min() < 0 or faces.max() >= count):
            raise ValueError('Invalid source body topology.')
        packed = None if raw else data['packed']
        if packed is not None and (packed.dtype != np.float32 or packed.shape != (count * (507 * 3 + 55),)):
            raise ValueError('Invalid SMPL-X preview asset.')
    disk_check(work, take.frames * count * 12 + faces.nbytes + count * 12)
    cache = 'surface' + suffix + '.pc2'
    basis = 'surface' + suffix + '.npz'
    frames = np.load(track(project / name), allow_pickle=False, mmap_mode='r')
    try:
        if len(frames) != take.frames:
            raise ValueError('Body mesh length differs from the selected take.')
        first = write_surface(work / cache, frames, count, emit, packed=packed,
                              transform=take.scene['transform'] if take.scene else None)
    finally:
        frames._mmap.close()
    np.savez(work / basis, first=first, faces=faces)
    return dict(cache=cache, basis=basis, model='SMPL-H' if raw else 'SMPL-X')
