"""Build a preview skin from the pinned SOMA-X rig without changing joint transforms."""
from functools import lru_cache
import hashlib
from io import BytesIO
import json
from pathlib import Path

import numpy as np
from scipy.interpolate import RBFInterpolator
from scipy.sparse import csr_matrix

from . import skeleton as sk

SURFACE_ASSETS = {
    'SOMA_template_rig.usda': 'a952cb7bdf4ccd801e355d53122d395b985b69d0d9181439edad5081bb171856',
    'SOMA_neutral.npz': '5829af4a5333abdba5ad449360b868faacee99d395971e62f35c0e7169432b63',
}


def _read(folder, name):
    data = (Path(folder) / name).read_bytes()
    if hashlib.sha256(data).hexdigest() != SURFACE_ASSETS[name]:
        raise ValueError(f'Unsupported SOMA preview asset: {name}')
    return data


def _array(text, key):
    # Only the pinned, single-line arrays in the template are supported.
    return text.split(' ' + key + ' = [', 1)[1].split(']', 1)[0]


def _numbers(text, key, width):
    raw = _array(text, key).replace('(', '').replace(')', '')
    return np.fromstring(raw, sep=',').reshape(-1, width)


def _names(text, key):
    return [n.rsplit('/', 1)[-1] for n in json.loads('[' + _array(text, key) + ']')]


@lru_cache(maxsize=1)
def template(folder):
    """Convert native bind space to the same pelvis-centered T pose as calibration."""
    text = _read(folder, 'SOMA_template_rig.usda').decode('utf8')
    with np.load(BytesIO(_read(folder, 'SOMA_neutral.npz')), allow_pickle=False) as data:
        key = 't_pose_world__v0.2.0'
        if (data[key + '__joint_names'][1:].tolist() != sk.names
                or not np.array_equal(data[key + '__parent_ids'][1:] - 1, sk.q)
                or not np.allclose(data[key][1:], sk.T, atol=1e-6)):
            raise ValueError('Incompatible SOMA bind axes')
        faces = data['triangles']
    order = _names(text, 'joints')
    transforms = _numbers(text, 'bindTransforms', 16).reshape(-1, 4, 4)
    native = sk.tr(transforms[[order.index(n) for n in sk.names]])
    left, _, right = np.linalg.svd(native[:, :3, :3])
    axes = left @ right
    centers = native[:, :3, 3] * .01
    mesh = text.split('def Mesh', 1)[1]
    points = _numbers(mesh, 'points', 3) * .01
    # The output rig has no separate procedural twist drivers.
    joints = [sk.names.index(n.split('Twist')[0]) for n in _names(mesh, 'skel:joints')]
    indices = np.fromstring(_array(mesh, 'primvars:skel:jointIndices'), sep=',', dtype=int)
    ids = np.asarray(joints)[indices.reshape(len(points), -1)]
    values = np.fromstring(_array(mesh, 'primvars:skel:jointWeights'), sep=',').reshape(ids.shape)
    weights = np.zeros((len(points), len(sk.names)))
    np.add.at(weights, (np.arange(len(points))[:, None], ids), values)
    if (points.shape != (18056, 3) or faces.shape != (36108, 3)
            or weights.min() < 0 or not np.allclose(weights.sum(1), 1, atol=1e-4)):
        raise ValueError('Invalid SOMA skin')
    weights /= weights.sum(1, keepdims=True)
    base = np.zeros_like(points)
    for j in range(len(sk.names)):
        use = weights[:, j] > 0
        base[use] += weights[use, j, None] * (
            (points[use] - centers[j]) @ axes[j] @ sk.T[j].T + sk.B[j])
    for array in (base, weights, faces):
        array.setflags(write=False)
    return base, weights, faces


def _smooth(t):
    t = np.clip(t, 0., 1.)
    return t * t * (3. - 2. * t)


def _hand(base, skin, weights, bind, wrist):
    # Pin the wrist and smoothly fit the hand, excluding internal palm helpers.
    side = np.sign(sk.B[wrist, 0])
    ids = np.flatnonzero((base[:, 0] - sk.B[wrist, 0]) * side > -.06)
    local = base[ids] - sk.B[wrist]
    pins = np.array([(x * side, y, z) for x in (-.06, -.02, 0.)
                     for y in (0., .03, -.03) for z in (0., .035, -.035)])
    digits = [i for i in range(wrist + 1, wrist + 25)
              if not sk.names[i].endswith('1') or 'Thumb' in sk.names[i]]
    source = np.vstack((pins, sk.B[digits] - sk.B[wrist]))
    target = np.vstack((pins, bind[digits] - bind[wrist]))
    fitted = bind[wrist] + local + RBFInterpolator(source, target - source, smoothing=.00028)(local)
    # Keep finger cross sections rigid while allowing changes in segment length.
    for first in range(wrist + 1, wrist + 22, 5):
        influence = weights[ids, first:first + 4].sum(1)
        for i in range(first, first + 3):
            old = sk.B[i + 1] - sk.B[i]
            new = bind[i + 1] - bind[i]
            axis = sk.unit(old)
            cross = np.cross(axis, sk.unit(new))
            rel = base[ids] - sk.B[i]
            t = rel @ axis
            radial = rel - t[:, None] * axis
            turn = np.cross(cross, radial)
            radial += turn + np.cross(cross, turn) / max(1e-8, 1 + axis @ sk.unit(new))
            point = bind[i] + np.outer(t / sk.norm(old), new) + radial
            weight = influence * np.clip((t + .009) / .018, 0, 1)
            if i == first:
                weight *= np.clip(t / .032, 0, 1)
            fitted += (point - fitted) * weight[:, None]
    skin[ids] += np.clip((local[:, 0] * side + .06) / .08, 0, 1)[:, None] * (fitted - skin[ids])


def fit_surface(bind, folder):
    base, original, faces = template(folder)
    anchors = sk.m[[0, 4, 5, 7, 8, 10, 11, 15, 16, 17, 18, 19, 20, 21]]
    delta = bind - sk.B
    loc, shift = list(sk.B[anchors]), list(delta[anchors])
    for j in (0, 4, 5, 7, 8, 15, 16, 17, 18, 19, 20, 21):
        for axis in ((0, 2) if j <= 15 else (1, 2)):
            for sign in (-1, 1):
                loc.append(sk.B[sk.m[j]] + sign * np.eye(3)[axis] * (.095 if j in (0, 15) else .045))
                shift.append(delta[sk.m[j]])
    for j in sk.shoulders:
        loc.append(sk.B[j] * [.4, 1., 1.])
        shift.append(delta[j] * [.4, 1., 1.])
    skin = base + RBFInterpolator(np.array(loc), np.array(shift), smoothing=.0004)(base)
    for wrist in sk.m[[20, 21]]:
        _hand(base, skin, original, bind, wrist)
    # Preserve the native head shape above the collar. Only its rigid pose changes.
    height = base[:, 1]
    collar = _smooth((height - sk.B[sk.neck, 1] + .053) / .098)
    skin += collar[:, None] * (base + delta[sk.neck] - skin)
    weights = original.copy()
    skull = _smooth(weights[:, sk.region[2:]].sum(1) / .72)
    skull = np.maximum(skull, _smooth((height - .548) / .050))
    skull = np.maximum(skull, _smooth((base[:, 2] - .066) / .034) * _smooth((height - .501) / .033))
    keep = np.maximum(weights[:, sk.region].sum(1), _smooth((height - .464) / .070))
    weights[:, sk.region] = 0
    rest = weights.sum(1)
    weights *= np.divide(1 - keep, rest, out=np.zeros_like(rest), where=rest > 1e-12)[:, None]
    weights[:, sk.neck] = keep * (1 - skull)
    weights[:, sk.head] = keep * skull
    if not np.isfinite(skin).all() or not np.allclose(weights.sum(1), 1):
        raise ValueError('Invalid calibrated SOMA surface')
    return skin, csr_matrix(weights), faces


def _matrices(positions, axes):
    out = np.zeros((*positions.shape[:-1], 4, 4), dtype=np.float32)
    out[..., :3, :3] = axes
    out[..., :3, 3] = positions
    out[..., 3, 3] = 1
    return out


def skin_block(skin, weights, bind, pos, rot):
    """World deltas rotate each skin point about its calibrated pivot."""
    shift = pos - sk.apply(rot, bind)
    transforms = np.concatenate((rot, shift[..., None]), axis=-1)
    blend = weights @ transforms.swapaxes(0, 1).reshape(len(bind), -1)
    blend = blend.reshape(len(skin), len(pos), 3, 4)
    points = np.einsum('vtij,vj->tvi', blend[..., :3], skin) + blend[..., 3].swapaxes(0, 1)
    if not np.isfinite(points).all():
        raise ValueError('Invalid SOMA preview frame')
    return np.ascontiguousarray(points, dtype=np.float32)


def write_preview(folder, pose, assets, *, fitted=None, display_pose=None):
    """Stream the existing viewport's Native77 files into an unpublished take."""
    from ..gemx_result import ASSET, MESH, POSE
    bind, basis = pose['bind'], pose['basis']
    if (not np.array_equal(pose['names'], sk.names) or not np.array_equal(pose['parents'], sk.q)
            or not np.allclose(basis, sk.T, atol=1e-8, rtol=0)):
        raise ValueError('Incompatible Native77 rig')
    skin, weights, faces = fit_surface(bind, assets) if fitted is None else fitted
    view = pose if display_pose is None else display_pose
    rest = _matrices(view['bind'], view['basis'])
    pos, rot = pose['positions'], pose['rotations']
    # Skeleton roll is output-only. Always deform the mesh with the raw pose.
    world = _matrices(pos, view['rotations'] @ view['basis'])
    from .motion import display_tails
    ends = display_tails(view['bind'], sk.q).astype(np.float32)
    with (folder / ASSET).open('xb') as stream:
        np.savez(stream, names=pose['names'], parents=sk.q, rest=rest, faces=faces, ends=ends)
    with (folder / POSE).open('xb') as stream:
        np.save(stream, world, allow_pickle=False)
    with (folder / MESH).open('xb') as stream:
        np.lib.format.write_array_header_1_0(stream, dict(
            descr='<f4', fortran_order=False, shape=(len(pos), len(skin), 3)))
        for start in range(0, len(pos), 12):
            block = slice(start, start + 12)
            stream.write(skin_block(skin, weights, bind, pos[block], rot[block]).tobytes())
