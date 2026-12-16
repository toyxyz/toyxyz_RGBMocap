"""Numerical FlowHMR to SOMA-X binding. All world positions are in meters."""
import warnings
import numpy as np
from scipy.spatial.transform import Rotation

from . import skeleton as sk
from .morph import revised, settings
from .prior import assemble
from ..source_bvh import continuous_angles, write_channels


def convert(rot6d, shapes, pelvis_world, *, rotation=None, offset=None):
    r, shape, pelvis = (np.asarray(x, dtype=np.float64) for x in (rot6d, shapes, pelvis_world))
    if r.ndim != 3 or r.shape[1:] != (52, 6) or not len(r):
        raise ValueError('Expected a non-empty sequence of 52 six-dimensional rotations')
    if shape.shape != (1, 16) or pelvis.shape != (len(r), 3):
        raise ValueError('Invalid clip shape or pelvis dimensions')
    basis = np.eye(3) if rotation is None else np.asarray(rotation, dtype=float)
    delta = np.zeros(3) if offset is None else np.asarray(offset, dtype=float)
    if not all(np.isfinite(x).all() for x in (r, shape, pelvis, basis, delta)):
        raise ValueError('Non-finite FlowHMR input')
    if (basis.shape != (3, 3) or delta.shape != (3,) or
            not np.allclose(basis.T @ basis, np.eye(3), atol=1e-7) or np.linalg.det(basis) < 0):
        raise ValueError('Invalid rigid placement')
    g = sk.world(r)
    if not np.allclose(sk.tr(g) @ g, np.eye(3), atol=1e-7):
        raise ValueError('Degenerate FlowHMR rotation')
    g = basis @ g
    root = pelvis @ basis.T + delta
    clip = {'shapes': shape}
    vectors = revised(assemble(None, clip), clip, settings)
    bind, positions, rotations = sk.build(vectors, g, root)
    if not all(np.isfinite(v).all() for v in (bind, positions, rotations)):
        raise ValueError('Non-finite SOMA pose')
    if not np.allclose(rotations[:, sk.m], g, atol=1e-8, rtol=0):
        raise ValueError('SOMA rotation mapping failed')
    parents = sk.q[1:]
    rigid = sk.apply(rotations[:, parents], bind[1:] - bind[parents])
    if not np.allclose(positions[:, 1:] - positions[:, parents], rigid, atol=1e-7, rtol=0):
        raise ValueError('Non-rigid SOMA pose')
    return dict(names=np.asarray(sk.names), parents=sk.q.copy(), mapping=sk.m.copy(),
                bind=bind, basis=sk.T.copy(), positions=positions, rotations=rotations)


def display_tails(bind, parents):
    """Short terminal markers for display only, without extra pose channels."""
    tails = np.zeros_like(bind)
    leaves = np.setdiff1d(np.arange(len(bind)), parents)
    tails[leaves] = .4 * (bind[leaves] - bind[parents[leaves]])
    return tails


def export_bvh(path, pose, fps):
    """Generic Y-up BVH with world rotation deltas relative to the calibrated rest."""
    if not np.isfinite(fps) or fps <= 0:
        raise ValueError('Invalid frame rate')
    parents, bind = pose['parents'], pose['bind']
    world = pose['rotations']
    local = world.copy()
    local[:, 1:] = sk.tr(world[:, parents[1:]]) @ world[:, 1:]
    ends = display_tails(bind, parents)
    orders = ['ZXY'] * len(bind)
    angles = np.empty(local.shape[:2] + (3,))
    with warnings.catch_warnings():
        warnings.filterwarnings('ignore', message='Gimbal lock detected')
        for j in range(len(bind)):
            if 'alignment' in pose:
                orders[j] = _stable_order(local[:, j], bind, parents, ends, j)
            angles[:, j] = continuous_angles(Rotation.from_matrix(local[:, j]).as_euler(orders[j]))
    roots = pose['positions'][:, 0] - bind[0]
    write_channels(path, pose['names'].tolist(), parents, bind, ends, roots,
                   np.degrees(angles), orders, fps, exclusive=True)


def _stable_order(local, bind, parents, ends, j):
    """Maximise the smallest Euler margin in BVH and Blender native axes."""
    from ..bone_overlay import reference_frame
    kids = np.flatnonzero(parents == j)
    delta = bind[kids].mean(0) - bind[j] if len(kids) else ends[j]
    if np.linalg.norm(delta) <= .001:
        delta = delta + [0., .1, 0.]
    d = reference_frame(delta)
    native = d.T @ local @ d
    # For intrinsic ABC, |sin(B)| = |R[A,C]|. Blender uses extrinsic abc.
    # Minimise the largest such value without decomposing six times.
    orders = ('ZXY', 'XYZ', 'XZY', 'YXZ', 'YZX', 'ZYX')

    def proximity(order):
        a, c = 'XYZ'.index(order[0]), 'XYZ'.index(order[2])
        return max(abs(local[:, a, c]).max(), abs(native[:, c, a]).max())

    return min(orders, key=proximity)
