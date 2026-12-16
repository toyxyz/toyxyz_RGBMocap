"""Rest-relative knee and elbow alignment from SOMA-X skin only.

The raw world deltas drive skinning. The adjusted deltas are for skeleton
display and export. All four limb tips keep their inferred world frames.
"""
import numpy as np

from ..mixamo_rig import align
from ..source_animation import temporal_halo
from ..surface_roll import ACTIVE, LIMBS, confidence_solve, paired, smooth
from . import skeleton as sk
from .surface import skin_block, template

VERSION = 'soma-surface-v3'
BODY = sk.m[:22]
MOVING = BODY[ACTIVE]


def _directions(k):
    # Straight reference shafts and signed lateral axes for the paired solver.
    shaft = ([0., -1., 0.] if k < 2 else [1. if k == 2 else -1., 0., 0.])
    front = np.array([0., 0., 1.])
    return np.array(shaft), front, np.cross(shaft, front)


def patches(assets):
    """Pick four compact patches per cross section on the pinned SOMA T pose."""
    points, weights, _ = template(assets)
    groups = []
    for proximal in (False, True):
        for k, (_, upper, middle, _) in enumerate(LIMBS):
            u, j = BODY[[upper, middle]]
            shaft, front, side = _directions(k)
            length = np.linalg.norm(sk.B[j] - sk.B[u])
            center = sk.B[j] - (.33 if proximal else 0.) * length * shaft
            distance = points - center
            axial = distance @ shaft
            radial = sk.unit(distance - axial[:, None] * shaft)
            eligible = (weights[:, u] + weights[:, j] > .9) & (abs(axial) < .19 * length)
            ring = []
            for d in (front, -front, side, -side):
                cosine = radial @ d
                candidates = np.flatnonzero(eligible & (cosine > .65))
                if len(candidates) < 5:
                    raise ValueError('Missing SOMA limb surface patch')
                cost = (axial[candidates] / (.15 * length)) ** 2 + 2 * (1 - cosine[candidates])
                ring.append(candidates[np.argsort(cost, kind='stable')[:5]])
            groups.append(ring)
    return np.asarray(groups)


def samples(pose, fitted, ids):
    """Evaluate only the patch vertices, including when no preview is baked."""
    skin, weights, _ = fitted
    flat = ids.ravel()
    rest = skin[flat]
    subset = weights[flat]
    pos, rot = pose['positions'], pose['rotations']
    result = np.empty((len(pos), 8, 4, 3))
    for start in range(0, len(pos), 128):
        chunk = slice(start, start + 128)
        # Only direction differences are used. Remove translation before the
        # float32 skin pass to keep precision on long trajectories.
        relative = pos[chunk] - pos[chunk, :1]
        xyz = skin_block(rest, subset, pose['bind'], relative, rot[chunk])
        result[chunk] = xyz.reshape(-1, *ids.shape, 3).mean(axis=-2, dtype=float)
    return skin[ids].astype(np.float32).mean(axis=-2, dtype=float), result


def _frames(bind, points, rotations, evidence, fps):
    # The near -Y direction of a shin makes an arbitrary zero-roll reference
    # ill-conditioned. Express each pair in a straight frame before fitting.
    straight = bind.copy()
    basis = np.broadcast_to(np.eye(3), (len(bind), 3, 3)).copy()
    for k, (_, u, j, e) in enumerate(LIMBS):
        shaft = _directions(k)[0]
        for a, b in ((u, j), (j, e)):
            straight[b] = straight[a] + shaft
            basis[a] = align(shaft, bind[b] - bind[a])
    base = rotations @ basis
    target = confidence_solve(points, base, straight, evidence, fps)[0]
    return paired(points, target, straight, fps, base)[0]


def _bend_pole(upper, lower, axis, pole):
    # Near extension the surface fixes the sign. In a clear bend the line
    # from the effector axis to the actual joint reconstructs the original IK plane.
    bend = np.degrees(np.arctan2(sk.norm(np.cross(upper, lower)), (upper * lower).sum(-1)))
    offset = upper - axis * (upper * axis).sum(-1, keepdims=True)
    desired = sk.unit(offset)
    agreement = (desired * pole).sum(-1)
    weight = smooth(bend, 20, 45) * (1 - smooth(bend, 155, 175))
    weight *= smooth(agreement, -.2, .25) * smooth(sk.norm(offset), .01, .05)
    return sk.unit(pole + weight[:, None] * (desired - pole))


def _poles(points, frames):
    """Signed IK pole directions, including at exact extension."""
    poles = []
    for k, (_, u, j, e) in enumerate(LIMBS):
        upper = sk.unit(points[:, j] - points[:, u])
        shaft = points[:, e] - points[:, u]
        axis = np.where(sk.norm(shaft)[:, None] > 1e-6, sk.unit(shaft), upper)
        lateral = frames[:, u] @ _directions(k)[2]
        normal = -lateral if k < 2 else lateral
        # Transport the signed pole to the effector line by the shortest swing.
        # This stays defined at extension, where cross(upper, lower) vanishes.
        pole = np.cross(upper, normal)
        cross = np.cross(upper, axis)
        dot = np.sum(upper * axis, axis=-1, keepdims=True)
        step = np.cross(cross, pole)
        moved = pole + step + np.cross(cross, step) / np.maximum(1 + dot, 1e-8)
        moved = np.where(1 + dot < 1e-7, pole, moved)
        pole = sk.unit(moved - axis * np.sum(moved * axis, axis=-1, keepdims=True))
        lower = sk.unit(points[:, e] - points[:, j])
        poles.append(_bend_pole(upper, lower, axis, pole))
    return np.stack(poles, axis=1)


def aligned(pose, fitted, assets, fps, *, chunk_size=512):
    if not np.isfinite(fps) or not 1 <= fps <= 240:
        raise ValueError('Invalid SOMA animation frame rate')
    bind = pose['bind'][BODY]
    points = pose['positions'][:, BODY]
    source = pose['rotations'][:, BODY]
    rest_ep, ep = samples(pose, fitted, patches(assets))
    identity = np.broadcast_to(np.eye(3), (1, len(bind), 3, 3))
    neutral = _frames(bind, bind[None], identity, rest_ep[None], fps)[0]
    if chunk_size < 1 or not len(points):
        raise ValueError('Invalid alignment batch')
    halo = temporal_halo(fps)
    rotations = pose['rotations'].copy()
    poles = np.empty((len(points), 4, 3))
    for first in range(0, len(points), chunk_size):
        stop = min(first + chunk_size, len(points))
        start = max(0, first - halo)
        part = slice(start, stop + halo)
        core = slice(first - start, stop - start)
        frames = _frames(bind, points[part], source[part], ep[part], fps)[core]
        rotations[first:stop, MOVING] = frames[:, ACTIVE] @ sk.tr(neutral[ACTIVE])
        poles[first:stop] = _poles(points[first:stop], frames)
    parents = sk.q[1:]
    delta = sk.apply(rotations[:, parents], pose['bind'][1:] - pose['bind'][parents])
    if (not np.allclose(delta, pose['positions'][:, 1:] - pose['positions'][:, parents], atol=1e-7, rtol=0)
            or not np.allclose(sk.norm(poles), 1, atol=1e-7)
            or not np.allclose(sk.tr(rotations) @ rotations, np.eye(3), atol=1e-7, rtol=0)):
        raise ValueError('Invalid SOMA surface alignment')
    # Deltas alone lose the surface's neutral roll. Retain the mapping
    # from straight display shafts into the anatomical bind for every output.
    alignment = np.broadcast_to(np.eye(3), pose['basis'].shape).copy()
    alignment[MOVING] = neutral[ACTIVE]
    return dict(pose, rotations=rotations, alignment=alignment), poles
