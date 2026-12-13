"""Attach a tracked object to a body part during its contact intervals (experimental, off by default).

Lanes follow the contact timeline: 0 L foot, 1 R foot, 2 L hand, 3 R hand. During an interval the object
keeps the pose it has relative to that body part (the median over the interval's tracked frames), so it
moves rigidly with the hand or foot, also through frames where tracking lost it. The pose blends in and out
at the interval edges. Where two parts hold the object at once, their poses are averaged.
"""

import numpy as np
from scipy.spatial.transform import Rotation, Slerp

LANES = ('L Foot', 'R Foot', 'L Hand', 'R Hand')
BLEND_SECONDS = .1


def unit(v):
    norm = np.linalg.norm(v)
    return v / norm if norm > 1e-8 else None


def frame(origin, forward, across):
    """Rigid frame with Y along forward and X along across (made orthogonal), or None."""
    y = unit(forward)
    if y is None:
        return None
    x = unit(across - y * float(across @ y))
    if x is None:
        return None
    result = np.eye(4)
    result[:3, :3] = np.column_stack((x, y, np.cross(x, y)))
    result[:3, 3] = origin
    return result


def palm_points(points):
    """Palm centres of both hands; the wrist pushed forward when the skeleton has no fingers."""
    wrist = points[[20, 21]]
    if len(points) >= 52:
        roots = points[np.arange(22, 52, 3)].reshape(2, 5, 3)
        if np.isfinite(roots).all():
            return (wrist + roots.mean(axis=1)) * .5
    forward = wrist - points[[18, 19]]
    return wrist + .055 * forward / np.maximum(1e-6, np.linalg.norm(forward, axis=1, keepdims=True))


def contact_points(points):
    """(4, 3) contact point per lane: the base of the toes and the palm centres."""
    return np.concatenate((points[[10, 11]], palm_points(points)))


def orthonormal(matrix):
    u, _, vt = np.linalg.svd(matrix)
    turn = u @ vt
    return turn if np.linalg.det(turn) > 0 else None


def part_frames(points, rotations=None):
    """(4, 4, 4) frame per lane; NaN rotation where the skeleton cannot orient the part.

    With global joint rotations, the foot (base of the toes) and wrist joints orient the parts. Otherwise feet use
    Y from ankle to the base of the toes and X across the knee-ankle plane, and hands with fingers Y from the wrist
    to the middle finger and X from the little finger to the index finger."""
    points = np.asarray(points, float)
    result = np.full((4, 4, 4), np.nan)
    origins = contact_points(points)
    if rotations is not None and len(rotations) >= 22 and np.isfinite(rotations[[10, 11, 20, 21]]).all():
        for lane, joint in enumerate((10, 11, 20, 21)):
            turn = orthonormal(np.asarray(rotations[joint], float))
            if turn is not None:
                result[lane, :3, :3] = turn
        for lane in range(4):
            result[lane, :3, 3] = origins[lane]
            result[lane, 3] = (0., 0., 0., 1.)
        return result
    for lane, (knee, ankle, toe) in enumerate(((4, 7, 10), (5, 8, 11))):
        made = frame(origins[lane], points[toe] - points[ankle], np.cross(points[ankle] - points[knee], points[toe] - points[ankle]))
        if made is not None:
            result[lane] = made
    if len(points) >= 52:
        for side, first in enumerate((22, 37)):
            index, middle, little = points[first], points[first + 3], points[first + 6]
            made = frame(origins[2 + side], middle - points[20 + side], index - little)
            if made is not None:
                result[2 + side] = made
    for lane in range(4):
        result[lane, :3, 3] = origins[lane]
        result[lane, 3] = (0., 0., 0., 1.)
    return result


def lane_pose(track, frames, first, end):
    """Attached positions and rotations over [first, end), or None without a tracked frame on the part."""
    span = np.arange(first, end)
    valid = np.asarray(track['valid'], bool)[span]
    origin = frames[span, :3, 3]
    reachable = np.isfinite(origin).all(axis=1)
    known = valid & reachable
    if not known.any():
        return None
    positions = np.asarray(track['position'], float)[span]
    rotations = Rotation.from_quat(np.asarray(track['rotation'], float)[span[valid]] if valid.any() else [[0, 0, 0, 1]])
    oriented = np.isfinite(frames[span, :3, :3]).all(axis=(1, 2))
    if (oriented | ~reachable).all():
        parts = frames[span, :3, :3]
        local = np.einsum('fji,fj->fi', parts[known], positions[known] - origin[known])
        held = Rotation.from_matrix(parts[known]).inv() * Rotation.from_quat(np.asarray(track['rotation'], float)[span[known]])
        offset, turn = np.median(local, axis=0), held.mean()
        attached = np.full((len(span), 3), np.nan)
        attached[reachable] = origin[reachable] + np.einsum('fij,j->fi', parts[reachable], offset)
        quats = np.full((len(span), 4), np.nan)
        quats[reachable] = (Rotation.from_matrix(parts[reachable]) * turn).as_quat()
        return attached, quats, reachable
    # Without an orientation for the part the object keeps its own rotation and a fixed offset.
    offset = np.median(positions[known] - origin[known], axis=0)
    attached = np.full((len(span), 3), np.nan)
    attached[reachable] = origin[reachable] + offset
    if valid.any():
        times = np.flatnonzero(valid)
        own = Slerp(times, rotations)(np.clip(np.arange(len(span)), times[0], times[-1])).as_quat() if len(times) > 1 \
            else np.repeat(rotations.as_quat(), len(span), axis=0)
    else:
        own = np.repeat([[0., 0., 0., 1.]], len(span), axis=0)
    quats = np.where(reachable[:, None], own, np.nan)
    return attached, quats, reachable


def weights(length, fps, blend=BLEND_SECONDS):
    ramp = max(1, min(round(blend * fps), length // 3))
    w = np.ones(length)
    rise = np.arange(1, ramp + 1) / (ramp + 1)
    w[:ramp] = np.minimum(w[:ramp], rise)
    w[length - ramp:] = np.minimum(w[length - ramp:], rise[::-1])
    return w


def attach_track(track, frames, intervals, fps):
    """Track with the object attached to each lane's part during its intervals.

    frames: (n, 4, 4, 4) lane frames in the track's space (NaN where the person is missing).
    intervals: four lists of half-open (first, end) frame intervals, one per lane."""
    count = len(track['valid'])
    held = [[] for _ in range(count)]
    for lane, ranges in enumerate(intervals):
        for first, end in ranges:
            first, end = max(0, int(first)), min(count, int(end))
            if end - first < 1:
                continue
            pose = lane_pose(track, frames[:, lane], first, end)
            if pose is None:
                continue
            attached, quats, reachable = pose
            w = weights(end - first, fps)
            for j in np.flatnonzero(reachable):
                held[first + j].append((w[j], attached[j], quats[j]))
    if not any(held):
        return track
    position = np.array(track['position'], float, copy=True)
    rotation = np.array(track['rotation'], float, copy=True)
    valid = np.array(track['valid'], bool, copy=True)
    for index, entries in enumerate(held):
        if not entries:
            continue
        w = max(entry[0] for entry in entries)
        target = np.mean([entry[1] for entry in entries], axis=0)
        turn = Rotation.from_quat([entry[2] for entry in entries]).mean()
        if not valid[index]:
            w = 1.  # tracking lost the object while it was held
        current = Rotation.from_quat(rotation[index] if valid[index] else turn.as_quat())
        blend = Slerp([0., 1.], Rotation.concatenate((current, turn)))([w])[0]
        position[index] = (1 - w) * position[index] + w * target if valid[index] else target
        rotation[index] = blend.as_quat()
        valid[index] = True
    return dict(track, position=position, rotation=rotation, valid=valid)


def track_space(frames, alignment):
    """Map world-space lane frames into the object's tracking space (the inverse of its alignment)."""
    if alignment is None:
        return frames
    turn, shift = np.asarray(alignment)[:3, :3], np.asarray(alignment)[:3, 3]
    result = frames.copy()
    result[..., :3, 3] = (frames[..., :3, 3] - shift) @ turn
    result[..., :3, :3] = np.einsum('ji,...jk->...ik', turn, frames[..., :3, :3])
    return result
