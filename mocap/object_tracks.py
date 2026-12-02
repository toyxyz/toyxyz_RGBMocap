"""Project-local rigid object tracks, sampled on the source video clock."""

import json
from pathlib import Path
from uuid import UUID, uuid4
from zipfile import BadZipFile, ZipFile

import numpy as np
from scipy.spatial.transform import Rotation, Slerp

from .storage import atomic_json


MAX_FRAMES = 1800
SIDES = ('Left', 'Right')
POSE_POINT_COUNTS = {'Sphere': (1, 5), 'Rod': (2, 8), 'Box': (3, 8)}


def pose_points_ready(kind, points):
    minimum, maximum = POSE_POINT_COUNTS[kind]
    if not minimum <= len(points) <= maximum:
        return False
    xy = np.asarray(points, dtype=float)
    if xy.shape != (len(points), 2) or not ((xy >= 0) & (xy < 1)).all():
        return False
    if len(np.unique(xy, axis=0)) != len(points):
        return False
    if kind == 'Box':
        spread = np.linalg.svd(xy - xy.mean(axis=0), compute_uv=False)
        return bool(spread[1] > spread[0] * .025)
    return True


def identity_offset():
    return dict(position=[0., 0., 0.], rotation=[0., 0., 0., 1.], scale=[1., 1., 1.])


def read_objects(root):
    index = root / 'objects' / 'index.json'
    if not index.exists():
        return []
    if index.stat().st_size > 4 * 1024 ** 2:
        raise ValueError('Object index is too large.')
    data = json.loads(index.read_text(encoding='utf-8'))
    if data['version'] != 1 or not isinstance(data['objects'], list):
        raise ValueError('Unsupported object tracks.')
    seen = set()
    for row in data['objects']:
        offset = row['offset']
        if (not isinstance(row['id'], str) or row['id'] in seen or not isinstance(row['name'], str)
                or row['kind'] not in POSE_POINT_COUNTS or not isinstance(row['visible'], bool)
                or not np.isfinite(row['start']) or not np.isfinite(row['fps']) or row['fps'] <= 0
                or any(np.asarray(offset[key]).shape != (count,) or not np.isfinite(offset[key]).all()
                       for key, count in (('position', 3), ('rotation', 4), ('scale', 3)))
                or min(offset['scale']) <= 0 or not np.isclose(np.linalg.norm(offset['rotation']), 1, atol=1e-4)):
            raise ValueError('Invalid saved object settings.')
        seen.add(row['id'])
    return data['objects']


def write_objects(root, objects):
    atomic_json(root / 'objects' / 'index.json', dict(version=1, objects=objects))


def track_folder(root, ident):
    if UUID(hex=ident).hex != ident:
        raise ValueError('Invalid object identity.')
    folder = root / 'objects' / ident
    if not folder.resolve().is_relative_to(root.resolve()):
        raise ValueError('Invalid object data path.')
    return folder


def load_track(folder):
    path = folder / 'track.npz'
    if path.stat().st_size > 1024 ** 2:
        raise ValueError('Object track is too large.')
    keys = ('position', 'rotation', 'valid', 'size')
    try:
        with ZipFile(path) as archive:
            if sum(archive.getinfo(key+'.npy').file_size for key in keys) > 1024 ** 2:
                raise ValueError('Unpacked object track is too large.')
    except BadZipFile as error:
        raise ValueError('Invalid object track archive.') from error
    with np.load(path, allow_pickle=False) as archive:
        result = {key: archive[key] for key in keys}
    count = len(result['valid'])
    if (not 1 <= count <= MAX_FRAMES or result['valid'].shape != (count,)
            or result['position'].shape != (count, 3) or result['rotation'].shape != (count, 4)
            or result['size'].shape != (3,) or not all(np.isfinite(a).all() for a in result.values())
            or (result['size'] <= 0).any() or not np.allclose(np.linalg.norm(result['rotation'], axis=1), 1, atol=1e-4)):
        raise ValueError('Invalid object transform results.')
    return result


def load_object_camera(folder, count):
    path = folder/'camera.npz'
    try:
        with ZipFile(path) as archive:
            if sum(entry.file_size for entry in archive.infolist()) > 1024**2:
                raise ValueError('Object camera track is too large.')
        with np.load(path, allow_pickle=False) as data:
            matrices, k = data['world_to_camera'], data['K']
    except BadZipFile as error:
        raise ValueError('Invalid object camera archive.') from error
    if (matrices.shape != (count,4,4) or k.shape != (3,3) or not np.isfinite(matrices).all()
            or not np.isfinite(k).all() or min(k[0,0], k[1,1]) <= 0
            or not np.allclose(k[2], [0.,0.,1.]) or not np.allclose(matrices[:,3], [0.,0.,0.,1.])):
        raise ValueError('Invalid object camera matrices.')
    from .camera_tracks import valid_rotations
    valid_rotations(matrices[:,:3,:3])
    return matrices, k


def commit_track(root, staging, meta):
    track = load_track(staging)
    names = ['track.npz', 'masks.npz']
    if 'camera_stamp' in meta:
        load_object_camera(staging, len(track['valid']))
        names.append('camera.npz')
    objects = read_objects(root)
    ident = uuid4().hex
    folder = track_folder(root, ident)
    folder.mkdir(parents=True)
    # Copy the complete track before the index makes it visible.
    import shutil
    try:
        for name in names:
            shutil.copyfile(staging / name, folder / name)
        kind = meta['kind']
        number = len(objects) + 1
        used_names = {row['name'] for row in objects}
        while f'{kind} {number}' in used_names:
            number += 1
        label = f'{kind} {number}'
        row = {**meta, 'id': ident, 'name': label, 'visible': True, 'offset': identity_offset()}
        write_objects(root, [*objects, row])
    except BaseException:
        for name in names:
            (folder / name).unlink(missing_ok=True)
        folder.rmdir()
        raise
    return row


def remove_track(root, ident):
    """Remove the index entry before cleaning up generated files."""
    objects = read_objects(root)
    remaining = [row for row in objects if row['id'] != ident]
    if len(remaining) == len(objects):
        raise ValueError('The object is no longer in this project.')
    write_objects(root, remaining)
    try:
        folder = track_folder(root, ident)
        if folder.resolve() != root.resolve() / 'objects' / ident:
            return 'The object files were kept because their folder redirects elsewhere.'
        for name in ('track.npz', 'masks.npz', 'camera.npz'):
            (folder / name).unlink(missing_ok=True)
        if folder.is_dir() and not any(folder.iterdir()):
            folder.rmdir()
    except (OSError, ValueError) as error:
        return f'Could not clean up the object files. {error}'
    return None


def interpolate_object_gaps(track):
    """Fill internal gaps for display and export without modifying observations."""
    valid = np.asarray(track['valid'], dtype=bool)
    observed = np.flatnonzero(valid)
    if len(observed) < 2:
        return track
    first, last = observed[0], observed[-1]
    missing = np.flatnonzero(~valid[first:last+1]) + first
    if not len(missing):
        return track

    position = np.array(track['position'], dtype=float, copy=True)
    position[missing] = np.column_stack([np.interp(missing, observed, axis[observed]) for axis in position.T])
    rotation = np.array(track['rotation'], dtype=float, copy=True)
    rotation[missing] = Slerp(observed, Rotation.from_quat(rotation[observed]))(missing).as_quat()
    available = valid.copy()
    available[missing] = True
    return dict(track, position=position, rotation=rotation, valid=available)


def frame_at(row, track, seconds):
    frame = int(np.floor((seconds - row['start']) * row['fps'] + 1e-6))
    return frame if 0 <= frame < len(track['valid']) and track['valid'][frame] else None


def pose_at(track, frame, offset, alignment=None):
    parent = Rotation.from_quat(track['rotation'][frame]).as_matrix()
    center = track['position'][frame] + parent @ np.asarray(offset['position'])
    axis = parent @ Rotation.from_quat(offset['rotation']).as_matrix()
    if alignment is not None:
        center = alignment[:3, :3] @ center + alignment[:3, 3]
        axis = alignment[:3, :3] @ axis
    return center, axis, track['size'] * np.asarray(offset['scale'])


def surface_point(kind, pose, hand):
    center, axis, size = pose
    local = (hand - center) @ axis
    half = size / 2
    if kind == 'Sphere':
        # The affine image of a sphere. Keep the marker on the displayed
        # ellipsoid even after applying nonuniform scale.
        length = np.linalg.norm(local / half)
        point = local / length if length > 1e-8 else np.array([half[0], 0., 0.])
    elif kind == 'Rod':
        radial = local[[0, 2]] / half[[0, 2]]
        length = np.linalg.norm(radial)
        point = local.copy()
        point[1] = np.clip(local[1], -half[1], half[1])
        if length >= 1:
            point[[0, 2]] /= length
        elif abs(local[1]) < half[1]:
            side = local.copy()
            side[[0, 2]] = local[[0, 2]] / length if length > 1e-8 else [min(half[0], half[2]), 0.]
            if length <= 1e-8 and half[2] < half[0]:
                side[[0, 2]] = [0., half[2]]
            point[1] = np.copysign(half[1], local[1])
            if np.linalg.norm(side - local) < abs(point[1] - local[1]):
                point = side
    else:
        point = np.clip(local, -half, half)
        if np.all(np.abs(local) <= half):
            k = int(np.argmin(half - np.abs(local)))
            point[k] = half[k] if local[k] >= 0 else -half[k]
    return center + axis @ point


def contact_candidates(row, track, hands, alignment):
    """Suggest half-open intervals independently for each hand."""
    near = np.zeros((len(track['valid']), 2), dtype=bool)
    previous = None
    for index, good in enumerate(track['valid']):
        if not good or not np.isfinite(hands[index]).all():
            previous = None
            continue
        pose = pose_at(track, index, row['offset'], alignment)
        relative = (hands[index] - pose[0]) @ pose[1]
        slow = True if previous is None else np.linalg.norm(relative - previous, axis=1) * row['fps'] < .85
        near[index] = (np.linalg.norm([surface_point(row['kind'], pose, hand) - hand for hand in hands[index]], axis=1) < .12) & slow
        previous = relative
    minimum = max(2, round(.08 * row['fps']))
    return [[(int(first), int(end)) for first, end in np.flatnonzero(np.diff(np.r_[False, flags, False])).reshape(-1, 2)
             if end - first >= minimum] for flags in near.T]
