"""Optional ARKit morph data for the character's existing GPU skinning pass."""
from pathlib import Path
from zipfile import BadZipFile, ZipFile

import numpy as np

from .blender_face import face_track
from .file_paths import io_path


FILE = 'preview-face.npz'
MAX_BYTES = 48 * 1024**2
MAX_MORPHS = 72


def coordinates(block, count):
    result = np.empty((count, 3), dtype=np.float32)
    block.data.foreach_get('co', result.ravel())
    return result


def group_weights(mesh, index):
    return np.fromiter(
        (next((g.weight for g in vertex.groups if g.group == index), 0.) for vertex in mesh.vertices),
        dtype=np.float32, count=len(mesh.vertices),
    )


def write_preview(path, objects, axes, weights_path, frames, *, pmx=False):
    names, weights, match_name = face_track(objects, weights_path, frames, pmx=pmx)
    if len(names) > MAX_MORPHS:
        raise ValueError('The character has too many mapped face morphs for the preview.')
    channels = {match_name(name): i for i, name in enumerate(names)}
    vertex_count = sum(len(obj.data.vertices) for obj in objects)
    budget = MAX_BYTES - weights.nbytes - (vertex_count + 1) * 4 - 4096
    indices, entries = [], []
    matched = set()
    start = 0
    for obj in objects:
        mesh = obj.data
        count = len(mesh.vertices)
        shapes = mesh.shape_keys
        if shapes is not None and shapes.use_relative:
            groups = {}
            to_world = np.asarray(obj.matrix_world, dtype=np.float32)[:3, :3].T @ axes
            for block in shapes.key_blocks[1:]:
                channel = channels.get(match_name(block.name))
                if channel is None:
                    continue
                delta = coordinates(block, count) - coordinates(block.relative_key, count)
                group = obj.vertex_groups.get(block.vertex_group) if block.vertex_group else None
                if group is not None:
                    if group.index not in groups:
                        groups[group.index] = group_weights(mesh, group.index)
                    delta *= groups[group.index][:, None]
                used = np.flatnonzero(np.any(np.abs(delta) > 1e-8, axis=1))
                if not len(used):
                    continue
                budget -= len(used) * 16
                if budget < 0:
                    raise ValueError('Face shape keys exceed the character preview size limit.')
                packed = np.empty((len(used), 4), dtype=np.float32)
                packed[:, :3] = delta[used] @ to_world
                packed[:, 3] = channel
                if not np.isfinite(packed).all():
                    raise ValueError('Face shape keys contain invalid vertex deltas.')
                indices.append(used + start)
                entries.append(packed)
                matched.add(channel)
        start += count
    if not entries:
        return 0
    # Store only nonzero deltas, grouped by vertex. The GPU traverses each row
    # before skinning with only the morph weights uploaded each frame.
    vertices = np.concatenate(indices)
    offsets = np.empty(vertex_count + 1, dtype=np.uint32)
    offsets[0] = 0
    np.cumsum(np.bincount(vertices, minlength=vertex_count), out=offsets[1:])
    deltas = np.concatenate(entries)[np.argsort(vertices, kind='stable')]
    np.savez(io_path(path), face_offsets=offsets, face_deltas=deltas,
             face_weights=np.clip(weights, 0., 1.))
    return len(matched)


def read_preview(folder, vertices, frames):
    path = Path(io_path(folder / FILE))
    try:
        if path.stat().st_size > MAX_BYTES:
            return {}
        with ZipFile(path) as archive:
            if sum(item.file_size for item in archive.infolist()) > MAX_BYTES:
                return {}
        with np.load(path, allow_pickle=False) as archive:
            face = {name: archive[name] for name in ('face_offsets', 'face_deltas', 'face_weights')}
    except (OSError, BadZipFile, ValueError, KeyError, EOFError):
        return {}
    # NumPy returns raw bytes for ZIP entries without an NPY header.
    if not all(isinstance(value, np.ndarray) for value in face.values()):
        return {}
    offsets, deltas, weights = face['face_offsets'], face['face_deltas'], face['face_weights']
    if (offsets.shape != (vertices + 1,) or offsets.dtype != np.uint32
            or deltas.ndim != 2 or deltas.shape[1] != 4 or deltas.dtype != np.float32
            or weights.ndim != 2 or weights.shape[0] != frames or not 1 <= weights.shape[1] <= MAX_MORPHS
            or weights.dtype != np.float32 or not np.isfinite(weights).all()
            or np.any((weights < 0.) | (weights > 1.))
            or not np.isfinite(deltas).all() or offsets[0] != 0 or offsets[-1] != len(deltas)
            or np.any(offsets[1:] < offsets[:-1])):
        return {}
    channels = deltas[:, 3]
    if np.any((channels < 0) | (channels >= weights.shape[1]) | (channels != np.floor(channels))):
        return {}
    return face
