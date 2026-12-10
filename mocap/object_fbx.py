"""Export the committed viewport mesh and poses of a tracked object."""

import os
from pathlib import Path
import time

from .result_artifacts import file_stat


def destination_stamp(path):
    try:
        return file_stat(path)
    except FileNotFoundError:
        return None


def payload(row, track, alignment):
    import numpy as np
    from scipy.spatial.transform import Rotation
    from .object_tracks import pose_at
    from .object_view import geometry

    available = np.flatnonzero(track['valid'])
    if not len(available):
        raise ValueError('This object has no tracked frames to export.')
    # Internal gaps were filled by the display track. Hold its edge poses where
    # the viewport hides the object because FBX visibility is not portable.
    frames = np.maximum(0, np.searchsorted(available, np.arange(len(track['valid'])), side='right')-1)
    poses = [pose_at(track, int(i), row['offset'], alignment) for i in available]
    centers, rotations, sizes = map(np.asarray, zip(*poses))
    quaternions = Rotation.from_matrix(rotations).as_quat()
    vertices, mesh = geometry(row['kind'])
    return dict(name=row['name'], kind=row['kind'], fps=float(row['fps']),
                vertices=(vertices*sizes[0]).tolist(), faces=mesh['faces'].tolist(),
                position=centers[frames].tolist(), rotation=quaternions[frames].tolist())


def run(request, emit):
    from .blend_support import build, cleanup, partial, read
    from .storage import atomic_json

    request = Path(request)
    data = read(request)
    target = Path(data['target'])
    if target.suffix.lower() != '.fbx' or not target.parent.is_dir() or target.is_dir():
        raise ValueError('Choose an FBX file in an existing folder.')
    if destination_stamp(target) != data['target_stamp']:
        raise ValueError('The destination changed. Choose the export file again.')
    work = partial(target, request)
    work.mkdir()
    try:
        (work/'.rgbmocap-owner').write_text(request.stem, encoding='utf-8')
    except OSError:
        (work/'.rgbmocap-owner').unlink(missing_ok=True)
        work.rmdir()
        raise
    try:
        atomic_json(work/'object.json', data['object'])
        build(work, 'object_fbx_scene.py', emit, 'object_fbx')
        output = work/'object.fbx'
        if not output.is_file() or not output.stat().st_size:
            raise RuntimeError('Blender did not write the object FBX.')
        if destination_stamp(target) != data['target_stamp']:
            raise ValueError('The destination changed during export. The existing file was kept.')
        os.replace(output, target)
    finally:
        cleanup(work, request)
    return target


def main(emit):
    import argparse
    import sys
    import traceback

    parser = argparse.ArgumentParser()
    parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args(sys.argv[2:])
    started = time.monotonic()
    try:
        target = run(args.output, emit)
    except (OSError, ValueError, KeyError, TypeError, RuntimeError) as error:
        traceback.print_exc()
        emit('failed', stage='object_fbx', message=str(error))
        return 1
    finally:
        args.output.unlink(missing_ok=True)
    emit('complete', stage='object_fbx', files=1, elapsed=time.monotonic()-started, output=str(target))
    return 0
