"""Share one original-pixel camera across the visible intervals of a group job."""
import shutil
import numpy as np

from . import session
from ..people_store import root_for, safe_child, load_people
from ..storage import atomic_json, sha256


def prepare(project, state, flow, key, work, estimate):
    root = root_for(project, state)
    scene = session.read(root/'project.json')
    start, end = state['person_frames']
    if (not 0 <= start < end <= scene['frames'] or end-start != state['frames']
            or any(scene[k] != state[k] for k in ('width','height','fps'))
            or abs(scene['start'] + start/scene['fps'] - state['start']) > .5/scene['fps']):
        raise ValueError('Actor timing does not match the shared clip.')
    identity = dict(video=sha256(root/'input.mp4'), options=flow, frames=scene['frames'])
    if flow['camera_interval'] == -1:
        return
    shared = session.folder(root, key)
    camera = shared/'flow_camera.npz'
    if not shared.exists():
        scratch = work/'scene'
        scratch.mkdir()
        shutil.copyfile(root/'input.mp4', scratch/'input.mp4')
        if sha256(scratch/'input.mp4') != identity['video']:
            raise ValueError('Group video changed during camera estimation.')
        scene['flow_options'] = flow
        scene['manual_lens'] = flow.get('manual_lens')
        atomic_json(scratch/'project.json', scene)
        _, details = estimate(scratch, scene)
        shared.mkdir(parents=True, exist_ok=False)
        shutil.copyfile(scratch/'flow_camera.npz', camera)
        atomic_json(shared/'scene.json', dict(identity=identity, details=details, digest=sha256(camera)))
    record = session.read(shared/'scene.json')
    if record['identity'] != identity or sha256(camera) != record['digest']:
        raise ValueError('Shared camera changed while processing actors.')
    with np.load(camera, allow_pickle=False) as archive:
        rt = archive['camera_RT_yup']
        if rt.shape != (scene['frames'],4,4):
            raise ValueError('Incomplete shared camera.')
        # Each SAM job consumes its own interval. WV heading and translation
        # origin always refer to frame zero of the full shot.
        state['_shared_camera'] = dict(record['details'], first=rt[0].tolist(),
                                        shot=record['digest'], frame=start)
        np.savez(work/'input'/'camera-slice.npz', camera_RT_yup=rt[start:end],
                 K=archive['K'][start:end], camera_sampling_interval=record['details']['interval'])


def median_height(project, source_info, fallback):
    """One vote per actor. Ignore unrelated, missing and stale take generations."""
    state = session.read(project/'project.json')
    if not state.get('people_root'):
        return fallback, []
    root = root_for(project, state)
    shot = (source_info.get('camera_details') or {}).get('shot')
    samples = {}
    paths = [root/'people.json']
    for person in load_people(root)['people']:
        for take in person.get('takes', []):
            actor = safe_child(root, take['project'])
            try:
                info = session.saved(actor)
                if not info:
                    continue
                source, folder, pair = session.resolve(actor, info)
                record = session.read(source/'receipt.json')
                if (record['camera'] != source_info['camera'] or
                        (record.get('camera_details') or {}).get('shot') != shot):
                    continue
                height = float(record['camera_height']) + pair.get('floor_shift', 0.)
                if np.isfinite(height):
                    samples.setdefault(person['id'], []).append(height)
                    paths.extend([session.folder(actor)/'current.json', source/'receipt.json', folder/'comparison.json'])
            except (OSError, ValueError, KeyError, TypeError):
                continue
    if not samples:
        return fallback, paths
    return float(np.median([np.median(x) for x in samples.values()])), paths
