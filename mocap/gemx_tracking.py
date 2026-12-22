"""Bridge one selected SAM 3.1 track into the pinned native GEM-X worker."""

from contextlib import contextmanager
from types import SimpleNamespace

from .gemx_result import FPS, manifest
from .people_store import load_people, safe_child
from .storage import sha256


def resolve_track(root, ref, video, start, end, interpolation):
    """Pin the actor and the exact clip used for discovery before inference."""
    from .project_workspace import child

    if not isinstance(ref, dict) or not isinstance(ref.get('project'), str):
        raise ValueError('Invalid SAM 3.1 selection.')
    folder = child(root, ref['project'], 'gemx')
    state = manifest(folder)
    if (state.get('pipeline', {}).get('model') != 'gemx' or state.get('fps') != FPS
            or abs(state['start'] - start) > 1e-6
            or min(abs(state['end'] - end), abs(start + state['frames']/FPS - end)) > 1e-5
            or state.get('interpolation', '') != interpolation
            or state.get('source_sha256') != sha256(video)):
        raise ValueError('Video, trim or interpolation changed. Run Find person again.')
    clip = safe_child(folder, 'input.mp4')
    if state.get('gemx_discovery'):
        group = load_people(folder)
        if not group or group.get('method') != 'SAM 3.1' or group['fingerprint'] != ref.get('fingerprint'):
            raise ValueError('SAM 3.1 tracking changed. Run Find person again.')
        person = next((p for p in group['people'] if p['id'] == ref.get('person')), None)
        if person is None:
            raise ValueError('Choose a tracked person for GEM-X.')
        boxes = safe_child(folder, person['preview'] + '/tracking.npz')
        origin = dict(method='SAM 3.1', person=person['id'], fingerprint=group['fingerprint'])
    else:
        origin = state.get('gemx_tracking', {})
        boxes = safe_child(folder, 'gemx_face_boxes.npz')
        if (origin.get('method') != 'SAM 3.1' or type(origin.get('person')) is not int
                or origin.get('boxes_sha256') != sha256(boxes)
                or origin.get('clip_sha256') != sha256(clip)):
            raise ValueError('Saved SAM 3.1 tracking is unavailable. Run Find person again.')
    return clip, boxes, state, origin


def actor_boxes(path, length, width, height):
    import numpy as np
    from zipfile import ZipFile, is_zipfile
    if not is_zipfile(path):
        raise ValueError('Invalid SAM 3.1 track. Run Find person again.')
    with ZipFile(path) as archive:
        if not {'boxes.npy', 'observed.npy'} <= set(archive.namelist()):
            raise ValueError('Incomplete SAM 3.1 track. Run Find person again.')
        if sum(i.file_size for i in archive.infolist()) > 256 * 1024:
            raise ValueError('Unexpected SAM 3.1 track size.')
    with np.load(path, allow_pickle=False) as data:
        boxes, seen = data['boxes'], data['observed']
    if (boxes.shape != (length, 4) or seen.shape != (length,) or seen.dtype != np.bool_
            or boxes.dtype.kind != 'f'):
        raise ValueError('SAM 3.1 track does not match the working video.')
    indices = np.flatnonzero(seen)
    valid = boxes[seen]
    if (len(indices) < 3 or not np.isfinite(valid).all() or (valid[:, :2] < 0).any()
            or (valid[:, 2:] > [width, height]).any() or (valid[:, 2:] <= valid[:, :2]).any()):
        raise ValueError('Invalid SAM 3.1 person boxes. Run Find person again.')
    # Follow the People workflow gap limit. Never follow another actor through a long absence.
    if np.diff(np.r_[-1, indices, length]).max() > FPS // 2 + 1:
        raise ValueError('Selected person is missing for over 0.5 s. Trim to a continuous shot and run Find person again.')
    return boxes.astype(np.float32), seen


@contextmanager
def selected_actor(body_video, track):
    """The pinned worker has no external track argument. Override only its detector
    boundary for this call in the single-job process, including CUDA retries."""
    if track is None:
        yield
        return
    import numpy as np
    from gem.common.detectors.tracks import _interpolate_gaps, smooth_boxes, square_crops

    boxes, observed = track
    boxes = boxes.copy()
    _interpolate_gaps(boxes, np.where(observed, 1, -1), 1)

    def use_actor(frames, detector, *, bbox_enlarge=1.2, **kwargs):
        if len(frames) != len(boxes):
            raise ValueError('Unexpected GEM-X frame count for SAM 3.1.')
        return SimpleNamespace(boxes_xyxy=boxes, observed_primary=observed,
                               boxes_xys=square_crops(smooth_boxes(boxes), bbox_enlarge))

    original = body_video.YOLOXONNX, body_video.detect_track
    try:
        body_video.YOLOXONNX = lambda *args, **kwargs: None
        body_video.detect_track = use_actor
        yield
    finally:
        body_video.YOLOXONNX, body_video.detect_track = original
