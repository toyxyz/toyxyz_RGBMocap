"""Translate SAM 3.1 masks to the app's standard person observations."""

import argparse
import hashlib
import json
import math
import shutil
import sqlite3
import uuid
from contextlib import closing, contextmanager, nullcontext
from itertools import chain
from pathlib import Path

from .compute_policy import GIB
from .people_store import load_people, media_receipt, person_color, safe_child
from .storage import sha256


RETRY_WITH_OFFLOAD = 75


class _FastTrackingOOM(RuntimeError):
    """A fresh offloaded worker may recover the fast attempt."""


def _fast_vram_estimate(count, width, height, bidirectional):
    # Keep conservative routing headroom for tracker history and for the
    # resolution-dependent mask work buffers used during bidirectional runs.
    frame_bytes = 12 * 1024**2
    if bidirectional:
        frame_bytes += 4 * width * height
    return (12 if bidirectional else 11) * GIB + count * frame_bytes


def selected_ids(outputs, points):
    if not points:
        return None
    ids = outputs['out_obj_ids']
    masks = outputs['out_binary_masks']
    selected = set()
    for x, y in points:
        for ident, mask in zip(ids, masks):
            height, width = mask.shape[-2:]
            if bool(mask.reshape(height, width)[int(y * height), int(x * width)]):
                selected.add(int(ident))
                break
        else:
            raise ValueError('A marker did not hit a person matching the prompt. Mark the torso or change the prompt.')
    return selected


def discover(project, prompt, anchor_time, points, emit, *, force_offload=False):
    import cv2
    import torch
    from . import sam31_engine
    from .compute_policy import configure_worker_cpu
    from .memory_mode import announce, available_vram, decide, requested_mode
    from .model_session import set_memory_budget
    from .models import BY_KEY, ready
    from .sam31_runtime import REVISION, SUPPORTED, activate, location

    manifest = json.loads((project / 'project.json').read_text(encoding='utf-8'))
    if manifest.get('pipeline', {}).get('model', 'gvhmr') not in SUPPORTED:
        raise ValueError('SAM 3.1 discovery is available for ExMR, FlowHMR, GVHMR and GEM-X.')
    count, width, height = (manifest.get(key) for key in ('frames', 'width', 'height'))
    if any(type(value) is not int or value < 1 for value in (count, width, height)):
        raise ValueError('SAM 3.1 needs the prepared working video for this motion model.')
    if not 1 <= count <= 1800:
        raise ValueError('Trim SAM 3.1 discovery to 1,800 working frames or fewer.')
    seed = 0
    if points:
        if not manifest['start'] <= anchor_time < manifest['end']:
            raise ValueError('The marked frame is outside the working clip.')
        # A valid source frame can round just beyond the end of the
        # resampled 30 fps clip. Use the nearest frame that actually exists.
        seed = min(count-1, round((anchor_time - manifest['start']) * manifest['fps']))
    weight = BY_KEY['sam31_people']
    if not ready(weight):
        raise ValueError('Prepare the SAM 3.1 checkpoint in Model Manager.')
    folder = location()
    identity = [media_receipt(project), REVISION, weight.expected_sha256, str(torch.__version__),
                sha256(Path(__file__)), sha256(Path(sam31_engine.__file__)),
                sha256(Path(__file__).with_name('person_tracking.py')), prompt, seed, points]
    digest = hashlib.sha256(json.dumps(identity).encode()).hexdigest()
    try:
        cached = load_people(project)
    except (OSError, ValueError, KeyError):
        cached = None
    if cached and cached['fingerprint'] == digest and all(
            (safe_child(project, p['preview']) / 'tracking.npz').is_file() for p in cached['people']):
        emit('people_found', project=str(project), count=len(cached['people']), cached=True)
        return project / 'people.json'

    torch.set_num_threads(configure_worker_cpu('sam31_people'))
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported(including_emulation=False):
        raise RuntimeError('SAM 3.1 requires an NVIDIA CUDA GPU with native bfloat16 support.')
    set_memory_budget(*torch.cuda.mem_get_info())
    cv2.setNumThreads(2)
    activate(folder)
    budget = available_vram()
    estimate = _fast_vram_estimate(count, width, height, 0 < seed < count-1)
    use_offload = force_offload or decide(requested_mode(), budget, estimate) == 'low_memory'
    reason = (f'Available GPU budget {budget/GIB:.2f} GiB; '
              f'fast-path estimate {estimate/GIB:.2f} GiB.')
    if force_offload:
        reason = 'Retrying with CPU tracking state and mask cache after CUDA out of memory.'
    elif use_offload:
        reason += ' Tracking state and mask cache will use CPU RAM.'
    announce('SAM 3.1 person tracking', 'low_memory' if use_offload else 'auto', reason, emit)
    emit('progress', current=0, total=count, message='Loading SAM 3.1')
    try:
        predictor = sam31_engine.predictor(weight.path, folder)
        scope = sam31_engine.offload_tracking(predictor) if use_offload else nullcontext()
        with scope:
            result = _track(project, manifest, predictor, digest, prompt, seed, points, emit)
    except torch.cuda.OutOfMemoryError as error:
        if use_offload:
            raise
        raise _FastTrackingOOM(str(error)) from error
    emit('people_found', project=str(project), count=len(result), cached=False)
    return project / 'people.json'


def _track(project, manifest, predictor, digest, prompt, seed, points, emit):
    import cv2
    import numpy as np
    from .person_tracking import publish_discovery

    count, width, height = (manifest[key] for key in ('frames', 'width', 'height'))
    generation = 'people/' + uuid.uuid4().hex
    output = safe_child(project, generation)
    output.mkdir(parents=True)
    people = {}
    processed = set()
    if count < 12 or (seed and min(seed, count-seed) < 12):
        predictor.model.batched_grounding_batch_size = 1
    with _discard_on_oom(output), closing(sqlite3.connect(output / 'observations.sqlite')) as db:
        db.execute('CREATE TABLE observations(person INTEGER, frame INTEGER, x1 REAL,y1 REAL,x2 REAL,y2 REAL, score REAL, PRIMARY KEY(person,frame))')
        session = predictor.handle_request(dict(type='start_session', resource_path=str(project / 'input.mp4'),
                                                offload_video_to_cpu=True))['session_id']
        try:
            response = predictor.handle_request(dict(type='add_prompt', session_id=session,
                                                     frame_index=seed, text=prompt))
            chosen = selected_ids(response['outputs'], points)
            anchor = response if seed and seed == count-1 else None
            del response
            if seed == 0:
                directions = ('forward',)
            elif seed == count-1:
                directions = ('backward',)
            else:
                directions = ('forward', 'backward')
            for direction in directions:
                # The pinned detector uses this untrimmed forward span to
                # bound its last batch, even if propagation clips it itself.
                span = count-seed if direction == 'forward' else count
                # Full propagation only visits each frame once: the reverse
                # pass starts before the seed. We keep observations in SQLite.
                requests = predictor.handle_stream_request(dict(type='propagate_in_video', session_id=session,
                    start_frame_index=seed, max_frame_num_to_track=span, propagation_direction=direction,
                    evict_cached_frame_outputs=True))
                if anchor is not None:
                    # A reverse pass starts one frame before the seed.
                    requests = chain((anchor,), requests)
                for record in requests:
                    frame = record['frame_index']
                    if frame in processed:
                        continue
                    processed.add(frame)
                    masks = record['outputs']
                    for ident, score, box in zip(masks['out_obj_ids'], masks['out_probs'], masks['out_boxes_xywh']):
                        ident = int(ident)
                        if chosen is not None and ident not in chosen:
                            continue
                        x, y, w, h = map(float, box)
                        score = float(score)
                        if not all(map(math.isfinite, (x, y, w, h, score))):
                            continue
                        x1, x2 = np.clip([x, x + w], 0, 1) * width
                        y1, y2 = np.clip([y, y + h], 0, 1) * height
                        if x2 - x1 < 2 or y2 - y1 < 2:
                            continue
                        db.execute('INSERT INTO observations VALUES(?,?,?,?,?,?,?)',
                                   (ident, frame, float(x1), float(y1), float(x2), float(y2), score))
                        entry = people.setdefault(ident, dict(id=ident, name='', color=person_color(ident + 1),
                            checked=chosen is not None, first=frame, last=frame+1, observations=0,
                            preview=f'{generation}/person_{ident + 1:04d}', takes=[]))
                        entry['first'] = min(entry['first'], frame)
                        entry['last'] = max(entry['last'], frame+1)
                        entry['observations'] += 1
                        quality = score * (x2-x1) * (y2-y1)
                        if '_sample' not in entry or quality > entry['_thumbnail_quality']:
                            entry['_thumbnail_quality'] = quality
                            entry['_sample'] = (frame, int(x1), int(y1), int(x2), int(y2))
                    if len(processed) % 15 == 0 or len(processed) == count:
                        emit('progress', current=len(processed), total=count,
                             message=f'SAM 3.1 tracking: {len(people)} people')
        finally:
            predictor.handle_request(dict(type='close_session', session_id=session))
        if len(processed) != count or min(processed, default=-1) != 0 or max(processed, default=-1) != count-1:
            raise RuntimeError('SAM 3.1 did not process the expected frame range.')
        capture = cv2.VideoCapture(str(project / 'input.mp4'))
        try:
            for entry in people.values():
                target = safe_child(project, entry['preview'])
                target.mkdir()
                frame, x1, y1, x2, y2 = entry.pop('_sample')
                capture.set(cv2.CAP_PROP_POS_FRAMES, frame)
                ok, image = capture.read()
                if ok:
                    crop = image[y1:y2, x1:x2]
                    scale = min(96 / crop.shape[1], 144 / crop.shape[0])
                    thumb = cv2.resize(crop, (max(1, round(crop.shape[1]*scale)), max(1, round(crop.shape[0]*scale))))
                    success, encoded = cv2.imencode('.png', thumb)
                    if success:
                        (target / 'thumbnail.png').write_bytes(encoded.tobytes())
        finally:
            capture.release()
        db.commit()
        entries = dict(sorted(people.items(), key=lambda row: (-row[1]['observations'], row[0])))
        result = publish_discovery(project, manifest, db, entries, generation, digest, 'SAM 3.1')
    return result


@contextmanager
def _discard_on_oom(output):
    import torch

    try:
        yield
    except torch.cuda.OutOfMemoryError:
        # This attempt has not committed People results. Remove its own
        # generation after closing SQLite, leaving the active result available.
        shutil.rmtree(output, ignore_errors=True)
        raise



def main(arguments, emit, *, force_offload=False):
    parser = argparse.ArgumentParser()
    parser.add_argument('--project', required=True, type=Path)
    parser.add_argument('--sam31-options', required=True)
    args = parser.parse_args(arguments)
    stage = 'sam31_people'
    try:
        from time import monotonic
        started = monotonic()
        request = json.loads(args.sam31_options)
        prompt = request['prompt'].strip() or 'person'
        points, anchor = request['points'], request['time']
        if len(prompt) > 256 or len(points) > 16 or not math.isfinite(anchor) or any(
                not 0 <= x < 1 or not 0 <= y < 1 for x, y in points):
            raise ValueError('Invalid SAM 3.1 prompt or markers.')
        output = discover(args.project, prompt, anchor, points, emit, force_offload=force_offload)
        emit('complete', stage=stage, output=str(output), elapsed=monotonic()-started)
        return 0
    except _FastTrackingOOM as error:
        emit('info', message=f'SAM 3.1 CUDA out of memory in fast tracking. {error}')
        return RETRY_WITH_OFFLOAD
    except Exception as error:
        import traceback
        traceback.print_exc()
        message = str(error)
        if 'out of memory' in message.lower():
            message += ' Trim to a shorter clip or close other GPU applications and try again.'
        emit('failed', stage=stage, message=message)
        return 1
