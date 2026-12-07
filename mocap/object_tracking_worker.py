"""Separate CUDA worker for the two optional object tracking stages."""

import argparse
import json
import os
from pathlib import Path
import sys

import numpy as np

from .object_tracks import MAX_FRAMES, pose_points_ready
from .paths import MODELS, ROOT


def runtime_root():
    return Path(os.environ.get('RGB_MOCAP_TRACK_RUNTIME', ROOT)).resolve()


def mose3_assets():
    source = Path(os.environ.get('RGB_MOCAP_MOSE3_SOURCE', ROOT / 'third_party' / 'MoSE3')).resolve()
    weights = Path(os.environ.get('RGB_MOCAP_MOSE3_WEIGHTS', MODELS / 'mose3')).resolve()
    if not (source / 'mose3' / 'models' / 'mose3.py').is_file():
        raise ValueError(f'MoSE3 source is missing at {source}. Close RGB MoCap and run '
                         f'{"Setup_MoSE3.cmd" if os.name == "nt" else "./Setup_MoSE3.sh"}, '
                         'or check RGB_MOCAP_MOSE3_SOURCE if you use a custom source folder.')
    if not all((weights / name).is_file() for name in ('model.safetensors', 'config.json')):
        raise ValueError('MoSE3 files are missing. Open FlowHMR > Model Manager and download the optional MoSE3 model.')
    return source, weights


def read_masks(folder):
    with np.load(folder / 'masks.npz', allow_pickle=False) as data:
        height, width = map(int, data['shape'])
        packed = data['packed']
    if (not 0 < height <= 560 or not 0 < width <= 560 or packed.ndim != 2
            or not 1 <= len(packed) <= MAX_FRAMES or packed.shape[1] != (height * width + 7) // 8):
        raise ValueError('Invalid object mask results.')
    return packed, height, width


def mask_at(packed, height, width, frame):
    return np.unpackbits(packed[frame], count=height * width).reshape(height, width)


def mask_accepts_points(mask, include, exclude):
    h, w = mask.shape[-2:]
    image = mask.reshape(h, w)
    return (all(image[int(y*h), int(x*w)] for x, y in include)
            and not any(image[int(y*h), int(x*w)] for x, y in exclude))


def sam_masks(request, folder, emit):
    import cv2
    import torch
    from .sam31_engine import offload_tracking, predictor
    from .sam31_runtime import activate, location

    count = request['frames']
    anchors = sorted((int(k), value) for k, value in request['points'].items())
    exclusions = request.get('negative_points', {})
    unseeded = {int(key) for key, points in exclusions.items() if points} - {frame for frame, points in anchors if points}
    if unseeded:
        raise ValueError(f'Add an include point or region on frame {min(unseeded)+1} to use its red points.')
    weights = runtime_root() / 'models/sam31/sam3.1_multiplex_fp16.safetensors'
    if not weights.is_file():
        weights = MODELS / 'sam31/sam3.1_multiplex_fp16.safetensors'
    overlay = location(runtime_root())
    activate(overlay)
    emit('status', message='Loading SAM 3.1…')
    engine = predictor(weights, overlay)
    # Corrective clicks and short clips are sensitive to the inference schedule.
    # Preserve the SAM engine's configured grounding batch size.
    factor = min(1., 560 / max(request['width'], request['height']))
    height, width = (max(1, round(request[key] * factor)) for key in ('height', 'width'))
    packed = np.zeros((count, (height * width + 7) // 8), np.uint8)
    done = set()

    def receive(frame, outputs, chosen):
        for ident, mask in zip(outputs['out_obj_ids'], outputs['out_binary_masks']):
            if int(ident) == chosen:
                image = np.asarray(mask, dtype=np.uint8).reshape(mask.shape[-2:])
                small = cv2.resize(image, (width, height), interpolation=cv2.INTER_NEAREST)
                packed[frame] = np.packbits(small.reshape(-1))
                break
        done.add(frame)
        if len(done) % 5 == 0 or len(done) == count:
            emit('progress', current=len(done), total=count, message='Tracking SAM 3.1 masks')

    with torch.inference_mode(), offload_tracking(engine):
        for index, (seed, points) in enumerate(anchors):
            left = (anchors[index - 1][0] + seed) // 2 + 1 if index else 0
            right = (anchors[index + 1][0] + seed) // 2 + 1 if index + 1 < len(anchors) else count
            session = engine.handle_request(dict(type='start_session', resource_path=request['video'],
                                                 offload_video_to_cpu=True))['session_id']
            try:
                prompt = dict(type='add_prompt', session_id=session, frame_index=seed)
                negative = exclusions.get(str(seed), [])
                point_prompt = dict(prompt, points=[*points, *negative],
                                    point_labels=[1]*len(points) + [0]*len(negative), obj_id=1)
                response = engine.handle_request(point_prompt)
                outputs = response['outputs']
                chosen = 1
                hint = request.get('hint')
                region = request.get('regions', {}).get(str(seed))
                valid_point_mask = any(int(ident) == 1 and mask.any()
                                       and (not negative or mask_accepts_points(mask, points, negative))
                                       for ident, mask in zip(outputs['out_obj_ids'], outputs['out_binary_masks']))
                if not valid_point_mask or hint or region:
                    # Grounding can improve propagation from a valid point mask.
                    # It must still respect the include and exclude points.
                    xs, ys = zip(*points)
                    shorter = min(request['width'], request['height'])
                    dx, dy = (.11 * shorter / request[key] for key in ('width', 'height'))
                    x1, y1 = max(0., min(xs)-dx), max(0., min(ys)-dy)
                    x2, y2 = min(1., max(xs)+dx), min(1., max(ys)+dy)
                    box = [region or [x1, y1, x2-x1, y2-y1]]
                    captions = {'Sphere': ('ball', 'sphere'),
                                'Rod': ('baseball bat', 'rod', 'stick'),
                                'Box': ('box', 'rectangular block', 'wooden block')}[request['kind']]
                    if hint:
                        captions = (hint, *captions)
                    chosen = None
                    for caption in captions:
                        engine.handle_request(dict(type='reset_session', session_id=session))
                        outputs = engine.handle_request(dict(prompt, text=caption, bounding_boxes=box,
                                                             bounding_box_labels=[1]))['outputs']
                        candidates = []
                        for ident, mask in zip(outputs['out_obj_ids'], outputs['out_binary_masks']):
                            if mask_accepts_points(mask, points, negative):
                                candidates.append((mask.sum(), int(ident)))
                        if candidates:
                            _, chosen = min(candidates)
                            break
                    if chosen is None:
                        if valid_point_mask and negative:
                            # All grounded candidates violate the clicks. Restore
                            # the valid point session before propagating.
                            engine.handle_request(dict(type='reset_session', session_id=session))
                            outputs = engine.handle_request(point_prompt)['outputs']
                            chosen = 1
                        elif negative:
                            raise ValueError(f'SAM 3.1 could not separate the include and exclude points on frame {seed+1}.')
                        else:
                            continue
                receive(seed, outputs, chosen)
                for direction, needed in (('forward', right > seed + 1), ('backward', left < seed)):
                    if not needed:
                        continue
                    stream = engine.handle_stream_request(dict(type='propagate_in_video', session_id=session,
                        start_frame_index=seed, max_frame_num_to_track=count - seed if direction == 'forward' else count,
                        propagation_direction=direction, evict_cached_frame_outputs=True))
                    try:
                        for record in stream:
                            frame = record['frame_index']
                            if (direction == 'forward' and frame >= right) or (direction == 'backward' and frame < left):
                                break
                            if left <= frame < right and frame != seed:
                                receive(frame, record['outputs'], chosen)
                    finally:
                        stream.close()
            finally:
                engine.handle_request(dict(type='close_session', session_id=session))
    if not packed.any():
        raise ValueError('SAM 3.1 found no object. Click a clearer frame, add a description, or Shift-drag around the target.')
    np.savez_compressed(folder / 'masks.npz', packed=packed, shape=[height, width])


def seed_pixels(mask):
    from scipy.spatial.distance import cdist
    y, x = np.nonzero(mask)
    if len(x) < 8:
        return None
    candidates = np.column_stack((x, y))
    # Spread correspondences over the mask instead of letting a textured corner
    # dominate the fit. A very small mask may supply fewer distinct points.
    bounds = np.percentile(candidates, [12, 88], axis=0)
    gx, gy = (np.linspace(a, b, 5) for a, b in zip(*bounds))
    targets = np.stack(np.meshgrid(gx, gy), axis=-1).reshape(-1, 2)
    return np.unique(candidates[cdist(targets, candidates, 'sqeuclidean').argmin(axis=1)], axis=0)


def snap_to_mask(mask, point):
    height, width = mask.shape
    x, y = np.minimum(np.array(point) * [width, height], [width-1e-6, height-1e-6]).astype(int)
    margin = max(2, round(max(height, width) * .008))
    left, top = max(0, x-margin), max(0, y-margin)
    yy, xx = np.nonzero(mask[top:y+margin+1, left:x+margin+1])
    if not len(xx):
        return None
    distances = (left+xx-x)**2 + (top+yy-y)**2
    nearest = np.argmin(distances)
    if distances[nearest] > margin**2:
        return None
    return [(left+xx[nearest]+.5)/width, (top+yy[nearest]+.5)/height]


def rod_outline(mask):
    y, x = np.nonzero(mask)
    if len(x) < 8:
        return None
    pixels = np.column_stack((x, y)) + .5
    center = pixels.mean(axis=0)
    _, axes = np.linalg.eigh(np.cov(pixels.T))
    length, thickness = (np.percentile((pixels - center) @ axis, [2, 98]) for axis in axes.T[::-1])
    diameter = max(1., np.ptp(thickness))
    if np.ptp(length) < max(6., diameter * 1.45):
        return None
    return center + length[:, None] * axes[:, 1], diameter


def query_pixels(kind, mask, manual=None):
    height, width = mask.shape
    if manual is None and kind != 'Rod':
        return seed_pixels(mask)
    if manual is None:
        outline = rod_outline(mask)
        if outline is None:
            return None
        targets = np.linspace(*outline[0], 15) / [width, height]
    elif kind == 'Rod':
        # Keep grip and tip first, and track the intervening visible material
        # so a briefly hidden endpoint does not invalidate the entire rod.
        targets = np.vstack((manual, np.linspace(manual[0], manual[1], 15)[1:-1]))
    else:
        targets = manual
    points = []
    for index, target in enumerate(targets):
        snapped = snap_to_mask(mask, target)
        if snapped is not None:
            pixel = tuple((np.array(snapped) * [width, height]).astype(int))
            if pixel not in points:
                points.append(pixel)
        if manual is not None and kind == 'Rod' and index < 2 and len(points) != index+1:
            # Both labeled ends must survive resizing to the MoSE3 grid.
            return None
    minimum = {'Sphere': 1, 'Rod': 2, 'Box': 3}[kind]
    return np.asarray(points) if len(points) >= minimum else None


def tracking_windows(count, span, manual):
    starts = list(range(0, max(1, count-span+1), span-8))
    if starts[-1] + span < count:
        starts.append(count-span)
    windows = [(start, None) for start in starts]
    for frame in manual:
        start = min(max(0, frame-span//2), max(0, count-span))
        windows.append((start, frame))
    return sorted(windows, key=lambda item: item[0])


def rod_pose(mask, xy, points, good, scale, k, native_size, directed):
    outline = rod_outline(mask)
    if outline is None or good.sum() < 2:
        return None
    ends, diameter = outline
    direction = ends[1] - ends[0]
    labeled = directed and good[:2].all() and np.linalg.norm(xy[1]-xy[0]) > 3
    if labeled and direction @ (xy[1]-xy[0]) < 0:
        ends = ends[::-1]
        direction = -direction
    distance = (xy[good]-ends[0]) @ direction / (direction @ direction)
    depths = points[good, 2] * scale
    depth = float(np.median(depths))
    # Accept longitudinal depth differences only when samples support both ends.
    left, right = distance < .37, distance > .63
    end_depths = np.full(2, depth)
    if left.any() and right.any():
        end_depths = np.clip([np.median(depths[left]), np.median(depths[right])], .82*depth, 1.18*depth)
    image_size = np.asarray(mask.shape[::-1])
    rays = np.linalg.solve(k, np.column_stack((ends * native_size / image_size, np.ones(2))).T).T
    a, b = rays * end_depths[:, None]
    diameter *= depth * np.mean(native_size / image_size / k.diagonal()[:2])
    return (a+b)*.5, b-a, diameter, labeled


def rod_axes(directions, directed, valid):
    from scipy.spatial.transform import Rotation

    axes = np.repeat(np.eye(3)[None], len(valid), axis=0)
    anchor = next((i for i in np.flatnonzero(valid) if directed[i]), np.flatnonzero(valid)[0])
    for frames in (range(anchor, len(valid)), range(anchor, -1, -1)):
        basis = np.eye(3)
        for frame in frames:
            if not valid[frame]:
                continue
            up = directions[frame] / np.linalg.norm(directions[frame])
            previous = basis[:, 1]
            if not directed[frame] and up @ previous < 0:
                up = -up
            cross = np.cross(previous, up)
            length = np.linalg.norm(cross)
            if length > 1e-8:
                basis = Rotation.from_rotvec(cross * (np.arctan2(length, previous @ up)/length)).as_matrix() @ basis
            elif previous @ up < 0:
                basis = basis @ np.diag([1., -1., -1.])
            axes[frame] = basis
    return axes


def rigid_rotation(reference, current):
    a = reference - reference.mean(axis=0)
    b = current - current.mean(axis=0)
    left, singular, right = np.linalg.svd(a.T @ b)
    if singular[1] < max(1e-10, singular[0] * .005):
        return None
    sign = np.linalg.det(right.T @ left.T)
    return right.T @ np.diag([1., 1., sign]) @ left.T


def mask_plane(mask, image_size, intrinsic):
    """Frame the mask in the image plane, preserving an upright-ish local X axis."""
    y, x = np.where(mask)
    if len(x) < 8:
        return np.eye(3), None
    cloud = np.column_stack((x, y)) * image_size / np.asarray(mask.shape[::-1]) / intrinsic.diagonal()[:2]
    _, axes = np.linalg.eigh(np.cov(cloud.T))
    axis = max(axes.T, key=lambda a: abs(a[0])).copy()
    if axis[0] < 0:
        axis *= -1
    rotation = np.array([[axis[0], -axis[1], 0.], [axis[1], axis[0], 0.], [0., 0., 1.]])
    return rotation, np.ptp(cloud @ rotation[:2, :2], axis=0)


def metric_scale(hands_body, point_map, intrinsics, image_size, previous):
    body = hands_body[np.isfinite(hands_body).all(axis=1) & (hands_body[:, 2] > .1)]
    xy = (body / body[:, 2, None]) @ intrinsics.T
    height, width = point_map.shape[:2]
    xy = np.rint(xy[:, :2] * np.array([width, height]) / image_size - .5).astype(int)
    inside = ((xy >= 0) & (xy < [width, height])).all(axis=1)
    x, y = xy[inside].T
    depth = point_map[y, x, 2]
    use = np.isfinite(depth) & (depth > 1e-6)
    ratios = body[inside, 2][use] / depth[use]
    if len(ratios) < 4:
        return previous
    center = np.median(ratios)
    keep = np.abs(ratios / center - 1) < .24
    return float(np.median(ratios[keep])) if keep.sum() >= 4 else previous


def windows_attention(q, k, v, half_dtypes):
    """The upstream checkout requests Flash-only for BF16. Windows wheels vary."""
    import math
    import torch
    from torch.nn.attention import SDPBackend, sdpa_kernel
    from torch.nn.functional import scaled_dot_product_attention

    params = torch.backends.cuda.SDPAParams(q, k, v, None, 0., False, False)
    backends = []
    for supported, backend in ((torch.backends.cuda.can_use_flash_attention, SDPBackend.FLASH_ATTENTION),
                               (torch.backends.cuda.can_use_efficient_attention, SDPBackend.EFFICIENT_ATTENTION),
                               (torch.backends.cuda.can_use_cudnn_attention, SDPBackend.CUDNN_ATTENTION)):
        if supported(params):
            backends.append(backend)
    if backends:
        with sdpa_kernel(backends):
            return scaled_dot_product_attention(q, k, v)
    # Keep all keys and values in each softmax, while bounding the temporary
    # score matrix. This also handles unaligned input sizes and older cards.
    step = max(1, 12_000_000 // (math.prod(q.shape[:-2]) * k.shape[-2]))
    with sdpa_kernel(SDPBackend.MATH):
        return torch.cat([scaled_dot_product_attention(chunk, k, v) for chunk in q.split(step, dim=-2)], dim=-2)


def track_objects(request, folder, emit):
    import cv2
    import torch
    from scipy.spatial.transform import Rotation

    source, weights = mose3_assets()
    sys.path.insert(0, str(source))
    from mose3.models.mose3 import MoSE3
    if os.name == 'nt':
        from mose3.models.layers import attention
        attention._sdpa = windows_attention

    packed, mh, mw = read_masks(folder)
    count = len(packed)
    if count != request['frames']:
        raise ValueError('The mask preview belongs to a different clip.')
    kind = request['kind']
    manual = {int(frame): np.asarray(points, dtype=float) for frame, points in request.get('mose_points', {}).items()}
    if any(not 0 <= frame < count or not pose_points_ready(kind, points)
           for frame, points in manual.items()):
        raise ValueError('Finish marking MoSE3 points on each frame before starting 3D tracking.')
    if 'mose_points' in request and not manual:
        raise ValueError('Mark MoSE3 points on the SAM mask before starting 3D tracking.')
    emit('status', message='Loading MoSE3…')
    dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else None
    model = MoSE3.from_pretrained(str(weights), strict=True).eval()
    model._rigidity_head = lambda *args: None
    del model.rigid_decoder, model.rigid_head
    if dtype is not None:
        for part in (model.base.encoder, model.base.decoder, model.tracking_blocks, model.base.camera_decoder,
                     model.base.point_decoder, model.base.conf_decoder, model.track_decoder):
            part.to(dtype=dtype)
    model.cuda()
    width, height = request['width'], request['height']
    native_size = np.asarray([width, height], dtype=float)
    ratio = min(1, 448 / max(width, height))
    iw, ih = (max(14, round(n * ratio / 14) * 14) for n in (width, height))
    image_center = .5 * np.array([iw, ih])
    half_diagonal = .5 * np.hypot(iw, ih)
    mask_margin = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (13, 13))
    k = np.asarray(request['K'], dtype=float)
    camera = np.asarray(request['camera_to_world'], dtype=float)
    moving = camera.ndim == 3
    c2w = camera if moving else np.broadcast_to(camera, (count, 4, 4))
    body = np.load(folder / 'body.npy', allow_pickle=False)
    camera_positions = np.asarray(request.get('camera_displacement', []), dtype=float)
    calibration = []
    if moving:
        from .object_camera_motion import camera_scale_sample, displacement_scale, stabilize_rigid_depth, static_matches
        if c2w.shape != (count, 4, 4) or camera_positions.shape != (count, 3):
            raise ValueError('The moving camera path does not match the object clip.')
        fit_translation = np.max(np.linalg.norm(camera_positions-camera_positions[0], axis=1)) > 1.e-5
        small_k = np.diag([iw/width, ih/height, 1.]) @ k
    positions = np.zeros((count, 3), dtype=np.float32)
    axes = np.repeat(np.eye(3)[None], count, axis=0)
    pixel_sizes = np.zeros((count, 2), dtype=float)
    valid = np.zeros(count, dtype=bool)
    rod_directions = np.zeros((count, 3))
    rod_directed = np.zeros(count, dtype=bool)
    manual_fit = np.zeros(count, dtype=bool)
    cache = {}
    span = 32 if kind == 'Sphere' else 19
    windows = tracking_windows(count, span, manual)
    capture = cv2.VideoCapture(request['video'])
    scale = None
    reference_frame = request['reference'] if request['reference'] is not None else 0
    have_reference_axis = False

    try:
        cursor = 0
        for run, (start, anchor) in enumerate(windows):
            end = min(count, start + span)
            cache = {frame: img for frame, img in cache.items() if frame >= start}
            while cursor < end:
                ok, image = capture.read()
                if not ok:
                    raise ValueError(f'Could not decode working frame {cursor + 1}.')
                image = cv2.resize(image, (iw, ih), interpolation=cv2.INTER_AREA)
                cache[cursor] = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
                cursor += 1
            masks = [cv2.resize(mask_at(packed, mh, mw, j), (iw, ih), interpolation=cv2.INTER_NEAREST)
                     for j in range(start, end)]
            middle = min(len(masks) - 1, len(masks) // 2)
            queries = sorted(range(len(masks)), key=lambda j: (not np.isfinite(body[start+j]).all(), abs(j-middle)))
            if anchor is None:
                query, seeds = next(((j, p) for j in queries if (p := query_pixels(kind, masks[j])) is not None),
                                    (None, None))
            else:
                query = anchor-start
                seeds = query_pixels(kind, masks[query], manual[anchor])
                if seeds is None:
                    raise ValueError(f'MoSE3 points are too close or outside the mask at frame {anchor+1}.')
            if seeds is not None:
                x, y = seeds.T
                tensor = torch.from_numpy(np.stack([cache[j] for j in range(start, end)])).to('cuda')
                tensor = tensor.permute(0, 3, 1, 2).float().div_(255.).unsqueeze(0)
                with torch.inference_mode(), torch.autocast('cuda', dtype=dtype, enabled=dtype is not None):
                    output = model(tensor, query_frame_idx=query)
                    samples = output['tracks_local'][0][:, y, x].float().cpu().numpy()
                    pixels = output['tracks_pix_norm'][0][:, y, x].float().cpu().numpy()
                    visibility = output['visibility_logits'][0][:, y, x].float().cpu().numpy()
                    point_map = output['point_map'][0, query].float().cpu().numpy()
                    del output, tensor
                scale = metric_scale(body[start+query], point_map, k, native_size, scale)
                if scale is not None:
                    if moving and fit_translation:
                        source_frame = start+query
                        for target in (start, end-1):
                            if abs(source_frame-target) < 4:
                                continue
                            matches = static_matches(cache[source_frame], cache[target], masks[query], masks[target-start],
                                                     body[source_frame], body[target], small_k)
                            if matches is not None:
                                px, py = np.rint(matches[0]).astype(int).T
                                sample = camera_scale_sample(matches, point_map[py,px,2]*scale, c2w[source_frame],
                                                             c2w[target], camera_positions[target]-camera_positions[source_frame],
                                                             small_k)
                                if sample is not None:
                                    calibration.append(sample)
                    local_axes = {}
                    centers, sizes, rods = {}, {}, {}
                    for j, (points, xy, flags, mask) in enumerate(zip(samples, pixels, visibility, masks)):
                        frame = start + j
                        camera_rotation = c2w[frame,:3,:3]
                        camera_center = c2w[frame,:3,3]
                        yy, xx = np.where(mask)
                        good = (flags > 0) & np.isfinite(points).all(axis=1) & (points[:, 2] > 0)
                        xy = xy * half_diagonal + image_center
                        in_image = np.isfinite(xy).all(axis=1) & ((xy >= 0) & (xy < [iw, ih])).all(axis=1)
                        px, py = np.floor(xy[in_image]).astype(int).T
                        nearby = cv2.dilate(mask, mask_margin)
                        good[in_image] &= nearby[py, px].astype(bool)
                        good[~in_image] = False
                        minimum = 1 if kind == 'Sphere' and anchor is not None else 2 if kind == 'Rod' else 3
                        if len(xx) < 8 or good.sum() < minimum:
                            continue
                        if kind == 'Rod':
                            rod = rod_pose(mask, xy, points, good, scale, k, native_size, anchor is not None)
                            if rod is not None:
                                center, direction, diameter, directed = rod
                                centers[frame] = camera_rotation @ center + camera_center
                                rods[frame] = (camera_rotation @ direction, directed)
                                sizes[frame] = [diameter, np.linalg.norm(direction)]
                            continue
                        # Use mask center for image alignment and MoSE3 for depth.
                        uv = np.array([np.median(xx), np.median(yy)]) + .5
                        if kind == 'Sphere' and anchor is not None and good[0] and np.linalg.norm(uv - xy[0]) < .3 * min(np.ptp(xx)+1, np.ptp(yy)+1):
                            uv = .5 * (uv + xy[0])
                        uv *= native_size / [iw, ih]
                        depth = float(np.median(points[good, 2]) * scale)
                        xy_size = np.array([np.ptp(xx) + 1, np.ptp(yy) + 1]) * native_size / [iw, ih]
                        xy_size *= depth / k.diagonal()[:2]
                        if kind == 'Sphere':
                            depth += .5 * float(np.min(xy_size))
                        center = np.linalg.solve(k, [*uv, 1.]) * depth
                        if kind == 'Box':
                            matched = good & np.isfinite(samples[query]).all(axis=1)
                            fit = rigid_rotation(samples[query, matched], points[matched]) if matched.sum() >= 3 else None
                            if fit is not None:
                                local_axes[frame] = camera_rotation @ fit @ c2w[start+query,:3,:3].T
                            if frame == reference_frame and not have_reference_axis:
                                angle, outline = mask_plane(mask, native_size, k)
                                xy_size = outline * depth
                                have_reference_axis = True
                            center *= (depth + .5 * float(np.min(xy_size))) / depth
                        centers[frame] = camera_rotation @ center + camera_center
                        sizes[frame] = xy_size
                    overlap = next((f for f in local_axes if valid[f]), None)
                    if overlap is not None:
                        reference = local_axes[overlap].T @ axes[overlap]
                    elif reference_frame in local_axes and have_reference_axis:
                        reference = local_axes[reference_frame].T @ c2w[reference_frame,:3,:3] @ angle
                    else:
                        reference = next(iter(local_axes.values()), np.eye(3)).T @ c2w[start,:3,:3]
                    for frame, center in centers.items():
                        explicit = anchor is not None and (kind != 'Rod' or rods[frame][1])
                        if valid[frame] and manual_fit[frame] and not explicit:
                            continue
                        if valid[frame] and explicit == manual_fit[frame]:
                            weight = min(.85, (frame-start+1)/9)
                            positions[frame] = (1.-weight)*positions[frame] + weight*center
                            if kind == 'Rod' and explicit:
                                rod_directions[frame], rod_directed[frame] = rods[frame]
                            continue
                        positions[frame] = center
                        pixel_sizes[frame] = sizes[frame]
                        if kind == 'Box':
                            nearest = min(local_axes, key=lambda i: abs(i-frame), default=None)
                            axes[frame] = local_axes.get(nearest, np.eye(3)) @ reference
                        elif kind == 'Rod':
                            rod_directions[frame], rod_directed[frame] = rods[frame]
                        manual_fit[frame] = explicit
                        valid[frame] = True
            emit('progress', current=run+1, total=len(windows), message='Tracking 3D points with MoSE3')
    finally:
        capture.release()
    if not valid.any():
        raise ValueError('Could not align object depth with the person. Choose a clip where both are visible.')
    first = int(np.flatnonzero(valid)[0])
    if request['reference'] is None and first != 0:
        raise ValueError('The first frame has no reliable 3D size. Select another size reference frame.')
    if not valid[reference_frame]:
        raise ValueError('The size reference has no reliable 3D track. Choose a clearer frame.')
    if moving:
        camera = c2w.copy()
        factor = 0.
        if fit_translation:
            factor, before, after = displacement_scale(calibration, small_k)
            emit('status', message=f'Camera background error: {before:.2f} to {after:.2f} px at tracking resolution.')
        shift = camera_positions*factor
        positions[valid] += shift[valid]
        camera[:,:3,3] += shift
        if kind == 'Box':
            masks = ((frame, mask_at(packed, mh, mw, frame)) for frame in np.flatnonzero(valid))
            stabilize_rigid_depth(positions, valid, camera, masks, reference_frame, request['fps'])
        np.savez_compressed(folder/'camera.npz', world_to_camera=np.linalg.inv(camera), K=k, scale=factor)
    else:
        (folder/'camera.npz').unlink(missing_ok=True)
    w, h = pixel_sizes[reference_frame]
    if kind == 'Rod':
        axes = rod_axes(rod_directions, rod_directed, valid)
        size = [w, h, w]
    else:
        size = [min(w, h)] * 3 if kind == 'Sphere' else [w, h, min(w, h)]
    np.savez_compressed(folder / 'track.npz', position=positions, rotation=Rotation.from_matrix(axes).as_quat(),
                        valid=valid, size=np.clip(size, .005, 10.))


def main(emit):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('mask', 'track'))
    parser.add_argument('folder', type=Path)
    args = parser.parse_args()
    try:
        import torch
        from .model_session import set_memory_budget

        if not torch.cuda.is_available():
            raise ValueError('Object tracking requires CUDA in the optional inference runtime.')
        set_memory_budget(*torch.cuda.mem_get_info())
        request = json.loads((args.folder / 'request.json').read_text(encoding='utf-8'))
        if not 1 <= request['frames'] <= MAX_FRAMES:
            raise ValueError(f'Trim the working clip to {MAX_FRAMES} frames or fewer.')
        worker = sam_masks if args.stage == 'mask' else track_objects
        worker(request, args.folder, emit)
    except Exception as error:
        import traceback
        traceback.print_exc()
        emit('failed', message=str(error))
        return 1
    emit('complete')
    return 0
