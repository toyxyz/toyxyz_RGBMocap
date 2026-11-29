"""PromptHMR world alignment using GeoCalib in the separate Flow runtime."""
import json
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

import numpy as np

from .mamma_gravity import angular, spherical, support_identity, unit
from .storage import atomic_json, sha256


def identity():
    return dict(runtime=support_identity(), adapter=sha256(Path(__file__)),
                worker=sha256(Path(__file__).with_name('prompthmr_gravity_worker.py')))


def consensus(observations, rotations):
    vectors = []
    for row in observations:
        sigma = row['uncertainty_deg']
        if not np.isfinite(sigma) or not 0 <= sigma <= 10 or row['background_fraction'] < .25:
            continue
        vectors.append(unit(rotations[row['frame']] @ unit(row['up_camera'])))
    required = max(3, len(observations)//2 + 1)
    if len(vectors) < required:
        raise ValueError('Too few reliable background samples for PromptHMR GeoCalib.')
    samples = np.asarray(vectors)
    distances = angular(samples[:, None], samples[None, :])
    seed = np.argmax((distances <= 6).sum(axis=1))
    inliers = samples[distances[seed] <= 6]
    if len(inliers) < required:
        raise ValueError('PromptHMR GeoCalib samples disagree after compensating for camera motion.')
    up = spherical(inliers)
    spread = float(np.percentile(angular(inliers, up), 90))
    if spread > 5:
        raise ValueError('PromptHMR GeoCalib estimates do not form a stable vertical direction.')
    return dict(up=up.tolist(), accepted=len(inliers), total=len(observations), spread_p90_deg=spread)


def to_camera_up(up):
    """Map the estimated vertical to OpenCV camera-up before PromptHMR's Y flip."""
    current = unit(up)
    target = np.array([0., -1., 0.])
    axis = np.cross(current, target)
    cosine = float(np.clip(current @ target, -1., 1.))
    if cosine < -1. + 1e-8:
        return np.diag([1., -1., -1.])
    x, y, z = axis
    skew = np.array([[0., -z, y], [z, 0., -x], [-y, x, 0.]])
    return np.eye(3) + skew + skew @ skew / (1. + cosine)


def infer(pipe, work, emit):
    import cv2
    from .paths import ROOT
    from .runtime_registry import managed_python
    from prompt_hmr.utils.one_euro_filter import smooth_one_euro

    camera = pipe.results['camera']
    rotations = np.asarray(camera['pred_cam_R'])
    translations = np.asarray(camera['pred_cam_T'])
    if pipe.cfg.smooth_cam:
        rotations = np.asarray(smooth_one_euro(rotations, min_cutoff=.001, beta=.1, is_rot=True))
        translations = np.asarray(smooth_one_euro(translations, min_cutoff=.001, beta=.1))
    frames = np.linspace(0, len(pipe.images)-1, min(len(pipe.images), 17), dtype=int)
    height, width = pipe.images[0].shape[:2]
    scale = min(1., 896/max(height, width))
    size = (max(1, round(width*scale)), max(1, round(height*scale)))
    images = np.stack([cv2.resize(pipe.images[i], size, interpolation=cv2.INTER_AREA) for i in frames])
    masks = pipe.results['masks']
    background = np.stack([1-cv2.resize(np.asarray(masks[i], np.uint8), size,
                                         interpolation=cv2.INTER_NEAREST) for i in frames])
    with TemporaryDirectory(prefix='geocalib-', dir=work) as folder:
        request = Path(folder)/'samples.npz'
        output = request.with_suffix('.json')
        np.savez(request, frames=frames, images=images, background=background)
        command = [str(managed_python(ROOT, 'shared')), '-I', '-X', 'utf8', '-B', '-u',
                   str(ROOT/'worker_boot.py'), 'flow_prompthmr_gravity', str(request)]
        emit('progress', current=0, total=len(frames), message='PromptHMR: estimate background vertical with GeoCalib')
        with subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                              text=True, encoding='utf-8', errors='replace',
                              creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0)) as process:
            tail = []
            try:
                for line in process.stdout:
                    tail = (tail + [line.rstrip()])[-12:]
                    if line.startswith('@@MOCAP@@'):
                        event = json.loads(line[len('@@MOCAP@@'):])
                        emit(event.pop('type'), **event)
                if process.wait():
                    raise RuntimeError('PromptHMR GeoCalib failed. ' + '\n'.join(tail)[-2500:])
            finally:
                if process.poll() is None:
                    process.kill()
                    process.wait()
        if output.stat().st_size > 64*1024:
            raise ValueError('Invalid PromptHMR GeoCalib output.')
        samples = json.loads(output.read_text(encoding='utf-8'))
    if [row['frame'] for row in samples] != frames.tolist():
        raise ValueError('PromptHMR GeoCalib returned different camera samples.')
    result = consensus(samples, rotations)
    aligned = to_camera_up(result['up'])
    camera['pred_cam_R'] = np.asarray(aligned @ rotations, np.float32)
    camera['pred_cam_T'] = np.asarray(translations @ aligned.T, np.float32)
    pipe.cfg.smooth_cam = False
    pipe.cfg.use_spec_calib = False
    pipe.cfg.use_floor_rectify = False
    pipe.results['geocalib'] = result
    atomic_json(work/'geocalib.json', dict(result, observations=samples))
