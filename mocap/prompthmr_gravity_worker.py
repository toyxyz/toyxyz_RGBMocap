"""Estimate per-frame camera-up vectors using the shared GeoCalib checkpoint."""
import sys
from pathlib import Path

import numpy as np

from .storage import atomic_json, sha256


def main(emit):
    request = Path(sys.argv[-1]).resolve()
    if (request.name != 'samples.npz' or not request.parent.name.startswith('geocalib-')
            or not 0 < request.stat().st_size <= 64*1024**2):
        raise ValueError('Invalid PromptHMR GeoCalib request.')
    with np.load(request, allow_pickle=False) as data:
        frames, images, background = (data[name] for name in ('frames', 'images', 'background'))
    if (images.ndim != 4 or images.shape[-1] != 3 or images.dtype != np.uint8
            or not 4 <= len(images) <= 17 or max(images.shape[1:3]) > 896
            or frames.shape != (len(images),) or frames.dtype.kind not in 'iu'
            or frames[0] < 0 or frames[-1] >= 1800 or np.any(np.diff(frames) <= 0)
            or background.dtype != np.uint8 or background.shape != images.shape[:3]
            or background.max() > 1):
        raise ValueError('Invalid PromptHMR GeoCalib samples.')
    from .camera_alignment_support import activate
    activate()
    import torch
    from geocalib import GeoCalib
    from .models import BY_KEY
    from .compute_policy import gpu_memory_fraction

    model = BY_KEY['pear_geocalib']
    if sha256(model.path) != model.expected_sha256:
        raise ValueError('Prepare Scene Gravity / GeoCalib in Model Manager.')
    torch.set_num_threads(4)
    free, total = torch.cuda.mem_get_info()
    torch.cuda.set_per_process_memory_fraction(gpu_memory_fraction(free, total))
    estimator = GeoCalib(str(model.path)).cuda().eval()
    active = None

    def exclude_people(module, args, output):
        for name in ('up_confidence', 'latitude_confidence'):
            field = output[name]
            mask = torch.nn.functional.interpolate(active, size=field.shape[-2:], mode='nearest')
            output[name] = field * (mask[:, 0] if field.ndim == 3 else mask)
        return output

    handle = estimator.model.perspective_decoder.register_forward_hook(exclude_people)
    rows = []
    try:
        with torch.inference_mode():
            for index, (frame, im, mask) in enumerate(zip(frames, images, background), 1):
                active = estimator.image_processor(torch.from_numpy(mask).float().cuda()[None, None])['image']
                rgb = torch.from_numpy(im[..., ::-1].copy()).permute(2, 0, 1).float().cuda()/255
                result = estimator.calibrate(rgb)
                up = result['gravity'].vec3d[0].cpu().numpy()
                sigma = float(result['gravity_uncertainty'].reshape(-1)[0].cpu())
                rows.append(dict(frame=int(frame), up_camera=up.tolist(),
                                 uncertainty_deg=float(np.degrees(sigma)), background_fraction=float(mask.mean())))
                emit('progress', current=index, total=len(images), message=f'PromptHMR: GeoCalib {index}/{len(images)}')
    finally:
        handle.remove()
    atomic_json(request.with_suffix('.json'), rows)
    return 0
