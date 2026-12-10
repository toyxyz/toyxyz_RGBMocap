"""Optional temporal smoothing of 45-D SMPL-X finger poses for export bones."""
import numpy as np

SIGMA = 1.5  # frames: removes frame-to-frame finger jitter and keeps the finger range
RADIUS = 6  # frames of Gaussian support


def smooth_rotvecs(full):
    """Gaussian-smooth (frames, 45) axis-angle finger rotations as sign-aligned quaternions."""
    from scipy.ndimage import gaussian_filter1d
    from scipy.spatial.transform import Rotation
    full = np.asarray(full, np.float64)
    q = Rotation.from_rotvec(full.reshape(-1, 3)).as_quat().reshape(len(full), -1, 4)
    flips = np.sign(np.sum(q[1:] * q[:-1], -1))
    flips[flips == 0] = 1
    q[1:] *= np.cumprod(flips, 0)[..., None]  # one hemisphere per joint before averaging
    q = gaussian_filter1d(q, SIGMA, axis=0, mode='nearest', truncate=RADIUS / SIGMA)
    return Rotation.from_quat(q.reshape(-1, 4)).as_rotvec().reshape(full.shape)


def smoothed_hands(params, body):
    """Copy of params whose 45-D hand poses are smoothed over the whole take."""
    import torch
    bm = getattr(body, 'bm', body)
    out = dict(params)
    for side in ('left', 'right'):
        field = side + '_hand_pose'
        if field not in params or params[field].shape[-1] != 45:
            continue
        value = params[field].detach().cpu().numpy().astype(np.float64)
        mean = getattr(bm, side + '_hand_mean').detach().cpu().numpy().astype(np.float64)
        out[field] = torch.as_tensor(smooth_rotvecs(value + mean) - mean, dtype=params[field].dtype)
    return out
