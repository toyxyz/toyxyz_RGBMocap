"""Stay in Place: remove whole-body horizontal travel measured at the grounded soles.

Monocular capture can add slow root travel to a performer who stays in place,
for example when bending changes the apparent size of the body. The travel
is measured where it shows: a sole that carries weight should not move. Only
the horizontal velocity of grounded soles is integrated, so a lifted foot, a
real step and the pelvis moving over the feet (bending, leaning, shifting
weight) are kept. The offset moves the whole body; the solver then sees a
source whose soles stay where they started. Vertical motion is never changed.
"""
import numpy as np
from scipy.ndimage import gaussian_filter1d

# A sole within this height of the lower sole is treated as carrying weight.
GROUND_BAND_M = .04
# Temporal smoothing of the removed travel, in seconds.
SMOOTHING_S = .05
METHOD = 'grounded-sole horizontal velocity integrated and removed from the whole body'


def drift(probes, fps):
    """Return the (n, 3) horizontal travel of the grounded soles from frame 0; Y is zero.

    probes are the solver's (n, 4, 3) sole samples: heel and forefoot of the left
    foot, then of the right foot, in world metres with Y up.
    """
    probes = np.asarray(probes, dtype=np.float64)
    n = len(probes)
    if probes.shape != (n, 4, 3) or not np.isfinite(probes).all():
        raise ValueError('Invalid sole positions for Stay in Place')
    if not np.isfinite(fps) or fps <= 0:
        raise ValueError('Invalid frame rate for Stay in Place')
    offset = np.zeros((n, 3))
    if n < 2:
        return offset
    height = probes[..., 1].reshape(n, 2, 2).min(2)
    points = probes.reshape(n, 2, 2, 3).mean(2)[..., [0, 2]]
    grounded = height <= height.min(1, keepdims=True) + GROUND_BAND_M
    # Integrate velocity rather than averaging positions: the set of grounded
    # feet changes during the clip, and averaging positions would jump by half
    # the stance width each time one foot lifts or lands.
    weight = (grounded[1:] & grounded[:-1]).astype(np.float64)
    count = weight.sum(1)
    step = (np.diff(points, axis=0) * weight[..., None]).sum(1) / np.maximum(count, 1.)[:, None]
    travel = np.concatenate((np.zeros((1, 2)), np.cumsum(step, axis=0)))
    travel = gaussian_filter1d(travel, max(1., fps * SMOOTHING_S), axis=0, mode='nearest')
    offset[:, [0, 2]] = travel - travel[0]
    return offset


def apply(options, fps, root, probes, *samples):
    """Remove the travel from root and world-space samples in place.

    Return the report entry, or None when Stay in Place is off; then nothing is
    changed, so results without the option stay identical.
    """
    if not options.get('stationary'):
        return None
    offset = drift(probes, fps)
    root -= offset.astype(root.dtype)
    for points in (probes, *samples):
        if points is not None:
            points -= offset[:, None].astype(points.dtype)
    planar = np.linalg.norm(offset[:, [0, 2]], axis=1)
    return {'method': METHOD, 'ground_band_m': GROUND_BAND_M, 'smoothing_s': SMOOTHING_S,
            'max_removed_m': float(planar.max()), 'final_removed_m': float(planar[-1])}
