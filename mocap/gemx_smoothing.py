"""Optional temporal smoothing of GEM-X body motion.

Runs on the native SOMA parameters after GEM-X inference and before the bones
and surface are evaluated, so preview, Motion Correction and export all read
the same smoothed motion. Rotations are filtered on SO(3), not as Euler angles
or joint positions; the per-frame shape and bone lengths are kept.

- Leg chains, pelvis orientation and horizontal root travel: zero-phase One
  Euro (forward and backward passes, SO(3) midpoint). Slow or still limbs get
  strong smoothing, fast motion little.
- Spine, neck, head, arms and hands: a light Gaussian so arm accents remain.
- Root height is not filtered. Smoothing it made the corrected pelvis rise
  briefly between floor contacts.
"""
import numpy as np
from scipy.spatial.transform import Rotation

# Strength multiplies the smoothing time constants.
LEVELS = {'weak': .5, 'normal': 1., 'strong': 1.5}
UPPER_SIGMA = .5  # frames at normal strength
MIN_CUTOFF = .8   # Hz at normal strength
BETA = .3         # cutoff increase per rad/s (per 0.1 m/s for root travel)
DERIVATIVE_CUTOFF = 1.
LEG = ('Leg', 'Shin', 'Foot', 'ToeBase', 'ToeEnd')
ROOT_AXES = (0, 2)  # horizontal root travel; Y stays as inferred


def _log(rotation):
    return Rotation.from_matrix(rotation.reshape(-1, 3, 3)).as_rotvec().reshape(rotation.shape[:-1])


def _exp(vector):
    return Rotation.from_rotvec(vector.reshape(-1, 3)).as_matrix().reshape(vector.shape + (3,))


def _relative(a, b):
    return _log(a.swapaxes(-1, -2) @ b)


def gaussian(rotation, sigma):
    """Gaussian along the first axis of [frames, ..., 3, 3]: one weighted tangent-space step per frame."""
    radius = int(np.ceil(3 * sigma))
    offsets = np.arange(-radius, radius + 1)
    weights = np.exp(-.5 * (offsets / sigma) ** 2)
    weights /= weights.sum()
    frames = np.arange(len(rotation))
    mean = sum(w * _relative(rotation, rotation[np.clip(frames + k, 0, len(rotation) - 1)])
               for k, w in zip(offsets, weights))
    return rotation @ _exp(mean)


def _alpha(cutoff, fps):
    return 1 / (1 + fps / (2 * np.pi * cutoff))


def _one_euro_pass(rotation, fps, min_cutoff, beta):
    out = np.empty_like(rotation)
    value = out[0] = rotation[0]
    speed = np.zeros(rotation.shape[1:-1])
    for t in range(1, len(rotation)):
        step = _relative(value, rotation[t])
        speed += _alpha(DERIVATIVE_CUTOFF, fps) * (step * fps - speed)
        cutoff = min_cutoff + beta * np.linalg.norm(speed, axis=-1)
        value = out[t] = value @ _exp(_alpha(cutoff, fps)[..., None] * step)
    return out


def one_euro(rotation, fps, min_cutoff, beta):
    """Zero-phase One Euro on SO(3) along the first axis of [frames, ..., 3, 3]."""
    forward = _one_euro_pass(rotation, fps, min_cutoff, beta)
    backward = _one_euro_pass(rotation[::-1], fps, min_cutoff, beta)[::-1]
    return forward @ _exp(.5 * _relative(forward, backward))


def _one_euro_vector_pass(values, fps, min_cutoff, beta):
    out = np.empty_like(values)
    value = out[0] = values[0]
    speed = np.zeros_like(value)
    for t in range(1, len(values)):
        speed += _alpha(DERIVATIVE_CUTOFF, fps) * ((values[t] - value) * fps - speed)
        cutoff = min_cutoff + beta * 10 * np.linalg.norm(speed)
        value = out[t] = value + _alpha(cutoff, fps) * (values[t] - value)
    return out


def one_euro_vector(values, fps, min_cutoff, beta):
    """Filter horizontal travel without shortening the clip's net displacement."""
    time = np.linspace(0., 1., len(values))[:, None]
    travel = values[0] + time * (values[-1] - values[0])
    deviation = values - travel
    forward = _one_euro_vector_pass(deviation, fps, min_cutoff, beta)
    backward = _one_euro_vector_pass(deviation[::-1], fps, min_cutoff, beta)[::-1]
    filtered = .5 * (forward + backward)
    # Anchor the smoothed deviation at both trim edges as well.
    edge_drift = filtered[0] + time * (filtered[-1] - filtered[0])
    return travel + (filtered - edge_drift)


def smooth_parameters(parameters, names, level, fps):
    """Smoothed copies of global_orient, body_pose and transl.

    ``names`` are the 77 native SOMA joints with Hips first; body_pose holds
    the 76 joints after Hips in the same order. Other parameters are not used.
    """
    strength = LEVELS[level]
    names = list(names)
    if len(names) < 2 or names[0] != 'Hips':
        raise ValueError('Unsupported native SOMA hierarchy for smoothing.')
    orient = np.asarray(parameters['global_orient'], np.float64)
    pose = np.asarray(parameters['body_pose'], np.float64)
    transl = np.asarray(parameters['transl'], np.float64)
    n = len(orient)
    if pose.shape != (n, 3 * (len(names) - 1)) or orient.shape != (n, 3) or transl.shape != (n, 3):
        raise ValueError('Unexpected native SOMA parameters for smoothing.')
    lower = [names.index(side + part) - 1 for side in ('Left', 'Right') for part in LEG]
    upper = [j for j in range(len(names) - 1) if j not in lower]
    local = _exp(pose.reshape(n, -1, 3))
    smoothed = local.copy()
    min_cutoff, beta = MIN_CUTOFF / strength, BETA / strength
    smoothed[:, upper] = gaussian(local[:, upper], UPPER_SIGMA * strength)
    smoothed[:, lower] = one_euro(local[:, lower], fps, min_cutoff, beta)
    orient = one_euro(_exp(orient), fps, min_cutoff, beta)
    transl = transl.copy()
    transl[:, ROOT_AXES] = one_euro_vector(transl[:, ROOT_AXES], fps, min_cutoff, beta)
    return {'global_orient': _log(orient).astype(np.float32),
            'body_pose': _log(smoothed).reshape(n, -1).astype(np.float32),
            'transl': transl.astype(np.float32)}
