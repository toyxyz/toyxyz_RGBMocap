"""Optional constant intrinsics in the oriented source video's pixel coordinates."""
import json
import math
import os

ENV = 'RGB_MOCAP_MANUAL_LENS'
KEY = 'manual_lens'
MODELS = ('gvhmr', 'flowhmr', 'exmr')


def matrix(lens, width, height):
    """Use one focal length for square pixels. Reject a crop or a rotated input."""
    if lens is None:
        return None
    import numpy as np
    try:
        w, h, f, cx, cy = (float(lens[k]) for k in ('width', 'height', 'f', 'cx', 'cy'))
        if not all(map(math.isfinite, (w, h, f, cx, cy))) or min(w, h, width, height) <= 0:
            raise ValueError
        if not (0 < f <= 1e7 and 0 <= cx <= w and 0 <= cy <= h):
            raise ValueError
    except (ValueError, KeyError, TypeError, OverflowError) as exc:
        raise ValueError('Invalid lens calibration. Check focal length and principal point in pixels.') from exc
    sx, sy = width / w, height / h
    if abs(sx / sy - 1) > .002:
        raise ValueError('Lens calibration does not match this clip. Reset or enter the lens settings again.')
    return np.array([[f*sx, 0, cx*sx], [0, f*sx, cy*sy], [0, 0, 1]], np.float32)


def configure(state, model):
    # The GUI sends explicit null for Auto. Other callers retain the project choice.
    if model not in MODELS or ENV not in os.environ:
        return
    value = json.loads(os.environ[ENV])
    if value is None:
        state.pop(KEY, None)
    else:
        matrix(value, state['width'], state['height'])
        state[KEY] = value


def calibrated(state):
    if state.get(KEY) is not None:
        return matrix(state[KEY], state['width'], state['height'])
    return None
