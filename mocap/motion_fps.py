"""Frame-rate policy shared by offline video preparation and the workspace."""
from fractions import Fraction

DEFAULT = 'default'
ORIGINAL = 'original'
SUPPORTED = {'exmr', 'flowhmr', 'prompthmr'}


def saved_mode(state):
    return state.get('fps_mode', DEFAULT)


def rate_fields(rate):
    return {'fps_mode': ORIGINAL, 'fps_num': rate.numerator, 'fps_den': rate.denominator}


def saved_rate(state):
    if saved_mode(state) == ORIGINAL:
        return Fraction(state['fps_num'], state['fps_den'])
    return Fraction(str(state['fps']))


def first_second(state):
    return max(1, round(saved_rate(state))) if saved_mode(state) == ORIGINAL else 30


def original_unavailable(model, fps):
    if model not in SUPPORTED:
        return 'Original FPS is not available for this motion model.'
    if not fps or fps <= 0:
        return 'Open a video to use Original FPS.'
    if fps < 1:
        return 'Original FPS requires at least 1 fps.'
    if model == 'prompthmr' and fps > 60:
        return 'PromptHMR supports Original FPS up to 60 fps.'
    if fps > 120:
        return 'Original FPS supports video up to 120 fps.'
    return ''
