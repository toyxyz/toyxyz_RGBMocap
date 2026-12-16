"""Open-hand reference transport for FlowHMR Native77 character bakes."""

import numpy as np


def hand_offsets(source, target, align):
    """Return right factors for rest-relative world rotations in source space.

    source contains Native77 bind heads. target contains target bone vectors
    expressed in that same frame, indexed by their mapped Native77 names.
    The wrist inherits the forearm offset. Finger shafts use the same open
    reference as bvh_bind, including the oblique thumb and the final End.
    """
    result = {}
    for side, sign in (('Left', 1.), ('Right', -1.)):
        wrist = side + 'Hand'
        lateral = np.array([sign, 0., 0.])
        for name, vector in target.items():
            if not name.startswith(wrist):
                continue
            if name == wrist:
                outgoing = source[wrist + 'Middle2'] - source[wrist]
                reference = lateral
            else:
                digit = name[len(wrist):-1]
                last = 3 if digit == 'Thumb' else 4
                segment = int(name[-1])
                child = name[:-1] + ('End' if segment == last else str(segment + 1))
                outgoing = source[child] - source[name]
                reference = np.array([sign * .769, -.447, .458]) if digit == 'Thumb' else lateral
            if min(np.linalg.norm(vector), np.linalg.norm(outgoing)) < 1.e-8:
                continue
            result[name] = align(reference, outgoing) @ align(vector, reference)
    return result
