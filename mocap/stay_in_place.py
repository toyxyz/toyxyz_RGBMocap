"""Plan the horizontal root path from the foot contact intervals before Motion Correction.

Stay in Place removes horizontal sole drift during the contacts. Walk from March does the opposite for a march in
place: it moves the root one estimated step forward between alternating touchdowns, and the contacts pin the feet."""
from dataclasses import dataclass

import numpy as np

from .contact_trajectory import runs, support_weights

# Walking step length relative to the pelvis height above the soles (step ~0.41 of body height, pelvis ~0.53).
STEP_PER_PELVIS_HEIGHT = .75
# Share of the walking speed kept while both feet are down. A march holds both feet down longer than a walk; moving
# mostly in single support keeps each planted foot within reach of the hip.
DOUBLE_SUPPORT_SPEED = .35
# A planted foot passes at most this share of the pelvis height in front of or behind the pelvis. The march keeps
# its flat feet and straight stance legs, so a longer reach would lower the pelvis; the step is shortened instead.
MAX_PLANT_REACH = .3
# Alternating touchdowns further apart than this are standing, not marching: no travel between them.
MAX_STEP_SECONDS = .9


@dataclass
class StayInPlacePlan:
    contacts: tuple
    automatic_ranges: list
    report: dict
    key: str = 'stay_in_place'  # the correction report entry


def horizontal_offset(probes, active, fps, track=None):
    """Integrate supported edge displacement. Keep the offset through gaps.
    Only edges inside the ``track`` intervals count (None: the whole clip), so the offset is held outside them."""
    patches = probes.reshape(-1, 2, 2, 3)
    weights = support_weights(probes, active, fps)
    edge_weights = (weights[:-1] + weights[1:]) * .5
    delta = np.diff(patches[..., [0, 2]], axis=0)
    # Blend material velocities so a heel-to-toe handoff creates no drift.
    foot_delta = delta[:, :, 0] * (1. - edge_weights[..., None]) + delta[:, :, 1] * edge_weights[..., None]
    supported = active[:-1] & active[1:]
    count = supported.sum(axis=1)
    drift = (foot_delta * supported[..., None]).sum(axis=1) / np.maximum(count, 1)[:, None]
    # A single root translation cannot satisfy two conflicting foot velocities.
    # Attenuate the shared estimate when their motion disagrees.
    both = count == 2
    disagreement = np.linalg.norm(foot_delta[both, 0] - foot_delta[both, 1], axis=1) * fps
    drift[both] *= np.clip(1. - disagreement / .35, 0., 1.)[:, None]
    if track is not None:
        from .foot_contacts import range_mask
        inside = range_mask(track, len(probes))
        drift *= (inside[:-1] & inside[1:])[:, None]
    offset = np.zeros((len(probes), 3), dtype=np.float64)
    offset[1:, [0, 2]] = np.cumsum(drift, axis=0)
    return offset


def march_heading(probes, fps):
    """Per-frame horizontal unit forward direction, from heel to forefoot of both feet, smoothed over 0.25 s."""
    from scipy.ndimage import gaussian_filter1d

    patches = probes.reshape(-1, 2, 2, 3)
    forward = (patches[:, :, 1] - patches[:, :, 0]).sum(axis=1)[:, [0, 2]]
    forward = gaussian_filter1d(forward, max(1., fps * .25), axis=0, mode='nearest')
    return forward / np.maximum(np.linalg.norm(forward, axis=1, keepdims=True), 1e-8)


def march_offset(roots, probes, active, fps):
    """Horizontal root offset [n,3] that moves one step forward between alternating touchdowns.
    Returns (offset, step length in m, step count). The step length is estimated from the pelvis height and
    shortened so that no planted foot passes more than MAX_PLANT_REACH of it in front of or behind the pelvis."""
    n = len(roots)
    touchdowns = sorted((first, foot) for foot in range(2) for first, _ in runs(active[:, foot]) if first > 0)
    soles = np.where(active, probes.reshape(n, 2, 2, 3)[..., 1].min(axis=2), np.inf).min(axis=1)
    supported = np.isfinite(soles)
    offset = np.zeros((n, 3))
    if not supported.any():
        return offset, 0., 0
    height = float(np.median(roots[supported, 1] - soles[supported]))
    speed = np.zeros(max(n - 1, 0))
    share = np.where(active[:-1].all(axis=1) & active[1:].all(axis=1), DOUBLE_SUPPORT_SPEED, 1.)
    steps = 0
    for (first, foot), (end, other) in zip(touchdowns, touchdowns[1:]):
        if foot != other and end - first <= MAX_STEP_SECONDS * fps:
            speed[first:end] = share[first:end] / share[first:end].sum()
            steps += 1
    if not steps or height <= 0:
        return offset, 0., 0
    from scipy.ndimage import gaussian_filter1d

    # Ease into and out of walking; the smoothing keeps the distance travelled. Speed is per unit step here.
    speed = gaussian_filter1d(speed, max(1., fps * .08), mode='constant')
    travel = [speed[first:end - 1].sum() for foot in range(2) for first, end in runs(active[:, foot])]
    longest = float(np.quantile(travel, .9))
    step = STEP_PER_PELVIS_HEIGHT * height
    if longest > 0:
        step = min(step, 2 * MAX_PLANT_REACH * height / longest)
    speed *= step
    heading = march_heading(probes, fps)
    offset[1:, [0, 2]] = np.cumsum(speed[:, None] * (heading[:-1] + heading[1:]) * .5, axis=0)
    return offset, step, steps


def prepare_walk(options, roots, probes, probabilities, fps, floor, ranges, body_probes=None):
    """Walk from March: move the root forward and plan the contacts on the travelling motion."""
    from .correction import prepare_contacts
    from .foot_contacts import apply_timing_overrides, segment_ranges

    preset, mode = options['preset'], options['mode']
    automatic = prepare_contacts(probes, probabilities, fps, floor, preset, mode=mode)
    active = automatic[0].copy()
    apply_timing_overrides(active, ranges)
    offset, step, steps = march_offset(roots, probes, active, fps)
    if not steps:
        return None
    roots += offset
    probes += offset[:, None, :]
    if body_probes is not None:
        body_probes += offset[:, None, :]
    # The march timing is the walk timing: each stance keeps one anchor while the body passes over it.
    contacts = prepare_contacts(probes, probabilities, fps, floor, preset, ranges, mode, automatic_plan=automatic)
    contacts[3][:, [0, 2]] = 0.  # no horizontal pull of the pelvis toward the anchors: the root path is the walk
    seconds = len(roots) / fps
    distance = float(np.linalg.norm(offset[-1]))
    return StayInPlacePlan(contacts, segment_ranges(automatic[5]), {
        'steps': steps, 'step_length_m': round(step, 3), 'distance_m': round(distance, 3),
        'path_length_m': round(float(np.linalg.norm(np.diff(offset, axis=0), axis=1).sum()), 3),
        'mean_speed_mps': round(distance / seconds, 3) if seconds else 0.,
    }, key='walk_from_march')


def retain_starting_stances(contacts, original, first_shift, fps, mode):
    """Keep the anchors of stances established before the offset begins."""
    from .correction import horizontal_contact_shift

    active, anchors, points, shift, _, segments = contacts
    anchors[:first_shift] = original[1][:first_shift]
    original_segments = {(s['foot'], s['start'], s['end']): s for s in original[5]}
    for index, segment in enumerate(segments):
        start, end, foot = segment['start'], segment['end'], segment['foot']
        if start < first_shift:
            anchors[start:end, foot] = original[1][start:end, foot]
            segments[index] = original_segments[foot, start, end].copy()
    if mode == 'flat':
        shift[:, [0, 2]] = horizontal_contact_shift(anchors, points, active, fps)
        shift[:first_shift] = original[3][:first_shift]


def prepare(options, roots, probes, probabilities, fps, floor, ranges, body_probes=None, track=None):
    """Plan from original timing and translate the solver's working arrays.
    ``track`` lists the frames to work on (None: the whole clip); an empty track acts as the option off.
    Walk from March plans instead when it is on and Stay in Place is off."""
    if options.get('walk_from_march') and options['foot_lock'] and not options['stay_in_place'] and len(roots) >= 2:
        return prepare_walk(options, roots, probes, probabilities, fps, floor, ranges, body_probes)
    if not options['stay_in_place'] or not options['foot_lock'] or len(roots) < 2 or (track is not None and not track):
        return None
    from .correction import prepare_contacts
    from .foot_contacts import apply_timing_overrides, range_mask, segment_ranges

    preset, mode = options['preset'], options['mode']
    automatic = prepare_contacts(probes, probabilities, fps, floor, preset, mode=mode)
    active = automatic[0].copy()
    apply_timing_overrides(active, ranges)
    offset = horizontal_offset(probes, active, fps, track)
    original = None
    if track is not None and not range_mask(track, len(roots)).all():
        shifted = np.flatnonzero(offset.any(axis=1))
        if not len(shifted):
            return None
        first_shift = shifted[0]
        original = (prepare_contacts(probes, probabilities, fps, floor, preset, ranges, mode)
                    if ranges is not None and any(lane is not None for lane in ranges) else automatic)
    roots -= offset
    probes -= offset[:, None, :]
    if body_probes is not None:
        body_probes -= offset[:, None, :]
    contacts = prepare_contacts(probes, probabilities, fps, floor, preset, ranges, mode, automatic_plan=automatic)
    if original is not None:
        retain_starting_stances(contacts, original, first_shift, fps, mode)
    return StayInPlacePlan(contacts, segment_ranges(automatic[5]), {
        'supported_edges': int((active[:-1] & active[1:]).any(axis=1).sum()),
        'max_offset_m': float(np.linalg.norm(offset, axis=1).max()),
        **({'ranges': [list(interval) for interval in track]} if track is not None else {}),
    })
