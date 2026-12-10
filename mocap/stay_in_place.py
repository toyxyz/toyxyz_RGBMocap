"""Remove horizontal sole drift during the existing foot contact intervals."""
from dataclasses import dataclass

import numpy as np

from .contact_trajectory import support_weights


@dataclass
class StayInPlacePlan:
    contacts: tuple
    automatic_ranges: list
    report: dict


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
    ``track`` lists the frames to work on (None: the whole clip); an empty track acts as the option off."""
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
