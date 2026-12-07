"""Remove horizontal sole drift during the existing foot contact intervals."""
from dataclasses import dataclass

import numpy as np

from .contact_trajectory import support_weights


@dataclass
class StayInPlacePlan:
    contacts: tuple
    automatic_ranges: list
    report: dict


def horizontal_offset(probes, active, fps):
    """Integrate supported edge displacement. Keep the offset through gaps."""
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
    offset = np.zeros((len(probes), 3), dtype=np.float64)
    offset[1:, [0, 2]] = np.cumsum(drift, axis=0)
    return offset


def prepare(options, roots, probes, probabilities, fps, floor, ranges, body_probes=None):
    """Plan from original timing and translate the solver's working arrays."""
    if not options['stay_in_place'] or not options['foot_lock'] or len(roots) < 2:
        return None
    from .correction import prepare_contacts
    from .foot_contacts import apply_timing_overrides, segment_ranges

    preset, mode = options['preset'], options['mode']
    automatic = prepare_contacts(probes, probabilities, fps, floor, preset, mode=mode)
    active = automatic[0].copy()
    apply_timing_overrides(active, ranges)
    offset = horizontal_offset(probes, active, fps)
    roots -= offset
    probes -= offset[:, None, :]
    if body_probes is not None:
        body_probes -= offset[:, None, :]
    contacts = prepare_contacts(probes, probabilities, fps, floor, preset, ranges, mode, automatic_plan=automatic)
    return StayInPlacePlan(contacts, segment_ranges(automatic[5]), {
        'supported_edges': int((active[:-1] & active[1:]).any(axis=1).sum()),
        'max_offset_m': float(np.linalg.norm(offset, axis=1).max()),
    })
