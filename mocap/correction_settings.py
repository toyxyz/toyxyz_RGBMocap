"""Lightweight correction settings shared by GUI, cache and CPU worker."""

PRESETS = {
    'weak': dict(confidence=.75, release=.75, minimum=.06, ramp=.16,
                 anchor_drift=.12, strength=.6, gap=0.),
    # Keep legacy contact thresholds, timing and strength. Solver defect fixes
    # are shared by all presets and may change the corrected pose.
    'normal': dict(confidence=.65, release=.65, minimum=.06, ramp=.1,
                   anchor_drift=.12, strength=1., gap=0.),
    'strong': dict(confidence=.65, release=.5, minimum=.06, ramp=.06,
                   anchor_drift=.20, strength=1., gap=.08),
}

DESCRIPTIONS = {
    'weak': 'Gentler locking; keeps more original foot movement. Contact position correction is 60%, with smooth transitions outside contacts.',
    'normal': 'Balanced foot locking. Full position holds in stable contacts, with adaptive transitions and smooth automatic travel handoffs. Inferred foot rotation is retained.',
    'strong': 'Firmer holds: keeps lower-confidence contacts and bridges brief grounded dropouts. Stable contacts use full position holds; automatic travel handoffs remain smooth. Avoid deliberate foot slides; inferred foot rotation is retained.',
}

MODES = {'flat': 'Flat Ground', 'multi_level': 'Multi Level'}
# Boolean correction switches, in the order the CLI and project defaults list them.
LOCK_KEYS = ('foot_lock', 'hand_lock', 'body_contact', 'stationary', 'pin_left_foot', 'pin_right_foot')
MODE_HELP = ('Flat Ground uses one correction floor. Multi Level keeps source elevation and locks each stance at its own 3D position. '
             'Use for stairs, slopes and climbing. It preserves inferred distal rotations and does not reconstruct terrain. Overhead hand contacts require manual timing.')


def correction_options(options=None):
    import math
    options = options or {}
    mode=options.get('mode','flat')
    if mode not in MODES:raise ValueError('Unknown Motion Correction mode: '+str(mode))
    preset = options.get('preset', 'normal')
    if preset not in PRESETS:
        raise ValueError('Unknown Motion Correction preset: ' + str(preset))
    auto = bool(options.get('auto_floor', True))
    floor = 0. if auto else float(options.get('floor', 0.))
    if not math.isfinite(floor):
        raise ValueError('Correction floor must be finite')
    pelvis = float(options.get('pelvis_offset', 0.))
    if not math.isfinite(pelvis) or abs(pelvis) > .25:
        raise ValueError('Pelvis height offset must be between -0.25 and +0.25 meters')
    return {'auto_floor': auto, 'floor': floor, 'preset': preset, 'pelvis_offset': pelvis, 'mode':mode, 'foot_lock':bool(options.get('foot_lock',True)), 'hand_lock':bool(options.get('hand_lock',False)),
            'body_contact':bool(options.get('body_contact',False)),'stationary':bool(options.get('stationary',False)),
            'pin_left_foot':bool(options.get('pin_left_foot',False)),'pin_right_foot':bool(options.get('pin_right_foot',False))}


def pinned_foot_ranges(ranges, options, frames):
    """Give each pinned foot one manual stance over the whole clip.

    A manual stance is never split when the source foot travels, so the foot
    keeps one anchor from the first frame to the last. The other lanes keep
    their automatic or edited timing. Pins need Foot locking on.
    """
    pins=(options.get('pin_left_foot',False),options.get('pin_right_foot',False))
    if not options.get('foot_lock',True) or not any(pins) or frames<1:return ranges
    result=list(ranges) if ranges is not None else [None,None]
    for foot,pinned in enumerate(pins):
        if pinned:result[foot]=[(0,int(frames))]
    return result


def effective_options(project,state):
    """Per-actor locking preset, but a people group's floor is authoritative."""
    options=correction_options(state.get('correction',{}))
    from .scene_floor import scene_root,read_config
    root=scene_root(project,state)
    shared=read_config(root) if root is not None else None
    return {**options,**shared,'mode':shared.get('mode','flat')} if shared is not None else options
