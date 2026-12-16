"""CPU contact correction on a calibrated FlowHMR SOMA-X take, before display roll."""
import numpy as np
from scipy.spatial.transform import Rotation

from .. import body_contacts, correction, foot_contacts
from ..correction_settings import correction_options
from ..gemx_correct import body_plan, hand_plan, sample_surface, sole_groups
from ..gemx_contact_solver import surface_report
from ..hand_lock import apply as apply_hands
from ..stay_in_place import prepare as prepare_stay
from . import skeleton as sk
from .surface import _matrices

BODY = sk.m[:22]
PARENTS = sk.p[:22]
VERSION = 1


def settings(config, n):
    if not isinstance(config, dict) or set(config) - {'options', 'ranges', 'tracks'}:
        raise ValueError('Expected options, ranges and tracks')
    raw = config.get('options', {})
    defaults = correction_options()
    if not isinstance(raw, dict) or set(raw) - (set(defaults) - {'finger_smoothing'}):
        raise ValueError('Unknown or unsupported correction option')
    for key, value in raw.items():
        if isinstance(defaults[key], bool) and type(value) is not bool:
            raise ValueError('Expected a boolean for ' + key)
    opts = correction_options(raw, model='flowhmr')
    if (opts['knee_pin'] or opts['hand_floor_guard']) and not body_contacts.enabled(opts):
        raise ValueError('Knee Pin and Hand Floor Guard require Body and Flat Ground')
    if opts['stay_in_place'] and not opts['foot_lock']:
        raise ValueError('Stay in Place requires Foot')
    edits = config.get('ranges')
    if edits is not None:
        edits = foot_contacts.normalize_ranges(edits, n)
    return opts, edits, foot_contacts.normalize_body(config.get('tracks', {}), n)


def _publish(pose, root, quat, new_root, new_quat, legs, arms, shift):
    # Keep all distal world frames exact, including fingers, toes and helpers.
    # The solver preserves the ankle/wrist frames by counter-rotating their locals.
    if not (legs or arms or shift):
        return pose
    rot = pose['rotations'].copy()
    points = pose['positions'].copy()
    if legs or shift:
        points[:, 0] += new_root.astype(float) - root
    roles = ((1, 2, 4, 5) if legs else ()) + ((13, 14, 16, 17, 18, 19) if arms else ())
    for role in roles:
        j, parent = BODY[role], BODY[PARENTS[role]]
        local = Rotation.from_quat(new_quat[:, role, [1, 2, 3, 0]]).as_matrix()
        changed = np.any(quat[:, role] != new_quat[:, role], axis=-1)
        changed |= np.any(rot[:, parent] != pose['rotations'][:, parent], axis=(1, 2))
        rot[changed, j] = rot[changed, parent] @ local[changed]
    bind = pose['bind']
    for j, parent in enumerate(sk.q[1:], 1):
        points[:, j] = points[:, parent] + sk.apply(rot[:, parent], bind[j] - bind[parent])
    if not np.isfinite(points).all():
        raise ValueError('Invalid corrected FK')
    return dict(pose, rotations=rot, positions=points)


def solve(pose, scores, fps, fitted, surface, config, emit=lambda *a, **k: None):
    """Use the shared solver's 22 semantic roles and the actual native skin."""
    pos, rot, bind = pose['positions'], pose['rotations'], pose['bind']
    n = len(pos)
    if not np.array_equal(PARENTS, correction.PARENTS) or not np.array_equal(sk.q, pose['parents']):
        raise ValueError('Unexpected correction skeleton')
    if scores.shape != (n, 4) or not np.isfinite(scores).all():
        raise ValueError('Expected four FlowHMR contact values per frame')
    scores = np.clip(scores, 0., 1.).astype(np.float32)
    options, edited, tracks = settings(config, n)
    rest = bind[BODY]
    raw_root = pos[:, 0].astype(np.float32)
    root = raw_root.copy()
    local = rot[:, BODY].copy()
    local[:, 1:] = sk.tr(local[:, PARENTS[1:]]) @ local[:, 1:]
    quat = Rotation.from_matrix(local.reshape(-1, 3, 3)).as_quat().reshape(n, 22, 4)
    quat = quat[..., [3, 0, 1, 2]].astype(np.float32)
    check, _ = correction.fk(rest, root, quat)
    if not np.allclose(check, pos[:, BODY], atol=1e-5, rtol=1e-6):
        raise ValueError('SOMA FK mismatch in contact input')
    skin, weights, _ = fitted
    groups = sole_groups(skin, rest)
    before = sample_surface(surface, groups)
    probes = before.copy()  # Stay in Place translates its planning buffers.
    palms = []
    for side, wrist in (('Left', 20), ('Right', 21)):
        center = bind[[sk.names.index(side + 'Hand' + d + '2')
                       for d in ('Index', 'Middle', 'Ring', 'Pinky')]].mean(0)
        palms.append(.65 * (center - rest[wrist]) + [0., -.012, 0.])
    body = {}
    if body_contacts.enabled(options):
        dense = weights.toarray()
        body = body_plan(skin, surface, dense, sk.q, BODY, rest)
        if options['hand_floor_guard']:
            body.update(hand_plan(surface, dense, sk.q, BODY,
                                  _matrices(bind, sk.T), _matrices(pos, rot @ sk.T)))
    preset, mode = options['preset'], options['mode']
    floor = None if options['auto_floor'] else options['floor']
    feet = foot_contacts.timing_pair(edited, 0)
    stay = prepare_stay(options, root, probes, scores, fps, floor, feet,
                        body.get('body_probes'), track=tracks.get('stay_in_place'))
    plan = None
    if body:
        plan = body_contacts.BodyContacts(
            body['body_probes'], body_contacts.layout_from_codes(body['body_layout']), fps,
            level=body['body_level'], preset=preset, ranges=foot_contacts.body_overrides(tracks),
            config=body_contacts.options_config(options, tracks))
    new_root, new_quat, report = correction.correct_arrays(
        rest, root, quat, probes, scores, fps=fps, floor=floor, preset=preset, mode=mode,
        pelvis_offset=options['pelvis_offset'], foot_enabled=options['foot_lock'],
        contact_ranges=feet, body=plan, stay_plan=stay, emit=emit)
    hand = report['hand_lock'] = apply_hands(
        rest, root, quat, new_root, new_quat, np.asarray(palms), fps, mode,
        report['floor'], preset, manual=foot_contacts.timing_pair(edited, 2),
        enabled=options['hand_lock'], emit=emit)
    arms = bool(hand['contacts'])
    legs = bool(report['contacts'])
    lift = False
    if plan is not None and n > 1:
        arms = body_contacts.finish(plan, new_root, new_quat, report,
                                    hand_points=body.get('hand_points')) or arms
        legs |= bool(plan.active.any())
        lift = bool(plan.stats.get('upper_lift_frames', 0))
    warning = body_contacts.WARNING if options['body_contact'] and mode != 'flat' else ''
    report['warning'] = ' '.join(filter(None, (report['warning'], hand['warning'], warning)))
    result = _publish(pose, raw_root, quat, new_root, new_quat, legs, arms, lift)
    report['source_contacts'] = 'flowhmr_ankle_toe'
    report['root_shift_max_m'] = float(sk.norm(result['positions'][:, 0] - pos[:, 0]).max())
    return result, report, before, groups


def measure(report, before, groups, corrected_surface, fps):
    after = sample_surface(corrected_surface, groups)
    report.update(surface_report(before, after, report, fps))
    active = np.zeros((len(before), 2), bool)
    for item in report['segments']:
        active[item['start']:item['end'], item['foot']] = True
    if report['mode'] == 'flat' and active.any():
        for key, probes in [('before', before), ('after', after)]:
            gap = probes[..., 1].reshape(-1, 2, 2).min(2) - report['floor']
            report['contact_height_' + key + '_mm'] = float(np.mean(abs(gap[active])) * 1000)
            report['penetration_' + key + '_mm'] = float(max(0., -gap[active].min()) * 1000)
