import re
import unicodedata

import numpy as np

A = np.array([[1.0, 0, 0], [0, 0, -1], [0, 1, 0]])
NAMES = ['Hips', 'LeftUpLeg', 'RightUpLeg', 'Spine', 'LeftLeg', 'RightLeg', 'Spine1', 'LeftFoot', 'RightFoot', 'Spine2', 'LeftToeBase', 'RightToeBase', 'Neck', 'LeftShoulder', 'RightShoulder', 'Head', 'LeftArm', 'RightArm', 'LeftForeArm', 'RightForeArm', 'LeftHand', 'RightHand']
PARENTS = np.array([-1, 0, 0, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 9, 9, 12, 13, 14, 16, 17, 18, 19])
VRM = ['hips', 'leftUpperLeg', 'rightUpperLeg', 'spine', 'leftLowerLeg', 'rightLowerLeg', 'chest', 'leftFoot', 'rightFoot', 'upperChest', 'leftToes', 'rightToes', 'neck', 'leftShoulder', 'rightShoulder', 'head', 'leftUpperArm', 'rightUpperArm', 'leftLowerArm', 'rightLowerArm', 'leftHand', 'rightHand']
PMX = ['下半身', '足.L', '足.R', '上半身', 'ひざ.L', 'ひざ.R', '上半身1', '足首.L', '足首.R', '上半身2', 'つま先.L', 'つま先.R', '首', '肩.L', '肩.R', '頭', '腕.L', '腕.R', 'ひじ.L', 'ひじ.R', '手首.L', '手首.R']

# ---------------------------------------------------------------------------
# Alias table for "semi standard" MMD / PMX rigs (Japanese + common English).
# Keys are generic bone names (without Left/Right). Values are base-name
# aliases in priority order. They are compared after _split_side() +
# normalisation, so '足.L', '足_L', '左足', 'L_足', 'Leg_L', 'leg.l' ... all
# resolve to base '足' + side 'l'. IK / twist / helper bones (足ＩＫ, 腕捩,
# 肩P, 腕補助 ...) never match because comparison is exact.
# ---------------------------------------------------------------------------
_ALIASES = {
    'Hips': ['下半身', 'lowerbody', 'lower body', '腰', 'hips', 'pelvis', 'センター', 'center'],
    'Spine': ['上半身', 'upperbody', 'spine'],
    'Spine1': ['上半身1', 'upperbody1', 'spine1'],
    'Spine2': ['上半身2', 'upperbody2', 'spine2', 'chest'],
    'Neck': ['首', 'neck'],
    'Head': ['頭', 'head'],
    'Shoulder': ['肩', 'shoulder', 'clavicle'],
    'Arm': ['腕', 'arm', 'upperarm'],
    'ForeArm': ['ひじ', '肘', 'elbow', 'forearm', 'lowerarm'],
    'Hand': ['手首', 'wrist', 'hand'],
    'UpLeg': ['足', 'leg', 'upperleg', 'thigh'],
    'Leg': ['ひざ', '膝', 'knee', 'lowerleg', 'calf', 'shin'],
    'Foot': ['足首', 'ankle', 'foot'],
    'ToeBase': ['つま先', '足先', 'toe', 'toes', 'toebase'],
}

# Bones that may be absent in real-world models. If missing, they are filled
# with the nearest available neighbour (see _FALLBACK) so import never fails.
_OPTIONAL = {'Spine1', 'Spine2', 'ToeBase', 'Shoulder'}
_FALLBACK = {
    'Spine1': ['Spine', 'Spine2'],
    'Spine2': ['Spine1', 'Spine'],
    'ToeBase': ['Foot'],
    'Shoulder': ['Neck', 'Spine2', 'Spine1', 'Spine'],
}


def _side_of(target):
    if target.startswith('Left'):
        return 'l'
    if target.startswith('Right'):
        return 'r'
    return None


def _generic(target):
    for p in ('Left', 'Right'):
        if target.startswith(p):
            return target[len(p):]
    return target


def _clean(s):
    return re.sub(r'[\s_\-\.]+', '', s)


def _split_side(name):
    """Return (normalised_base, side) where side is 'l', 'r' or None."""
    s = unicodedata.normalize('NFKC', str(name)).replace('\u3000', ' ').strip().lower()
    m = re.match(r'^(左|右)\s*(.+)$', s)
    if m:
        return _clean(m.group(2)), 'l' if m.group(1) == '左' else 'r'
    m = re.match(r'^(left|right|l|r)[\s._\-]+(.+)$', s)
    if m:
        return _clean(m.group(2)), 'l' if m.group(1) in ('left', 'l') else 'r'
    m = re.match(r'^(.+?)([\s._\-]+)(left|right|l|r)$', s)
    if m:
        return _clean(m.group(1)), 'l' if m.group(3) in ('left', 'l') else 'r'
    # 'ひざL' / '足R' : side letter glued to a non-ASCII base
    m = re.match(r'^(.*[^\x00-\x7f])(l|r)$', s)
    if m:
        return _clean(m.group(1)), m.group(2)
    return _clean(s), None


def _resolve_mmd(names):
    """Resolve 22 humanoid bones from arbitrary MMD-like bone names.

    Returns (mapping, report). mapping[i] is a bone name or None if missing.
    """
    names = list(names)
    nameset = set(names)
    lookup = {}
    for n in names:
        lookup.setdefault(_split_side(n), []).append(n)

    mapping, how, ambiguous = [], {}, []
    for i, target in enumerate(NAMES):
        # 1) exact standard PMX name always wins
        if PMX[i] in nameset:
            mapping.append(PMX[i])
            continue
        side, generic = _side_of(target), _generic(target)
        found = None
        for alias in _ALIASES[generic]:
            key = (_clean(unicodedata.normalize('NFKC', alias).lower()), side)
            cands = lookup.get(key, [])
            if len(cands) == 1:
                found = cands[0]
                break
            if len(cands) > 1:
                ambiguous.append((target, cands))
        mapping.append(found)
        if found is not None:
            how[target] = found
    return mapping, ambiguous


def _fill_fallbacks(mapping, generic_of=None):
    """Fill optional missing bones with neighbours. Returns (mapping, filled, missing)."""
    mapping = list(mapping)
    filled, missing = {}, []
    for i, target in enumerate(NAMES):
        if mapping[i] is not None:
            continue
        generic = _generic(target)
        if generic not in _OPTIONAL:
            missing.append(target)
            continue
        side = _side_of(target)
        for fb in _FALLBACK[generic]:
            # sided optional bones fall back to the same side first
            sided = ('Left' if side == 'l' else 'Right') + fb if side else None
            cand_name = sided if sided in NAMES else fb
            if cand_name in NAMES and mapping[NAMES.index(cand_name)] is not None:
                mapping[i] = mapping[NAMES.index(cand_name)]
                filled[target] = f'{cand_name} ({mapping[i]})'
                break
        else:
            missing.append(target)
    return mapping, filled, missing


def body_trajectory_root(parents, mapped, strict=True):
    """Use the body's existing root; independent control trees may coexist.

    strict=False: if mapped bones live in several trees (e.g. 上半身 and
    下半身 without センター), use the root of the first mapped bone (hips).
    """
    roots, order = set(), []
    for name in mapped:
        seen = set()
        while True:
            if name not in parents or name in seen:
                raise ValueError('Invalid humanoid bone hierarchy.')
            seen.add(name)
            parent = parents[name]
            if parent is None or parent == '' or parent == -1:
                roots.add(name)
                order.append(name)
                break
            name = parent
    if len(roots) != 1:
        if not strict and order:
            return order[0]
        raise ValueError('The mapped humanoid body must share one hierarchy root.')
    return next(iter(roots))


def body_mapping(kind, bones, semantic=None, return_report=False):
    """Map a rig to the 22 humanoid bones in NAMES order.

    kind: 'mixamo' | 'vrm' | anything else -> MMD/PMX (semi-standard names).
    Missing optional bones (Spine1/Spine2/toes/shoulders) are filled with a
    neighbour instead of raising; with return_report=True you also get
    {'filled': {...}, 'ambiguous': [...]} describing what was substituted.
    """
    names = set(bones)
    report = {'filled': {}, 'ambiguous': []}

    if kind == 'mixamo':
        suffix = {}
        for name in names:
            suffix.setdefault(name.split(':')[-1], []).append(name)
        mapping = [suffix.get(n, []) for n in NAMES]
        # tolerate rigs without optional bones
        res = [v[0] if len(v) == 1 else None for v in mapping]
        ambiguous = [n for n, v in zip(NAMES, mapping) if len(v) > 1]
        if ambiguous:
            raise ValueError('Ambiguous Mixamo bones: ' + ', '.join(ambiguous))
        res, filled, missing = _fill_fallbacks(res)
        if missing:
            raise ValueError('Expected a Mixamo humanoid rig. Missing bones: ' + ', '.join(missing))
        report['filled'] = filled
        return (res, report) if return_report else res

    if kind == 'vrm':
        semantic = semantic or {}
        res = [semantic.get(n) if semantic.get(n) in names else None for n in VRM]
    else:
        res, report['ambiguous'] = _resolve_mmd(names)

    res, filled, missing = _fill_fallbacks(res)
    report['filled'] = filled
    if missing:
        msg = 'Unsupported humanoid mapping, missing: ' + ', '.join(missing)
        if report['ambiguous']:
            msg += ' | ambiguous: ' + '; '.join(f'{t}={c}' for t, c in report['ambiguous'])
        msg += ' | available bones: ' + ', '.join(sorted(names)[:60])
        raise ValueError(msg)

    # required (non-substituted) bones must be distinct
    real = [m for t, m in zip(NAMES, res) if t not in filled]
    if len(set(real)) != len(real):
        raise ValueError('Humanoid bones must have distinct mappings')
    return (res, report) if return_report else res
