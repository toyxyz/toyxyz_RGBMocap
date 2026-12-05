import numpy as np
A = np.array([[1.0, 0, 0], [0, 0, -1], [0, 1, 0]])
NAMES = ['Hips', 'LeftUpLeg', 'RightUpLeg', 'Spine', 'LeftLeg', 'RightLeg', 'Spine1', 'LeftFoot', 'RightFoot', 'Spine2', 'LeftToeBase', 'RightToeBase', 'Neck', 'LeftShoulder', 'RightShoulder', 'Head', 'LeftArm', 'RightArm', 'LeftForeArm', 'RightForeArm', 'LeftHand', 'RightHand']
PARENTS = np.array([-1, 0, 0, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 9, 9, 12, 13, 14, 16, 17, 18, 19])
VRM = ['hips', 'leftUpperLeg', 'rightUpperLeg', 'spine', 'leftLowerLeg', 'rightLowerLeg', 'chest', 'leftFoot', 'rightFoot', 'upperChest', 'leftToes', 'rightToes', 'neck', 'leftShoulder', 'rightShoulder', 'head', 'leftUpperArm', 'rightUpperArm', 'leftLowerArm', 'rightLowerArm', 'leftHand', 'rightHand']
PMX = ['下半身', '足.L', '足.R', '上半身', 'ひざ.L', 'ひざ.R', '上半身1', '足首.L', '足首.R', '上半身2', 'つま先.L', 'つま先.R', '首', '肩.L', '肩.R', '頭', '腕.L', '腕.R', 'ひじ.L', 'ひじ.R', '手首.L', '手首.R']

def body_trajectory_root(parents, mapped):
    """Use the body's existing root; independent control trees may coexist."""
    roots = set()
    for name in mapped:
        seen = set()
        while True:
            if name not in parents or name in seen:
                raise ValueError('Invalid humanoid bone hierarchy.')
            seen.add(name)
            parent = parents[name]
            if parent is None:
                roots.add(name)
                break
            name = parent
    if len(roots) != 1:
        raise ValueError('The mapped humanoid body must share one hierarchy root.')
    return next(iter(roots))

FINGERS = ('Thumb', 'Index', 'Middle', 'Ring', 'Pinky')
FINGER_ROLES = tuple(f'{side}Hand{finger}{n}' for side in ('Left', 'Right') for finger in FINGERS for n in (1, 2, 3))


def character_roles(kind, bones, semantic, parents):
    """Mixamo role -> bone of an imported character, from its body mapping. Mixamo rigs add their fingers
    (names matched after any namespace); VRM and PMX rigs map the body only."""
    roles = dict(zip(NAMES, body_mapping(kind, bones, semantic, parents=parents)))
    if kind == 'mixamo':
        suffix = {}
        for name in bones:
            suffix.setdefault(name.split(':')[-1], []).append(name)
        roles.update({role: suffix[role][0] for role in FINGER_ROLES if len(suffix.get(role, ())) == 1})
    return roles

def body_mapping(kind,bones,semantic,*,parents=None):
    names=set(bones)
    if kind=='mixamo':
        suffix={}
        for name in names:
            suffix.setdefault(name.split(':')[-1],[]).append(name)
        mapping=[suffix.get(n,[]) for n in NAMES]
        missing=[n for n,v in zip(NAMES,mapping) if len(v)!=1]
        if missing:raise ValueError('Expected a Mixamo humanoid rig. Missing or ambiguous bones: '+', '.join(missing))
        return [v[0] for v in mapping]
    mapping=[semantic.get(n) for n in VRM] if kind=='vrm' else PMX.copy()
    if kind=='pmx' and parents is not None and mapping[6] not in names:
        # Some PMX rigs label the middle torso bone as Upper Body 3.
        lower, upper = mapping[3], mapping[9]
        middle = parents.get(upper)
        if (middle in ('上半身１','上半身3','上半身３') and middle in names
                and parents.get(middle)==lower):
            mapping[6]=middle
    missing=[NAMES[i] for i,n in enumerate(mapping) if n not in names]
    if missing:raise ValueError('Unsupported humanoid mapping (manual mapping is not available yet): '+', '.join(missing))
    if len(set(mapping))!=22:raise ValueError('Humanoid bones must have distinct mappings')
    return mapping
