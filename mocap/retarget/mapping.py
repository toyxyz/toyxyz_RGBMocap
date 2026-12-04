import numpy as np
A = np.array([[1.0, 0, 0], [0, 0, -1], [0, 1, 0]])
NAMES = ['Hips', 'LeftUpLeg', 'RightUpLeg', 'Spine', 'LeftLeg', 'RightLeg', 'Spine1', 'LeftFoot', 'RightFoot', 'Spine2', 'LeftToeBase', 'RightToeBase', 'Neck', 'LeftShoulder', 'RightShoulder', 'Head', 'LeftArm', 'RightArm', 'LeftForeArm', 'RightForeArm', 'LeftHand', 'RightHand']
PARENTS = np.array([-1, 0, 0, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 9, 9, 12, 13, 14, 16, 17, 18, 19])
VRM = ['hips', 'leftUpperLeg', 'rightUpperLeg', 'spine', 'leftLowerLeg', 'rightLowerLeg', 'chest', 'leftFoot', 'rightFoot', 'upperChest', 'leftToes', 'rightToes', 'neck', 'leftShoulder', 'rightShoulder', 'head', 'leftUpperArm', 'rightUpperArm', 'leftLowerArm', 'rightLowerArm', 'leftHand', 'rightHand']
PMX = ['下半身', '足.L', '足.R', '上半身', 'ひざ.L', 'ひざ.R', '上半身1', '足首.L', '足首.R', '上半身2', 'つま先.L', 'つま先.R', '首', '肩.L', '肩.R', '頭', '腕.L', '腕.R', 'ひじ.L', 'ひじ.R', '手首.L', '手首.R']
# Common rigging convention (pelvis / thigh_l / ... naming) mapped to Mixamo roles.
HUMANOID_ALIASES = {
    'pelvis': 'Hips',
    'spine_01': 'Spine', 'spine_02': 'Spine1', 'spine_03': 'Spine2',
    'neck_01': 'Neck',
    'clavicle_l': 'LeftShoulder', 'clavicle_r': 'RightShoulder',
    'thigh_l': 'LeftUpLeg', 'thigh_r': 'RightUpLeg',
    'calf_l': 'LeftLeg', 'calf_r': 'RightLeg',
    'foot_l': 'LeftFoot', 'foot_r': 'RightFoot',
    'ball_l': 'LeftToeBase', 'ball_r': 'RightToeBase',
    'upperarm_l': 'LeftArm', 'upperarm_r': 'RightArm',
    'lowerarm_l': 'LeftForeArm', 'lowerarm_r': 'RightForeArm',
    'hand_l': 'LeftHand', 'hand_r': 'RightHand',
}
for _src, _dst in (('l', 'Left'), ('r', 'Right')):
    for _finger, _mix in (('thumb', 'Thumb'), ('index', 'Index'), ('middle', 'Middle'), ('ring', 'Ring'), ('pinky', 'Pinky')):
        for _i in (1, 2, 3):
            HUMANOID_ALIASES[f'{_finger}_0{_i}_{_src}'] = f'{_dst}Hand{_mix}{_i}'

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

def body_mapping(kind,bones,semantic,*,parents=None):
    names=set(bones)
    if kind in {'mixamo','blend'}:
        # .blend characters use the same Mixamo-style bone names as FBX imports.
        suffix={}
        for name in names:
            suffix.setdefault(name.split(':')[-1],[]).append(name)
        mapping=[suffix.get(n,[]) for n in NAMES]
        missing=[n for n,v in zip(NAMES,mapping) if len(v)!=1]
        if missing:raise ValueError('Expected a Mixamo-style humanoid rig (Hips, Spine, LeftUpLeg, ...). Missing or ambiguous bones: '+', '.join(missing))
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

def humanoid_alias_rename(bones):
    """Rename the common pelvis/thigh_l convention to Mixamo names when it covers all body roles."""
    bones=set(bones)
    rename={old:new for old,new in HUMANOID_ALIASES.items() if old in bones and new not in bones}
    covered=(bones&set(NAMES))|{new for new in rename.values() if new in NAMES}
    return rename if len(covered)==22 else {}
