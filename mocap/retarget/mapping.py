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
# Unreal Mannequin names (UE4 and UE5) for the Mixamo roles. The torso roles
# come from the hierarchy because Unreal rigs use two to five spine bones.
UNREAL = {
    'Hips': 'pelvis', 'Neck': 'neck_01', 'Head': 'head',
    **{f'{side}{role}': f'{bone}_{lr}' for side, lr in (('Left', 'l'), ('Right', 'r'))
       for role, bone in (('UpLeg', 'thigh'), ('Leg', 'calf'), ('Foot', 'foot'), ('ToeBase', 'ball'),
                          ('Shoulder', 'clavicle'), ('Arm', 'upperarm'), ('ForeArm', 'lowerarm'), ('Hand', 'hand'))},
    **{f'{side}Hand{finger}{n}': f'{finger.lower()}_0{n}_{lr}' for side, lr in (('Left', 'l'), ('Right', 'r'))
       for finger in FINGERS for n in (1, 2, 3)},
}
ROLES = (*NAMES, *(f'{side}Hand{finger}{n}' for side in ('Left', 'Right') for finger in FINGERS for n in (1, 2, 3)))


def _by(bones, key):
    found = {}
    for name in bones:
        found.setdefault(key(name), []).append(name)
    return found


def fbx_roles(bones, parents=None):
    """Map Mixamo role names to the bones of a Mixamo or Unreal Mannequin FBX rig.

    Mixamo names match after any namespace. Unreal names match without case;
    with parents, Spine, Spine1 and Spine2 take the first, middle and last bone
    between the pelvis and the clavicles. A two-bone torso gives Spine and
    Spine1 its lower bone.
    """
    mixamo = _by(bones, lambda n: n.split(':')[-1])
    if all(len(mixamo.get(n, ())) == 1 for n in NAMES):
        return {role: mixamo[role][0] for role in ROLES if len(mixamo.get(role, ())) == 1}
    unreal = _by(bones, lambda n: n.split(':')[-1].lower())
    roles = {role: unreal[bone][0] for role, bone in UNREAL.items() if len(unreal.get(bone, ())) == 1}
    if not {'Hips', 'LeftUpLeg', 'LeftArm'} <= roles.keys():
        return {role: mixamo[role][0] for role in ROLES if len(mixamo.get(role, ())) == 1}
    if parents is not None and {'Hips', 'LeftShoulder', 'RightShoulder'} <= roles.keys():
        top = parents.get(roles['LeftShoulder'])
        chain, name = [], top
        while name is not None and name != roles['Hips'] and name not in chain:
            chain.append(name)
            name = parents.get(name)
        if name == roles['Hips'] and len(chain) >= 2 and parents.get(roles['RightShoulder']) == top:
            chain.reverse()
            roles.update(Spine=chain[0], Spine1=chain[0] if len(chain) == 2 else chain[len(chain) // 2], Spine2=chain[-1])
    return roles


def body_mapping(kind,bones,semantic,*,parents=None):
    names=set(bones)
    if kind=='mixamo':
        roles=fbx_roles(names,parents)
        missing=[n for n in NAMES if n not in roles]
        if missing:raise ValueError('Expected a Mixamo or Unreal Mannequin humanoid rig. Missing or ambiguous bones: '+', '.join(missing))
        mapping=[roles[n] for n in NAMES]
        # Only a two-bone Unreal torso shares its lower bone between Spine and Spine1.
        if len(set(mapping))!=22-(mapping[3]==mapping[6]):raise ValueError('Humanoid bones must have distinct mappings')
        return mapping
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
