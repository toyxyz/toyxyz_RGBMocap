"""Native SOMA names in the app's humanoid role order."""

BODY = (
    'Hips', 'LeftLeg', 'RightLeg', 'Spine1', 'LeftShin', 'RightShin', 'Spine2',
    'LeftFoot', 'RightFoot', 'Chest', 'LeftToeBase', 'RightToeBase', 'Neck1',
    'LeftShoulder', 'RightShoulder', 'Head', 'LeftArm', 'RightArm',
    'LeftForeArm', 'RightForeArm', 'LeftHand', 'RightHand',
)


# Next native joint along each retargeted segment, for rest-pose alignment.
CHILD = {
    'Spine1': 'Spine2', 'Spine2': 'Chest', 'Chest': 'Neck1', 'Neck1': 'Head',
    **{side + bone: side + child for side in ('Left', 'Right') for bone, child in (
        ('Leg', 'Shin'), ('Shin', 'Foot'), ('Foot', 'ToeBase'),
        ('Arm', 'ForeArm'), ('ForeArm', 'Hand'), ('Hand', 'HandMiddle2'))},
    **{f'{side}Hand{finger}{n}': f'{side}Hand{finger}{n + 1}' for side in ('Left', 'Right')
       for finger in ('Thumb', 'Index', 'Middle', 'Ring', 'Pinky')
       for n in ((1, 2) if finger == 'Thumb' else (2, 3))},
}


def finger_mapping(kind, bones, semantic):
    from mocap.retarget.mapping import fbx_roles
    suffix = fbx_roles(bones) if kind == 'mixamo' else {}
    digits = {'Thumb': '親指', 'Index': '人指', 'Middle': '中指', 'Ring': '薬指', 'Pinky': '小指'}
    mapping = {}
    for side, lr in (('Left', 'L'), ('Right', 'R')):
        for finger, japanese in digits.items():
            thumb = finger == 'Thumb'
            for segment, part in enumerate(('Proximal', 'Intermediate', 'Distal'), 1):
                if kind == 'mixamo':
                    target = suffix.get(f'{side}Hand{finger}{segment}')
                elif kind == 'vrm':
                    digit = 'Little' if finger == 'Pinky' else finger
                    target = semantic.get(side.lower() + digit + part)
                else:
                    number = '０１２３'[segment - int(thumb)]
                    target = f'{japanese}{number}.{lr}'
                if target in bones:
                    # SOMA's non-thumb chains include a separate metacarpal.
                    mapping[target] = f'{side}Hand{finger}{segment + int(not thumb)}'
    return mapping
