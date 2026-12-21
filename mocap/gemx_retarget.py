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


def rest_swings(mapping, heads, source, axes_map, align):
    """Map target bind segments to GEM-X directions once, in armature world space."""
    targets = {key: name for name, key in mapping.items()}
    swings = {}
    for key, child in CHILD.items():
        if key not in targets or child not in targets or child not in source:
            continue
        target = heads[targets[child]] - heads[targets[key]]
        swings[key] = align(target, axes_map @ (source[child] - source[key]))

    # Each bone receives an absolute world rotation. Without the same bind
    # correction at an unmapped tip, the last joint undoes its parent's swing.
    # FBX terminal bone tails can be synthetic, so use the preceding shaft.
    for side in ('Left', 'Right'):
        hand = side + 'Hand'
        forearm = side + 'ForeArm'
        if hand not in swings and forearm in swings:
            swings[hand] = swings[forearm]
        for finger in ('Thumb', 'Index', 'Middle', 'Ring', 'Pinky'):
            previous = hand
            first = 1 if finger == 'Thumb' else 2
            for n in range(first, first + 3):
                key = hand + finger + str(n)
                if key not in swings and previous in swings:
                    swings[key] = swings[previous]
                previous = key
    return {targets[key]: value for key, value in swings.items() if key in targets}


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
