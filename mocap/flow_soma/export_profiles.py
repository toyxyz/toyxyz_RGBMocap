"""Optional export-only copies of FlowHMR Native77 skeletons."""
import numpy as np


def symmetric(names, parents, bind, ends):
    # The jaw and eyes must retain their offsets from the head.
    rest = bind.copy()
    tips = ends.copy()
    mirror = np.array([-1., 1., 1.])
    for i, name in enumerate(names):
        if name.startswith('Left'):
            j = names.index('Right' + name[4:])
            rest[i] = (bind[i] + bind[j] * mirror) * .5
            rest[j] = rest[i] * mirror
            tips[i] = (ends[i] + ends[j] * mirror) * .5
            tips[j] = tips[i] * mirror
        elif name in ('Spine1', 'Spine2', 'Chest', 'Neck1', 'Neck2', 'Head', 'HeadEnd'):
            rest[i] = rest[parents[i]] + [0., np.linalg.norm(bind[i] - bind[parents[i]]), 0.]
        elif name == 'Jaw':
            rest[i] = rest[parents[i]] + bind[i] - bind[parents[i]]
    return rest, tips


def biped(names, parents, rest, world):
    """Collapse helper joints while retaining the selected world rotations."""
    from ..biped_bvh import bone_names
    from ..gemx_retarget import BODY
    labels = ['Hips', 'LeftUpLeg', 'RightUpLeg', 'Spine', 'LeftLeg', 'RightLeg',
              'Spine1', 'LeftFoot', 'RightFoot', 'Spine2', 'LeftToeBase', 'RightToeBase',
              'Neck', 'LeftShoulder', 'RightShoulder', 'Head', 'LeftArm', 'RightArm',
              'LeftForeArm', 'RightForeArm', 'LeftHand', 'RightHand']
    keep = [names.index(k) for k in BODY]
    for side in ('Left', 'Right'):
        for digit in ('Thumb', 'Index', 'Middle', 'Ring', 'Pinky'):
            for n in (1, 2, 3):
                key = side + 'Hand' + digit
                labels.append(key + str(n))
                keep.append(names.index(key + str(n + int(digit != 'Thumb'))))
    hierarchy = [-1]
    for i in keep[1:]:
        j = parents[i]
        while j >= 0 and j not in keep:
            j = parents[j]
        hierarchy.append(keep.index(j))
    ends = np.zeros((len(keep), 3))
    for j, i in enumerate(keep):
        if j not in hierarchy:
            child = next(k for k, p in enumerate(parents) if p == i and names[k].endswith('End'))
            ends[j] = rest[child] - rest[i]
    mapping = bone_names()
    return [mapping[label] for label in labels], np.array(hierarchy), rest[keep], ends, world[:, keep]
