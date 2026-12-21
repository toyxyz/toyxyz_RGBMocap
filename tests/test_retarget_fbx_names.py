import tempfile
import unittest
from pathlib import Path

import numpy as np

from mocap.gemx_retarget import finger_mapping, rest_swings
from mocap.retarget.mapping import NAMES, body_mapping, fbx_roles


def unreal_rig(spines, necks=1, fingers=True, metacarpals=False):
    parents = {'root': None, 'pelvis': 'root'}
    previous = 'pelvis'
    for i in range(1, spines + 1):
        parents[f'spine_0{i}'] = previous
        previous = f'spine_0{i}'
    top = previous
    for i in range(1, necks + 1):
        parents[f'neck_0{i}'] = previous
        previous = f'neck_0{i}'
    parents['head'] = previous
    for lr in 'lr':
        parents.update({f'thigh_{lr}': 'pelvis', f'calf_{lr}': f'thigh_{lr}', f'foot_{lr}': f'calf_{lr}',
                        f'ball_{lr}': f'foot_{lr}', f'clavicle_{lr}': top, f'upperarm_{lr}': f'clavicle_{lr}',
                        f'lowerarm_{lr}': f'upperarm_{lr}', f'hand_{lr}': f'lowerarm_{lr}'})
        if fingers:
            for finger in ('thumb', 'index', 'middle', 'ring', 'pinky'):
                base = f'hand_{lr}'
                if metacarpals and finger != 'thumb':
                    parents[f'{finger}_metacarpal_{lr}'] = base
                    base = f'{finger}_metacarpal_{lr}'
                for n in (1, 2, 3):
                    parents[f'{finger}_0{n}_{lr}'] = base
                    base = f'{finger}_0{n}_{lr}'
    return parents


class FbxNameTests(unittest.TestCase):
    def test_mixamo_rig_keeps_its_names(self):
        bones = {'mixamorig:' + name for name in NAMES} | {'mixamorig:LeftHandIndex1'}
        mapping = body_mapping('mixamo', bones, {})
        self.assertEqual(mapping, ['mixamorig:' + name for name in NAMES])
        self.assertEqual(finger_mapping('mixamo', bones, {}), {'mixamorig:LeftHandIndex1': 'LeftHandIndex2'})

    def test_unreal_torso_uses_first_middle_and_last_spine(self):
        for spines, expected in ((3, ('spine_01', 'spine_02', 'spine_03')),
                                 (5, ('spine_01', 'spine_03', 'spine_05'))):
            with self.subTest(spines=spines):
                parents = unreal_rig(spines, necks=2 if spines == 5 else 1)
                mapping = body_mapping('mixamo', parents, {}, parents=parents)
                self.assertEqual(tuple(mapping[i] for i in (3, 6, 9)), expected)
                self.assertEqual([mapping[i] for i in (0, 12, 15, 13, 16, 18, 20, 10)],
                                 ['pelvis', 'neck_01', 'head', 'clavicle_l', 'upperarm_l', 'lowerarm_l', 'hand_l', 'ball_l'])

    def test_two_bone_unreal_torso_shares_the_lower_bone(self):
        parents = unreal_rig(2)
        mapping = body_mapping('mixamo', parents, {}, parents=parents)
        self.assertEqual(tuple(mapping[i] for i in (3, 6, 9)), ('spine_01', 'spine_01', 'spine_02'))
        self.assertEqual(len(set(mapping)), 21)

    def test_two_spine_rig_is_refused_before_the_smpl_solver(self):
        from mocap.retarget.pipeline import run
        parents = unreal_rig(2)
        roles = body_mapping('mixamo', parents, {}, parents=parents)
        with tempfile.TemporaryDirectory() as folder:
            np.savez(Path(folder) / 'mixamo-canonical.npz', names=roles)
            with self.assertRaisesRegex(ValueError, 'two spine bones'):
                run(folder, 'mixamo')

    def test_unreal_names_match_without_case_or_namespace(self):
        parents = {'Rig:' + k.upper(): v and 'Rig:' + v.upper() for k, v in unreal_rig(3).items()}
        mapping = body_mapping('mixamo', parents, {}, parents=parents)
        self.assertEqual(mapping[0], 'Rig:PELVIS')
        self.assertEqual(mapping[9], 'Rig:SPINE_03')

    def test_unreal_fingers_skip_metacarpals(self):
        parents = unreal_rig(5, necks=2, metacarpals=True)
        fingers = finger_mapping('mixamo', parents, {})
        self.assertEqual(fingers['thumb_01_l'], 'LeftHandThumb1')
        self.assertEqual(fingers['index_01_l'], 'LeftHandIndex2')
        self.assertEqual(fingers['pinky_03_r'], 'RightHandPinky4')
        self.assertNotIn('index_metacarpal_l', fingers)
        self.assertEqual(len(fingers), 30)

    def test_unreal_rig_without_fingers_maps_the_body(self):
        parents = unreal_rig(3, fingers=False)
        self.assertEqual(len(body_mapping('mixamo', parents, {}, parents=parents)), 22)
        self.assertEqual(finger_mapping('mixamo', parents, {}), {})

    def test_torso_needs_two_spine_bones(self):
        parents = unreal_rig(1)
        with self.assertRaisesRegex(ValueError, 'Spine'):
            body_mapping('mixamo', parents, {}, parents=parents)

    def test_unknown_rig_reports_the_mixamo_roles(self):
        with self.assertRaisesRegex(ValueError, 'Mixamo or Unreal Mannequin.*Hips'):
            body_mapping('mixamo', {'Bone', 'Bone.001'}, {}, parents={'Bone': None, 'Bone.001': 'Bone'})
        self.assertEqual(fbx_roles({'Bone'}), {})


class GemxBindTests(unittest.TestCase):
    def test_rest_swing_reaches_finger_tips_and_fingerless_wrists(self):
        # Non-collinear segment directions make the wrist and finger
        # offsets distinguishable from each other and from the forearm.
        for side in ('Left', 'Right'):
            hand = side + 'Hand'
            arm = side + 'ForeArm'
            keys = [arm, hand]
            for digit in ('Thumb', 'Index', 'Middle', 'Ring', 'Pinky'):
                first = 1 if digit == 'Thumb' else 2
                keys.extend(hand + digit + str(i) for i in range(first, first + 3))
            source = {k: np.array([i, 0., 0.]) for i, k in enumerate(keys)}
            heads = {'rig:' + k: np.array([i, i*i, 0.]) for i, k in enumerate(keys)}

            def offsets(bones):
                mapping = {'rig:' + k: k for k in reversed(bones)}
                return rest_swings(mapping, heads, source, np.eye(3), lambda a, b: np.cross(a, b))

            bare = offsets([arm, hand])
            np.testing.assert_array_equal(bare['rig:' + hand], bare['rig:' + arm])
            full = offsets(keys)
            self.assertFalse(np.array_equal(full['rig:' + hand], full['rig:' + arm]))
            for digit in ('Thumb', 'Index', 'Middle', 'Ring', 'Pinky'):
                last = 3 if digit == 'Thumb' else 4
                prefix = 'rig:' + hand + digit
                np.testing.assert_array_equal(full[prefix + str(last)], full[prefix + str(last - 1)])
                self.assertFalse(np.array_equal(full[prefix + str(last)], full['rig:' + hand]))


if __name__ == '__main__':
    unittest.main()
