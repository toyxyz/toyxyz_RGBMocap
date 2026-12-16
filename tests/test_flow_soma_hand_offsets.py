import unittest
import numpy as np

from mocap.mixamo_rig import align
from mocap.retarget.flow_hands import hand_offsets


class HandTransport(unittest.TestCase):
    def test_palm_and_all_finger_segments(self):
        for side, sign in [('Left', 1), ('Right', -1)]:
            wrist = side + 'Hand'
            rest = {wrist: np.zeros(3)}
            target = {wrist: np.array([sign, -.6, .02])}
            expected = {}
            for digit in ('Thumb', 'Index', 'Middle', 'Ring', 'Pinky'):
                last = 3 if digit == 'Thumb' else 4
                base = wrist + digit
                rest[base+'1'] = np.array([sign, 0., .2])
                for j in range(1, last+1):
                    key = base + str(j)
                    tail = base + ('End' if j == last else str(j+1))
                    rest[tail] = rest[key] + [sign, .15*j, -.07*j]
                    if last == 3 or j > 1:
                        target[key] = np.array([sign, -.3, .7])
                        expected[key] = rest[tail] - rest[key]
            expected[wrist] = rest[wrist + 'Middle2']
            result = hand_offsets(rest, target, align)
            self.assertEqual(result.keys(), target.keys())
            for k, offset in result.items():
                self.assertAlmostEqual(np.linalg.det(offset), 1.)
                v = offset @ target[k]
                np.testing.assert_allclose(v / np.linalg.norm(v),
                                           expected[k] / np.linalg.norm(expected[k]), atol=1.e-7)
