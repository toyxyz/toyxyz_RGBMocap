"""Stay in Place travel removal and whole-clip foot pins."""
import unittest

import numpy as np

from mocap.correction_settings import correction_options, pinned_foot_ranges
from mocap.stationary import apply, drift

FPS = 30.


def soles(frames, left, right, left_height=None, right_height=None):
    """(n, 4, 3) heel/forefoot samples of two feet centred on the given XZ paths."""
    probes = np.zeros((frames, 4, 3))
    for foot, (path, height) in enumerate(((left, left_height), (right, right_height))):
        y = np.zeros(frames) if height is None else height
        for k, dz in enumerate((-.1, .1)):
            probes[:, 2 * foot + k, 0] = path[:, 0]
            probes[:, 2 * foot + k, 1] = y
            probes[:, 2 * foot + k, 2] = path[:, 1] + dz
    return probes


class StayInPlace(unittest.TestCase):
    def test_removes_travel_of_grounded_feet(self):
        n = 150
        slide = np.column_stack((np.linspace(0, .3, n), np.linspace(0, -.25, n)))
        probes = soles(n, slide + [-.12, 0], slide + [.12, 0])
        offset = drift(probes, FPS)
        np.testing.assert_allclose(offset[:, [0, 2]], slide, atol=.01)
        self.assertTrue(np.all(offset[:, 1] == 0))

    def test_keeps_a_lifted_foot_step(self):
        n = 90
        planted = np.tile([-.12, 0.], (n, 1))
        swing = np.tile([.12, 0.], (n, 1))
        swing[30:60, 1] = np.linspace(0, .4, 30)
        swing[60:, 1] = .4
        lift = np.zeros(n)
        lift[30:60] = .15
        offset = drift(soles(n, planted, swing, right_height=lift), FPS)
        self.assertLess(np.abs(offset).max(), .02)

    def test_off_changes_nothing(self):
        n = 40
        root = np.random.default_rng(1).normal(size=(n, 3)).astype(np.float32)
        probes = soles(n, np.tile([-.1, 0.], (n, 1)), np.column_stack((np.full(n, .1), np.linspace(0, .2, n))))
        before = root.copy(), probes.copy()
        self.assertIsNone(apply(correction_options({}), FPS, root, probes))
        np.testing.assert_array_equal(root, before[0])
        np.testing.assert_array_equal(probes, before[1])

    def test_on_moves_root_and_samples_together(self):
        n = 60
        slide = np.column_stack((np.linspace(0, .2, n), np.zeros(n)))
        probes = soles(n, slide + [-.1, 0], slide + [.1, 0]).astype(np.float32)
        root = np.zeros((n, 3), np.float32)
        root[:, 1] = .9
        extra = probes[:, :1].copy()
        report = apply({'stationary': True}, FPS, root, probes, extra)
        self.assertGreater(report['max_removed_m'], .18)
        np.testing.assert_allclose(root[:, 1], .9)
        np.testing.assert_allclose(probes[:, :, 0].mean(1), 0, atol=.01)
        np.testing.assert_allclose(extra[:, 0, 0], probes[:, 0, 0])

    def test_rejects_bad_input(self):
        with self.assertRaises(ValueError):
            drift(np.zeros((5, 3, 3)), FPS)
        with self.assertRaises(ValueError):
            drift(np.zeros((5, 4, 3)), 0.)


class FootPins(unittest.TestCase):
    def test_options_default_off_and_old_records_match(self):
        options = correction_options({})
        self.assertFalse(options['stationary'] or options['pin_left_foot'] or options['pin_right_foot'])
        old = {'auto_floor': True, 'floor': 0., 'preset': 'normal', 'pelvis_offset': 0., 'mode': 'flat',
               'foot_lock': True, 'hand_lock': False, 'body_contact': False}
        self.assertEqual(correction_options(old), options)

    def test_pin_replaces_only_its_lane(self):
        edited = [[(3, 9)], None]
        options = correction_options({'pin_right_foot': True})
        self.assertEqual(pinned_foot_ranges(edited, options, 50), [[(3, 9)], [(0, 50)]])
        self.assertEqual(pinned_foot_ranges(None, correction_options({'pin_left_foot': True}), 50), [[(0, 50)], None])

    def test_pins_need_foot_lock_and_leave_input_alone(self):
        edited = [None, None]
        self.assertIs(pinned_foot_ranges(edited, correction_options({}), 50), edited)
        off = correction_options({'foot_lock': False, 'pin_left_foot': True})
        self.assertEqual(pinned_foot_ranges([[], []], off, 50), [[], []])


if __name__ == '__main__':
    unittest.main()
