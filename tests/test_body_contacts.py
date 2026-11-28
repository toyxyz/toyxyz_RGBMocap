"""Model-free tests for the knee / shin / buttock / elbow contact extension."""

import unittest

import numpy as np

from mocap import correction
from mocap.body_contacts import BodyContacts, intervals, taper


def rest_pose():
    rest = np.zeros((22, 3))
    rest[0] = [0, .95, 0]
    for side, x in enumerate((.09, -.09)):
        hip, knee, ankle, toe = (1, 4, 7, 10) if side == 0 else (2, 5, 8, 11)
        rest[[hip, knee, ankle, toe]] = [[x, .88, 0], [x, .48, .01], [x, .08, -.02], [x, .02, .1]]
        collar, shoulder, elbow, wrist = (13, 16, 18, 20) if side == 0 else (14, 17, 19, 21)
        rest[[collar, shoulder, elbow, wrist]] = [[x * .5, 1.38, 0], [x * 2, 1.4, 0], [x * 5, 1.4, 0], [x * 7.5, 1.4, 0]]
    rest[[3, 6, 9, 12, 15]] = [[0, 1.05, 0], [0, 1.18, 0], [0, 1.3, 0], [0, 1.45, 0], [0, 1.55, 0]]
    return rest


def kneel(n=40, knee_height=.05, knee_speed=0.):
    """Feet planted on the floor (y = 0), both knees hovering ``knee_height`` above it."""
    rest = rest_pose()
    root = np.tile(rest[0], (n, 1)).astype(np.float32)
    quat = np.zeros((n, 22, 4), np.float32)
    quat[..., 0] = 1
    soles = np.zeros((n, 4, 3))
    soles[:, :2, 0], soles[:, 2:, 0] = .09, -.09
    knees = np.zeros((n, 2, 3))
    knees[:, 0, 0], knees[:, 1, 0] = .09, -.09
    knees[:, :, 1] = knee_height
    knees[:, :, 2] = .3 + knee_speed / 30. * np.arange(n)[:, None]
    active = np.ones((n, 2), bool)
    return rest, root, quat, soles, active, knees


class BodyContactsTest(unittest.TestCase):
    def plan(self, knees):
        return BodyContacts(knees, [('knee', 0), ('knee', 1)], 30., level=knees[..., 1])

    def test_hovering_knees_ground_the_whole_body(self):
        rest, root, quat, soles, active, knees = kneel()
        plan = self.plan(knees)
        shift = np.zeros((len(root), 3))
        out, floor = plan.ground(rest, root, quat, soles, active, shift, 0., 30., 'flat')
        self.assertEqual(floor, 0.)
        self.assertEqual(plan.report()['contact_frames'], {'knee_L': len(root), 'knee_R': len(root)})
        np.testing.assert_allclose(out[:, 1], -.05, atol=1e-6)
        np.testing.assert_array_equal(out[:, [0, 2]], 0.)
        # the root never pushes a grounded knee below the floor
        self.assertTrue(np.all(knees[..., 1].min(1) + out[:, 1] >= floor - 1e-6))

    def test_fast_moving_knee_is_not_a_contact(self):
        rest, root, quat, soles, active, knees = kneel(knee_speed=1.)
        plan = self.plan(knees)
        shift = np.zeros((len(root), 3))
        out, _ = plan.ground(rest, root, quat, soles, active, shift, 0., 30., 'flat')
        self.assertEqual(sum(plan.report()['contact_frames'].values()), 0)
        np.testing.assert_array_equal(out, shift)

    def test_body_root_offset_is_rate_limited(self):
        rest, root, quat, soles, active, knees = kneel(n=60)
        knees[:30, :, 1] = .30                     # knees come down onto the floor at frame 30
        plan = self.plan(knees)
        out, _ = plan.ground(rest, root, quat, soles, active, np.zeros((60, 3)), 0., 30., 'flat')
        self.assertLessEqual(np.abs(np.diff(out[:, 1])).max(), .03 + 1e-9)

    def test_limit_drop_keeps_supported_frames(self):
        rest, root, quat, soles, active, knees = kneel()
        plan = self.plan(knees)
        plan.ground(rest, root, quat, soles, active, np.zeros((len(root), 3)), 0., 30., 'flat')
        drop = np.full(len(root), .04, np.float32)
        np.testing.assert_allclose(plan.limit_drop(drop), 0., atol=1e-7)

    def test_helpers(self):
        self.assertEqual(intervals(np.array([0, 1, 1, 0, 1], bool)), [(1, 3), (4, 5)])
        w = taper(np.array([0, 0, 0, 1, 0, 0, 0], bool), 2)
        self.assertEqual(w[3], 1.)
        self.assertTrue(0 < w[2] < 1 and w[0] == 0)

    def test_ground_target_matches_flat_support(self):
        n = 20
        target = correction.ground_target(np.full(n, .07), np.ones(n, bool), 0., 30.)
        np.testing.assert_allclose(target, -.07, atol=1e-9)


if __name__ == "__main__":
    unittest.main()
