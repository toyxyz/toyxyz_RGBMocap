"""Model-free tests for the knee / shin / buttock / elbow contact extension."""

import unittest

import numpy as np

from mocap import correction
from mocap.body_contacts import (BodyContacts, enabled, intervals, layout_codes, layout_from_codes, role_weights,
                                 taper)
from mocap.correction_settings import correction_options


def native_backend():
    try:
        correction.backend()
    except (RuntimeError, OSError, ImportError):
        return False
    return True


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

    def test_upper_clearance_keeps_hand_and_foot_locks_and_adds_markers(self):
        n = 40
        _, root, quat, *_ = kneel(n)
        layout = [('head', 0), ('shoulder', 0), ('shoulder', 1)]
        probes = np.zeros((n, len(layout), 3))
        probes[..., 1] = .6
        probes[8:15, 0, 1] = -.075
        probes[22:26, 1, 1] = -.065
        probes[29:33, 2, 1] = -.055
        locks = [{'start': 10, 'end': 11}, {'start': 23, 'end': 24}]
        plan = BodyContacts(probes, layout, 30.)
        before = root.copy()
        plan.apply_upper_clearance(root, quat, 0., locks, lambda roots, quats: (probes, None))
        added = root[:, 1] - before[:, 1]
        np.testing.assert_array_equal(root[[10, 23]], before[[10, 23]])
        self.assertLessEqual(np.abs(np.diff(added)).max(), .03 + 1.e-6)
        self.assertGreater(added[13], .06)
        self.assertGreater(added[31], .04)
        report = plan.report()
        self.assertEqual(report['contact_frames'], {'head_C': 7, 'shoulder_L': 4, 'shoulder_R': 4})
        self.assertEqual({segment['kind'] for segment in report['segments']}, {'head', 'shoulder'})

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


    def test_presets_change_contact_timing(self):
        rest, root, quat, soles, active, knees = kneel(n=60, knee_height=.08)
        knees[20:23, :, 1] = .30                      # a three-frame dropout inside the stance
        frames = {}
        for preset in ('weak', 'normal', 'strong'):
            plan = BodyContacts(knees, [('knee', 0), ('knee', 1)], 30., level=knees[..., 1], preset=preset)
            plan.ground(rest, root, quat, soles, active, np.zeros((60, 3)), 0., 30., 'flat')
            frames[preset] = sum(plan.report()['contact_frames'].values())
        self.assertEqual(frames['weak'], 0)            # 8 cm is above the weak knee height
        self.assertLess(frames['normal'], frames['strong'])
        self.assertEqual(frames['strong'], 120)        # strong bridges the dropout

    def test_elbow_on_the_floor_becomes_a_wrist_goal(self):
        rest = rest_pose()
        n = 30
        root = np.tile(rest[0] - [0, rest[18, 1] - .03, 0], (n, 1)).astype(np.float32)    # left elbow 3 cm above y = 0
        quat = np.zeros((n, 22, 4), np.float32)
        quat[..., 0] = 1
        joints, _ = correction.fk(rest, root, quat)
        elbows = joints[:, [18, 19]].astype(np.float64)
        elbows[:, 1, 1] += .5                           # the right elbow stays up
        soles = np.zeros((n, 4, 3))
        plan = BodyContacts(elbows, [('elbow', 0), ('elbow', 1)], 30., level=elbows[..., 1])
        plan.ground(rest, root, quat, soles, np.ones((n, 2), bool), np.zeros((n, 3)), 0., 30., 'flat')
        before = quat.copy()
        self.assertTrue(plan.arm_goals(root, quat, [], 0.))
        after, _ = correction.fk(rest, root, quat)
        self.assertLess(after[n // 2, 18, 1], elbows[n // 2, 0, 1] - .01)
        np.testing.assert_array_equal(quat[:, [0, 3, 6, 9, 12, 15]], before[:, [0, 3, 6, 9, 12, 15]])
        np.testing.assert_array_equal(quat[:, [1, 2, 4, 5, 7, 8]], before[:, [1, 2, 4, 5, 7, 8]])
        self.assertGreater(plan.report()['arm_goal_frames'], 0)

    @unittest.skipUnless(native_backend(), 'native Motion Correction module is not built')
    def test_plan_without_contacts_matches_correction_without_body_contact(self):
        rest, root, quat, soles, active, knees = kneel(n=50)
        knees[..., 1] = .40                             # knees never come down
        probes = soles.astype(np.float32)
        probabilities = np.ones((50, 4), np.float32)
        reference = correction.correct_arrays(rest, root, quat, probes, probabilities, 30.)
        plan = BodyContacts(knees, [('knee', 0), ('knee', 1)], 30., level=knees[..., 1])
        result = correction.correct_arrays(rest, root, quat, probes, probabilities, 30., body=plan)
        np.testing.assert_array_equal(result[0], reference[0])
        np.testing.assert_array_equal(result[1], reference[1])
        self.assertEqual(sum(result[2]['body_contacts']['contact_frames'].values()), 0)


class BodyContactOptionTest(unittest.TestCase):
    def test_option_is_off_by_default_and_flat_ground_only(self):
        self.assertFalse(correction_options()['body_contact'])
        self.assertTrue(correction_options({'body_contact': True})['body_contact'])
        self.assertTrue(enabled(correction_options({'body_contact': True})))
        self.assertFalse(enabled(correction_options({'body_contact': True, 'mode': 'multi_level'})))
        self.assertFalse(enabled(correction_options()))

    def test_role_weights_fold_children_into_their_role(self):
        parents = [-1, 0, 1, 2, 2]                      # joint 3, 4 (e.g. fingers) hang below role 2
        weights = np.array([[1., 0, 0, 0, 0], [0, 0, .5, .25, .25], [0, .2, 0, 0, .8]])
        out = role_weights(weights, parents, roles=(0, 1, 2))
        np.testing.assert_allclose(out, [[1, 0, 0], [0, 0, 1], [0, .2, .8]])

    def test_layout_codes_round_trip(self):
        layout = [('elbow', 1), ('hip', 0), ('knee', 0), ('thigh', 1)]
        self.assertEqual(layout_from_codes(layout_codes(layout)), layout)

    def test_cli_and_worker_arguments(self):
        from mocap.cli import parser
        from mocap.workflow_jobs import correction_arguments
        self.assertTrue(parser().parse_args(['correct', 'project', '--body-contact']).body_contact)
        self.assertFalse(parser().parse_args(['correct', 'project', '--no-body-contact']).body_contact)
        self.assertIsNone(parser().parse_args(['correct', 'project']).body_contact)
        arguments = correction_arguments(correction_options({'body_contact': True}))
        self.assertEqual(arguments[arguments.index('--body-contact') + 1], '1')

    def test_cli_correct_keeps_or_changes_the_saved_option(self):
        from unittest.mock import patch
        from mocap import cli_workflows as workflows
        from mocap.cli import parser
        existing = {'correction': dict(body_contact=True)}
        with patch.object(workflows, 'saved', return_value=None):
            _, kept, _ = workflows.chosen_settings(parser().parse_args(['correct', 'take']), existing)
            _, off, _ = workflows.chosen_settings(parser().parse_args(['correct', 'take', '--no-body-contact']), existing)
        self.assertTrue(kept['body_contact'])
        self.assertFalse(off['body_contact'])


if __name__ == "__main__":
    unittest.main()
