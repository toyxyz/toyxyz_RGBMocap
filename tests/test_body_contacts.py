"""Model-free tests for the knee / shin / buttock / elbow contact extension."""

import unittest

import numpy as np

from mocap import correction
from mocap.body_contacts import (BodyContacts, enabled, hand_points, hand_vertices, intervals, layout_codes,
                                 layout_from_codes, options_config, role_weights, taper)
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


def lift_left_knee(quat, frames, degrees=-70.):
    """Raise the left thigh (hip about x) on ``frames``: the knee leaves the floor."""
    from scipy.spatial.transform import Rotation
    quat[frames, 1] = Rotation.from_euler('x', degrees, degrees=True).as_quat()[[3, 0, 1, 2]]


class BodyContactOptionsTest(unittest.TestCase):
    """Hand Floor Guard and Knee Pin: Body Contact sub-options, off by default."""

    def grounded(self, n=60, config=None, knees=None, fps=30.):
        rest, root, quat, soles, active, kn = kneel(n)
        plan = BodyContacts(kn if knees is None else knees, [('knee', 0), ('knee', 1)], fps, level=(kn if knees is None else knees)[..., 1],
                            config=config)
        plan.ground(rest, root, quat, soles, active, np.zeros((n, 3)), 0., fps, 'flat')
        return plan, rest, root, quat

    def test_sub_options_off_leave_the_pose_unchanged(self):
        plan, rest, root, quat = self.grounded()
        before = quat.copy()
        points = np.tile([[0., -2., 0.]], (2, 4, 1))           # far below the floor
        report = {'hand_lock': {}, 'floor': 0.}
        from mocap.body_contacts import finish
        finish(plan, root, quat, report, hand_points=points)
        np.testing.assert_array_equal(quat, before)
        self.assertNotIn('pin_segments', report['body_contacts'])
        self.assertNotIn('hand_floor_frames', report['body_contacts'])

    def test_hand_floor_guard_lifts_a_sunk_hand_with_the_arm_only(self):
        n = 40
        plan, rest, _, quat = self.grounded(n, config=dict(hand_floor_guard=True))
        root = np.tile(rest[0] - [0, 1.37, 0], (n, 1)).astype(np.float32)      # wrists 3 cm above the floor
        points = np.zeros((2, 3, 3))
        points[0] = [[0, -.06, 0], [.04, -.05, 0], [.02, 0, 0]]                 # left palm reaches 3 cm below it
        points[1] = [[0, .05, 0], [.04, .06, 0], [.02, .1, 0]]                  # right hand stays above
        before = quat.copy()
        self.assertTrue(plan.hand_floor(root, quat, 0., points))
        joints, world = correction.fk(rest, root, quat)
        lowest = (joints[:, 20, None, 1] + np.einsum('tij,kj->tki', world[:, 20], points[0])[..., 1]).min(1)
        self.assertGreater(lowest.min(), -.005)
        np.testing.assert_array_equal(quat[:, :16], before[:, :16])            # legs, root and trunk untouched
        np.testing.assert_array_equal(quat[:, [17, 19, 21]], before[:, [17, 19, 21]])
        self.assertEqual(plan.report()['hand_floor_frames'], n)

    def test_hand_floor_guard_keeps_hand_lock_frames(self):
        n = 40
        plan, rest, _, quat = self.grounded(n, config=dict(hand_floor_guard=True))
        root = np.tile(rest[0] - [0, 1.37, 0], (n, 1)).astype(np.float32)
        points = np.tile([[[0, -.06, 0]], [[0, .2, 0]]], (1, 1, 1))
        before = quat.copy()
        plan.hand_floor(root, quat, 0., points, [{'foot': 0, 'start': 15, 'end': 25}])
        np.testing.assert_array_equal(quat[15:25], before[15:25])
        joints, _ = correction.fk(rest, root, quat)
        self.assertLessEqual(np.abs(np.diff(joints[:, 20, 1])).max(), .02 + 1e-4)
        self.assertGreater(joints[0, 20, 1], rest[20, 1] - 1.37 + .02)

    def test_hand_floor_guard_ramps_the_raise(self):
        n = 60
        plan, rest, _, quat = self.grounded(n, config=dict(hand_floor_guard=True))
        root = np.tile(rest[0] - [0, 1.37, 0], (n, 1)).astype(np.float32)
        points = np.tile([[[0, .2, 0]]], (n, 2, 1, 1))
        points[30:33, 0, 0, 1] = -.12                                          # a 9 cm dip on three frames
        plan.hand_floor(root, quat, 0., points)
        joints, _ = correction.fk(rest, root, quat)
        self.assertLessEqual(np.abs(np.diff(joints[:, 20, 1])).max(), .02 + 1e-4)

    def test_hand_floor_guard_limits_elbow_steps_near_arm_extension(self):
        from scipy.spatial.transform import Rotation

        for fps in (30, 60, 120):
            with self.subTest(fps=fps):
                n = 2 * fps
                rest, root, quat, soles, planted, knees = kneel(n)
                quat[:, 16] = Rotation.from_euler('z', -60., degrees=True).as_quat()[[3, 0, 1, 2]]
                before, world = correction.fk(rest, root, quat)
                root[:, 1] += .03 - before[0, 20, 1]
                before, _ = correction.fk(rest, root, quat)
                points = np.zeros((n, 2, 1, 3))
                points[fps:fps + round(fps * 4 / 30), 0, 0] = world[0, 20].T @ [0., -.11, 0.]
                plan = BodyContacts(knees, [('knee', 0), ('knee', 1)], fps, config=dict(hand_floor_guard=True))
                plan.ground(rest, root, quat, soles, planted, np.zeros((n, 3)), 0., fps, 'flat')
                original_pose = quat.copy()
                lock = {'foot': 0, 'start': fps + round(fps * 10 / 30), 'end': fps + round(fps * 19 / 30)}
                self.assertTrue(plan.hand_floor(root, quat, 0., points, [lock]))
                j, _ = correction.fk(rest, root, quat)
                added = j - before
                step = np.linalg.norm(np.diff(added[:, 18], axis=0), axis=1)
                self.assertLessEqual(step.max(), .02 * 30. / fps + 1e-6)
                self.assertGreater(added[fps, 20, 1], .03)
                np.testing.assert_array_equal(quat[lock['start']:lock['end']], original_pose[lock['start']:lock['end']])

    def test_hand_floor_guard_whole_clip_track_is_the_whole_clip_option(self):
        n = 40
        points = np.zeros((2, 3, 3))
        points[0] = [[0, -.06, 0], [.04, -.05, 0], [.02, 0, 0]]
        points[1] = [[0, .05, 0], [.04, .06, 0], [.02, .1, 0]]
        results = []
        for config in (dict(hand_floor_guard=True), dict(hand_floor_guard=True, hand_floor_ranges=[(0, n)])):
            plan, rest, _, quat = self.grounded(n, config=config)
            root = np.tile(rest[0] - [0, 1.37, 0], (n, 1)).astype(np.float32)
            self.assertTrue(plan.hand_floor(root, quat, 0., points))
            results.append((quat, plan.report()['hand_floor_frames'], plan.report()['hand_floor_residual_max_m']))
        np.testing.assert_array_equal(results[0][0], results[1][0])
        self.assertEqual(results[0][1:], results[1][1:])

    def test_hand_floor_guard_track_acts_only_inside_and_eases_at_its_edges(self):
        n = 120
        plan, rest, _, quat = self.grounded(n, config=dict(hand_floor_guard=True, hand_floor_ranges=[(20, 100)]))
        root = np.tile(rest[0] - [0, 1.37, 0], (n, 1)).astype(np.float32)      # wrists 3 cm above the floor
        points = np.tile([[[0, -.12, 0]], [[0, .2, 0]]], (1, 1, 1))              # the left palm 9 cm below it, every frame
        quat[:, 16:22] = [-1, 0, 0, 0]          # the same pose written with the other sign: the arm solve would rewrite it
        before = quat.copy()
        self.assertTrue(plan.hand_floor(root, quat, 0., points))
        np.testing.assert_array_equal(quat[:20], before[:20])                  # outside: the guard-off arms, to the bit
        np.testing.assert_array_equal(quat[100:], before[100:])
        joints, _ = correction.fk(rest, root, quat)
        start, _ = correction.fk(rest, root, before)
        raised = joints[:, 20, 1] - start[:, 20, 1]
        # The edges sit on a hand 9 cm in the floor: the raise eases in and out inside the interval, by at most
        # hand_edge_step (5 mm) a frame and over more than ramp (6 frames), within the guard's bound on the elbow.
        self.assertLessEqual(np.abs(np.diff(raised)).max(), .005 + 1e-6)
        self.assertLess(max(raised[26], raised[93]), raised[60] - .01)
        self.assertGreater(raised[50:70].min(), .05)
        self.assertLessEqual(np.linalg.norm(np.diff(joints[:, 18] - start[:, 18], axis=0), axis=1).max(), .02 + 1e-6)
        self.assertEqual(plan.report()['hand_floor_frames'], 80)

    def test_edge_ease_lasts_at_least_its_shortest_and_keeps_its_step(self):
        from mocap.body_contacts import edge_ease
        inside = np.zeros(100, bool)
        inside[30:70] = True
        flat = edge_ease(inside, np.zeros(100), .005, 6, 48)                   # nothing raised at the edges: the shortest
        np.testing.assert_array_equal(flat[~inside], 0.)
        self.assertTrue(((0 < flat[30:36]) & (flat[30:36] < 1) & (0 < flat[64:70]) & (flat[64:70] < 1)).all())
        np.testing.assert_array_equal(flat[36:64], 1.)
        for depth in (.02, .04, .09):                                          # deeper: longer, by at most step a frame
            raise_ = np.full(100, depth) * edge_ease(inside, np.full(100, depth), .005, 6, 48)
            self.assertLessEqual(np.abs(np.diff(raise_)).max(), .005)
        np.testing.assert_array_equal(edge_ease(np.ones(100, bool), np.full(100, .04), .005, 6, 48), 1.)  # no edge
        long = np.zeros(200, bool)
        long[10:190] = True
        capped = edge_ease(long, np.ones(200), .005, 6, 48)                     # at most the longest
        self.assertLess(capped[57], 1.)
        np.testing.assert_array_equal(capped[58:142], 1.)

    def test_hand_floor_guard_track_ignores_a_penetration_outside_it(self):
        n = 60
        plan, rest, _, quat = self.grounded(n, config=dict(hand_floor_guard=True, hand_floor_ranges=[(20, 40)]))
        root = np.tile(rest[0] - [0, 1.37, 0], (n, 1)).astype(np.float32)
        points = np.tile([[[0, .2, 0]]], (n, 2, 1, 1))
        points[14:20, 0, 0, 1] = -.12                                          # a dip just before the interval
        points[40:46, 0, 0, 1] = -.12                                          # and just after it
        before = quat.copy()
        self.assertFalse(plan.hand_floor(root, quat, 0., points))
        np.testing.assert_array_equal(quat, before)
        self.assertEqual(plan.report()['hand_floor_residual_max_m'], 0.)       # only the frames inside are reported

    def test_hand_floor_guard_ranges_are_independent(self):
        for fps in (30, 60, 120):
            scale = fps // 30
            n = 200 * scale
            early = (10 * scale, 60 * scale)
            for late in ((120 * scale, 134 * scale), (early[1] + 1, 74 * scale)):
                with self.subTest(fps=fps, late=late):
                    outputs = []
                    for ranges in ([late], [early, late]):
                        plan, rest, _, quat = self.grounded(n, fps=fps, config=dict(
                            hand_floor_guard=True, hand_floor_ranges=ranges))
                        root = np.tile(rest[0] - [0, 1.37, 0], (n, 1)).astype(np.float32)
                        points = np.tile([[[0, .2, 0]]], (n, 2, 1, 1))
                        points[slice(*early), 0, 0, 1] = -.25
                        points[slice(*late), 0, 0, 1] = -.06
                        base, _ = correction.fk(rest, root, quat)
                        plan.hand_floor(root, quat, 0., points)
                        raised, _ = correction.fk(rest, root, quat)
                        outputs.append(raised[slice(*late), 20, 1] - base[slice(*late), 20, 1])
                    self.assertGreater(outputs[0].max(), .01)
                    np.testing.assert_array_equal(*outputs)

    def test_ranged_stay_in_place_preserves_the_incoming_foot_locks(self):
        try:
            correction.backend()
        except (ImportError, OSError, RuntimeError) as exc:
            self.skipTest(str(exc))
        from mocap.stay_in_place import prepare

        for fps in (24, 30, 60, 120):
            n = round(160 * fps / 30)
            first, end = round(50 * fps / 30), round(145 * fps / 30)
            travel = np.arange(n) * .15 / fps
            for mode in ('flat', 'multi_level'):
                with self.subTest(fps=fps, mode=mode):
                    rest, root, quat, _, _, _ = kneel(n)
                    root[:, 0] += travel
                    probes = np.broadcast_to(travel[:, None, None] * [1, 0, 0],
                                             (n, 4, 3)).copy()
                    probes[:, :, 0] += [-.1, -.1, .1, .1]
                    probes[:, :, 2] = [0., .2, 0., .2]
                    scores = np.ones((n, 4))
                    manual = [[(0, n)], [(0, n)]]
                    settings = dict(fps=fps, floor=0., contact_ranges=manual, mode=mode)
                    baseline = correction.correct_arrays(rest, root, quat, probes, scores, **settings)
                    shifted_root, shifted_probes = root.copy(), probes.copy()
                    plan = prepare(correction_options({'stay_in_place': True, 'mode': mode}),
                                   shifted_root, shifted_probes, scores, fps, 0., manual, track=[(first, end)])
                    reference = correction.prepare_contacts(probes, scores, fps, 0., contact_ranges=manual, mode=mode)
                    np.testing.assert_array_equal(plan.contacts[1], reference[1])
                    ranged = correction.correct_arrays(rest, shifted_root, quat, shifted_probes, scores,
                                                       stay_plan=plan, **settings)
                    np.testing.assert_array_equal(ranged[0][:first, [0, 2]], baseline[0][:first, [0, 2]])
                    self.assertLess(abs(ranged[0][end - 1, 0] - ranged[0][first, 0]), .01)
                    if fps == 30:
                        original_joints, _ = correction.fk(rest, baseline[0], baseline[1])
                        ranged_joints, _ = correction.fk(rest, ranged[0], ranged[1])
                        prefix_delta = np.linalg.norm(ranged_joints[:first] - original_joints[:first], axis=-1)
                        self.assertLess(prefix_delta.max(), .001)

    def test_empty_hand_floor_guard_track_acts_on_no_frame(self):
        config = options_config(correction_options({'body_contact': True, 'hand_floor_guard': True}), {'hand_floor_guard': []})
        self.assertEqual(config['hand_floor_ranges'], [])
        plan, rest, _, quat = self.grounded(30, config=config)
        root = np.tile(rest[0] - [0, 1.37, 0], (30, 1)).astype(np.float32)
        before = quat.copy()
        self.assertFalse(plan.hand_floor(root, quat, 0., np.tile([[[0, -.12, 0]]], (2, 1, 1))))
        np.testing.assert_array_equal(quat, before)

    def test_hand_floor_guard_track_needs_the_guard(self):
        n = 30
        plan, rest, _, quat = self.grounded(n, config=dict(hand_floor_guard=False, hand_floor_ranges=[(0, 10)]))
        root = np.tile(rest[0] - [0, 1.37, 0], (n, 1)).astype(np.float32)
        before = quat.copy()
        self.assertFalse(plan.hand_floor(root, quat, 0., np.tile([[[0, -.12, 0]]], (2, 1, 1))))
        np.testing.assert_array_equal(quat, before)
        tracks = {'hand_floor_guard': [(3, 9)], 'knee_0': [(0, 2)]}
        self.assertEqual(options_config(correction_options({'hand_floor_guard': True}), tracks),
                         dict(hand_floor_guard=True, knee_pin=False, hand_floor_ranges=[(3, 9)]))
        self.assertEqual(options_config(correction_options(), {'knee_0': [(0, 2)]}), dict(hand_floor_guard=False, knee_pin=False))

    def test_knee_pin_holds_the_knee_and_splits_at_a_lifted_knee(self):
        n = 60
        rest, root, quat, soles, active, knees = kneel(n)
        knees[25:31, 0, 1] = .30                                               # the left knee lifts for six frames
        lift_left_knee(quat, slice(25, 31))
        segments = {}
        for travel in (.05, 10.):
            plan = BodyContacts(knees, [('knee', 0), ('knee', 1)], 30., level=knees[..., 1],
                                config=dict(knee_pin=True, pin_travel=travel))
            plan.ground(rest, root, quat, soles, active, np.zeros((n, 3)), 0., 30., 'flat')
            q = quat.copy()
            plan.pin_legs(root, q, 0.)
            segments[travel] = [(s['start'], s['end']) for s in plan.report()['pin_segments'] if s['side'] == 0]
            np.testing.assert_array_equal(q[:, [0, 3, 6, 9, 12, 15, 16, 17, 18, 19, 20, 21]],
                                          quat[:, [0, 3, 6, 9, 12, 15, 16, 17, 18, 19, 20, 21]])
        self.assertEqual(segments[.05], [(0, 25), (31, 60)])                    # no pin across the moving knee
        self.assertEqual(segments[10.], [(0, 60)])

    def test_knee_pin_keeps_the_planted_leg_pose(self):
        n = 60
        rest, root, quat, soles, planted, _ = kneel(n)
        quat[:, 4] = [np.cos(np.pi / 3), np.sin(np.pi / 3), 0., 0.]
        joints, _ = correction.fk(rest, root, quat)
        root += [.09, .08, 0.] - joints[:, 7]
        joints, _ = correction.fk(rest, root, quat)
        knees = joints[:, [4]].copy()
        knees[:, 0, 1] -= .08
        plan = BodyContacts(knees, [('knee', 0)], 30., config=dict(knee_pin=True),
                            ranges={('knee', 0): [(0, n)]})
        plan.ground(rest, root, quat, soles, planted, np.zeros((n, 3)), 0., 30., 'flat')
        before = quat.copy()
        plan.pin_legs(root, quat, 0.)
        np.testing.assert_array_equal(quat, before)

    def test_knee_pin_reduces_sliding_on_a_free_leg(self):
        from scipy.spatial.transform import Rotation

        n = 60
        rest, root, quat, soles, planted, _ = kneel(n)
        quat[:, 1] = Rotation.from_euler('x', -30., degrees=True).as_quat()[[3, 0, 1, 2]]
        quat[:, 4] = Rotation.from_euler('x', 100., degrees=True).as_quat()[[3, 0, 1, 2]]
        j, _ = correction.fk(rest, root, quat)
        root[:, 0] += np.linspace(-.03, .03, n)
        root[:, 1] += .08 - j[0, 4, 1]
        j, _ = correction.fk(rest, root, quat)
        knees = j[:, [4]].copy()
        knees[..., 1] -= .08
        planted[:, 0] = False
        plan = BodyContacts(knees, [('knee', 0)], 30., config=dict(knee_pin=True))
        plan.ground(rest, root, quat, soles, planted, np.zeros((n, 3)), 0., 30., 'flat')
        before = quat.copy()
        plan.pin_legs(root, quat, 0.)
        solved_j, solved_g = correction.fk(rest, root, quat)
        patch = solved_j[:, 4] + np.einsum('tij,tj->ti', solved_g[:, 4], plan.offsets[:, 0])
        self.assertLess(np.ptp(patch[:, 0]), .02)
        self.assertGreaterEqual(patch[:, 1].min(), -1e-5)
        np.testing.assert_array_equal(quat[:, [2, 5, 8]], before[:, [2, 5, 8]])

    def test_knee_pin_respects_a_manual_gap_at_each_motion_rate(self):
        for fps in (30, 60, 120):
            with self.subTest(fps=fps):
                n = 2 * fps
                rest, root, quat, soles, planted, knees = kneel(n)
                planted[:] = False
                start, end = fps, fps + fps // 5
                expected = [(0, start), (end, n)]
                plan = BodyContacts(knees[:, :1], [('knee', 0)], fps, config=dict(knee_pin=True),
                                    ranges={('knee', 0): expected})
                plan.ground(rest, root, quat, soles, planted, np.zeros((n, 3)), 0., fps, 'flat')
                j, g = correction.fk(rest, root, quat)
                ids, *_, segments = plan._pin_plan(0, j, g, 0., round(.2 * fps))
                self.assertEqual([(seg['start'], seg['end']) for seg in segments], expected)
                self.assertFalse(((ids >= start) & (ids < end)).any())
                before = quat.copy()
                plan.pin_legs(root, quat, 0.)
                np.testing.assert_array_equal(quat[start:end], before[start:end])

    def test_knee_pin_rejection_on_last_pass_keeps_incoming_pose(self):
        from unittest.mock import patch
        from scipy.spatial.transform import Rotation

        n = 90
        rest, root, quat, soles, planted, knees = kneel(n)
        planted[:] = False
        plan = BodyContacts(knees[:, :1], [('knee', 0)], 30., config=dict(knee_pin=True))
        plan.ground(rest, root, quat, soles, planted, np.zeros((n, 3)), 0., 30., 'flat')
        rejected_frames = iter([0, 1, 2, 3, 4, 5])
        before = quat.copy()

        def reject_one(leg, root, source, ids, cols, weights, anchor, material, floor):
            local = source[ids].copy()
            local[:, 1] = Rotation.from_euler('x', .1).as_matrix()
            return local, np.zeros(len(ids), bool), ids == next(rejected_frames)

        with patch.object(plan, '_pin_leg', side_effect=reject_one) as solve:
            plan.pin_legs(root, quat, 0.)
        self.assertEqual(solve.call_count, 6)
        np.testing.assert_array_equal(quat[:6], before[:6])
        self.assertFalse(np.array_equal(quat[-1], before[-1]))

    def test_knee_pin_rejects_a_new_floor_penetration_after_ik(self):
        from scipy.spatial.transform import Rotation
        from mocap.body_contacts import _fk_local
        from mocap.mixamo_rig import align

        n = 30
        rest = rest_pose()
        rest[4] = rest[1] + [0., -.5, 0.]
        rest[7] = rest[4] + [0., -.4, 0.]
        root = np.tile(rest[0] + [0., -.48, 0.], (n, 1))
        source = np.tile(np.eye(3), (n, 22, 1, 1))
        source[:, 1] = align([0., -.5, 0.], [.3, -.4, 0.])
        source[:, 4] = Rotation.from_euler('x', 58., degrees=True).as_matrix()
        q = Rotation.from_matrix(source.reshape(-1, 3, 3)).as_quat().reshape(n, 22, 4)[..., [3, 0, 1, 2]]
        j, _ = correction.fk(rest, root, q)
        plan = BodyContacts(j[:, [4]], [('knee', 0)], 30., config=dict(knee_pin=True))
        plan.ground(rest, root, q, np.zeros((n, 4, 3)), np.zeros((n, 2), bool), np.zeros((n, 3)), 0., 30., 'flat')
        ids = np.arange(n)
        anchor = np.tile([.24, 0., .26], (n, 1))
        local, _, rejected = plan._pin_leg((1, 4, 7), root, source, ids, np.zeros(n, int), np.full(n, .5),
                                           anchor, np.zeros((n, 3)), 0.)
        solved, _ = _fk_local(rest, root, local, correction.PARENTS)
        np.testing.assert_allclose(j[:, 4, 1], 0., atol=1e-8)
        self.assertLess(solved[0, 4, 1], -.01)
        self.assertTrue(rejected.all())

    def test_helpers(self):
        self.assertEqual(options_config(correction_options()), dict(hand_floor_guard=False, knee_pin=False))
        weights = np.zeros((7, 22))
        weights[[0, 1, 2], 20] = 1
        weights[[3, 4], 21] = 1
        weights[[5, 6], 0] = 1
        np.testing.assert_array_equal(hand_vertices(weights), [[0, 2], [3, 4]])
        self.assertIsNone(hand_vertices(np.zeros((3, 22))))
        rest = rest_pose()
        np.testing.assert_allclose(hand_points(rest[[[20], [21]]] + .01, rest), .01)


class BodyContactOptionTest(unittest.TestCase):
    def test_option_is_off_by_default_and_flat_ground_only(self):
        self.assertFalse(correction_options()['body_contact'])
        self.assertFalse(correction_options()['hand_floor_guard'])
        self.assertFalse(correction_options()['knee_pin'])
        self.assertTrue(correction_options({'knee_pin': True})['knee_pin'])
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
        for flag, key in (('--hand-floor-guard', 'hand_floor_guard'), ('--knee-pin', 'knee_pin')):
            self.assertTrue(getattr(parser().parse_args(['correct', 'project', flag]), key))
            self.assertFalse(getattr(parser().parse_args(['correct', 'project', '--no-' + flag[2:]]), key))
            self.assertIsNone(getattr(parser().parse_args(['correct', 'project']), key))
            self.assertEqual(arguments[arguments.index(flag) + 1], '0')
            on = correction_arguments(correction_options({'body_contact': True, key: True}))
            self.assertEqual(on[on.index(flag) + 1], '1')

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
