import unittest

import numpy as np

from mocap.correction import prepare_contacts
from mocap.correction_settings import correction_options
from mocap.stay_in_place import horizontal_offset, prepare


def soles(travel):
    patches = np.zeros((len(travel), 4, 3), dtype=np.float64)
    patches[..., 0] = np.asarray(travel)[:, None] + [-.1, -.1, .1, .1]
    patches[..., 2] = [0., .2, 0., .2]
    return patches


class StayInPlaceTests(unittest.TestCase):
    def test_subtracts_shared_drift_and_preserves_flight_and_support_switch(self):
        probes = soles([0., .01, .02, .08, .19, .27, .28, .29, .30])
        active = np.array([(1, 0)] * 3 + [(0, 0)] * 2 + [(0, 1), (0, 1), (1, 1), (1, 0)], bool)
        shift = horizontal_offset(probes, active, 30.)
        np.testing.assert_allclose(shift[:, 0], [0., .01, .02, .02, .02, .02, .03, .04, .05])
        np.testing.assert_allclose(shift[:, 1:], 0., atol=1e-12)

    def test_heel_roll_and_conflicting_feet_do_not_pull_root(self):
        probes = soles(np.zeros(10))
        probes[:, 0, 1] = .1  # Only the left forefoot is planted.
        probes[:, 0, 0] += np.arange(10) * .03
        active = np.tile([True, False], (10, 1))
        np.testing.assert_allclose(horizontal_offset(probes, active, 30.), 0.)
        active[:, 1] = True
        probes[4:, 2:, 0] += .10  # A relative step conflicts with the other foot.
        np.testing.assert_allclose(horizontal_offset(probes, active, 30.), 0.)

    def test_manual_timing_and_raw_automatic_timing_survive_translation(self):
        travel = np.arange(30) * .005
        source = soles(travel)
        scores = np.ones((len(travel), 4))
        for mode in ('flat', 'multi_level'):
            with self.subTest(mode=mode):
                options = correction_options({'stay_in_place': True, 'mode': mode})
                automatic = prepare_contacts(source, scores, 60., mode=mode)[0]
                self.assertTrue(automatic.all())
                roots = np.column_stack((travel, np.linspace(1., 1.2, len(travel)), -travel))
                original = roots.copy()
                probes = source.copy()
                body_samples = roots[:, None].copy()
                result = prepare(options, roots, probes, scores, 60., None, [[], [(1, 26)]], body_samples)
                expected = np.zeros_like(automatic)
                expected[1:26, 1] = True
                np.testing.assert_array_equal(result.contacts[0], expected)
                self.assertTrue(all(result.automatic_ranges))
                np.testing.assert_allclose(roots[1:26, 0], travel[1])
                np.testing.assert_allclose(roots[:, 1:], original[:, 1:], atol=1e-12)
                np.testing.assert_allclose(body_samples[:, 0], roots)
                self.assertEqual(result.report['supported_edges'], 24)

    def test_disabled_and_empty_overrides_keep_input(self):
        travel = np.arange(20) * .005
        roots = np.column_stack((travel, travel, travel))
        original = roots.copy()
        probes = soles(travel)
        scores = np.ones((len(travel), 4))
        for options in (correction_options(), correction_options({'stay_in_place': True, 'foot_lock': False})):
            self.assertIsNone(prepare(options, roots, probes, scores, 30., None, None))
        result = prepare(correction_options({'stay_in_place': True}), roots, probes, scores, 30., None, [[], []])
        self.assertFalse(result.contacts[0].any())
        self.assertEqual(result.report['max_offset_m'], 0.)
        np.testing.assert_array_equal(roots, original)
        np.testing.assert_array_equal(probes, soles(travel))

    def test_automatic_anchor_splits_keep_timeline_boundaries(self):
        travel = np.arange(40) * .01
        scores = np.ones((len(travel), 4))
        for mode in ('flat', 'multi_level'):
            with self.subTest(mode=mode):
                options = correction_options({'stay_in_place': True, 'mode': mode})
                roots = np.column_stack((travel, np.ones_like(travel), travel))
                probes = soles(travel)
                result = prepare(options, roots, probes, scores, 30., None, None)
                self.assertGreater(len(result.automatic_ranges[0]), 2)
                for foot, ranges in enumerate(result.automatic_ranges):
                    self.assertEqual(ranges, [(s['start'], s['end']) for s in result.contacts[5] if s['foot'] == foot])
                np.testing.assert_allclose(roots[:, 0], 0., atol=1e-12)


class StayInPlaceTrackTests(unittest.TestCase):
    """The Stay in Place row of the timeline's Options group: the frames the correction works on."""

    def test_a_whole_clip_track_is_the_whole_clip_option(self):
        travel = np.cumsum(np.random.default_rng(4).normal(.004, .003, 40))
        active = np.ones((40, 2), bool)
        active[12:18, 1] = False
        np.testing.assert_array_equal(horizontal_offset(soles(travel), active, 30., [(0, 40)]),
                                      horizontal_offset(soles(travel), active, 30.))
        results = []
        for track in (None, [(0, 40)]):
            roots, probes = np.column_stack((travel, np.ones(40), travel)), soles(travel)
            plan = prepare(correction_options({'stay_in_place': True}), roots, probes, np.ones((40, 4)), 30., None, None,
                           track=track)
            results.append((roots, probes, plan.contacts[0], plan.automatic_ranges, plan.report['max_offset_m']))
        for whole, ranged in zip(*results):
            np.testing.assert_array_equal(whole, ranged)

    def test_a_track_removes_drift_inside_its_intervals_and_holds_it_outside(self):
        travel = np.arange(40) * .01
        roots, probes = np.column_stack((travel, np.ones(40), travel)), soles(travel)
        expected = np.zeros(40)                                   # before the first interval: unchanged
        expected[5:15] = travel[5:15] - travel[5]                 # inside: the drift of the steps inside is removed
        expected[15:25] = expected[14]                            # between and after: one held offset
        expected[25:35] = expected[14] + travel[25:35] - travel[25]
        expected[35:] = expected[34]
        shift = horizontal_offset(probes, np.ones((40, 2), bool), 30., [(25, 35), (5, 15)])
        np.testing.assert_allclose(shift[:, 0], expected, atol=1e-12)
        np.testing.assert_allclose(shift[:, 1:], 0., atol=1e-12)
        plan = prepare(correction_options({'stay_in_place': True}), roots, probes, np.ones((40, 4)), 30., None, None,
                       track=[(5, 15), (25, 35)])
        np.testing.assert_allclose(roots[:, 0], travel - expected, atol=1e-12)
        self.assertEqual(plan.report['ranges'], [[5, 15], [25, 35]])

    def test_an_empty_track_acts_as_the_option_off(self):
        travel = np.arange(20) * .005
        roots, probes = np.column_stack((travel, travel, travel)), soles(travel)
        self.assertIsNone(prepare(correction_options({'stay_in_place': True}), roots, probes, np.ones((20, 4)), 30., None,
                                  None, track=[]))
        np.testing.assert_array_equal(roots, np.column_stack((travel, travel, travel)))
        np.testing.assert_array_equal(probes, soles(travel))


class Geometry:
    """Stands in for the pipelines' SoleGeometry: two body regions; soles and regions sampled at the root."""
    body_layout = [('knee', 0), ('knee', 1)]
    rest = np.zeros((24, 3))

    def sample(self, root, quat):
        return (np.repeat(np.asarray(root, np.float32)[:, None], 4, 1),)

    def body_sample(self, root, quat):
        return np.repeat(np.asarray(root, np.float64)[:, None], 2, 1), np.zeros((len(root), 2))


class OptionTracksReachThePipelines(unittest.TestCase):
    """In each correction pipeline the saved option tracks reach the corrections they limit."""
    FRAMES = 8

    def run_pipeline(self, run, patches):
        import json
        import tempfile
        from contextlib import ExitStack
        from pathlib import Path
        from unittest import mock
        seen = {}

        class Stop(Exception):
            pass

        def stay_in_place(*args, track=None, **kwargs):
            seen['stay in place'] = track

        def body_contacts(*args, config=None, **kwargs):
            seen['hand floor guard'] = config.get('hand_floor_ranges')
            raise Stop

        options = correction_options({'stay_in_place': True, 'body_contact': True, 'hand_floor_guard': True})
        tracks = {'stay_in_place': [(2, 5)], 'hand_floor_guard': [(1, 3)], 'knee_0': [(0, 2)]}
        with ExitStack() as stack, tempfile.TemporaryDirectory() as folder:
            for target, value in {**patches, 'mocap.stay_in_place.prepare': stay_in_place,
                                  'mocap.body_contacts.BodyContacts': body_contacts,
                                  'mocap.foot_contacts.read_contact_edits': lambda *a: (None, dict(tracks), 'r', ''),
                                  'mocap.correction_settings.effective_options': lambda *a: options,
                                  'mocap.scene_floor.binding': lambda *a: None,
                                  'mocap.camera_alignment.read': lambda *a: None}.items():
                stack.enter_context(mock.patch(target, value))
            Path(folder, 'project.json').write_text(json.dumps({'fps': 30, 'frames': self.FRAMES}), encoding='utf-8')
            with self.assertRaises(Stop):
                run(Path(folder))
        return seen

    def test_flowhmr(self):
        from mocap import flow_correction
        n = self.FRAMES
        quat = np.zeros((n, 22, 4), np.float32)
        quat[..., 0] = 1
        motion = (None, Geometry(), np.zeros((n, 3), np.float32), quat, np.zeros((n, 4), np.float32))
        seen = self.run_pipeline(flow_correction.run, {
            'mocap.motion_tools.result_is_current': lambda *a: True,
            'mocap.flow_correction.file_stat': lambda *a: None,
            'mocap.flow_correction.motion_geometry': lambda *a, **k: motion})
        self.assertEqual(seen, {'stay in place': [(2, 5)], 'hand floor guard': [(1, 3)]})

    def test_exmr(self):
        import torch
        from unittest import mock
        from mocap import correction
        from mocap.motion_tools import RESULTS
        n = self.FRAMES
        self.addCleanup(torch.set_num_threads, torch.get_num_threads())
        filename, key = RESULTS['initial']                                     # the source file holds both
        params = {name: torch.zeros(n, size) for name, size in (('body_pose', 63), ('global_orient', 3), ('transl', 3), ('betas', 10))}
        files = {filename: {'net_outputs': {'static_conf_logits': torch.zeros(1, n, 6)}, key: params}}
        seen = self.run_pipeline(lambda project: correction.run(project, lambda *a, **k: None, 'corrected_initial'), {
            'mocap.mamma_body.body_path': lambda *a: 'body model',
            'mocap.result_artifacts.file_stat': lambda *a: None,
            'mocap.scene_floor.scene_root': lambda *a: None,
            'mocap.correction.SoleGeometry': lambda *a, **k: Geometry(),
            'smplx.SMPLX': mock.MagicMock(),
            'torch.load': lambda path, **k: files[path.name]})
        self.assertEqual(seen, {'stay in place': [(2, 5)], 'hand floor guard': [(1, 3)]})

    def test_gemx(self):
        # On a stand-in SOMA result: the twin has no GEM-X runtime, and no real GEM-X clip was corrected.
        from mocap import gemx_contact_solver
        from mocap.gemx_result import POSE
        from mocap.gemx_retarget import BODY
        n = self.FRAMES
        neutral = np.tile(np.eye(4), (len(BODY), 1, 1))
        neutral[:, :3, 3] = np.arange(len(BODY) * 3).reshape(-1, 3) * .01
        options = {'stay_in_place': True, 'body_contact': True, 'hand_floor_guard': True}

        def run(project):
            np.save(project / POSE, np.broadcast_to(neutral, (n, *neutral.shape)).copy())
            np.savez(project / 'plan.npz', probes=np.zeros((n, 4, 3)), palms=np.zeros((n, 2, 3)),
                     body_probes=np.zeros((n, 1, 3)), body_level=np.zeros((n, 1)), body_layout=np.array([[0, 0]]),
                     hand_points=np.zeros((2, 1, 3)))
            gemx_contact_solver.solve(project, project / 'plan.npz', project / 'out', project / 'report.json',
                                      lambda *a, **k: None)
        seen = self.run_pipeline(run, {
            'mocap.compute_policy.configure_worker_cpu': lambda *a: None,
            'mocap.gemx_result.manifest': lambda project: {'correction': options},
            'mocap.gemx_result.load_rig': lambda project: {'names': list(BODY), 'rest': neutral},
            'mocap.gemx_correct.context': lambda *a: None})
        self.assertEqual(seen, {'stay in place': [(2, 5)], 'hand floor guard': [(1, 3)]})


def march(frames=170, period=34, turn=0.):
    """Feet heel-to-forefoot along +Z (turning toward +X by ``turn`` radians), each lifted 13 of every 34 frames."""
    from scipy.spatial.transform import Rotation

    probes = soles(np.zeros(frames))
    active = np.ones((frames, 2), bool)
    for foot, phase in ((0, 0), (1, period // 2)):
        lifted = (np.arange(frames) + phase) % period >= period - 13
        active[:, foot] = ~lifted
        probes[lifted, 2 * foot:2 * foot + 2, 1] = .15
    turns = Rotation.from_rotvec(np.linspace(0., turn, frames)[:, None] * [0, 1, 0])
    probes = np.einsum('fij,fkj->fki', turns.as_matrix(), probes)
    roots = np.column_stack((np.zeros(frames), np.full(frames, .93), np.zeros(frames)))
    return roots, probes, active


class WalkFromMarchTests(unittest.TestCase):
    def test_each_alternating_step_moves_forward_within_reach_of_the_planted_foot(self):
        from mocap.contact_trajectory import runs
        from mocap.stay_in_place import MAX_PLANT_REACH, STEP_PER_PELVIS_HEIGHT, march_offset

        roots, probes, active = march()
        offset, step, steps = march_offset(roots, probes, active, 30.)
        self.assertEqual(steps, 8)
        self.assertGreater(step, .2)
        self.assertLessEqual(step, STEP_PER_PELVIS_HEIGHT * .93 + 1e-9)
        np.testing.assert_allclose(offset[:, :2], 0., atol=1e-9)
        self.assertTrue((np.diff(offset[:, 2]) >= -1e-9).all())
        self.assertAlmostEqual(offset[-1, 2], steps * step, places=3)
        for foot in range(2):
            for first, end in runs(active[:, foot]):
                self.assertLessEqual(offset[end - 1, 2] - offset[first, 2], 2 * MAX_PLANT_REACH * .93 + 1e-6)

    def test_standing_and_long_pauses_add_no_travel(self):
        from mocap.stay_in_place import march_offset

        roots, probes, active = march()
        active[:] = True
        self.assertEqual(march_offset(roots, probes, active, 30.)[2], 0)
        roots, probes, active = march(260)
        active[80:200] = True  # both feet down for four seconds
        offset, step, steps = march_offset(roots, probes, active, 30.)
        self.assertGreater(steps, 2)
        self.assertLess(np.ptp(offset[90:185, 2]), 1e-6)

    def test_the_path_follows_the_feet_when_they_turn(self):
        from mocap.stay_in_place import march_offset

        offset = march_offset(*march(turn=np.pi / 2), 30.)[0]
        late = offset[-1] - offset[-30]
        self.assertGreater(offset[-1, 0], .3)
        self.assertGreater(offset[-1, 2], .3)
        self.assertGreater(late[0], 3 * abs(late[2]))

    def test_prepare_pins_each_stance_once_and_reports_the_walk(self):
        roots, probes, _ = march()
        scores = np.ones((len(roots), 4))
        for mode in ('flat', 'multi_level'):
            with self.subTest(mode=mode):
                moved_roots, moved_probes, body = roots.copy(), probes.copy(), roots[:, None].copy()
                plan = prepare(correction_options({'walk_from_march': True, 'mode': mode}),
                               moved_roots, moved_probes, scores, 30., 0., None, body)
                self.assertEqual(plan.key, 'walk_from_march')
                self.assertGreater(plan.report['distance_m'], 1.)
                np.testing.assert_allclose(body[:, 0], moved_roots)
                np.testing.assert_allclose(moved_probes - probes - (moved_roots - roots)[:, None], 0., atol=1e-12)
                active, anchors, _, shift, _, segments = plan.contacts
                np.testing.assert_allclose(shift[:, [0, 2]], 0.)
                travelling = [s for s in segments if s['end'] - s['start'] > 3 and
                              np.ptp(moved_roots[s['start']:s['end'], 2]) > .05]
                self.assertGreater(len(travelling), 4)
                for segment in travelling:
                    pinned = anchors[segment['start']:segment['end'], segment['foot']][:, [0, 2]]
                    self.assertLess(np.ptp(pinned, axis=0).max(), 1e-6)

    def test_off_by_default_and_stay_in_place_takes_precedence(self):
        self.assertFalse(correction_options({})['walk_from_march'])
        roots, probes, _ = march()
        scores = np.ones((len(roots), 4))
        moved = roots.copy()
        plan = prepare(correction_options({'walk_from_march': True, 'stay_in_place': True}),
                       moved, probes.copy(), scores, 30., 0., None)
        self.assertTrue(plan is None or plan.key == 'stay_in_place')
        self.assertLess(np.abs(moved[:, 2]).max(), 1e-6)
        self.assertIsNone(prepare(correction_options({'walk_from_march': True, 'foot_lock': False}),
                                  roots.copy(), probes.copy(), scores, 30., 0., None))
