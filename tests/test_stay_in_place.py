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
