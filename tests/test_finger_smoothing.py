from types import SimpleNamespace
import unittest

import numpy as np
import torch
from scipy.spatial.transform import Rotation

from mocap.correction_settings import correction_options
from mocap.finger_smoothing import smooth_rotvecs, smoothed_hands
from mocap.workflow_jobs import correction_arguments


def matrices(rotvecs):
    return Rotation.from_rotvec(np.asarray(rotvecs).reshape(-1, 3)).as_matrix().reshape(len(rotvecs), 15, 3, 3)


def angle(a, b):
    return np.degrees(Rotation.from_matrix((a.transpose(0, 1, 3, 2) @ b).reshape(-1, 3, 3)).magnitude()).reshape(a.shape[:2])


class FingerSmoothingTest(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(3)
        t = np.linspace(0, 4 * np.pi, 300)[:, None, None]
        curl = np.concatenate([np.sin(t + k) * [[.9, .1, .05]] for k in range(15)], 1)  # slow finger curls
        self.truth = curl.reshape(300, 45)
        self.noisy = self.truth + rng.normal(0, .08, self.truth.shape)

    def test_off_by_default(self):
        self.assertFalse(correction_options()['finger_smoothing'])
        self.assertTrue(correction_options({'finger_smoothing': True})['finger_smoothing'])
        arguments = correction_arguments(correction_options({'finger_smoothing': True}))
        self.assertEqual(arguments[arguments.index('--finger-smoothing') + 1], '1')

    def test_jitter_drops_and_curls_survive(self):
        truth, raw, smooth = matrices(self.truth), matrices(self.noisy), matrices(smooth_rotvecs(self.noisy))
        self.assertLess(angle(smooth, truth).mean(), .6 * angle(raw, truth).mean())
        span = lambda r: angle(r[:1].repeat(300, 0), r).max()
        self.assertGreater(span(smooth), .9 * span(truth))

    def test_same_filter_duration_at_original_fps(self):
        gains = []
        for fps in (24, 30, 60, 120):
            t = np.arange(fps * 3) / fps
            pose = np.zeros((len(t), 45))
            pose[:, 0] = .1 * np.sin(2 * np.pi * 6 * t)
            middle = slice(fps, 2 * fps)
            smooth = smooth_rotvecs(pose, fps)
            gains.append(np.linalg.norm(smooth[middle, 0]) / np.linalg.norm(pose[middle, 0]))
        np.testing.assert_allclose(gains, gains[1], atol=.005)

    def test_option_is_effective_only_for_supported_corrected_fingers(self):
        options = {'finger_smoothing': True}
        for model, result, expected in (
                ('exmr', 'corrected_initial', True),
                ('mamma', 'corrected_initial', True),
                ('gvhmr', 'corrected_handflow_footmr_refined', True),
                ('gvhmr', 'corrected_initial', False),
                ('exmr', 'initial', False),
                ('flowhmr', 'corrected_initial', False),
                ('gemx', 'corrected_initial', False),
                ('prompthmr', 'corrected_initial', False),
                ('vidihand2', 'initial', False)):
            with self.subTest(model=model, result=result):
                self.assertEqual(correction_options(options, model=model, result=result)['finger_smoothing'], expected)

    def test_rotations_near_half_turn_do_not_average_to_garbage(self):
        flip = np.tile([np.pi - 1e-3, 0, 0], (20, 15))
        flip[1::2] = np.tile([-(np.pi - 1e-3), 0, 0], 15)  # same rotation, opposite quaternion hemisphere
        smooth = matrices(smooth_rotvecs(flip))
        self.assertLess(angle(smooth, smooth[:1].repeat(20, 0)).max(), .5)

    def test_hand_mean_is_kept_out_of_the_stored_pose(self):
        mean = torch.full((45,), .2)
        body = SimpleNamespace(left_hand_mean=mean, right_hand_mean=-mean)
        pose = torch.tensor(self.noisy, dtype=torch.float32)
        params = {'left_hand_pose': pose, 'right_hand_pose': pose, 'body_pose': torch.zeros(300, 63)}
        out = smoothed_hands(params, body)
        self.assertIs(out['body_pose'], params['body_pose'])
        self.assertEqual(out['left_hand_pose'].dtype, torch.float32)
        for side, offset in (('left', mean), ('right', -mean)):
            want = matrices(smooth_rotvecs(self.noisy + offset.numpy()))
            got = matrices((out[side + '_hand_pose'] + offset).numpy())
            self.assertLess(angle(got, want).max(), .01)
        self.assertIs(smoothed_hands({'left_hand_pose': torch.zeros(5, 6)}, body)['left_hand_pose'].shape[-1], 6)


if __name__ == '__main__':
    unittest.main()
