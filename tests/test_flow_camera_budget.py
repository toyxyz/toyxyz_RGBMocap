import unittest
from unittest.mock import patch

from mocap import flow_backend, mps_compat

GIB = 1024 ** 3


class CameraBudgetTests(unittest.TestCase):
    def fit(self, budget_gib, active=True, frames=510, interval=5):
        samples = len(set(range(0, frames, interval)) | {frames - 1})
        messages = []
        with (patch.object(mps_compat, 'ACTIVE', active),
              patch('mocap.memory_mode.available_vram', return_value=budget_gib * GIB)):
            result = flow_backend._fit_camera(frames, interval, samples, True, 4 + .065 * samples,
                                              lambda kind, **values: messages.append(values['message']))
        return result, messages

    def test_apple_gpu_samples_fewer_frames_to_fit_the_budget(self):
        (interval, samples, estimate), messages = self.fit(8.31)
        self.assertEqual((interval, samples), (8, 65))
        self.assertLessEqual(estimate, 8.31)
        self.assertIn('every 8 frames (65 frames) instead of every 5', messages[0])

    def test_cuda_and_roomy_budgets_keep_the_requested_sampling(self):
        self.assertEqual(self.fit(8.31, active=False)[0][:2], (5, 103))
        self.assertEqual(self.fit(14.0)[0][:2], (5, 103))

    def test_budget_too_small_for_sixteen_frames_keeps_sampling(self):
        self.assertEqual(self.fit(5.0)[0][:2], (5, 103))


if __name__ == '__main__':
    unittest.main()
