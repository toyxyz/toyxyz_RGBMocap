import tempfile
import unittest
from pathlib import Path

import numpy as np

from mocap import exmr_lens


def render(path, focal, yaws, size=(640, 360)):
    """A textured backdrop seen by a camera that only rotates, with a known focal length."""
    import cv2
    width, height = size
    rng = np.random.default_rng(0)
    scene = cv2.GaussianBlur(rng.integers(0, 255, (height * 3, width * 3), dtype=np.uint8), (0, 0), 2)
    scene = cv2.cvtColor(scene, cv2.COLOR_GRAY2BGR)
    K = np.array([[focal, 0, width / 2], [0, focal, height / 2], [0, 0, 1.]])
    centre = np.array([[1, 0, -width], [0, 1, -height], [0, 0, 1.]])  # the view starts mid-backdrop
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*'mp4v'), 30, size)
    for yaw in np.radians(yaws):
        R = np.array([[np.cos(yaw), 0, np.sin(yaw)], [0, 1, 0], [-np.sin(yaw), 0, np.cos(yaw)]])
        writer.write(cv2.warpPerspective(scene, K @ R @ np.linalg.inv(K) @ centre, size))
    writer.release()


class ExmrLensTests(unittest.TestCase):
    def test_rotating_camera_gives_its_lens(self):
        with tempfile.TemporaryDirectory() as folder:
            video = Path(folder) / 'pan.mp4'
            diagonal = np.hypot(640, 360)
            render(video, .7 * diagonal, 12 * np.sin(np.linspace(0, 4 * np.pi, 90)))
            lens = exmr_lens.measure(video)
        self.assertIsNotNone(lens)
        self.assertAlmostEqual(lens, .7 * exmr_lens.FULL_FRAME_DIAGONAL, delta=2.)

    def test_still_camera_keeps_the_default(self):
        with tempfile.TemporaryDirectory() as folder:
            video = Path(folder) / 'still.mp4'
            render(video, 500., np.zeros(40))
            self.assertIsNone(exmr_lens.measure(video))


if __name__ == '__main__':
    unittest.main()
