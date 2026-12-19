import importlib.util
from pathlib import Path
import unittest

import numpy as np
from scipy.spatial.transform import Rotation

path = Path(__file__).resolve().parents[1] / "mocap" / "lens_geometry.py"
spec = importlib.util.spec_from_file_location("lens_geometry", path)
lens = importlib.util.module_from_spec(spec)
spec.loader.exec_module(lens)

class LensGeometryTests(unittest.TestCase):
    def setUp(self):
        self.K = lens.matrix(1080, 1920, None)

    def test_horizon_pitch_and_roll(self):
        for pitch, roll in [(13, 0), (-7, 8), (0, 0)]:
            line = lens.horizon(self.K, pitch, roll)
            for x in [100, 540, 900]:
                y = -(line[0] * x + line[2]) / line[1]
                self.assertAlmostEqual(lens.pitch_at(self.K, x, y, roll), pitch, places=8)

    def test_projection_invariance(self):
        R = Rotation.from_euler("x", 180).as_matrix()
        target_pitch, target_roll = 13, 5
        Q = lens.correction(R, target_pitch, target_roll)
        R_new = R @ Q.T
        np.testing.assert_allclose(lens.angles(R_new), [target_pitch, target_roll], atol=1e-9)
        P = np.array([[0.0, 0.0, 0.0], [0.4, 1.5, 0.25], [-0.35, 0.2, -0.1]])
        center = np.array([0.1, 0.0, -0.2])
        t = np.array([0., 0., 4.])
        new = (P - center) @ Q.T + center
        t_new = t + R @ center - R_new @ center
        np.testing.assert_allclose(lens.project(P, self.K, R, t),
                                  lens.project(new, self.K, R_new, t_new), atol=1e-9)

    def test_intrinsics_resize(self):
        s = dict(w=1080, h=1920, f=2203, cx=540, cy=960)
        np.testing.assert_allclose(lens.matrix(540, 960, s),
                                  [[1101.5, 0, 270], [0, 1101.5, 480], [0, 0, 1]])
        with self.assertRaises(ValueError):
            lens.matrix(540, 1000, s)

if __name__ == "__main__":
    unittest.main()
