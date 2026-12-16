"""Preview invariants. Optional installed assets are never downloaded by these tests."""
import tempfile
from pathlib import Path
import unittest

import numpy as np
from scipy.spatial.transform import Rotation


class PreviewTests(unittest.TestCase):
    def setUp(self):
        from mocap.flow_soma.assets import BASE
        if not BASE.is_dir():
            self.skipTest('SOMA-X calibration missing')
        from mocap.flow_soma import surface
        self.surface = surface

    def test_skin_world_pivot(self):
        from scipy.sparse import csr_matrix
        skin = np.array([[1., 0, 0], [0., 2., 0], [1., 2., 3.]])
        bind = np.array([[0., 0, 0], [0., 1., 0]])
        weights = csr_matrix([[1., 0], [0., 1], [.25, .75]])
        rot = Rotation.from_euler('X', [0., 90., -45., 30.], degrees=True).as_matrix().reshape(2, 2, 3, 3)
        pos = np.stack([bind + 1., bind - 2.])
        expected = np.zeros((2, 3, 3))
        for j in range(2):
            v = (skin - bind[j]) @ rot[:, j].transpose(0, 2, 1) + pos[:, j, None]
            expected += v * weights.toarray()[:, j, None]
        np.testing.assert_allclose(self.surface.skin_block(skin, weights, bind, pos, rot), expected, atol=1e-6)

    def test_reject_different_template(self):
        with tempfile.TemporaryDirectory() as root:
            (Path(root) / 'SOMA_template_rig.usda').write_bytes(b'other')
            with self.assertRaisesRegex(ValueError, 'Unsupported'):
                self.surface.template(Path(root))

    def test_viewport_format(self):
        from mocap.paths import MODELS
        from mocap.flow_soma.motion import convert
        from mocap.gemx_result import load_rig, POSE, MESH
        assets = MODELS / 'gemx'
        if not all((assets / name).is_file() for name in self.surface.SURFACE_ASSETS):
            self.skipTest('SOMA assets missing')
        r = np.broadcast_to(np.eye(3)[:, :2].reshape(6), (13, 52, 6)).copy()
        root = np.arange(39).reshape(13, 3) * .05
        pose = convert(r, np.zeros((1, 16)), root)
        original = {k: a.copy() for k, a in pose.items()}
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            self.surface.write_preview(folder, pose, assets)
            rig = load_rig(folder)
            world, mesh = np.load(folder / POSE), np.load(folder / MESH)
            self.assertEqual(mesh.shape, (13, 18056, 3))
            np.testing.assert_allclose(mesh[-1] - mesh[0], np.broadcast_to(root[-1] - root[0], mesh[0].shape), atol=5e-7)
            np.testing.assert_allclose(world[..., :3, 3], pose['positions'], atol=3e-7)
            axes = rig['rest'][:, :3, :3]
            np.testing.assert_allclose(world[..., :3, :3] @ axes.transpose(0, 2, 1), pose['rotations'], atol=3e-7)
            for key, value in pose.items():
                np.testing.assert_array_equal(value, original[key])
            with self.assertRaises(FileExistsError):
                self.surface.write_preview(folder, pose, assets)


if __name__ == '__main__':
    unittest.main()
