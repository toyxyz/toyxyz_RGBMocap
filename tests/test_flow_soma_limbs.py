"""Independent synthetic and installed-SOMA regression checks."""
import tempfile
import unittest
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation


class LimbTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from mocap.flow_soma.assets import BASE
        if not BASE.is_dir():
            raise unittest.SkipTest('SOMA-X calibration not installed')
        from mocap.flow_soma import limbs, skeleton as sk
        from mocap.flow_soma.surface import fit_surface, SURFACE_ASSETS
        from mocap.paths import MODELS
        cls.assets = MODELS / 'gemx'
        if not all((cls.assets / name).is_file() for name in SURFACE_ASSETS):
            raise unittest.SkipTest('SOMA assets missing')
        cls.limbs = limbs
        cls.sk = sk
        cls.fitted = fit_surface(sk.B, cls.assets)

    def sequence(self, angles, twist=0.):
        sk = self.sk
        n = len(angles)
        local = np.broadcast_to(np.eye(3), (n, 77, 3, 3)).copy()
        for k, (_, u, j, _) in enumerate(self.limbs.LIMBS):
            axis = [[1, 0, 0], [1, 0, 0], [0, -1, 0], [0, 1, 0]][k]
            local[:, sk.m[j]] = Rotation.from_rotvec(np.deg2rad(angles)[:, None] * axis).as_matrix()
            if k >= 2:
                local[:, sk.m[j]] = local[:, sk.m[j]] @ Rotation.from_euler('X', twist, degrees=True).as_matrix()
        r = local.copy()
        x = np.zeros((n, 77, 3))
        for j, p in enumerate(sk.q[1:], 1):
            r[:, j] = r[:, p] @ r[:, j]
            x[:, j] = x[:, p] + r[:, p] @ (sk.B[j] - sk.B[p])
        return dict(rotations=r, positions=x, bind=sk.B.copy(), basis=sk.T.copy(),
                    parents=sk.q.copy(), mapping=sk.m.copy(), names=np.asarray(sk.names))

    def test_extension_twist_rebend(self):
        times = np.linspace(0, 2*np.pi, 301)
        angles = 72 * (1 + np.cos(times)) - 3
        angles[130:170] = 0
        pose = self.sequence(angles, 65 * np.sin(times))
        raw = pose['rotations'].copy()
        new, poles = self.limbs.aligned(pose, self.fitted, self.assets, 30)
        np.testing.assert_array_equal(pose['rotations'], raw)
        np.testing.assert_array_equal(pose['positions'], new['positions'])
        protected = np.setdiff1d(np.arange(77), self.limbs.MOVING)
        np.testing.assert_array_equal(new['rotations'][:, protected], raw[:, protected])
        self.assertTrue(np.max(abs(raw - new['rotations'])) > .01)
        np.testing.assert_allclose(np.linalg.norm(poles, axis=-1), 1., atol=1e-10)
        self.assertGreater(float((poles[1:] * poles[:-1]).sum(-1).min()), .98)
        for k, (_, u, j, e) in enumerate(self.limbs.LIMBS):
            a, b, c = pose['positions'][:, self.sk.m[[u, j, e]]].transpose(1, 0, 2)
            np.testing.assert_allclose((poles[:, k] * (c - a)).sum(-1), 0., atol=1e-8)
            self.assertGreater(float(((b - a) * poles[:, k]).sum(-1)[angles > 45].min()), 0.)
            axis = self.sk.unit(c - a)
            along = ((b - a) * axis).sum(-1, keepdims=True)
            actual = self.sk.unit((b - a) - along * axis)
            deep = (angles > 60) & (angles < 125)
            np.testing.assert_allclose(poles[deep, k], actual[deep], atol=1e-8)
        small, subset = self.limbs.aligned(pose, self.fitted, self.assets, 30, chunk_size=71)
        np.testing.assert_allclose(subset, poles, atol=1e-10)
        np.testing.assert_allclose(small['rotations'], new['rotations'], atol=1e-10)

    def test_neutral_and_rigid_rotation(self):
        pose = self.sequence(np.zeros(1))
        first, poles = self.limbs.aligned(pose, self.fitted, self.assets, 60)
        np.testing.assert_allclose(first['rotations'], pose['rotations'], atol=1e-6)
        self.assertTrue((poles[0, :2, 2] > .9).all() and (poles[0, 2:, 2] < -.9).all())
        q = Rotation.from_euler('XYZ', [32, -93, 21], degrees=True).as_matrix()
        posed = dict(pose, rotations=q @ pose['rotations'], positions=pose['positions'] @ q.T + [2, 3, -4])
        changed, moved = self.limbs.aligned(posed, self.fitted, self.assets, 60)
        np.testing.assert_allclose(changed['rotations'], q @ first['rotations'], atol=1e-5)
        np.testing.assert_allclose(moved, poles @ q.T, atol=1e-5)

    def test_surface_sample_and_output_consistency(self):
        from mocap.flow_soma.surface import skin_block
        from mocap.flow_soma.output import write_take
        pose = self.sequence(np.linspace(0, 95, 25), 43)
        skin, w, _ = self.fitted
        xyz = skin_block(skin, w, pose['bind'], pose['positions'], pose['rotations'])
        ids = self.limbs.patches(self.assets)
        _, ep = self.limbs.samples(pose, self.fitted, ids)
        np.testing.assert_allclose(ep, xyz[:, ids].mean(-2, dtype=float), atol=1e-9)
        with tempfile.TemporaryDirectory() as name:
            folder = Path(name)
            write_take(folder, pose, 30, self.assets, align_limbs=True, preview=True, fbx=True)
            np.testing.assert_array_equal(xyz, np.load(folder / 'soma-vertices.npy'))
            selected, poles = self.limbs.aligned(pose, self.fitted, self.assets, 30)
            with np.load(folder / 'limb-axes.npz') as info:
                np.testing.assert_allclose(info['poles'], poles, atol=1e-10)
            rig = np.load(folder / 'soma-world.npy')
            np.testing.assert_allclose(rig[..., :3, :3], selected['rotations'] @ pose['basis'], atol=1e-7)
            # Check the actual packed octahedron. Rest-relative deltas alone
            # cancel an incorrect constant roll in both rest and animation.
            from mocap.bone_overlay import geometry, reference_frame
            with np.load(folder / 'soma-rig.npz') as z:
                rest = z['rest']
                mesh = geometry(rest[:, :3, 3], z['parents'], z['ends'], ('test',),
                                count=77, rest_axes=rest[:, :3, :3])
            for k, (_, u, j, e) in enumerate(self.limbs.LIMBS):
                straight = self.limbs._directions(k)[0]
                for b, child in ((u, j), (j, e)):
                    index, tip = self.sk.m[[b, child]]
                    start = mesh['endpoint_vertices'][index][2]
                    packed = mesh['packed'][start:start+6, :3]
                    x = self.sk.unit(packed[1] + packed[2] - .2 * packed[3])
                    axes = rig[:, index, :3, :3]
                    expected = selected['rotations'][:, index] @ selected['alignment'][index]
                    np.testing.assert_allclose(axes @ x, expected @ reference_frame(straight)[:, 0],
                                               atol=1e-6)
                    np.testing.assert_allclose(axes @ packed[3], pose['positions'][:, tip] -
                                               pose['positions'][:, index], atol=1e-6)
            self.assertTrue((folder / 'motion.fbx').is_file() and (folder / 'motion.bvh').is_file())
            with self.assertRaises(FileExistsError):
                write_take(folder, pose, 30, self.assets, align_limbs=True, preview=True, fbx=True)
