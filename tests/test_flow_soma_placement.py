"""SOMA-X placement and private installation tests without large model assets."""
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from mocap.camera_tracks import at, centers
from mocap.flow_soma import assets, placement
from mocap.storage import sha256


class PlacementTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.folder = Path(temp.name)
        self.info = dict(stamp=dict(width=640, height=480), generation='one')
        self.world = np.array([[0.,-1.,0.,1.],[1.,0.,0.,2.],[0.,0.,1.,3.],[0.,0.,0.,1.]])

    def camera(self, receipt, alignment=None):
        path = self.folder / 'receipt.json'
        path.write_text(json.dumps(receipt), encoding='utf8')
        pair = dict(frames=2, fps=30, source_id=sha256(path), placement=alignment)
        return placement.camera_data(self.folder, pair, self.info, 1.)

    def test_static_and_legacy(self):
        item = self.camera(dict(camera='static'))
        self.assertTrue(item['warning'])
        self.assertIsNone(item['cameras'][0]['displacement'])
        item = self.camera(dict(camera='static', camera_height=1.6), self.world)
        self.assertFalse(item['warning'])
        np.testing.assert_allclose(centers(item['cameras'][0])[0], [-.6, 2., 3.])

    def test_same_view_including_scaled_motion(self):
        path = self.folder / 'flow_camera.npz'
        raw = np.tile(np.eye(4), (2,1,1))
        raw[1,0,3] = 1.2
        np.savez(path, camera_RT_yup=raw)
        receipt = dict(camera='vggt_commercial', outputs={path.name:sha256(path)},
                       camera_details=dict(intrinsics=np.eye(3).tolist()), camera_height=1.5)
        original = self.camera(receipt)['cameras'][0]
        moved = self.camera(receipt, self.world)['cameras'][0]
        for time in [1., 1.+1/30]:
            for scale in (0., 1., 3.):
                np.testing.assert_allclose(at(moved,time,scale) @ self.world, at(original,time,scale), atol=1e-9)
        path.write_bytes(b'corrupt')
        with self.assertRaises(ValueError):
            self.camera(receipt)

    def test_pose_and_inverse(self):
        pose = dict(positions=np.arange(18).reshape(2,3,3), bind=np.ones((3,3)),
                    rotations=np.tile(np.eye(3),(2,3,1,1)))
        moved = placement.place(pose, self.world)
        self.assertIs(moved['bind'], pose['bind'])
        np.testing.assert_array_equal(moved['positions'][0,0], [0.,2.,5.])
        restored = placement.place(moved, np.linalg.inv(self.world))
        for name in pose:
            np.testing.assert_allclose(restored[name], pose[name])
        self.assertIs(placement.place(pose, np.eye(4)), pose)
        for i,j,value in [(0,0,-1.),(0,0,1.05),(3,1,1e-7),(1,3,np.nan)]:
            invalid = np.eye(4)
            invalid[i,j] = value
            with self.assertRaises(ValueError):
                placement.normalized(invalid)

    def test_runtime_preflight_distinguishes_correction_from_reconstruction(self):
        with patch.object(assets, 'ROOT', self.folder):
            (self.folder / 'runtime_flow').mkdir()
            for name in ('runtime/python.exe', 'tools/flow_soma_job.py',
                         'tools/flow_soma_correct.py', 'tools/flow_soma_static.py'):
                path = self.folder / name
                path.parent.mkdir(exist_ok=True)
                path.touch()
            self.assertIn('KimodoMotionCorrection', assets.runtime_issue(correct_only=True))
            module = self.folder / 'third_party/KimodoMotionCorrection/bin/_motion_correction.cp310-win_amd64.pyd'
            module.parent.mkdir(parents=True)
            module.touch()
            self.assertFalse(assets.runtime_issue(correct_only=True))
            self.assertIn('requirements-windows.txt', assets.runtime_issue())

    def test_import_only_complete_set_without_overwrite(self):
        target = self.folder / 'installed'
        trusted = {'one':hashlib.sha256(b'good').hexdigest()}
        with patch.multiple(assets, INSTALLED=target, BASE=target, HASHES=trusted):
            (self.folder / 'one').write_bytes(b'bad')
            with self.assertRaises(ValueError):
                assets.install_calibration(self.folder)
            self.assertFalse(target.exists())
            (self.folder / 'unrelated').touch()
            (self.folder / 'one').write_bytes(b'good')
            for _ in range(2):
                self.assertEqual(assets.install_calibration(self.folder), target)
            self.assertEqual(list(target.iterdir()), [target / 'one'])
            (target / 'one').write_bytes(b'existing')
            with self.assertRaises(ValueError):
                assets.install_calibration(self.folder)
            self.assertEqual((target / 'one').read_bytes(), b'existing')
