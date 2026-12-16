"""Camera selection, calibration and cache boundaries for both FlowHMR bodies."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from mocap import flow_backend as backend, flow_commercial as commercial
from mocap.models import BY_KEY, STAGE_REQUIREMENTS, manual_download_page
from mocap.model_manager import workflow_catalog


class CameraTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        (self.root/'input.mp4').touch()
        self.scene = dict(frames=3, fps=30, width=720, height=1280, flow_options={})

    def signature(self, **options):
        self.scene['flow_options'] = options
        (self.root/'project.json').write_text(json.dumps(self.scene), encoding='utf8')
        return backend.identity(self.root, 'flow_camera')

    def test_model_scope(self):
        key = 'flow_vggt_commercial'
        self.assertEqual([k for k, v in workflow_catalog().items() if key in v], ['flowhmr'])
        self.assertNotIn(key, STAGE_REQUIREMENTS['flow_camera'])
        self.assertIn('VGGT-1B-Commercial/blob/', manual_download_page(key))
        self.assertNotEqual(BY_KEY[key].path, BY_KEY['flow_vggt'].path)
        self.assertEqual(backend.camera_asset({}), 'flow_vggt')
        with self.assertRaises(ValueError):
            backend.camera_asset({'camera_model':'unknown'})

    def test_static_bypass(self):
        a = self.signature(camera_interval=-1)
        self.assertFalse(a['models'])
        self.assertEqual(a, self.signature(camera_interval=-1, camera_model='vggt_commercial', vggt_opt=False))
        with patch('mocap.flow_commercial.estimate', side_effect=AssertionError):
            backend.camera(self.root, lambda *a, **kw: None)
        with np.load(self.root/'flow_camera.npz') as data:
            self.assertEqual(int(data['camera_sampling_interval']), -1)

    def test_moving_signature(self):
        with patch('mocap.flow_backend.file_stat', return_value=[12, 34]):
            a = self.signature(camera_model='vggt_commercial')
            self.assertEqual(list(a['models']), ['flow_vggt_commercial'])
            self.assertEqual(a, self.signature(camera_model='vggt_commercial', vggt_opt=False))
            self.assertNotEqual(a, self.signature())
            self.assertNotEqual(a, self.signature(camera_model='vggt_commercial', camera_interval=5))

    def test_cross_model_reuse_rejected(self):
        path = self.root/'flow_camera.npz'
        k = np.tile(np.eye(3), (3,1,1))
        np.savez(path, K=k)
        self.scene['flow_options']['camera_model'] = 'vggt_commercial'
        with self.assertRaises(ValueError):
            backend._moving_camera_intrinsics(self.root, self.scene)
        np.savez(path, K=k, camera_model='vggt_commercial')
        np.testing.assert_array_equal(backend._moving_camera_intrinsics(self.root, self.scene), k[0])
        self.scene['flow_options'].clear()
        with self.assertRaises(ValueError):
            backend._moving_camera_intrinsics(self.root, self.scene)

    def test_geometry_and_slerp(self):
        for width,height in ((721,1280), (1920,1080), (800,800)):
            (w,h), _, undo = commercial.input_geometry(width,height)
            pose = np.zeros((2,9))
            pose[0,6] = 1
            pose[1,5:7] = np.sqrt(.5)
            pose[:,7:] = np.pi/2
            pose[1,0] = 2
            rt, k = commercial.decode(pose, undo, [0,2], 3)
            np.testing.assert_allclose(k[1,:2,2], [width/2,height/2])
            np.testing.assert_allclose(k[1,[0,1],[0,1]], [259*width/w,259*height/h])
            np.testing.assert_allclose(rt[1,:2,0],np.sqrt(.5))
            self.assertEqual(rt[1,0,3], 1)
            pose[0,8] = 0
            with self.assertRaises(ValueError):
                commercial.decode(pose, undo, [0,2], 3)
