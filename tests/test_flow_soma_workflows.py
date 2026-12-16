"""Regression checks for the FlowHMR body and camera options."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from mocap.flow_soma import cli, jobs, shared
from mocap.retarget.pmx_hinge import hinge_chain
from mocap.storage import sha256


class FlowWorkflows(unittest.TestCase):
    def test_body_and_camera_choices(self):
        from mocap.cli import parser

        command = ['reconstruct', 'test.mp4', '--model', 'flowhmr']
        flow = {}
        cli.configure(parser().parse_args(command), flow)
        self.assertEqual(flow['body_model'], 'smplh')
        args = parser().parse_args(command + ['--body-model', 'soma_x', '--camera-model', 'vggt_commercial'])
        cli.configure(args, flow)
        self.assertEqual(flow, dict(body_model='soma_x', camera_model='vggt_commercial'))

    def test_smpl_check_uses_selected_camera(self):
        from mocap.cli import parser
        from mocap.cli_workflows import execute
        from mocap.models import BY_KEY

        command = ['check', '--model', 'flowhmr', '--body-model', 'smplh']
        for choice, key in [('vggt_omega', 'flow_vggt'), ('vggt_commercial', 'flow_vggt_commercial')]:
            args = parser().parse_args(command + ['--camera-model', choice])
            with patch('mocap.models.ready', return_value=False):
                result = execute(args, lambda *_: None)
            cameras = {BY_KEY[k].name for k in ('flow_vggt', 'flow_vggt_commercial')}
            self.assertEqual(cameras.intersection(result['missing_models']), {BY_KEY[key].name})

    def test_preview_repair_requires_original_receipt(self):
        with TemporaryDirectory() as directory:
            project = Path(directory)
            source = project / 'flow_soma' / ('a' * 32) / 'source'
            source.mkdir(parents=True)
            receipt = source / 'receipt.json'
            receipt.write_text('{}')
            stamp = dict(frames=10, fps=30)
            pair = dict(stamp, source_id=sha256(receipt))
            info = dict(source='a' * 32, generation='b' * 32, stamp=stamp, rebuild=pair)
            self.assertEqual(jobs.source_metadata(project, info), (source, pair))
            receipt.write_text('{"changed": true}')
            with self.assertRaisesRegex(ValueError, 'source changed'):
                jobs.source_metadata(project, info)

    def test_actors_share_origin_across_unequal_intervals(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            scene = dict(width=500, height=800, frames=12, start=2., fps=30.)
            (root / 'project.json').write_text(json.dumps(scene))
            (root / 'input.mp4').write_bytes(b'clip')
            camera = np.tile(np.eye(4), (12, 1, 1))
            camera[:, 0, 3] = np.arange(12)
            calls = []

            def estimate(path, state):
                calls.append(path)
                np.savez(path / 'flow_camera.npz', camera_RT_yup=camera, K=camera[:, :3, :3])
                return None, dict(interval=2)

            with patch.object(shared, 'root_for', return_value=root):
                for first, end in ((1, 7), (5, 12)):
                    work = root / str(first)
                    (work / 'input').mkdir(parents=True)
                    take = dict(scene, frames=end-first, start=scene['start']+first/30,
                                person_frames=[first, end])
                    shared.prepare(work, take, dict(camera_interval=2), 'a'*32, work, estimate)
                    np.testing.assert_allclose(take['_shared_camera']['first'], camera[0])
                    with np.load(work / 'input' / 'camera-slice.npz') as data:
                        np.testing.assert_allclose(data['camera_RT_yup'], camera[first:end])
            self.assertEqual(len(calls), 1)

    def test_pmx_knee_preserves_ankle_at_extension_and_bend(self):
        from scipy.spatial.transform import Rotation

        def align(a, b):
            return Rotation.align_vectors(b[None], a[None])[0].as_matrix()

        thigh, shin = np.array([0., -.45, 0.]), np.array([0., -.44, 0.])
        upper = np.tile(np.eye(3), (3, 1, 1))
        lower = Rotation.from_euler('z', [0., .05, 1.]).as_matrix()
        hip, knee = hinge_chain(upper, lower, thigh, shin, [1., 0., 0.], (-2., 0.), align)
        np.testing.assert_allclose(hip @ thigh + knee @ shin, upper @ thigh + lower @ shin, atol=1e-7)
        local = Rotation.from_matrix(hip.transpose(0, 2, 1) @ knee).as_rotvec()
        np.testing.assert_allclose(local[:, 1:], 0., atol=1e-7)
        np.testing.assert_allclose(local[:, 0], [0., -.05, -1.], atol=1e-7)
