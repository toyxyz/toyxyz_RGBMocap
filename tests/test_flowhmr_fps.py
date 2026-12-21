import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
import torch

from mocap import flow_backend, model_session, paths

# Adapter identity every saved 30 fps FlowHMR inference was cached under.
DEFAULT_ADAPTER = '11164f85046c4548f58bc74298b34e1f01b6b4b33309b314f4307d7a37b72a1b'
OLD_ORIGINAL_ADAPTER = '8164ae89a8ee83c9ee81e6e3fc2a64aa69b4df95f44695e2efec69483476174a'


class FlowHmrFrameRateTest(unittest.TestCase):
    def signature(self, **timing):
        with tempfile.TemporaryDirectory() as folder:
            project = Path(folder)
            fps = timing.get('fps_num', 30) / timing.get('fps_den', 1)
            (project / 'project.json').write_text(json.dumps(dict(frames=60, fps=fps, **timing)), encoding='utf-8')
            with patch.object(flow_backend, 'file_stat', return_value={'size': 1}):
                return flow_backend.identity(project, 'flowhmr')

    def test_saved_30_fps_inference_stays_cached(self):
        self.assertEqual(self.signature()['code']['adapter'], DEFAULT_ADAPTER)

    def test_original_fps_inference_runs_again(self):
        signature = self.signature(fps_mode='original', fps_num=60, fps_den=1)
        self.assertNotEqual(signature['code']['adapter'], OLD_ORIGINAL_ADAPTER)
        self.assertEqual(signature['fps_rate'], [60, 1])

    def test_smpl_decoder_uses_training_rate_for_original_fps(self):
        # Stop at the actual pipeline constructor, before loading any weights.
        config = dict(train_pipeline_args=dict(fps=30.), network_module_args={})
        build = Mock(side_effect=StopIteration)
        inference = SimpleNamespace(build_pipeline=build, load_yaml=lambda _: config,
                                    build_feature_dict=None)
        modules = {'flowhmr.pipeline.v2m_inference': inference,
                   'flowhmr.core.bodymodels.smpl_skeleton': SimpleNamespace(SMPLSkeleton=None)}
        with tempfile.TemporaryDirectory() as folder, patch.dict(sys.modules, modules), \
                patch.object(model_session, 'model_key', return_value='test'):
            project = Path(folder)
            torch.save(torch.zeros(2, 3072), project / 'flow_tokens.pt')
            np.savez(project / 'flow_camera.npz', camera_RT_yup=np.stack([np.eye(4)] * 2))
            for num, den in ((16, 1), (60000, 1001), (120, 1)):
                state = dict(frames=2, fps=num / den, fps_mode='original', fps_num=num, fps_den=den)
                (project / 'project.json').write_text(json.dumps(state), encoding='utf-8')
                with self.subTest(rate=num / den), self.assertRaises(StopIteration):
                    flow_backend.infer(project, None)
                self.assertEqual(build.call_args.args[0]['train_pipeline_args']['fps'], 30.)

    def test_soma_root_integration_keeps_every_sample(self):
        flow = paths.UPSTREAM / 'FlowHMR'
        # Decoding a supplied latent needs no ODE solver or optional FlowHMR runtime.
        modules = {'flowhmr.pipeline.ode_solvers': SimpleNamespace(odeint_custom=None)}
        with patch.object(sys, 'path', [str(flow), *sys.path]), patch.dict(sys.modules, modules):
            from mocap.flow_soma import raw_flow
        args = dict(fps=30., motion_style='basic', pred_type='velocity', noise_scheduler_cfg={})
        config = dict(train_pipeline_args=args, network_module='unused', network_module_args={})
        with patch.object(raw_flow, 'load_object', return_value=None):
            model = raw_flow.RawFlow(config, flow / 'assets/motion_stats.json')
        # Four increments of (0.1, -0.2) m, including the initial zero position.
        latent = torch.zeros(1, 5, model.LATENT_DIM)
        latent[..., :2] = ((torch.tensor([3., -6.]) - model.smooth_root_vel_mean[..., [0, 2]])
                           / model.smooth_root_vel_std[..., [0, 2]])
        decoded = model.decode_motion(latent)
        expected = torch.arange(5)[:, None] * torch.tensor([.1, -.2])
        torch.testing.assert_close(decoded['smooth_root_pos'][0, :, [0, 2]], expected)


if __name__ == '__main__':
    unittest.main()
