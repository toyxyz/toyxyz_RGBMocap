import inspect
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from mocap import flow_backend

# Adapter identity every saved 30 fps FlowHMR inference was cached under.
DEFAULT_ADAPTER = '11164f85046c4548f58bc74298b34e1f01b6b4b33309b314f4307d7a37b72a1b'


class FlowHmrFrameRateTest(unittest.TestCase):
    def signature(self, **timing):
        with tempfile.TemporaryDirectory() as folder:
            project = Path(folder)
            (project / 'project.json').write_text(json.dumps(dict(frames=60, fps=30, **timing)), encoding='utf-8')
            with patch.object(flow_backend, 'file_stat', return_value={'size': 1}):
                return flow_backend.identity(project, 'flowhmr')

    def test_saved_30_fps_inference_stays_cached(self):
        self.assertEqual(self.signature()['code']['adapter'], DEFAULT_ADAPTER)

    def test_original_fps_inference_runs_again(self):
        signature = self.signature(fps_mode='original', fps_num=60, fps_den=1)
        self.assertNotEqual(signature['code']['adapter'], DEFAULT_ADAPTER)
        self.assertEqual(signature['fps_rate'], [60, 1])

    def test_decoder_keeps_the_training_rate(self):
        # FlowHMR predicts root velocity per frame of its 30 fps training clips (#131).
        source = inspect.getsource(flow_backend.infer)
        self.assertNotIn("['fps']", source)
        self.assertNotIn('saved_rate', source)


if __name__ == '__main__':
    unittest.main()
