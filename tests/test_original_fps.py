from fractions import Fraction
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest

from mocap.motion_fps import ORIGINAL, saved_mode, saved_rate
from mocap.project_save import save_project
from mocap.project_workspace import model_project
from mocap.video import original_timing, prepare, prepare_people_clip, probe


@unittest.skipUnless(os.name == 'nt' and shutil.which('ffmpeg') and shutil.which('ffprobe'),
                     'Needs the Windows video tools')
class OriginalFpsTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = Path(folder.name)

    def video(self, rate, name='input.mp4', *, variable=False):
        path = self.folder / name
        args = ['-vf', "select='not(eq(n,10))'", '-fps_mode', 'vfr'] if variable else []
        subprocess.run(['ffmpeg', '-v', 'error', '-f', 'lavfi', '-i', f'testsrc=size=96x64:rate={rate}',
                        '-t', '1.2', *args, '-c:v', 'libx264', '-pix_fmt', 'yuv420p', '-y', str(path)],
                       check=True, capture_output=True)
        return path

    def test_fractional_grid_and_people_slice(self):
        for text in ('24', '30000/1001', '60000/1001', '120000/1001'):
            with self.subTest(rate=text):
                wanted = Fraction(text)
                source = self.video(wanted, f'{wanted.numerator}.mp4')
                rate, _ = original_timing(source, 'exmr')
                self.assertEqual(rate, wanted)
                root = self.folder / f'root-{wanted.numerator}'
                project = prepare(source, 3/rate, 19/rate, 'exmr', root, fps_mode=ORIGINAL)
                child = prepare_people_clip(project, 2, 13)
                for selected, frames, start in ((project, 16, 3/rate), (child, 11, 5/rate)):
                    manifest = json.loads((selected/'project.json').read_text())
                    self.assertEqual(saved_rate(manifest), wanted)
                    self.assertEqual(saved_mode(manifest), ORIGINAL)
                    self.assertEqual(manifest['frames'], frames)
                    self.assertAlmostEqual(manifest['start'], float(start))
                    self.assertAlmostEqual(manifest['end']-manifest['start'], frames/rate)
                    output = probe(selected/'input.mp4', include_rate=True)
                    self.assertEqual(output['rate'], wanted)
                    self.assertEqual(output['frames'], frames)

    def test_keep_both_modes_and_relocate(self):
        source = self.video('60000/1001')
        root = self.folder/'workspace'
        legacy = prepare(source, 0, 1, 'exmr', root)
        old = (legacy/'project.json').read_bytes()
        new = prepare(source, 0, 1, 'exmr', root, fps_mode=ORIGINAL)
        self.assertEqual(model_project(root,'exmr'), new)
        self.assertEqual(model_project(root,'exmr',fps_mode='default'), legacy)
        self.assertEqual(old,(legacy/'project.json').read_bytes())
        target = self.folder/'saved-copy'
        save_project(dict(source=str(root), active=str(new), target=str(target), model='exmr'))
        for mode, initial in (('default', legacy), (ORIGINAL, new)):
            copied = model_project(target,'exmr',fps_mode=mode)
            self.assertEqual(copied,target/initial.relative_to(root))
            self.assertTrue((copied/'input.mp4').is_file())
        self.assertEqual(prepare(source, 0, 1, 'exmr', root), legacy)
        self.assertEqual(model_project(root,'exmr',fps_mode=ORIGINAL),new)

    def test_vfr_and_unsupported_rate_are_rejected(self):
        source = self.video('60', variable=True)
        with self.assertRaisesRegex(ValueError, 'constant frame rate'):
            original_timing(source,'flowhmr')
        source = self.video('120','high.mp4')
        with self.assertRaisesRegex(ValueError, 'up to 60'):
            original_timing(source,'prompthmr')
        with self.assertRaisesRegex(ValueError, 'not available'):
            original_timing(source,'gvhmr')
