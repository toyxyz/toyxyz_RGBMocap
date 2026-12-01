"""A longer audio track must not extend the video trim sent by the desktop."""

import os
from pathlib import Path
import shutil
import subprocess
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import cv2

from mocap.gemx_ui import GemXWorkspace
from mocap.gui import MainWindow
from mocap.prompthmr_pipeline import prepare, work_for
from mocap.video import probe
from mocap.video_preview import preview_timing


@unittest.skipUnless(os.name == 'nt' and shutil.which('ffmpeg') and shutil.which('ffprobe'),
                     'Needs the Windows video tools')
class VideoStreamEndTests(unittest.TestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)

    def preview(self, video_seconds, audio_seconds):
        path = self.root / 'phone.mp4'
        subprocess.run(['ffmpeg', '-v', 'error', '-f', 'lavfi', '-i',
                        f'testsrc2=size=96x64:rate=30000/1001:duration={video_seconds}',
                        '-f', 'lavfi', '-i', f'sine=frequency=440:duration={audio_seconds}',
                        '-c:v', 'libx264', '-preset', 'ultrafast', '-c:a', 'aac',
                        '-threads', '2', '-movflags', '+cmaf', str(path)], check=True, capture_output=True)
        capture = cv2.VideoCapture(str(path), cv2.CAP_FFMPEG)
        try:
            frames = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
            fps = capture.get(cv2.CAP_PROP_FPS)
            self.assertGreater(frames / fps, video_seconds)
        finally:
            capture.release()
        count, rate, end = preview_timing(path, frames, fps)
        self.assertLess(count, frames)
        view = SimpleNamespace(info={'fps': rate}, source_offset=0., source_end=end,
                               slider=SimpleNamespace(clip_in=0, clip_out=count))
        return path, MainWindow.processing_range(view)

    def test_full_gemx_clip_below_limit_reaches_worker(self):
        path, clip = self.preview(59.98, 60.08)
        self.assertLess(clip[1], 60.)
        window = SimpleNamespace(busy=False, contact_saving=False, info={'fps': 30.},
                                 video_path=path, workspace_root=self.root,
                                 selected_interpolation=lambda: '', ready_for_interpolation=lambda _: True,
                                 processing_range=lambda: clip, motion_correction=Mock(),
                                 selected_correction_options=lambda: {}, start_jobs=Mock(),
                                 show_gemx_start_error=Mock())
        with patch('mocap.gemx_ui.configuration'), patch('mocap.models.missing', return_value=[]), \
                patch('mocap.offline_jobs.write_jobs', return_value=(None, ['worker'])) as write:
            GemXWorkspace.run_gemx(window)
        window.show_gemx_start_error.assert_not_called()
        window.start_jobs.assert_called_once_with(['worker'])
        self.assertEqual(write.call_args.args[1]['end'], clip[1])

    def test_full_prompthmr_clip_prepares_at_default_rate(self):
        path, clip = self.preview(26.96, 27.062)
        job = dict(version=1, video=str(path), root=self.root / 'workspace',
                   start=clip[0], end=clip[1], fps_mode='default', options={})
        with patch('mocap.prompthmr_runtime.configuration', return_value=dict(managed_id='test', engine_files={})), \
                patch('mocap.prompthmr_models.required_keys', return_value=[]):
            prepare(self.root / 'request.json', job)
        result = probe(work_for(job) / 'input.mp4')
        self.assertEqual((result['frames'], result['fps']), (809, 30.))
