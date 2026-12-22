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
import numpy as np

from mocap import mamma_pipeline
from mocap.gemx_ui import GemXWorkspace
from mocap.gui import MainWindow
from mocap.mamma_inputs import common_media
from mocap.preview_audio import source_for_preview
from mocap.preview_export_ui import PreviewExport
from mocap.prompthmr_pipeline import prepare, work_for
from mocap.video import frame_at_time, frame_time, prepare as prepare_video, probe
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
        timing = preview_timing(path, frames, fps)
        self.assertLess(timing['frames'], frames)
        view = SimpleNamespace(info=timing, source_offset=0., source_end=timing['duration'],
                               slider=SimpleNamespace(clip_in=0, clip_out=timing['frames']))
        return path, MainWindow.processing_range(view)

    def test_full_gemx_clip_below_limit_reaches_worker(self):
        path, clip = self.preview(59.98, 60.08)
        self.assertLess(clip[1], 60.)
        window = SimpleNamespace(busy=False, contact_saving=False, info={'fps': 30.},
                                 video_path=path, workspace_root=self.root,
                                 people_tracker=SimpleNamespace(currentData=lambda: 'default'),
                                 selected_interpolation=lambda: '', ready_for_interpolation=lambda _: True,
                                 processing_range=lambda: clip, motion_correction=Mock(),
                                 selected_correction_options=lambda: {}, gemx_options=lambda: {'smoothing': 'strong'},
                                 start_jobs=Mock(),
                                 show_gemx_start_error=Mock())
        with patch('mocap.gemx_ui.configuration'), patch('mocap.models.ready', return_value=True), \
                patch('mocap.offline_jobs.write_jobs', return_value=(None, ['worker'])) as write:
            GemXWorkspace.run_gemx(window)
        window.show_gemx_start_error.assert_not_called()
        window.start_jobs.assert_called_once_with(['worker'])
        self.assertEqual(write.call_args.args[1]['end'], clip[1])
        self.assertEqual(write.call_args.args[1]['gemx_options'], {'smoothing': 'strong'})
        self.assertIsNone(write.call_args.args[1]['sam31'])

    def test_gemx_target_follows_check_not_preview(self):
        target = dict(id=2, name='Person 2')
        window = SimpleNamespace(people_root=self.root, active_person_id=1,
                                 people_state=dict(method='SAM 3.1', fingerprint='test'),
                                 checked_people=Mock(return_value=[target]),
                                 people_tracker=Mock(), set_people_note=Mock())
        window.people_tracker.currentData.return_value = 'sam31'
        GemXWorkspace.sync_gemx_target(window)
        self.assertEqual(GemXWorkspace.gemx_track_request(window)['person'], 2)
        self.assertIn('Person 2', window.set_people_note.call_args.args[0])
        window.people_tracker.currentData.return_value = 'default'
        GemXWorkspace.sync_gemx_target(window)
        self.assertIn('Auto', window.set_people_note.call_args.args[0])
        for selected in ([], [target, dict(id=1)]):
            window.checked_people.return_value = selected
            with self.assertRaisesRegex(ValueError, 'exactly one'):
                GemXWorkspace.gemx_track_request(window)

    def test_gemx_discovery_frame_limit_and_replaced_source(self):
        workspace = self.root / 'workspace'
        path = self.root / 'same-name.mp4'
        previous = None
        for rate, frames in [(24, 10), (60, 13)]:
            with self.subTest(rate=rate):
                subprocess.run(['ffmpeg', '-v', 'error', '-y', '-f', 'lavfi', '-i',
                                f'testsrc2=size=96x64:rate={rate}:duration=1',
                                '-c:v', 'libx264', '-threads', '2', str(path)], check=True)
                group = prepare_video(path, 0, frames/rate, 'gemx', project=workspace)
                self.assertEqual(probe(group/'input.mp4')['frames'], round(frames/rate*30))
                same_range = prepare_video(path, 0, .5, 'gemx', project=workspace)
                self.assertEqual(prepare_video(path, 0, .5, 'gemx', project=workspace), same_range)
                if previous is not None:
                    self.assertNotEqual(previous, same_range)
                    self.assertTrue((previous/'input.mp4').exists())
                previous = same_range

    def test_full_prompthmr_clip_prepares_at_default_rate(self):
        path, clip = self.preview(26.96, 27.062)
        job = dict(version=1, video=str(path), root=self.root / 'workspace',
                   start=clip[0], end=clip[1], fps_mode='default', options={})
        with patch('mocap.prompthmr_runtime.configuration', return_value=dict(managed_id='test', engine_files={})), \
                patch('mocap.prompthmr_models.required_keys', return_value=[]):
            prepare(self.root / 'request.json', job)
        result = probe(work_for(job) / 'input.mp4')
        self.assertEqual((result['frames'], result['fps']), (809, 30.))

    def numbered_video(self, name, *, delay=0., first=0, variable=False):
        path = self.root / name
        filters = f"geq=lum='22+3*(N+{first})':cb=128:cr=128"
        if variable:
            filters += ",select='not(eq(mod(n,7),3))'"
        subprocess.run(['ffmpeg', '-v', 'error', '-itsoffset', str(delay), '-f', 'lavfi', '-i',
                        f'nullsrc=size=64x48:rate=30:duration={(60-first)/30}', '-f', 'lavfi', '-i',
                        'sine=frequency=440:duration=3', '-map', '0:v:0', '-map', '1:a:0',
                        '-vf', filters, '-fps_mode', 'passthrough', '-c:v', 'libx264', '-c:a', 'aac',
                        '-threads', '2', str(path)], check=True, capture_output=True)
        return path

    def decoded_levels(self, path):
        capture = cv2.VideoCapture(str(path), cv2.CAP_FFMPEG)
        levels = []
        try:
            while True:
                ok, frame = capture.read()
                if not ok:
                    return levels
                levels.append(float(frame.mean()))
        finally:
            capture.release()

    def clip_from_frames(self, timing, first, last, offset=0.):
        view = SimpleNamespace(info=timing, source_offset=offset, source_end=offset+timing['duration'],
                               slider=SimpleNamespace(clip_in=first, clip_out=last+1))
        return MainWindow.processing_range(view)

    def test_delayed_video_keeps_selected_frames_in_all_shared_models(self):
        path = self.numbered_video('delayed.mp4', delay=.4)
        timing = probe(path,include_seek_offset=True,include_frame_times=True)
        self.assertAlmostEqual(timing['seek_offset'], .4)
        start,end = self.clip_from_frames(timing, 7, 25)
        expected = self.decoded_levels(path)[7:26]
        for model in ('exmr','gvhmr','flowhmr','vidihand2'):
            with self.subTest(model=model):
                project = prepare_video(path, start, end, model, self.root / model)
                np.testing.assert_allclose(self.decoded_levels(project/'input.mp4'), expected, atol=1)
        job = dict(version=1,video=str(path),root=self.root/'prompt',start=start,end=end,
                   fps_mode='default',options={})
        with patch('mocap.prompthmr_runtime.configuration',return_value=dict(managed_id='test',engine_files={})), \
                patch('mocap.prompthmr_models.required_keys',return_value=[]):
            prepare(self.root/'prompt.json',job)
        np.testing.assert_allclose(self.decoded_levels(work_for(job)/'input.mp4'),expected,atol=1)

    def test_vfr_trim_uses_selected_frame_timestamps(self):
        path = self.numbered_video('variable.mp4', variable=True)
        timing = probe(path,include_frame_times=True)
        self.assertIn('frame_times',timing)
        start,end = self.clip_from_frames(timing, 10, 28)
        self.assertEqual((frame_at_time(timing,start),frame_at_time(timing,end)),(10,29))
        self.assertNotAlmostEqual(start,10/timing['fps'])
        project = prepare_video(path,start,end,'flowhmr',self.root/'variable')
        original = self.decoded_levels(path)
        result = self.decoded_levels(project/'input.mp4')
        np.testing.assert_allclose([result[0],result[-1]],[original[10],original[28]],atol=1)

    def test_mkv_video_end_ignores_audio_tail(self):
        path = self.numbered_video('missing-duration.mkv')
        timing = probe(path,include_seek_offset=True,include_frame_times=True)
        self.assertEqual(timing['frames'],60)
        self.assertAlmostEqual(timing['duration'],2.,delta=.002)
        self.assertGreater(frame_time(timing,60),frame_time(timing,59))

    def test_audio_uses_the_trim_offset_from_the_video_track(self):
        path = self.numbered_video('audio.mkv',delay=.4)
        window = SimpleNamespace(video_path=path, source_offset=.5, workspace_root=None, project=None,
                                 model_choice=SimpleNamespace(currentData=lambda: 'exmr'), info={'fps':30.})
        delay = probe(path,include_seek_offset=True)['seek_offset']
        self.assertGreater(delay,.39)
        with patch('mocap.video._probe_frames',side_effect=AssertionError('Playback scanned the entire video')):
            audio, start = source_for_preview(window)
        self.assertEqual(audio,path)
        self.assertAlmostEqual(start,.5+delay)
        _, export_start = PreviewExport.audio_source(SimpleNamespace(window=window,first=6))
        self.assertAlmostEqual(export_start,.7+delay)

    def test_mamma_cameras_trim_the_same_shared_frames(self):
        first = self.numbered_video('camera-a.mp4')
        second = self.numbered_video('camera-b.mp4',delay=.4,first=12)
        entries = [dict(id=p.stem,path=str(p),metadata=probe(p,include_seek_offset=True)) for p in (first,second)]
        timing = common_media(entries)
        self.assertAlmostEqual(timing['clock_start'],.4)
        start,end = self.clip_from_frames(timing, 3, 26)
        camera=dict(intrinsic_matrix=[[160.,0.,32.],[0.,160.,24.],[0.,0.,1.]],
                    extrinsics_matrix=[[1.,0.,0.,0.],[0.,1.,0.,0.],[0.,0.,1.,1.]],image_size=[64,48])
        job = dict(root=self.root/'mamma',inputs=entries,start=start,end=end,
                   options=dict(camera_mode='manual',calibration={'cameras': {e['id']:camera for e in entries}}))
        with patch('mocap.models.missing',return_value=[]), patch.dict('mocap.models.STAGE_REQUIREMENTS',{'mamma_assets':()}), \
                patch('mocap.mamma_runtime.configuration',return_value={'engine_files':{},'packages':{}}), \
                patch('mocap.mamma_runtime.verify_engine'), patch.object(mamma_pipeline,'emit'):
            mamma_pipeline.prepare(self.root/'mamma.json',job)
        expected = self.decoded_levels(first)[15:39]
        prepared = mamma_pipeline.work_for(job) / 'videos'
        for entry in entries:
            np.testing.assert_allclose(self.decoded_levels(prepared/(entry['id']+'.mp4')),expected,atol=1)
