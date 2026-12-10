from fractions import Fraction
from pathlib import Path
from subprocess import CalledProcessError
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from mocap.prompthmr_publish import publish_take_video


class PromptHMRTakeVideoTests(unittest.TestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.source = Path(folder.name) / 'source.mp4'
        self.clip = Path(folder.name) / 'input.mp4'
        self.source.write_bytes(b'source video')

    def test_failed_encode_keeps_existing_video_and_cleans_temporary_file(self):
        self.clip.write_bytes(b'old take video')

        def interrupt(_source, temporary, _rate, _first, _end):
            temporary.write_bytes(b'partial encode')
            raise CalledProcessError(1, 'ffmpeg')

        with patch('mocap.video.write_original_clip', side_effect=interrupt):
            with self.assertRaises(CalledProcessError):
                publish_take_video(self.source, self.clip, Fraction(30), 2, 22, 24, reuse=False)

        self.assertEqual(self.clip.read_bytes(), b'old take video')
        self.assertEqual(set(self.clip.parent.iterdir()), {self.source, self.clip})

    def test_retry_replaces_mismatched_video_and_reuses_valid_clip(self):
        rate = Fraction(30)
        self.clip.write_bytes(b'incomplete take video')

        def finish(_source, temporary, _rate, _first, _end):
            temporary.write_bytes(b'complete take video')

        with (patch('mocap.video.probe', side_effect=[
                {'frames': 5, 'rate': rate},
                {'frames': 20, 'rate': rate},
        ]), patch('mocap.video.write_original_clip', side_effect=finish) as write):
            publish_take_video(self.source, self.clip, rate, 2, 22, 24, reuse=True)
            publish_take_video(self.source, self.clip, rate, 2, 22, 24, reuse=True)

        self.assertEqual(self.clip.read_bytes(), b'complete take video')
        write.assert_called_once()
        source, temporary, fps, first, end = write.call_args.args
        self.assertEqual((source, fps, first, end), (self.source, rate, 2, 22))
        self.assertNotEqual(temporary, self.clip)
