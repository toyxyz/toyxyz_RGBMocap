from contextlib import redirect_stderr
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from mocap.cli import parser
from mocap.face_capture import lips_open, main as capture_main
from mocap.face_data import CHANNELS, FILE, POINT_INDEX, POINTS, FaceArchive, face_options, fingerprint, saved_options, save_options, write
from mocap.face_smoothing import expression_profile, smooth_face_values, smooth_valid

INFO = {'frames': 90, 'fps': 30., 'start': 0.}


class FaceOptionsTest(unittest.TestCase):
    def make_archive(self, root, **options):
        media = root/'input.mp4'
        media.write_bytes(b'video')
        (root/'project.json').write_text(json.dumps(INFO), encoding='utf8')
        write(root, identity=fingerprint(root, media, INFO, {1: None}, options=options),
              ids=np.array([1]), channels=np.array(CHANNELS), valid=np.ones((1,INFO['frames']),bool),
              values=np.zeros((1,INFO['frames'],len(CHANNELS))),
              offsets=np.zeros((1,INFO['frames'],len(POINTS),2)),
              indices=np.zeros((len(POINTS),3),np.int32), weights=np.zeros((len(POINTS),3)),
              binding_type='test', capture_options=np.asarray([key for key, on in options.items() if on],dtype=str))

    def test_failed_capture_preserves_previous_archive_and_options(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            self.make_archive(root)
            before = (root/FILE).read_bytes()
            with patch('mocap.face_capture.capture', side_effect=RuntimeError('detector stopped')), redirect_stderr(io.StringIO()):
                rc = capture_main(['--project', str(root), '--face-options', '{"sensitive_detection":true}'],
                                  lambda *args, **kwargs: None)
            self.assertEqual(rc, 1)
            self.assertEqual((root/FILE).read_bytes(), before)
            self.assertEqual(FaceArchive(root).options, face_options())
            self.assertNotIn('face_options', json.loads((root/'project.json').read_text()))

    def test_capture_options_are_read_from_archive_even_before_preferences_commit(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            self.make_archive(root, jaw_from_lips=True)
            save_options(root, {'steady_blinks': True})
            expected = face_options({'jaw_from_lips': True, 'steady_blinks': True})
            self.assertEqual(FaceArchive(root).options, expected)
            self.assertEqual(saved_options(root), expected)

    def test_options_are_off_by_default(self):
        self.assertEqual(face_options(), dict(sensitive_detection=False, jaw_from_lips=False, steady_blinks=False, gnm_reader=False))
        self.assertFalse(face_options({'jaw_from_lips': 1})['jaw_from_lips'])
        args = parser().parse_args(['face', 'track', 'project'])
        self.assertIsNone(args.sensitive_detection)
        self.assertTrue(parser().parse_args(['face', 'track', 'project', '--steady-blinks']).steady_blinks)

    def test_only_capture_options_change_the_capture_identity(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            (root/'input.mp4').write_bytes(b'video')
            identity = lambda options: fingerprint(root, root/'input.mp4', {**INFO, **options}, {})
            legacy = identity({})
            self.assertEqual(identity({'face_options': {'steady_blinks': True}}), legacy)
            self.assertNotEqual(identity({'face_options': {'sensitive_detection': True}}), legacy)
            self.assertNotEqual(identity({'face_options': {'jaw_from_lips': True}}),
                                identity({'face_options': {'sensitive_detection': True}}))

    def test_saving_keeps_only_enabled_options(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            (root/'project.json').write_text(json.dumps({'fps': 30}), encoding='utf8')
            before = (root/'project.json').read_bytes()
            save_options(root, face_options())
            self.assertEqual((root/'project.json').read_bytes(), before)
            save_options(root, {'jaw_from_lips': True, 'steady_blinks': False})
            self.assertEqual(json.loads((root/'project.json').read_text())['face_options'], {'jaw_from_lips': True})
            save_options(root, {})
            self.assertNotIn('face_options', json.loads((root/'project.json').read_text()))

    def test_jaw_follows_the_inner_lip_gap(self):
        geometry = np.zeros((1, 40, len(POINTS), 3), np.float32)
        geometry[0, :, POINT_INDEX[263], 0] = 1.  # eye width 1
        geometry[0, 30:, POINT_INDEX[14], 1] = .35  # lips open by 0.35 eye widths in the last 10 frames
        values = np.zeros((1, 40, 52), np.float32)
        valid = np.ones((1, 40), bool)
        lips_open(geometry, values, valid, CHANNELS, np)
        jaw = values[0, :, CHANNELS.index('jawOpen')]
        np.testing.assert_allclose(jaw[:30], 0)
        np.testing.assert_allclose(jaw[30:], 1)

    def test_steady_blinks_only_when_asked(self):
        frames = 120
        values = np.zeros((frames, 52), np.float32)
        left, right = CHANNELS.index('eyeBlinkLeft'), CHANNELS.index('eyeBlinkRight')
        values[:, left] = .6  # one eye reads half closed throughout
        values[60:64, [left, right]] = 1.  # one real blink
        valid = np.ones(frames, bool)
        plain = smooth_valid(values, valid, 30., [expression_profile(n) for n in CHANNELS])
        np.testing.assert_array_equal(smooth_face_values(values, valid, 30., CHANNELS), plain)
        steady = smooth_face_values(values, valid, 30., CHANNELS, steady_blinks=True)
        self.assertLess(steady[10, left], .05)
        self.assertGreater(steady[62, left], .5)
        np.testing.assert_array_equal(steady[:, left], steady[:, right])


if __name__ == '__main__':
    unittest.main()
