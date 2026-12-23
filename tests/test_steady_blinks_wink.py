"""Steady Blinks closes one eye alone only for a wink that the lids, eyeBlink and the head's turn all allow."""
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import MagicMock, patch

import numpy as np

from mocap.face_capture import capture
from mocap.face_data import CHANNELS, CONTOURS, EYELIDS, POINTS, FaceArchive, face_options, fingerprint, save_options, write
from mocap.face_neutral import expression_values
from mocap.face_smoothing import prepare_archive, smooth_face_values
from mocap.face_surface import head_turns

FPS = 30.
FRAMES = 150
EYES = [CHANNELS.index('eyeBlinkLeft'), CHANNELS.index('eyeBlinkRight')]


def face(blinks, lids):
    """The curves and offsets of a face; blinks and lids are (N, 2), left first, and lids run from 0 (open) to 1 (shut)."""
    values = np.zeros((len(blinks), len(CHANNELS)), np.float32)
    values[:, EYES] = blinks
    offsets = np.zeros((len(blinks), len(POINTS), 2), np.float32)
    for eye in (0, 1):
        offsets[:, EYELIDS[0, eye], 1] = -.08 * np.asarray(lids)[:, eye, None]  # most of it is the upper lid
        offsets[:, EYELIDS[1, eye], 1] = .02 * np.asarray(lids)[:, eye, None]
    return values, offsets


def turned(points, turn, tilt=0.):
    """These points of a head as MediaPipe gives them (y down, z away), the head turned and then tilted."""
    a, b = np.radians((turn, tilt))
    side = np.array([[np.cos(a), 0, np.sin(a)], [0, 1, 0], [-np.sin(a), 0, np.cos(a)]])
    lean = np.array([[np.cos(b), -np.sin(b), 0], [np.sin(b), np.cos(b), 0], [0, 0, 1]])
    return points@side.T@lean.T*(1., -1., -1.)


def still(left, right, frames=FRAMES):
    return np.tile(np.array([[left, right]], np.float32), (frames, 1))


def steady(blinks, lids, fps=FPS, turns=0.):
    """turns None is a capture made before the head turns were kept."""
    values, offsets = face(blinks, lids)
    turns = None if turns is None else np.zeros(len(values), np.float32) + turns
    return smooth_face_values(values, np.ones(len(values), bool), fps, CHANNELS, steady_blinks=True,
                              offsets=offsets, turns=turns)[:, EYES]


def wink(eye=0, start=60, length=20):
    """As MediaPipe reads one: the eye that is shut about half, and the open one a little."""
    blinks, lids = still(.05, .05), still(0., 0.)
    blinks[start:start+length] = (.55, .25) if eye == 0 else (.25, .55)
    lids[start:start+length] = (.55, .2) if eye == 0 else (.2, .55)
    return blinks, lids


class SteadyBlinksWinkTest(unittest.TestCase):
    def assertTogether(self, blinks, lids, fps=FPS, turns=0.):
        got = steady(blinks, lids, fps, turns)
        np.testing.assert_array_equal(got[:, 0], got[:, 1])
        np.testing.assert_array_equal(got, steady(blinks, lids, fps, None))

    def test_a_wink_closes_that_eye_alone(self):
        for eye in (0, 1):
            with self.subTest(eye=eye):
                got, before = steady(*wink(eye)), steady(*wink(eye), turns=None)
                self.assertGreater(got[65:78, eye].min(), .95)
                self.assertLess(before[65:78].max(), .3)
                np.testing.assert_array_equal(got[:, 1-eye], before[:, 1-eye])
                np.testing.assert_array_equal(got[:60], before[:60])
                np.testing.assert_array_equal(got[90:], before[90:])

    def test_a_wink_at_ten_frames_a_second(self):
        got = steady(*wink(0, 60, 4), fps=10.)
        self.assertGreater(got[61:63, 0].min(), .95)
        self.assertLess(got[61:63, 1].max(), .3)

    def test_a_real_blink_closes_both_eyes(self):
        blinks, lids = still(.05, .05), still(0., 0.)
        blinks[60:65], lids[60:65] = .9, 1.
        self.assertTogether(blinks, lids)
        self.assertGreater(steady(blinks, lids)[62].min(), .7)

    def test_one_eye_that_reaches_the_blink_first_is_no_wink(self):
        blinks, lids = still(.05, .05), still(0., 0.)
        blinks[60:68, 0], lids[60:68, 0] = .8, .9
        blinks[64:70, 1], lids[64:70, 1] = .8, .9
        self.assertTogether(blinks, lids)

    def test_an_eye_that_only_reads_closed_does_not_droop(self):
        self.assertTogether(still(.6, .1), still(0., 0.))
        blinks = still(.05, .1)
        blinks[60:100, 0] = .7
        self.assertTogether(blinks, still(0., 0.))

    def test_lids_alone_make_no_wink(self):
        lids = still(0., 0.)
        lids[60:80, 0] = .6
        self.assertTogether(still(.1, .1), lids)

    def test_a_lowered_gaze_does_not_droop(self):
        blinks, lids = still(.05, .05), still(0., 0.)
        blinks[40:110], lids[40:110] = (.5, .42), (.55, .45)
        self.assertTogether(blinks, lids)

    def test_one_eye_that_reads_closed_over_a_lowered_gaze_does_not_droop(self):
        blinks, lids = still(.05, .05), still(0., 0.)
        blinks[60:90], lids[60:90] = (.7, .1), (.5, .5)
        self.assertTogether(blinks, lids)

    def test_an_eye_that_narrows_a_little_is_no_wink(self):
        blinks, lids = still(.05, .05), still(0., 0.)
        blinks[60:90], lids[60:90] = (.35, .1), (.35, .05)
        self.assertTogether(blinks, lids)

    def test_an_eye_that_is_always_narrower_makes_no_wink(self):
        self.assertTogether(still(.5, .1), still(.5, 0.))

    def test_a_turned_head_makes_no_wink(self):
        # Both eyes are shut, but MediaPipe reads the far one half open.
        for turn in (30., -30.):
            self.assertTogether(*wink(), turns=turn)
        turns = np.zeros(FRAMES)
        turns[66:85] = -35.  # the head turns away while the eyes are shut
        self.assertTogether(*wink(), turns=turns)

    def test_a_wink_survives_a_short_turn(self):
        turns = np.zeros(FRAMES)
        turns[74:85] = 30.
        self.assertGreater(steady(*wink(), turns=turns)[65:78, 0].min(), .95)

    def test_the_other_curves_stay_the_same(self):
        values, offsets = face(*wink())
        values[:, CHANNELS.index('jawOpen')] = .4
        valid = np.ones(FRAMES, bool)
        valid[10:14] = False
        curves = [smooth_face_values(values, valid, FPS, CHANNELS, steady_blinks=on, offsets=offsets,
                                     turns=np.zeros(FRAMES)) for on in (False, True)]
        rest = [i for i in range(len(CHANNELS)) if i not in EYES]
        np.testing.assert_array_equal(curves[0][:, rest], curves[1][:, rest])
        np.testing.assert_array_equal(curves[1][10:14], values[10:14])


class HeadTurnsTest(unittest.TestCase):
    INFO = {'frames': FRAMES, 'fps': FPS, 'start': 0.}

    def project(self, folder, **arrays):
        root = Path(folder)
        (root/'input.mp4').write_bytes(b'video')
        (root/'project.json').write_text(json.dumps(self.INFO), encoding='utf8')
        values, offsets = face(*wink())
        write(root, identity=fingerprint(root, root/'input.mp4', self.INFO, {1: None}), ids=np.array([1]),
              channels=np.array(CHANNELS), valid=np.ones((1, FRAMES), bool), values=values[None],
              offsets=offsets[None], indices=np.zeros((len(POINTS), 3), np.int32),
              weights=np.zeros((len(POINTS), 3)), binding_type='test', **arrays)
        save_options(root, {'steady_blinks': True})
        return root

    def curves(self, root):
        return {'preview': prepare_archive(root).values[0],
                'export': expression_values(FaceArchive(root), 0, smooth=True)}

    def test_the_preview_and_the_exports_both_get_the_wink(self):
        with TemporaryDirectory() as folder:
            for name, got in self.curves(self.project(folder, turns=np.zeros((1, FRAMES), np.float32))).items():
                with self.subTest(name):
                    self.assertGreater(got[70, EYES[0]], .95)
                    self.assertLess(got[70, EYES[1]], .3)

    def test_an_older_capture_blinks_as_before(self):
        with TemporaryDirectory() as folder:
            for name, got in self.curves(self.project(folder)).items():
                with self.subTest(name):
                    np.testing.assert_array_equal(got[:, EYES[0]], got[:, EYES[1]])

    def test_head_turns_of_the_wrong_length_are_refused(self):
        with TemporaryDirectory() as folder:
            root = self.project(folder, turns=np.zeros((1, 3), np.float32))
            with self.assertRaisesRegex(ValueError, 'Invalid face tracking data'):
                FaceArchive(root)

    def test_an_older_capture_is_tracked_again_only_for_steady_blinks(self):
        class Started(Exception):
            pass
        with TemporaryDirectory() as folder, patch('mocap.face_runtime.setup', side_effect=Started):
            root = self.project(folder)
            self.assertEqual(capture(root, None, None, options=face_options()), (1, True))
            with self.assertRaises(Started):
                capture(root, None, None, options=face_options({'steady_blinks': True}))
            root = self.project(folder, turns=np.zeros((1, FRAMES), np.float32))
            self.assertEqual(capture(root, None, None, options=face_options({'steady_blinks': True})), (1, True))

    def test_tracking_keeps_the_head_turn_of_every_frame(self):
        try:
            import cv2  # noqa: F401
        except ModuleNotFoundError as error:
            raise unittest.SkipTest('Requires OpenCV') from error
        canonical = np.random.default_rng(1).normal(size=(478, 3))
        sides = [0., 20., -30.]
        scores = [SimpleNamespace(category_name=name, score=0.) for name in [*CHANNELS, '_neutral'] if name != 'tongueOut']
        found = iter([(turned(canonical, side)*100.+500., scores) for side in sides])
        video = SimpleNamespace(read=lambda: (True, np.zeros((8, 8, 3), np.uint8)), release=lambda: None)
        with TemporaryDirectory() as folder:
            root = Path(folder)
            (root/'input.mp4').write_bytes(b'video')
            (root/'project.json').write_text(json.dumps({**self.INFO, 'frames': 3}), encoding='utf8')
            with (patch.dict(sys.modules, mediapipe=MagicMock()), patch('cv2.VideoCapture', return_value=video),
                  patch('mocap.face_runtime.setup', return_value=root),
                  patch('mocap.face_surface.read_canonical', return_value=canonical),
                  patch('mocap.face_surface.surface_binding',
                        return_value=('test', np.zeros((len(POINTS), 3), np.int32), np.zeros((len(POINTS), 3)))),
                  patch('mocap.face_capture.find_unboxed', side_effect=lambda *args: next(found))):
                capture(root, None, lambda *args, **kwargs: None)
            np.testing.assert_allclose(FaceArchive(root).turns, [sides], atol=.01)

    def test_the_lids_are_those_of_each_eye(self):
        # In MediaPipe's numbering 263 is the outer corner of the person's left eye, 33 of the right.
        for eye, corner in enumerate((263, 33)):
            contour = next(c for c in CONTOURS[:2] if corner in c)
            around = contour[:-1]*2
            start = around.index(corner)
            upper, lower = around[start:start+8], around[start+8:start+16]
            self.assertLessEqual({POINTS[i] for i in EYELIDS[0, eye]}, set(upper))
            self.assertEqual([POINTS[i] for i in EYELIDS[1, eye]],
                             [lower[8-upper.index(POINTS[i])] for i in EYELIDS[0, eye]])

    def test_the_turn_is_read_from_the_points(self):
        canonical = np.random.default_rng(1).normal(size=(468, 3))
        for turn in (0., 25., -40.):
            for size, tilt in ((1., 0.), (300., 15.), (300., -80.)):
                with self.subTest(turn=turn, size=size, tilt=tilt):
                    seen = turned(canonical, turn, tilt)[POINTS]*size+(50., 80., 0.)
                    self.assertAlmostEqual(float(head_turns([seen], canonical)[0]), turn, places=3)


if __name__ == '__main__':
    unittest.main()
