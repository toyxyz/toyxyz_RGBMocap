from io import StringIO
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import cv2
import numpy as np

os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')
from PySide6.QtWidgets import QApplication

from mocap import face_gnm, gnm_to_arkit, paths
from mocap.cli import parser
from mocap.cli_tools import face_command
from mocap.face_capture import capture
from mocap.face_data import CHANNELS, POINT_INDEX, POINTS, FaceArchive, capture_options, face_options, fingerprint
from mocap.face_export import write_txt
from mocap.face_surface import expression_offsets
from mocap.gui import MainWindow, ModelsDialog
from mocap.model_manager import workflow_catalog
from mocap.models import GNM_KEYS

APP = QApplication.instance() or QApplication([])
INFO = {'frames': 12, 'fps': 30., 'start': 0.}
CHANNELS_SOLVED = [str(name) for name in gnm_to_arkit.tables()['solved']]
REST = np.concatenate([np.zeros(383+253), np.tile(np.eye(3).ravel(), 4)]).astype(np.float32)


def looking(shift=(0., 0.), size=100., unsure=.01):
    """A landmark model that sees one face, wherever it looks."""
    def look(image, box):
        grid = np.stack(np.meshgrid(np.linspace(0, 1, 27), np.linspace(0, 1, 27)), -1).reshape(-1, 2)
        return grid*size+shift, unsure
    return look


def expressions(numbers, shots=None):
    """Frames far apart, so that none has a neighbour to be averaged with."""
    frames = 9*np.arange(len(numbers))
    return face_gnm.expressions(numbers, frames, 0*frames if shots is None else shots, 30.)


def reader(**face):
    made = face_gnm.Reader.__new__(face_gnm.Reader)
    made.cv2 = cv2
    made.look = Mock(side_effect=looking(**face))
    made.regressor = Mock(return_value={'expression.coefficients': np.zeros((1, 383), np.float32),
                                        'identity.coefficients': np.zeros((1, 253), np.float32),
                                        'rotations.rotmats': np.eye(3, dtype=np.float32)[None, None].repeat(4, 1)})
    return made


class GnmOptionTest(unittest.TestCase):
    def track(self, folder, *words, missing=()):
        with (patch('mocap.cli_workflows.model_project'), patch('mocap.cli_workflows.environment'),
              patch('mocap.face_data.root_for', return_value=Path(folder)), patch('mocap.face_data.FaceArchive'),
              patch.object(face_gnm, 'missing_models', return_value=missing), patch('mocap.cli_tools.run_worker') as run):
            face_command(parser().parse_args(['face', 'track', folder, *words]), None)
        return json.loads(run.call_args.args[1][-1])['gnm_reader']

    def test_mediapipe_reads_unless_gnm_is_chosen(self):
        self.assertFalse(face_options()['gnm_reader'])
        with TemporaryDirectory() as folder:
            for saved in ({}, {'gnm_reader': True}):
                (Path(folder)/'project.json').write_text(json.dumps({'face_options': saved}), encoding='utf8')
                self.assertEqual(self.track(folder), bool(saved))
                self.assertTrue(self.track(folder, '--reader', 'gnm'))
                self.assertFalse(self.track(folder, '--reader', 'mediapipe'))
            with self.assertRaisesRegex(ValueError, 'gnm_regressor.*--reader mediapipe'):
                self.track(folder, missing=[Mock(key='gnm_regressor')])

    def test_mediapipe_adjustments_do_not_change_a_gnm_capture(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            (root/'input.mp4').write_bytes(b'video')
            identity = lambda **options: fingerprint(root, root/'input.mp4', INFO, {}, options=options)
            self.assertNotEqual(identity(gnm_reader=True), identity())
            self.assertEqual(identity(gnm_reader=True, sensitive_detection=True, jaw_from_lips=True), identity(gnm_reader=True))
            self.assertEqual(capture_options(face_options({'sensitive_detection': True})), ['sensitive_detection'])

    def test_the_text_file_says_when_the_tongue_was_read(self):
        state = {'fps': 30, 'frames': 0, 'start': 0}
        for chosen, tongue in ({}, 'unsupported_zero'), ({'gnm_reader': True}, 'estimated'):
            archive = SimpleNamespace(options=face_options(chosen), info={'fps': 30, 'start': 0}, channels=CHANNELS)
            stream = StringIO()
            write_txt(stream, archive, None, state, 0, False, 'Person 1', None)
            self.assertIn(f'# channels=ARKit52; tongueOut={tongue}\n', stream.getvalue())

    def test_missing_models_are_named_before_anything_is_downloaded(self):
        missing = [Mock()]
        missing[0].name = 'GNM Face Landmarks'
        with patch.object(face_gnm, 'missing_models', return_value=missing), patch.object(face_gnm, 'setup') as setup:
            with self.assertRaisesRegex(ValueError, 'GNM Face Landmarks'):
                face_gnm.open_reader(Mock(), cv2)
        setup.assert_not_called()

    def test_without_a_usable_graphics_card_the_processor_reads(self):
        made = []

        def start(landmarks, regressor, gpu, lite, cv2):
            made.append(gpu)
            if gpu:
                raise RuntimeError('no adapter')
            return 'reader'
        litert = Mock()
        with (patch.object(face_gnm, 'missing_models', return_value=[]), patch.object(face_gnm, 'setup'),
              patch.object(face_gnm, 'Reader', side_effect=start),
              patch.dict('sys.modules', {'ai_edge_litert': litert, 'ai_edge_litert.compiled_model': litert.compiled_model})):
            emit = Mock()
            self.assertEqual(face_gnm.open_reader(emit, cv2), 'reader')
        self.assertEqual(made, [True, False])
        self.assertIn('no adapter', emit.call_args.kwargs['message'])


class GnmWindowTest(unittest.TestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        home = patch.object(paths, 'HOME', Path(folder.name))
        home.start()
        self.addCleanup(home.stop)
        self.window = MainWindow()

        def close():
            self.window.close()
            self.window.deleteLater()
            APP.processEvents()
        self.addCleanup(close)

    def test_the_mediapipe_adjustments_are_greyed_out_and_kept(self):
        w = self.window
        w.face_sensitive.setChecked(True)
        w.face_reader.setCurrentIndex(1)
        self.assertEqual([box.isEnabled() for box in (w.face_sensitive, w.face_jaw, w.face_steady_blinks)], [False, False, True])
        self.assertEqual(w.selected_face_options(), face_options({'gnm_reader': True, 'sensitive_detection': True}))
        w.restore_face_options({})
        self.assertEqual(w.face_reader.currentText(), 'MediaPipe (Default)')
        self.assertTrue(w.face_sensitive.isEnabled())
        w.restore_face_options({'gnm_reader': True})
        self.assertEqual(w.face_reader.currentText(), 'GNM')
        self.assertFalse(w.face_sensitive.isEnabled())

    def test_missing_models_open_the_model_manager_and_start_nothing(self):
        w = self.window
        with (patch.object(w, 'face_job', return_value=('face_track', [])), patch.object(w, 'open_model_manager') as manager,
              patch.object(w, 'start_jobs') as start, patch.object(face_gnm, 'missing_models', return_value=[Mock()]) as missing):
            w.face_reader.setCurrentIndex(1)
            w.track_face.setChecked(True)
            manager.assert_called_once()
            start.assert_not_called()
            missing.return_value = []
            w.track_face_toggled(True)
            start.assert_called_once()

    def test_the_models_are_offered_but_not_part_of_download_all(self):
        catalog = workflow_catalog()
        self.assertTrue(set(GNM_KEYS) <= catalog['exmr'])
        self.assertFalse(set(GNM_KEYS) & catalog['vidihand2'])
        dialog = ModelsDialog(self.window)
        self.addCleanup(dialog.deleteLater)
        with patch('mocap.gui.ready', return_value=False):
            pending = {model.key for model in dialog.pending_downloads()}
        self.assertTrue(pending)
        self.assertFalse(pending & set(GNM_KEYS))


class GnmReaderTest(unittest.TestCase):
    def test_a_crop_keeps_its_pixels_and_colors_and_fills_the_outside(self):
        image = np.random.default_rng(0).integers(0, 255, (40, 40, 3), np.uint8)
        same = face_gnm.cut(image, (4., 6., 16.), 16, cv2.BORDER_CONSTANT, cv2)
        np.testing.assert_array_equal(same, image[6:22, 4:20, ::-1])
        outside = face_gnm.cut(image, (-16., 0., 16.), 16, cv2.BORDER_CONSTANT, cv2)
        self.assertEqual(outside[:, :15].max(), 0)

    def test_a_large_face_is_averaged_down_in_place(self):
        x, y = np.meshgrid(np.arange(1024, dtype=np.float32), np.arange(1024, dtype=np.float32))
        image = np.stack([x/5, y/5, (x+y)/10], -1).astype(np.uint8)
        small = face_gnm.cut(image, (100., 200., 512.), 64, cv2.BORDER_CONSTANT, cv2).astype(float)
        at = np.arange(64)*8+3.5
        np.testing.assert_allclose(small[10, :, 2], (100+at)/5, atol=1.5)
        np.testing.assert_allclose(small[:, 10, 1], (200+at)/5, atol=1.5)

    def test_shots_are_counted_at_cuts_only(self):
        noise = np.random.default_rng(2)
        rooms = [cv2.resize(noise.integers(0, 255, (9, 16, 3), np.uint8), (640, 360)) for _ in range(2)]
        made = reader()
        moving = [np.roll(rooms[0], 6*i, axis=1) for i in range(4)]
        darker = [(rooms[1]*share).astype(np.uint8) for share in (1., .8, .6)]
        self.assertEqual([made.shot_of(frame) for frame in moving+darker], [0, 0, 0, 0, 1, 1, 1])

    def test_a_look_tells_where_and_how_sure(self):
        made = face_gnm.Reader.__new__(face_gnm.Reader)
        made.cv2 = cv2
        made.landmarks = Mock(return_value={'landmarks_pixel': np.full((1, 670, 2), 224., np.float32),
                                            'landmarks_variances': np.full((1, 670, 2), (.01*448)**2, np.float32)})
        points, unsure = made.look(np.zeros((100, 100, 3), np.uint8), np.array([10., 20., 50.]))
        np.testing.assert_allclose(points, np.tile([35., 45.], (670, 1)))
        self.assertAlmostEqual(unsure, .01, places=5)

    def test_an_unsure_look_is_no_face(self):
        image = np.zeros((200, 300, 3), np.uint8)
        self.assertIsNotNone(reader().locate(image, np.array([0., 0., 200.])))
        self.assertIsNone(reader(unsure=face_gnm.UNSURE*1.01).locate(image, np.array([0., 0., 200.])))
        self.assertIsNone(reader(unsure=np.nan).locate(image, np.array([0., 0., 200.])))

    def test_landmarks_come_in_the_order_the_app_expects(self):
        points, box = reader(shift=(50., 20.)).locate(np.zeros((200, 300, 3), np.uint8), np.array([0., 0., 200.]))
        seen = looking(shift=(50., 20.))(None, None)[0]
        np.testing.assert_array_equal(points, seen[face_gnm.tables()['landmarks']])
        self.assertEqual(points.shape, (468, 2))
        np.testing.assert_allclose(box, [40., 10., 120.])

    def test_the_square_moves_smoothly_and_never_across_a_cut(self):
        frames, shots = np.arange(60), np.repeat([0, 1], 30)
        path = np.stack((np.where(shots, 900., 100.)+3.*frames, np.full(60, 50.), np.full(60, 200.)), 1)
        shaken = path+np.random.default_rng(0).normal(0., 4., path.shape)
        calm = face_gnm.steady_squares(shaken, frames, shots, 30.)
        jump = lambda squares: np.abs(np.diff(squares[:30], n=2, axis=0)).mean(0)
        self.assertTrue((jump(calm) < .2*jump(shaken)).all())
        self.assertLess(np.abs(calm-path).max(), 9.)
        alone = np.array([[5., 6., 70.]])
        np.testing.assert_allclose(face_gnm.steady_squares(alone, frames[:1], shots[:1], 30.), alone)

    def test_every_face_found_is_read_from_its_steadied_square(self):
        with TemporaryDirectory() as folder:
            media = Path(folder)/'clip.avi'
            video = cv2.VideoWriter(str(media), cv2.VideoWriter_fourcc(*'MJPG'), 30, (64, 48))
            for _ in range(6):
                video.write(np.zeros((48, 64, 3), np.uint8))
            video.release()
            made = reader()
            made.read = Mock(side_effect=lambda image, box: np.full(383+253+36, box[2], np.float32))
            squares = np.tile([10., 10., 20.], (2, 6, 1))
            squares[0, 3, 2] = 26.
            valid = np.array([[True]*6, [False, True, False, False, False, False]])
            numbers = made.read_clip(media, squares, valid, np.zeros(6, int), 30., Mock())
        np.testing.assert_array_equal(np.isfinite(numbers).all(2), valid)
        self.assertLess(numbers[0, 3, 0], 23.)
        self.assertEqual(numbers[1, 1, 0], 20.)

    def test_rest_is_a_neutral_face_and_moves_no_contour(self):
        geometry, values = expressions(np.tile(REST, (3, 1)))
        self.assertEqual(geometry.shape, (3, len(POINTS), 3))
        looks = [i for i, name in enumerate(CHANNELS) if name.startswith('eyeLook')]
        self.assertEqual(np.delete(values, looks, axis=1).max(), 0.)
        canonical = np.zeros((468, 3), np.float32)
        canonical[POINTS] = geometry[0]*[1, -1, -1]
        np.testing.assert_allclose(expression_offsets(geometry, geometry[0], canonical), 0, atol=1e-5)

    def test_a_dropped_jaw_opens_the_mouth_in_values_and_contour(self):
        tables = gnm_to_arkit.tables()
        numbers = np.tile(REST, (2, 1))
        numbers[1, :383] = tables['jaw_drop']/(tables['jaw_drop'] @ tables['jaw_drop'])
        geometry, values = expressions(numbers)
        jaw = CHANNELS.index('jawOpen')
        self.assertEqual(values[0, jaw], 0.)
        self.assertGreater(values[1, jaw], .8)
        gap = geometry[:, POINT_INDEX[14], 1]-geometry[:, POINT_INDEX[13], 1]
        self.assertGreater(gap[1]-gap[0], .005)

    def test_a_shot_that_shows_somebody_else_does_not_change_the_rest(self):
        t = gnm_to_arkit.tables()
        brows = t['identity_clip'][CHANNELS_SOLVED.index('browInnerUp')]
        numbers = np.tile(REST, (30, 1))
        numbers[20:, 383:383+253] = 90*brows/np.linalg.norm(brows)
        shots = np.repeat([0, 1], [20, 10])
        values = expressions(numbers, shots)[1]
        np.testing.assert_allclose(values[:20], expressions(numbers[:20], shots[:20])[1])
        pictures = gnm_to_arkit.arkit(*np.split(numbers[20:], (383, 383+253), axis=1))
        np.testing.assert_allclose(values[20:], pictures, rtol=1e-6)
        self.assertGreater(np.abs(pictures-gnm_to_arkit.arkit(*np.split(numbers, (383, 383+253), axis=1), shots=0*shots)[20:]).max(), .1)

    def test_both_eyes_look_the_same_way(self):
        numbers = REST.copy()
        for joint, yaw in ((2, np.radians(12.)), (3, np.radians(2.))):
            numbers[636+9*joint:645+9*joint] = [np.cos(yaw), 0, np.sin(yaw), 0, 1, 0, -np.sin(yaw), 0, np.cos(yaw)]
        values = dict(zip(CHANNELS, expressions(numbers[None])[1][0]))
        self.assertAlmostEqual(values['eyeLookOutLeft'], 7/gnm_to_arkit.EYE_SIDE, places=5)
        self.assertAlmostEqual(values['eyeLookInRight'], 7/gnm_to_arkit.EYE_SIDE, places=5)
        self.assertEqual(values['eyeLookInLeft']+values['eyeLookOutRight'], 0.)

    @staticmethod
    def eyes(shut, degrees):
        t = gnm_to_arkit.tables()
        numbers = REST.copy()
        numbers[:383] = -shut*np.linalg.pinv(t['lid_expression']) @ t['lid_rest']
        tilt = np.radians(gnm_to_arkit.EYE_LEVEL-degrees)
        for joint in (2, 3):
            numbers[636+9*joint:645+9*joint] = [1, 0, 0, 0, np.cos(tilt), np.sin(tilt), 0, -np.sin(tilt), np.cos(tilt)]
        return numbers

    def test_a_lowered_gaze_is_not_read_as_half_a_blink(self):
        full = gnm_to_arkit.EYE_DOWN
        rows = expressions(np.stack([self.eyes(.45, 0.), self.eyes(.45, full), self.eyes(1., full)]))[1]
        blink, down = rows[:, CHANNELS.index('eyeBlinkLeft')], rows[:, CHANNELS.index('eyeLookDownLeft')]
        # An ARKit face closes its lids by the blink and by a part of the lowered gaze, and a shut eye needs no gaze.
        np.testing.assert_allclose(down, [0., 1., 0.], atol=1e-5)
        self.assertGreater(blink[0], .3)
        self.assertAlmostEqual(blink[1]+gnm_to_arkit.LOOK_DOWN_LIDS, max(blink[0], gnm_to_arkit.LOOK_DOWN_LIDS), places=2)
        self.assertGreater(blink[2], .9)

    def test_a_trembling_gaze_does_not_wipe_out_a_blink(self):
        shut, down = np.full(60, .48), np.tile([.6, .8], 30)
        shut[30:33] = .87, .93, .73
        numbers = np.stack([self.eyes(s, gnm_to_arkit.EYE_DOWN*d) for s, d in zip(shut, down)])
        frames = np.arange(60)
        blink = face_gnm.expressions(numbers, frames, np.zeros(60, int), 30.)[1][:, CHANNELS.index('eyeBlinkLeft')]
        self.assertGreater(blink[30:33].min(), .8)
        self.assertLess(np.delete(blink, np.arange(28, 35)).max(), .35)

    def test_flicker_is_averaged_within_a_shot(self):
        flicker = np.tile([0., 1.], 6).astype(np.float32)[:, None]
        frames, shots = np.arange(12), np.repeat([0, 1], 6)
        step = lambda series: np.abs(np.diff(series[2:4, 0])).max()
        calm = face_gnm.steady(flicker, frames, shots, 30., .05)
        self.assertLess(step(calm), .3)
        np.testing.assert_allclose(calm[:6], face_gnm.steady(flicker[:6], frames[:6], shots[:6], 30., .05))
        np.testing.assert_array_equal(face_gnm.steady(flicker, 3*frames, shots, 30., .05), flicker)
        self.assertGreater(step(face_gnm.steady(flicker, frames, shots, 5., .05)), .9)

    def test_restless_lids_follow_a_slow_line_and_keep_a_blink(self):
        fps = 24.
        frames, shots = np.arange(96), np.zeros(96, int)
        shake = np.zeros((96, 4))
        shake[:, :2] = .3+.1*np.array([1., -1.])[frames % 2][:, None]
        turning = lambda lids: np.abs(np.diff(lids[:, 0], 2)).mean()
        calm = face_gnm.steady_lids(shake, frames, shots, fps)
        self.assertLess(turning(calm), .1*turning(face_gnm.steady(shake, frames, shots, fps, .1, alike=.25)))
        np.testing.assert_allclose(calm[10:-10, 0], .3, atol=.08)
        # A small tremble all the time, and one blink on it.
        blink = np.zeros((96, 4))
        blink[:, :2] = .02*np.array([1., -1.])[frames % 2][:, None]
        blink[47:51, :2] += np.array([.5, 1., 1., .5])[:, None]
        calm = face_gnm.steady_lids(blink, frames, shots, fps)
        self.assertGreater(calm[48:50, :2].min(), .9)
        self.assertLess(turning(calm[:40]), .1*turning(blink[:40]))

    def test_a_short_burst_is_no_blink(self):
        frames, shots = np.arange(72), np.zeros(72, int)
        lids = np.zeros((72, 4))
        lids[30:37, :2] = np.array([.2, 1., 0., 1., 0., 1., .1])[:, None]
        calm = face_gnm.steady_lids(lids, frames, shots, 24.)[:, 0]
        self.assertLess(np.abs(np.diff(calm)).max(), .3)
        self.assertGreater(calm.max(), .3)

    def test_wide_eyes_hold_and_give_way_to_a_blink(self):
        frames, shots = np.arange(90), np.zeros(90, int)
        lids = np.zeros((90, 4))
        lids[10, 2:] = lids[14, 2:] = .8                # flashes
        lids[40:80, 2:] = .8
        lids[60:63, :2] = 1.
        lids[60:63, 2:] = 0.
        calm = face_gnm.steady_lids(lids, frames, shots, 30.)
        self.assertEqual(calm[:30, 2:].max(), 0.)
        self.assertGreater(calm[45:55, 2:].min(), .75)
        self.assertEqual(calm[61, 2:].max(), 0.)
        self.assertEqual(face_gnm.steady_lids(lids[:, :2], frames, shots, 30.).shape, (90, 2))

    def test_blinks_in_a_row_are_left_alone(self):
        frames, shots = np.arange(120), np.zeros(120, int)
        lids = np.zeros((120, 4))
        for start in range(5, 115, 10):
            lids[start:start+4, :2] = np.array([.5, 1., 1., .5])[:, None]
        calm = face_gnm.steady_lids(lids, frames, shots, 30.)
        np.testing.assert_array_equal(calm, face_gnm.steady(lids, frames, shots, 30., .1, alike=.25))
        self.assertGreater(calm[lids[:, 0] == 1., 0].min(), .85)

    def test_lids_are_not_steadied_across_a_cut_or_a_gap(self):
        shake = np.random.default_rng(5).uniform(.1, .5, (48, 4))
        shut = np.ones((48, 4))
        for frames, shots in ((np.arange(96), np.repeat([0, 1], 48)), (np.r_[0:48, 60:108], np.zeros(96, int))):
            calm = face_gnm.steady_lids(np.concatenate((shake, shut)), frames, shots, 24.)
            np.testing.assert_allclose(calm[48:, :2], 1.)
            np.testing.assert_allclose(calm[:48], face_gnm.steady_lids(shake, np.arange(48), np.zeros(48, int), 24.))
        for few in range(4):
            self.assertEqual(face_gnm.steady_lids(shake[:few], np.arange(few), np.zeros(few, int), 24.).shape, (few, 4))

    def test_lids_lose_their_flutter_and_keep_a_blink_of_one_frame(self):
        lids = np.tile([0., .1], 6).astype(np.float32)[:, None]
        lids[5] = 1.
        calm = face_gnm.steady(lids, np.arange(12), np.zeros(12, int), 30., .1, alike=.25)
        self.assertGreater(calm[5, 0], .99)
        self.assertLess(calm[[4, 6], 0].max(), .06)
        self.assertLess(np.abs(np.diff(calm[7:11, 0])).max(), .04)
        numbers = np.tile(REST, (9, 1))
        t = gnm_to_arkit.tables()
        numbers[4, :383] = -np.linalg.pinv(t['lid_expression']) @ t['lid_rest']
        values = face_gnm.expressions(numbers, np.arange(9), np.zeros(9, int), 30.)[1]
        blinks = [CHANNELS.index('eyeBlinkLeft'), CHANNELS.index('eyeBlinkRight')]
        self.assertGreater(values[4, blinks].min(), .9)
        self.assertLess(values[[3, 5]][:, blinks].max(), .01)

    def test_the_gap_between_the_lips_opens_them(self):
        t = gnm_to_arkit.tables()
        def face(gap, drop=0., **values):
            """An expression with this gap between the lips, the lower teeth this far down, and these values otherwise."""
            wanted = sum((value*t['matrix'][CHANNELS_SOLVED.index(name)] for name, value in values.items()), np.zeros(len(t['matrix'])))
            rows = [t['lip_expression'], t['jaw_drop'], *(t['expression'] if values else ())]
            return np.linalg.pinv(np.vstack(rows)) @ [gap-t['lip_rest'], drop, *(wanted if values else ())]
        numbers = np.tile(REST, (7, 1))
        for row, expression in enumerate((face(.07), face(.25), face(.09, mouthPucker=.8), face(.5, drop=.8), face(.1, drop=.2)), 1):
            numbers[row, :383] = expression
        shut, parted, wide, kiss, shout, jaw_only, _ = expressions(numbers)[1]
        lower, upper, jaw, pucker = (CHANNELS.index(name) for name in ('mouthLowerDownLeft', 'mouthUpperUpLeft', 'jawOpen', 'mouthPucker'))
        self.assertEqual(shut[[lower, upper, jaw]].max(), 0.)
        np.testing.assert_allclose(parted[[lower, upper, jaw]], [.3, .25, .06], atol=.05)
        np.testing.assert_allclose(wide[[lower, upper, jaw]], [.6, 1., .12], atol=.05)
        self.assertGreater(kiss[pucker], .6)
        self.assertLess(kiss[[lower, upper, jaw]].max(), .1)
        self.assertGreater(shout[jaw], .9)
        self.assertLess(shout[upper], .5)
        self.assertGreater(jaw_only[jaw], .1)
        self.assertLess(jaw_only[lower], .2)

    def test_pressed_lips_are_no_kiss(self):
        t = gnm_to_arkit.tables()
        def lips(red):
            wanted = .9*t['matrix'][CHANNELS_SOLVED.index('mouthPucker')]
            return np.linalg.pinv(np.vstack((t['red_expression'], t['lip_expression'], t['expression']))) @ [red, 0., *wanted]
        numbers = np.tile(REST, (2, 1))
        numbers[0, :383], numbers[1, :383] = lips(.3), lips(-.2)
        kiss, pressed = expressions(numbers)[1]
        pucker, press, cheeks = (CHANNELS.index(name) for name in ('mouthPucker', 'mouthPressLeft', 'cheekPuff'))
        self.assertGreater(kiss[pucker], .8)
        self.assertLess(kiss[press], .1)
        self.assertLess(pressed[pucker], .35)
        self.assertGreater(pressed[press], .5)
        self.assertGreater(pressed[cheeks], kiss[cheeks]+.1)


class GnmCaptureTest(unittest.TestCase):
    def project(self, folder, boxes):
        root = Path(folder)
        video = cv2.VideoWriter(str(root/'input.mp4'), cv2.VideoWriter_fourcc(*'mp4v'), 30, (640, 360))
        for _ in range(INFO['frames']):
            video.write(np.zeros((360, 640, 3), np.uint8))
        video.release()
        (root/'project.json').write_text(json.dumps(INFO), encoding='utf8')
        seen = np.ones(INFO['frames'], bool)
        seen[3] = False
        np.savez(root/'tracking.npz', boxes=np.tile(np.float32(boxes), (INFO['frames'], 1)), observed=seen)
        return root

    def capture(self, root, made):
        with (patch('mocap.face_gnm.open_reader', return_value=made), patch('mocap.face_runtime.setup', return_value=root),
              patch.dict('sys.modules', {'mediapipe': Mock()}),
              patch('mocap.face_surface.read_canonical', return_value=np.random.default_rng(1).normal(size=(468, 3)).astype(np.float32)),
              patch('mocap.face_surface.surface_binding',
                    return_value=('smplx', np.zeros((len(POINTS), 3), np.int32), np.zeros((len(POINTS), 3), np.float32)))):
            return capture(root, set(), lambda *args, **kwargs: None, options={'gnm_reader': True, 'jaw_from_lips': True})

    def test_a_capture_is_saved_as_gnm_and_reused(self):
        with TemporaryDirectory() as folder:
            root = self.project(folder, [200, 40, 400, 340])
            made = reader(shift=(260., 50.), size=70.)
            self.assertEqual(self.capture(root, made), (1, False))
            archive = FaceArchive(root)
            self.assertEqual(archive.options, face_options({'gnm_reader': True}))
            np.testing.assert_array_equal(np.flatnonzero(~archive.valid[0]), [3])
            made.look.reset_mock()
            self.assertEqual(self.capture(root, made), (1, True))
            made.look.assert_not_called()

    def test_a_face_outside_the_persons_box_is_not_theirs(self):
        with TemporaryDirectory() as folder:
            root = self.project(folder, [200, 40, 400, 340])
            self.capture(root, reader(shift=(500., 50.), size=70.))
            self.assertFalse(FaceArchive(root).valid.any())


if __name__ == '__main__':
    unittest.main()
