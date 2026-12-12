from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch
from zipfile import ZipFile

import numpy as np

from mocap.face_export import hold_missing
from mocap.retarget.blender_face import key_name
from mocap.retarget.face_preview import FILE, read_preview, write_preview
from mocap.retarget.pmx_face import remap, sample_vmd_weights
from mocap.retarget.pmx_gaze import gaze_angles
from mocap.retarget.worker import export_takes, face_weights


class CharacterFaceTest(unittest.TestCase):
    def test_pmx_eyes_follow_the_subjects_left_right_and_vertical_directions(self):
        channels = [f'eyeLook{direction}{eye}' for eye in ('Left', 'Right')
                    for direction in ('Out', 'In', 'Up', 'Down')]
        weights = np.zeros((5, 8), dtype=np.float32)
        weights[1, [0, 5]] = weights[2, [1, 4]] = 1
        weights[3, [2, 6]] = weights[4, [3, 7]] = 1
        angles = gaze_angles(channels, weights, [])
        for eye in ('Left', 'Right'):
            np.testing.assert_allclose(np.rad2deg(angles[eye]),
                                       [[0, 0], [22, 0], [-22, 0], [0, 15], [0, -15]],
                                       atol=1e-5)

    def test_pmx_eye_morph_excludes_only_the_channel_it_already_drives(self):
        weights = np.ones((1, 2), dtype=np.float32)
        angles = gaze_angles(['eyeLookOutLeft', 'eyeLookUpLeft'], weights, ['Face.EyeLookOutLeft'])
        self.assertNotIn('Right', angles)
        np.testing.assert_allclose(np.rad2deg(angles['Left']), [[0, 15]], atol=1e-5)

    def test_missing_frames_hold_the_nearest_earlier_face(self):
        a, b = np.full(2, .2, np.float32), np.full(2, .7, np.float32)
        out = hold_missing([None, a, None, b, None], 2)
        np.testing.assert_allclose(out[:, 0], [.2, .2, .2, .7, .7])

    def test_no_tracked_face_is_an_error(self):
        with self.assertRaises(ValueError):
            hold_missing([None, None], 52)

    def test_shape_key_names_match_without_case_or_node_prefix(self):
        self.assertEqual(key_name('blendShape1.EyeBlinkLeft'), 'eyeblinkleft')
        self.assertEqual(key_name('jawOpen'), 'jawopen')

    def test_worker_writes_the_takes_face_weights(self):
        weights = np.full((3, 2), .5, np.float32)
        with TemporaryDirectory() as folder, \
                patch('mocap.face_export.character_weights', return_value=(['jawOpen', 'eyeBlinkLeft'], weights)) as read:
            path = face_weights(dict(source='take'), Path(folder) / 'face.npz', False)
            read.assert_called_once_with('take', smooth=False)
            with np.load(path) as data:
                self.assertEqual(data['channels'].tolist(), ['jawOpen', 'eyeBlinkLeft'])
                np.testing.assert_array_equal(data['weights'], weights)
            with self.assertRaises(ValueError):
                face_weights({}, Path(folder) / 'other.npz', True)


class FaceTakeExportTest(unittest.TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.folder = Path(directory.name)
        self.targets = [self.folder / '테이크 1.fbx', self.folder / 'テイク 2.fbx']
        for target in self.targets:
            target.write_bytes(b'old')
        self.job = dict(takes=[dict(folder='first', source='a'), dict(folder='second', source='b')],
                        files=list(map(str, self.targets)), export_face=True, face_format='shape_keys')

    def assert_old_outputs(self):
        self.assertEqual([target.read_bytes() for target in self.targets], [b'old', b'old'])
        self.assertEqual(sorted(self.folder.iterdir()), sorted(self.targets))

    @staticmethod
    def write_take(job, out, take, target, weights):
        target.write_bytes(take['source'].encode())

    def test_failed_face_preflight_does_not_start_blender(self):
        with patch('mocap.retarget.worker.face_weights', side_effect=['face.npz', ValueError('No face')]), \
                patch('mocap.retarget.worker.export_take') as take:
            with self.assertRaisesRegex(ValueError, 'No face'):
                export_takes(self.job, self.folder)
        take.assert_not_called()
        self.assert_old_outputs()

    def test_failed_second_take_does_not_publish_first(self):
        def write_take(job, out, take, target, weights):
            self.write_take(job, out, take, target, weights)
            if take['source'] == 'b':
                raise RuntimeError('Blender failed')

        with patch('mocap.retarget.worker.face_weights', return_value='face.npz'), \
                patch('mocap.retarget.worker.export_take', side_effect=write_take):
            with self.assertRaisesRegex(RuntimeError, 'Blender failed'):
                export_takes(self.job, self.folder)
        self.assert_old_outputs()

    def test_failed_second_publish_restores_first(self):
        replace = Path.replace

        def replace_target(source, target):
            if target.name == self.targets[1].name:
                raise PermissionError('FBX in use')
            return replace(source, target)

        with patch('mocap.retarget.worker.face_weights', return_value='face.npz'), \
                patch('mocap.retarget.worker.export_take', side_effect=self.write_take), \
                patch.object(Path, 'replace', replace_target):
            with self.assertRaisesRegex(PermissionError, 'FBX in use'):
                export_takes(self.job, self.folder)
        self.assert_old_outputs()

    def test_success_replaces_all_outputs_and_cleans_up(self):
        with patch('mocap.retarget.worker.face_weights', return_value='face.npz'), \
                patch('mocap.retarget.worker.export_take', side_effect=self.write_take):
            export_takes(self.job, self.folder)
        self.assertEqual([target.read_bytes() for target in self.targets], [b'a', b'b'])
        self.assertEqual(sorted(self.folder.iterdir()), sorted(self.targets))

    def test_vmd_face_without_mesh_stages_vmd_destinations(self):
        targets = [target.with_suffix('.vmd') for target in self.targets]
        job = dict(self.job, files=list(map(str, targets)), format='vmd', include_mesh=False,
                   face_format='pmx_morphs')
        with patch('mocap.retarget.worker.face_weights', return_value='face.npz'), \
                patch('mocap.retarget.worker.export_take', side_effect=self.write_take) as export:
            export_takes(job, self.folder)
        self.assertEqual([call.args[3].suffix for call in export.call_args_list], ['.vmd', '.vmd'])
        self.assertEqual([target.read_bytes() for target in targets], [b'a', b'b'])


class PmxFaceMappingTest(unittest.TestCase):
    def test_common_blink_and_winks_preserve_eye_weights(self):
        channels = ['eyeBlinkLeft', 'eyeBlinkRight']
        weights = np.array([[.8, .2], [.3, .9], [.7, .7]], np.float32)
        names = ['まばたき', 'ウィンク２', 'ｳｨﾝｸ２右', 'ウィンク']
        result, tracks = remap(channels, weights, names)
        self.assertEqual(result, names[:3])
        np.testing.assert_allclose(tracks, [[.2, .6, 0], [.3, 0, .6], [.7, 0, 0]], atol=1e-7)

    def test_matching_arkit_keys_take_precedence_over_pmx_aliases(self):
        channels = ['eyeBlinkLeft', 'eyeBlinkRight', 'jawOpen']
        weights = np.array([[.8, .2, .5]], np.float32)
        names = ['eyeBlinkLeft', 'まばたき', 'ウィンク２', 'ウィンク右', 'JawOpen', 'あ']
        result, tracks = remap(channels, weights, names)
        self.assertEqual(result, ['eyeBlinkLeft', 'JawOpen', 'ウィンク右'])
        np.testing.assert_array_equal(tracks, weights[:, [0, 2, 1]])

    def test_mouth_shapes_share_the_same_opening_budget(self):
        channels = ['jawOpen', 'mouthFunnel', 'mouthStretchLeft', 'mouthStretchRight']
        weights = np.array([[.7, 1., 1., 1.], [.3, 0., 1., 1.], [0., 1., 1., 1.]], np.float32)
        names, tracks = remap(channels, weights, ['あ', 'お', 'う', 'い'])
        self.assertEqual(names, ['あ', 'お', 'う', 'い'])
        np.testing.assert_allclose(tracks.sum(axis=1), weights[:, 0], atol=1e-7)
        self.assertGreater(tracks[0, 1], tracks[0, 2])
        self.assertGreater(tracks[1, 3], 0)

    def test_resample_vmd_tracks_with_body_times_and_hold_last_frame(self):
        weights = np.array([[0.], [1.], [.5]], np.float32)
        np.testing.assert_allclose(sample_vmd_weights(weights, 24., 4)[:, 0], [0., .8, .7, .5])
        np.testing.assert_allclose(sample_vmd_weights(weights, 60., 2)[:, 0], [0., .5])


class FacePreviewTest(unittest.TestCase):
    def test_sparse_deltas_keep_mesh_order_and_respect_relative_keys(self):
        class Coordinates:
            def __init__(self, values):
                self.values = np.asarray(values, dtype=np.float32)

            def foreach_get(self, name, out):
                out[:] = self.values.ravel()

        untouched = SimpleNamespace(data=SimpleNamespace(vertices=[None], shape_keys=None))
        basis = SimpleNamespace(data=Coordinates([[0, 0, 0], [1, 0, 0]]))
        relative = SimpleNamespace(data=Coordinates([[0, 0, 0], [1, 3, 0]]))
        smile = SimpleNamespace(name='blendShape1.MouthSmileLeft', data=Coordinates([[0, 0, 0], [1, 5, 0]]),
                                relative_key=relative, vertex_group='region')
        group = SimpleNamespace(group=0, weight=.25)
        mesh = SimpleNamespace(
            vertices=[SimpleNamespace(groups=[]), SimpleNamespace(groups=[group])],
            shape_keys=SimpleNamespace(use_relative=True, key_blocks=[basis, smile]),
        )
        obj = SimpleNamespace(data=mesh, matrix_world=np.diag([1., 2., 1., 1.]),
                              vertex_groups={'region': SimpleNamespace(index=0)})
        with TemporaryDirectory() as folder:
            folder = Path(folder)
            source = folder / 'weights.npz'
            np.savez(source, channels=['mouthSmileLeft'], weights=np.array([[0.], [1.]], np.float32))
            self.assertEqual(write_preview(folder / FILE, [untouched, obj], np.eye(3), source, 2), 1)
            face = read_preview(folder, 3, 2)
            np.testing.assert_array_equal(face['face_offsets'], [0, 0, 0, 1])
            np.testing.assert_allclose(face['face_deltas'], [[0., 1., 0., 0.]])
            np.testing.assert_array_equal(face['face_weights'], [[0.], [1.]])
            self.assertEqual(read_preview(folder, 3, 3), {})

    def test_missing_or_invalid_preview_leaves_body_data_available(self):
        with TemporaryDirectory() as folder:
            folder = Path(folder)
            self.assertEqual(read_preview(folder, 2, 1), {})
            with ZipFile(folder / FILE, 'w') as archive:
                for name in ('face_offsets', 'face_deltas', 'face_weights'):
                    archive.writestr(name + '.npy', b'invalid array')
            self.assertEqual(read_preview(folder, 2, 1), {})
            (folder / FILE).write_bytes(b'incomplete cache')
            self.assertEqual(read_preview(folder, 2, 1), {})


if __name__ == '__main__':
    unittest.main()
