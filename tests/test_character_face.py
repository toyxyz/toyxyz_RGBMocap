from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from mocap.face_export import hold_missing
from mocap.retarget.blender_face import key_name
from mocap.retarget.worker import export_takes, face_weights


class CharacterFaceTest(unittest.TestCase):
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


if __name__ == '__main__':
    unittest.main()
