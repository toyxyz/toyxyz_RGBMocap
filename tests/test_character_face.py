from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from mocap.face_export import hold_missing
from mocap.retarget.blender_face import key_name
from mocap.retarget.worker import face_weights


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


if __name__ == '__main__':
    unittest.main()
