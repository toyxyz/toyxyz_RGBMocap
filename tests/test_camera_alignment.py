import tempfile
import unittest
from pathlib import Path

import numpy as np

from mocap.camera_alignment import FILENAME, SOURCE, read, save
from mocap.result_artifacts import file_stat
from mocap.storage import atomic_json


class CameraAlignmentTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.project = Path(directory.name)
        atomic_json(self.project / 'project.json', {'pipeline': {'model': 'exmr'}})
        self.source = self.project / SOURCE
        self.source.write_bytes(b'original motion')
        self.stamp = file_stat(self.source)
        self.transform = np.array([[1., 0., 0., 0.],
                                   [0., 0., -1., .12],
                                   [0., 1., 0., .3],
                                   [0., 0., 0., 1.]])

    def test_apply_and_reset_are_opt_in_and_preserve_inference(self):
        self.assertIsNone(read(self.project))
        self.assertFalse((self.project / FILENAME).exists())
        self.assertFalse(save(self.project, np.eye(4), self.stamp, None))
        self.assertFalse((self.project / FILENAME).exists())
        self.assertTrue(save(self.project, self.transform, self.stamp, None))
        self.assertEqual(read(self.project), self.transform.tolist())
        self.assertTrue(save(self.project, np.eye(4), self.stamp, self.transform.tolist()))
        self.assertIsNone(read(self.project))
        self.assertEqual(self.source.read_bytes(), b'original motion')

    def test_new_reconstruction_ignores_previous_adjustment(self):
        save(self.project, self.transform, self.stamp, None)
        self.source.write_bytes(b'reconstructed motion')
        self.assertIsNone(read(self.project))
        with self.assertRaisesRegex(ValueError, 'changed'):
            save(self.project, self.transform, self.stamp, None)

    def test_stale_edit_cannot_replace_a_more_recent_adjustment(self):
        save(self.project, self.transform, self.stamp, None)
        with self.assertRaisesRegex(ValueError, 'changed'):
            save(self.project, np.eye(4), self.stamp, None)
        self.assertEqual(read(self.project), self.transform.tolist())

    def test_flowhmr_single_person_can_save_adjustment(self):
        atomic_json(self.project / 'project.json', {'pipeline': {'model': 'flowhmr'}})
        self.assertTrue(save(self.project, self.transform, self.stamp, None))
        self.assertEqual(read(self.project), self.transform.tolist())

    def test_unsupported_take_and_scaling_are_rejected(self):
        with self.assertRaisesRegex(ValueError, 'rigid'):
            save(self.project, np.diag([2., 1., 1., 1.]), self.stamp, None)
        atomic_json(self.project / 'project.json', {'pipeline': {'model': 'exmr'}, 'people_root': '../..'})
        with self.assertRaisesRegex(ValueError, 'single-person'):
            save(self.project, self.transform, self.stamp, None)
        self.assertFalse((self.project / FILENAME).exists())
