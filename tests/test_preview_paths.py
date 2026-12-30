"""Regression checks for #157, including when the host allows long paths."""
import errno
import json
import os
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from mocap.mesh_data import FRAME_FLOATS, _frame_output
from mocap.motion_tools import RESULTS
from mocap.storage import atomic_json, path_error_message


class PreviewPathTests(unittest.TestCase):
    def test_deep_person_take(self):
        # The reported project directory had 179 UTF-16 units. The previous
        # corrected_initial temporary filename pushed the full path to 264.
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            for kind in RESULTS:
                with self.subTest(kind=kind):
                    with _frame_output(root, kind, 1) as (target, frames):
                        staging = Path(frames.filename)
                        self.assertEqual(staging.parent, root)
                        self.assertFalse(target.exists())
                        frames[:] = 7
                    self.assertFalse(staging.exists())
                    self.assertTrue(target.match(f'{kind}_mesh-v*.npy'))
                    self.assertEqual(np.load(target).shape, (1, FRAME_FLOATS))
                    for path in (target, staging):
                        self.assertLess(179 + 1 + len(path.name), 260)

    def test_open_generation_survives_refresh_and_failure(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            with _frame_output(root, 'corrected_initial', 1) as (first, frames):
                frames[:] = 1
            pinned = np.load(first, mmap_mode='r')
            try:
                with _frame_output(root, 'corrected_initial', 1) as (second, frames):
                    frames[:] = 2
                with self.assertRaisesRegex(ValueError, 'cancelled'):
                    with _frame_output(root, 'corrected_initial', 1):
                        raise ValueError('cancelled')
                self.assertNotEqual(first, second)
                self.assertEqual(set(root.iterdir()), {first, second})
                self.assertTrue((pinned == 1).all())
                self.assertTrue((np.load(second) == 2).all())
            finally:
                pinned._mmap.close()

    def test_receipt_temp_name_does_not_grow_with_kind(self):
        with TemporaryDirectory() as tmp:
            receipt = Path(tmp) / 'corrected_initial_mixamo_pending.json'
            atomic_json(receipt, {'version': 1})
            with patch('mocap.storage.os.replace', side_effect=PermissionError) as replace:
                with self.assertRaises(PermissionError):
                    atomic_json(receipt, {'version': 2})
            staging, final = replace.call_args.args
            self.assertEqual(final, receipt)
            self.assertEqual(staging.parent, receipt.parent)
            self.assertLess(217 + 1 + len(staging.name), 260)
            self.assertFalse(staging.exists())
            self.assertEqual(json.loads(receipt.read_text())['version'], 1)

    @unittest.skipUnless(os.name == 'nt', 'Windows diagnostics')
    def test_numpy_enoent_without_winerror(self):
        # A non-BMP character occupies two Windows path units.
        prefix = 'C:\\' + 'x' * 100 + '\\' + '\U0001f3a5'
        for length in (259, 260, 264):
            name = prefix + 'y' * (length - len(prefix) - 1)
            error = FileNotFoundError(errno.ENOENT, 'missing', name)
            for enabled in (False, True, None):
                with patch('mocap.storage.windows_long_paths_enabled', return_value=enabled):
                    message = path_error_message(error)
                self.assertIn(str(error), message)
                self.assertEqual('shorter' in message, length >= 260)
                self.assertEqual('are disabled' in message, length >= 260 and enabled is False)


class ProjectCopyTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.source = self.root / 'source'
        self.target = self.root / ('session-' + 'x' * 24 + '\U0001f3a5')
        self.request = dict(source=self.source, target=self.target)
        atomic_json(self.source / 'project.json', dict(
            workspace_version=2, active_model='exmr', media='clip.mp4'))
        (self.source / 'clip.mp4').write_bytes(b'fixture')

    def test_copy_stays_within_destination_budget(self):
        from mocap.project_save import save_project
        data = Path('exmr/people/person/takes/001/frames.npy')
        (self.source / data).parent.mkdir(parents=True)
        (self.source / data).write_bytes(b'frames')
        with patch('mocap.project_save.shutil.copystat', wraps=shutil.copystat) as copies:
            save_project(self.request)
        for call in copies.call_args_list:
            source, staged = call.args
            final = self.target / source.relative_to(self.source)
            self.assertLessEqual(len(str(staged).encode('utf-16-le')), len(str(final).encode('utf-16-le')))
        self.assertEqual((self.target / data).read_bytes(), b'frames')
        self.assertEqual((self.source / data).read_bytes(), b'frames')

    def test_cancel_and_retry(self):
        from mocap.project_save import save_project, SaveCancelled
        phases = []

        def emit(event, **fields):
            phases.append(fields.get('phase'))

        with self.assertRaises(SaveCancelled):
            save_project(self.request, emit, lambda: 'copy' in phases)
        self.assertEqual(list(self.root.iterdir()), [self.source])
        save_project(self.request)
        self.assertEqual((self.target / 'clip.mp4').read_bytes(), b'fixture')

    def test_staging_collision_keeps_existing_directory(self):
        from mocap.project_save import save_project
        existing = self.root / '.save-collision'
        existing.mkdir()
        marker = existing / 'keep'
        marker.write_bytes(b'keep')
        with patch('mocap.project_save.secrets.token_hex', return_value='collision'):
            with self.assertRaises(FileExistsError):
                save_project(self.request)
        self.assertEqual(marker.read_bytes(), b'keep')
        self.assertFalse(self.target.exists())

    def test_unreadable_directory_cannot_publish_partial_copy(self):
        from mocap.project_save import save_project
        blocked = self.source / 'subfolder'
        blocked.mkdir()
        scan = os.scandir

        def deny(path):
            if not isinstance(path, int) and Path(path) == blocked.resolve():
                raise PermissionError('blocked')
            return scan(path)

        with patch('os.scandir', side_effect=deny):
            with self.assertRaisesRegex(PermissionError, 'blocked'):
                save_project(self.request)
        self.assertFalse(self.target.exists())

    @unittest.skipUnless(os.name == 'nt', 'Windows rename handling')
    def test_transient_publish_lock_retries_only_rename(self):
        from mocap.project_save import save_project
        rename = Path.rename
        attempts = []

        def locked_once(folder, target):
            attempts.append(folder)
            if len(attempts) == 1:
                raise PermissionError(errno.EACCES, 'busy', str(folder), 5)
            return rename(folder, target)

        with patch.object(Path, 'rename', locked_once):
            save_project(self.request)
        self.assertEqual(len(attempts), 2)
        self.assertEqual(attempts[0], attempts[1])
        self.assertEqual((self.target / 'clip.mp4').read_bytes(), b'fixture')

    @unittest.skipUnless(os.name == 'nt', 'Windows rename handling')
    def test_publish_retry_never_replaces_new_destination(self):
        from mocap.project_save import save_project
        marker = self.target / 'keep'

        def competing_save(folder, target):
            target.mkdir()
            marker.write_bytes(b'keep')
            raise PermissionError(errno.EACCES, 'busy', str(folder), 32)

        with patch.object(Path, 'rename', competing_save):
            with self.assertRaisesRegex(ValueError, 'destination appeared'):
                save_project(self.request)
        self.assertEqual(marker.read_bytes(), b'keep')
        self.assertEqual(set(self.root.iterdir()), {self.source, self.target})

    @unittest.skipUnless(os.name == 'nt', 'Windows rename handling')
    def test_persistent_publish_lock_fails_cleanly(self):
        from mocap.project_save import save_project
        error = PermissionError(errno.EACCES, 'busy', str(self.target), 5)
        with patch.object(Path, 'rename', side_effect=error) as rename, patch('time.sleep'):
            with self.assertRaises(PermissionError):
                save_project(self.request)
        self.assertEqual(rename.call_count, 8)
        self.assertEqual(list(self.root.iterdir()), [self.source])
