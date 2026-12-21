import json
import os
from pathlib import Path
import struct
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np

from mocap.blend_surface import MESH_VERSION, prepare_smpl, write_surface
from mocap.cli import parser
from mocap.workflow_jobs import export_row


class BodyMeshTests(unittest.TestCase):
    def test_pc2_applies_placement_before_axis_conversion_across_chunks(self):
        frames = np.arange(33 * 2 * 3, dtype=np.float32).reshape(33, 2, 3)
        placement = [[0, 0, 1, 10], [0, 1, 0, 20], [-1, 0, 0, 30], [0, 0, 0, 1]]
        x, y, z = frames.transpose(2, 0, 1)
        expected = np.stack([z + 10, x - 30, y + 20], axis=-1)
        with TemporaryDirectory() as tmp:
            cache = Path(tmp) / 'take.pc2'
            basis = write_surface(cache, frames, 2, Mock(), transform=placement)
            data = cache.read_bytes()
        self.assertEqual(struct.unpack('<12siiffi', data[:32]), (b'POINTCACHE2\0', 1, 2, 0, 1, 33))
        np.testing.assert_array_equal(basis, expected[0])
        np.testing.assert_array_equal(np.frombuffer(data, dtype='<f4', offset=32), expected.ravel())

    def test_reject_invalid_frames(self):
        with TemporaryDirectory() as tmp:
            for frames in (np.zeros((1, 2, 3), np.float32), np.full((1, 1, 3), np.nan, np.float32)):
                with self.assertRaises(ValueError):
                    write_surface(Path(tmp) / 'bad.pc2', frames, 1, Mock())

    def test_smplh_requires_matching_animation_and_mesh(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            take = SimpleNamespace(project=root, kind='initial', frames=2, scene=None,
                                   rig_info=dict(raw_asset='asset.npz', raw_file='vertices.npy'),
                                   inputs=SimpleNamespace(track=lambda p: p))
            info = dict(version=MESH_VERSION, frames_file='stale.npy', representation='smplh')
            meta = root / 'initial_mesh.json'
            meta.write_text(json.dumps(info), encoding='utf-8')
            with self.assertRaisesRegex(ValueError, 'differ'):
                prepare_smpl(take, root, '', Mock())
            info['frames_file'] = 'vertices.npy'
            meta.write_text(json.dumps(info), encoding='utf-8')
            np.savez(root / 'asset.npz', vertex_count=6890, faces=[[0, 1, 2]])
            np.save(root / 'vertices.npy', np.zeros((2, 6890, 3), np.float32))
            with patch('mocap.blend_surface.disk_check'):
                job = prepare_smpl(take, root, '-2', Mock())
            self.assertEqual(job['model'], 'SMPL-H')
            self.assertEqual((root / job['cache']).stat().st_size, 32 + 2 * 6890 * 12)
            with np.load(root / job['basis']) as data:
                np.testing.assert_array_equal(data['faces'], [[0, 1, 2]])

    def test_cli_and_request_preserve_explicit_false(self):
        for flags, expected in (([], None), (['--body-mesh'], True), (['--no-body-mesh'], False)):
            args = parser().parse_args(['export', '.', '--format', 'blend', '--output', 'take.blend'] + flags)
            self.assertIs(args.body_mesh, expected)
            options = dict(format='blend')
            if expected is not None:
                options['include_body_mesh'] = args.body_mesh
            row = export_row('.', 'initial', 'source', 'target', 'Person', options)
            self.assertIs(row.get('include_body_mesh'), expected)
            options['format'] = 'fbx'
            self.assertNotIn('include_body_mesh', export_row('.', 'initial', 'source', 'target', 'Person', options))

    def test_dialog_model_defaults_reset_and_visibility(self):
        try:
            from PySide6.QtWidgets import QApplication, QWidget, QComboBox
        except ImportError:
            self.skipTest('PySide6 is unavailable')
        from mocap.source_export_dialog import SourceExportDialog
        with patch.dict(os.environ, QT_QPA_PLATFORM='offscreen'), patch('mocap.source_export_dialog.restore', return_value={}):
            app = QApplication.instance() or QApplication([])
            for model in ('flowhmr', 'flow_soma', 'gemx', 'exmr', 'mamma'):
                parent = QWidget()
                parent.model_choice = QComboBox(parent)
                parent.model_choice.addItem(model, 'flowhmr' if model == 'flow_soma' else model)
                parent.soma_active = lambda: model == 'flow_soma'
                dialog = SourceExportDialog(parent, show_take_scope=True)
                for fmt in ('fbx', 'bvh'):
                    dialog.format.setCurrentIndex(dialog.format.findData(fmt))
                    self.assertTrue(dialog.body_mesh.isHidden())
                    self.assertNotIn('include_body_mesh', dialog.options())
                dialog.format.setCurrentIndex(dialog.format.findData('blend'))
                self.assertFalse(dialog.body_mesh.isHidden())
                default = model in ('flow_soma', 'gemx')
                self.assertIs(dialog.options()['include_body_mesh'], default)
                dialog.body_mesh.setChecked(not default)
                self.assertIs(dialog.options()['include_body_mesh'], not default)
                dialog.reset_defaults()
                dialog.format.setCurrentIndex(dialog.format.findData('blend'))
                self.assertIs(dialog.options()['include_body_mesh'], default)
                if model == 'mamma':
                    dialog.whole_scene.setChecked(True)
                    self.assertTrue(dialog.body_mesh.isHidden())
                    self.assertNotIn('include_body_mesh', dialog.options())
                parent.close()
                app.processEvents()
