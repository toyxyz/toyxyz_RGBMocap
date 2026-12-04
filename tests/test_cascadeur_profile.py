"""Cascadeur FBX profile: dialog options, CLI and export-request validation (no Blender run)."""
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')
from PySide6.QtWidgets import QApplication

from mocap import fbx_export, paths
from mocap.source_export_dialog import SourceExportDialog

APP = QApplication.instance() or QApplication([])


class CascadeurProfileTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.tmp = Path(tmp.name)
        home = patch.object(paths, 'HOME', self.tmp)
        home.start()
        self.addCleanup(home.stop)

    def test_dialog_drops_compatibility_and_leading_pose(self):
        dialog = SourceExportDialog()
        self.addCleanup(dialog.deleteLater)
        dialog.fbx_compatibility.setChecked(True)
        dialog.tpose.setChecked(True)
        dialog.fbx_profile.setCurrentIndex(dialog.fbx_profile.findData('cascadeur'))
        options = dialog.options()
        self.assertEqual((options['fbx_profile'], options['fbx_compatibility'], options['prepend_tpose']),
                         ('cascadeur', False, False))
        self.assertFalse(dialog.fbx_compatibility.isVisibleTo(dialog))
        self.assertFalse(dialog.tpose.isVisibleTo(dialog))
        self.assertTrue(dialog.fbx_rest_pose.isVisibleTo(dialog))

    def test_export_request_refuses_conflicting_options(self):
        for option in ('fbx_compatibility', 'prepend_tpose'):
            request = self.tmp / f'{option}.json'
            request.write_text(json.dumps([dict(project=str(self.tmp), kind='initial', source='x', target=str(self.tmp / 'a.fbx'),
                                                fbx_profile='cascadeur', **{option: True})]), encoding='utf-8')
            with self.assertRaisesRegex(ValueError, 'Cascadeur profile'):
                fbx_export.run(request)
            self.assertFalse(request.exists())

    def test_cli_accepts_profile(self):
        from mocap.cli import parser
        args = parser().parse_args(['export', 'p', '--fbx-profile', 'cascadeur', '--output', 'o.fbx'])
        self.assertEqual(args.fbx_profile, 'cascadeur')


if __name__ == '__main__':
    unittest.main()
