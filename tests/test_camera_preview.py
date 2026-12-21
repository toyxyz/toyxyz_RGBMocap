"""Camera and MP4 presentation, with no inference or OpenGL context required."""
import os
from types import SimpleNamespace
import unittest
from unittest.mock import Mock,patch

os.environ.setdefault('QT_QPA_PLATFORM','offscreen')
from PySide6.QtGui import QColor,QImage
from PySide6.QtWidgets import QApplication

from mocap.camera_ui import CameraCanvas
from mocap.preview_export import compose_frame,output_layout
from mocap.preview_export_ui import PreviewExport


APP = QApplication.instance() or QApplication([])


def image(color):
    result = QImage(6,4,QImage.Format_RGB888)
    result.fill(QColor(color))
    return result


class CameraPreviewTests(unittest.TestCase):
    def test_follow_does_not_move_source_overlay(self):
        source = SimpleNamespace(frame=image('red'),source_size=(6,4),index=1,update=Mock())
        view = SimpleNamespace(scene_time=1.,tracking=True,shot=Mock())
        window = SimpleNamespace(video_view=source,project=None,motion_view=view)
        camera = {'K':object()}
        canvas = CameraCanvas(SimpleNamespace(w=window,data={'model':'exmr','cameras':[camera]}))
        self.addCleanup(canvas.close)
        with patch('mocap.camera_ui.at') as at,patch('mocap.camera_ui.actors',return_value=[]):
            canvas.mirror()
            at.assert_called_once_with(camera,1.,0)
            self.assertIs(canvas.pair[1],at.return_value)
            self.assertIs(canvas.pair[2],camera['K'])

    def test_viewport_only_omits_video_and_row_padding(self):
        view = image('blue')
        layout = output_layout(None,view)
        self.assertEqual(layout,(0,6,4))
        self.assertEqual(compose_frame(None,view,layout),bytes([0,0,255])*24)

    def test_paired_preview_keeps_source_on_left(self):
        source,view = image('red'),image('blue')
        layout = output_layout(source,view)
        self.assertEqual(layout,(6,6,4))
        row = bytes([255,0,0])*6 + bytes([0,0,255])*6
        self.assertEqual(compose_frame(source,view,layout),row*4)

    def test_failed_grab_restores_editor_overlays(self):
        view = SimpleNamespace(show_inset=True,show_hud=True,isValid=lambda:True,
                               grabFramebuffer=Mock(side_effect=RuntimeError('capture failed')))
        with self.assertRaisesRegex(RuntimeError,'capture failed'):
            PreviewExport.capture_viewport(SimpleNamespace(viewport_only=True),view)
        self.assertTrue(view.show_inset)
        self.assertTrue(view.show_hud)
