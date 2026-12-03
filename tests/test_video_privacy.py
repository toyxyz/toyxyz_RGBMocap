"""Regression coverage for source images shown during screen capture."""
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')
from PySide6.QtGui import QColor, QImage
from PySide6.QtWidgets import QApplication

from mocap.camera_ui import CameraCanvas
from mocap.gui import MainWindow
from mocap.mamma_ui import CameraThumbnail
from mocap.resource_safety import update
from mocap.viewer import VideoView


APP = QApplication.instance() or QApplication([])


def frame(color):
    image = QImage(120, 80, QImage.Format_RGB888)
    image.fill(QColor(color))
    return image


class VideoPrivacyTests(unittest.TestCase):
    def setUp(self):
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        settings = patch('mocap.resource_safety.path', return_value=Path(temporary.name)/'config/local.json')
        settings.start()
        self.addCleanup(settings.stop)

    def test_invalid_settings_use_the_default_view(self):
        update({'video_privacy': 42})
        self.assertEqual(VideoView.privacy_settings(), (False, False, 24))

    def test_new_camera_preview_frame_gets_new_pixelation(self):
        movie = SimpleNamespace(frame=frame('red'), source_size=(120, 80), index=0, update=lambda: None)
        tools = SimpleNamespace(w=SimpleNamespace(video_view=movie, project=None,
                                motion_view=SimpleNamespace(scene_time=0, show_bones=True)),
                                data={'model': 'flowhmr', 'cameras': [{}]}, paint_overlay=lambda *args, **kwargs: None)
        canvas = CameraCanvas(tools)
        self.addCleanup(canvas.close)
        canvas.resize(440, 280)
        canvas.obscure_video = True
        with patch('mocap.camera_ui.at'), patch('mocap.camera_ui.intrinsics_at'), \
                patch('mocap.camera_ui.actors', return_value=[]):
            canvas.mirror()
            first = canvas.grab().toImage()
            movie.frame = frame('blue')
            movie.index = 1
            canvas.mirror()
            second = canvas.grab().toImage()
        self.assertEqual(first.pixelColor(220, 140), QColor('red'))
        self.assertEqual(second.pixelColor(220, 140), QColor('blue'))

    def test_source_thumbnails_disappear_and_return_with_the_setting(self):
        window = MainWindow()
        self.addCleanup(window.close)
        window._single_actor = {'id': 1, 'name': 'Person 1', 'color': '#ffffff',
                                'checked': True, 'thumbnail': frame('red')}
        window.update_single_actor_row()
        person = window.people_list.item(0)
        camera = CameraThumbnail(frame('blue'))
        window.mamma_thumbnail_buttons.append(camera)
        window.refresh_mamma_thumbnails()
        self.assertFalse(person.icon().isNull())
        self.assertFalse(camera.icon().isNull())

        window.video_hidden.setChecked(True)
        self.assertTrue(window.camera_tools.canvas.hide_video)
        self.assertTrue(person.icon().isNull())
        self.assertTrue(camera.icon().isNull())
        window.update_single_actor_row()
        self.assertTrue(person.icon().isNull())

        window.video_pixelate.setChecked(True)
        self.assertFalse(window.video_hidden.isChecked())
        self.assertTrue(window.camera_tools.canvas.obscure_video)
        self.assertFalse(person.icon().isNull())
        self.assertFalse(camera.icon().isNull())
        self.assertEqual(VideoView.privacy_settings(), (True, False, 24))
