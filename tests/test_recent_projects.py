"""Regression tests for the File menu and installation-local project history."""
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')
from PySide6.QtWidgets import QApplication

from mocap.gui import MainWindow
from mocap.local_choices import saved
from mocap.project_workspace import create, read
from mocap.recent_projects import available_projects, recent, record
from mocap.resource_safety import update
from mocap.storage import atomic_json


APP = QApplication.instance() or QApplication([])


class RecentProjectTests(unittest.TestCase):
    def setUp(self):
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name).resolve()
        settings = patch('mocap.resource_safety.path', return_value=self.root/'config/local.json')
        settings.start()
        self.addCleanup(settings.stop)

    def project(self, name):
        video = self.root/'video.mp4'
        video.touch(exist_ok=True)
        return create(self.root/name, video, {'path': str(video), 'fps': 30, 'duration': 1.}, 'exmr')

    def window(self):
        window = MainWindow()
        self.addCleanup(window.close)
        return window

    def test_recent_projects_cannot_open_during_processing(self):
        project = self.project('recent')
        record(project)
        window = self.window()
        menu = window.recent_projects_menu
        self.assertTrue(menu.menuAction().isEnabled())
        menu.aboutToShow.emit()
        action = menu.actions()[0]
        window.busy = True
        window.update_readiness()
        self.assertFalse(menu.menuAction().isEnabled())
        with patch.object(window, 'load_project') as load:
            action.trigger()
            window.open_project_file(str(project/'project.json'))
            load.assert_not_called()
        window.busy = False
        window.update_readiness()
        self.assertTrue(menu.menuAction().isEnabled())

    def test_video_only_workspace_is_recorded_after_open(self):
        project = self.project('video-only')
        window = self.window()
        with patch.object(window.video_view, 'open'):
            self.assertTrue(window.load_project(project))
        self.assertIsNone(window.project)
        self.assertEqual(recent(), [str(project)])

    def test_invalid_history_does_not_block_opening_or_other_settings(self):
        project = self.project('recover')
        update({'recent_projects': 42, 'ui_scale': 125})
        self.assertEqual(recent(), [])
        window = self.window()
        with patch.object(window.video_view, 'open'):
            self.assertTrue(window.load_project(project))
        self.assertEqual(recent(), [str(project)])
        self.assertEqual(saved('ui_scale'), 125)

    def test_unopenable_workspace_is_filtered_without_losing_video_only_workspace(self):
        valid = self.project('valid')
        invalid = self.project('invalid')
        state = read(invalid)
        state['models']['exmr'] = {'active': '../outside'}
        atomic_json(invalid/'project.json', state)
        for root in (valid, invalid, self.root/'deleted'):
            record(root)
        self.assertEqual(available_projects(), [valid])
