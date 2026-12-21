"""Playback at the end of a trimmed clip, using the real timeline controls."""
import math
import os
from fractions import Fraction
from pathlib import Path
import unittest
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch

os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')
from PySide6.QtCore import Qt
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication, QLineEdit

from mocap.gui import MainWindow


APP = QApplication.instance() or QApplication([])


class TimelinePlaybackTests(unittest.TestCase):
    def setUp(self):
        self.window = w = MainWindow()
        self.addCleanup(w.close)
        w.timer_resolution = Mock()
        w.start_preview_audio = Mock()
        w.preview_audio = Mock()
        w.play_clock = Mock()
        w.play_clock.nsecsElapsed.return_value = 0
        w.video_path = Path('test-preview.mp4')
        w.video_readable = True
        w.info = {'fps': 30.0, 'duration': 1.0}
        w.source_end = 1.0
        w.slider.setRange(0, 29)
        w.slider.set_clip(3, 9)
        w.slider.setValue(3)
        w.update_readiness()
        w.preview_audio.reset_mock()

    def tick(self, steps):
        w = self.window
        rate = w.info['fps'] * w.play_speed.currentData()
        w.play_clock.nsecsElapsed.return_value = math.ceil(steps * 1e9 / rate)
        w.next_frame()

    def test_audio_fits_movie_header_at_minimum_width(self):
        w = self.window
        w.resize(1280, 800)
        w.show()
        APP.processEvents()
        header = w.video_hidden.parentWidget()
        self.assertIs(w.preview_audio_enabled.parentWidget(), header)
        panel = header.parentWidget()
        panel.parentWidget().setSizes([1, 1300])
        APP.processEvents()
        self.assertGreater(w.preview_audio_enabled.x(), w.video_hidden.geometry().right())
        for control in (w.video_overlay, w.video_pixelate, w.video_block_size, w.video_hidden, w.preview_audio_enabled):
            self.assertTrue(control.isVisible())
            self.assertGreaterEqual(control.width(), control.minimumSizeHint().width())
            self.assertTrue(header.rect().contains(control.geometry()))

    def test_audio_off_bypasses_player_and_persists_across_windows(self):
        with (TemporaryDirectory() as folder, patch('mocap.paths.HOME', Path(folder)),
                patch('mocap.preview_audio.source_for_preview') as source,
                patch('mocap.preview_audio.PreviewAudio') as audio):
            from mocap.resource_safety import update, read_settings, path
            update({'resource_safety': False})
            w = MainWindow()
            try:
                self.assertTrue(w.preview_audio_enabled.isChecked())
                w.preview_audio_enabled.click()
            finally:
                w.close()
            self.assertFalse(read_settings(path())['resource_safety'])
            w = MainWindow()
            try:
                self.assertFalse(w.preview_audio_enabled.isChecked())
                w.video_path = Path('test-preview.mp4')
                w.video_readable = True
                w.info = {'fps': 30., 'duration': 1.}
                w.slider.setRange(0, 29)
                w.slider.set_clip(0, 30)
                w.toggle_play()
                for i in range(w.play_speed.count()):
                    w.play_speed.setCurrentIndex(i)
                    w.next_frame()
                self.assertTrue(w.timer.isActive())
                audio.assert_not_called()
                source.assert_not_called()
                w.stop_playback()
                w.preview_audio_enabled.click()
                self.assertTrue(read_settings(path())['preview_audio'])
                audio.assert_not_called()
            finally:
                w.close()

    def test_audio_toggle_while_playing_resumes_at_current_frame(self):
        w = self.window
        del w.start_preview_audio
        w.preview_audio = None
        path = Path('test-preview.mp4')
        with (patch('mocap.resource_safety.update'),
                patch('mocap.preview_audio.source_for_preview', return_value=(path, .2)),
                patch('mocap.preview_audio.PreviewAudio') as audio):
            w.preview_audio_enabled.setChecked(True)
            w.play_button.click()
            player = audio.return_value
            w.preview_audio_enabled.click()
            player.close.assert_called_once()
            self.assertIsNone(w.preview_audio)
            w.play_speed.setCurrentIndex(w.play_speed.findData(2.))
            self.tick(3)
            player.reanchor.assert_not_called()
            player.sync.assert_not_called()
            self.assertEqual(w.slider.value(), 6)
            w.preview_audio_enabled.click()
            player.start.assert_called_with(path, .2, 6 / 30, 2.)
            self.assertTrue(w.timer.isActive())
            self.tick(6)
            player.sync.assert_called_once_with(3 / 30, looping=True)

    def test_unknown_audio_layout_skips_rate_change_until_normal_speed(self):
        from PySide6.QtMultimedia import QAudioFormat
        from mocap.preview_audio import PreviewAudio
        audio = Mock()
        device = audio.output.device.return_value
        device.isNull.return_value = False
        device.channelConfiguration.return_value = QAudioFormat.ChannelConfig.ChannelConfigUnknown
        audio.pause.side_effect = lambda: PreviewAudio.pause(audio)
        audio.active = audio.pending = True
        for speed in (.25, .5, 1.5, 2.):
            PreviewAudio.reanchor(audio, .4, speed)
            self.assertFalse(audio.active or audio.pending)
        device.isNull.return_value = True
        PreviewAudio.reanchor(audio, .4, 1.)
        device.isNull.return_value = False
        audio.player.setPlaybackRate.assert_not_called()
        audio.sync.assert_not_called()
        PreviewAudio.reanchor(audio, .5, 1.)
        self.assertTrue(audio.active)
        audio.player.setPlaybackRate.assert_called_once_with(1.)
        audio.sync.assert_called_once_with(.5, looping=True)

    def test_brackets_set_and_reset_individual_trim_edges(self):
        w = self.window
        w.show()
        w.activateWindow()
        w.slider.setFocus()
        APP.processEvents()

        w.play_button.click()
        w.slider.setValue(4)
        QTest.keyClick(w.slider, Qt.Key_BracketLeft)
        self.assertEqual((w.slider.clip_in, w.slider.clip_out), (4, 9))
        self.assertFalse(w.timer.isActive())

        w.slider.setValue(12)
        QTest.keyClick(w.slider, Qt.Key_BracketRight)
        self.assertEqual((w.slider.clip_in, w.slider.clip_out), (4, 13))
        QTest.keyClick(w.slider, Qt.Key_BracketLeft, Qt.AltModifier)
        self.assertEqual((w.slider.clip_in, w.slider.clip_out), (0, 13))
        QTest.keyClick(w.slider, Qt.Key_BracketRight, Qt.AltModifier)
        self.assertEqual((w.slider.clip_in, w.slider.clip_out), (0, 30))
        self.assertEqual(w.slider.value(), 12)

    def test_trim_shortcuts_keep_minimum_length_and_respect_focus_and_busy_state(self):
        w = self.window
        w.info.update(fps=60, duration=.5)
        w.source_end = .5
        w.slider.set_media(60)
        w.slider.set_clip(6, 20)
        w.show()
        w.activateWindow()
        w.slider.setFocus()
        APP.processEvents()

        w.slider.setValue(20)
        QTest.keyClick(w.slider, Qt.Key_BracketLeft)
        self.assertEqual((w.slider.clip_in, w.slider.clip_out), (12, 20))
        w.slider.set_clip(6, 20)
        w.slider.setValue(5)
        QTest.keyClick(w.slider, Qt.Key_BracketRight)
        self.assertEqual((w.slider.clip_in, w.slider.clip_out), (6, 14))

        entry = QLineEdit(w)
        entry.show()
        entry.setFocus()
        APP.processEvents()
        QTest.keyClicks(entry, '[]')
        QTest.keyClick(entry, Qt.Key_BracketRight, Qt.AltModifier)
        self.assertEqual(entry.text(), '[]')
        self.assertEqual((w.slider.clip_in, w.slider.clip_out), (6, 14))
        w.slider.setFocus()
        w.busy = True
        w.update_readiness()
        QTest.keyClick(w.slider, Qt.Key_BracketLeft, Qt.AltModifier)
        self.assertEqual((w.slider.clip_in, w.slider.clip_out), (6, 14))

    def test_loop_is_on_by_default(self):
        w = self.window
        self.assertTrue(w.loop_playback.isChecked())
        w.play_button.click()
        self.tick(6)
        self.assertEqual(w.slider.value(), 3)
        self.assertTrue(w.timer.isActive())
        w.preview_audio.sync.assert_called_once_with(3 / 30, looping=True)

    def test_one_pass_holds_clip_end_even_if_a_tick_skips_it(self):
        w = self.window
        w.loop_playback.click()
        w.play_speed.setCurrentIndex(w.play_speed.findData(2.0))
        w.slider.setValue(6)
        w.play_button.click()
        self.tick(5)
        self.assertEqual(w.slider.value(), 8)
        self.assertFalse(w.timer.isActive())
        self.assertEqual(w.play_button.accessibleName(), 'Play')
        w.preview_audio.pause.assert_called_once()
        w.play_button.click()
        self.assertEqual(w.slider.value(), 3)

    def test_disabling_loop_during_playback_finishes_the_current_pass(self):
        w = self.window
        w.play_button.click()
        self.tick(8)
        self.assertEqual(w.slider.value(), 5)
        w.loop_playback.click()
        self.assertEqual(w.play_anchor, 5)
        self.tick(3)
        self.assertEqual(w.slider.value(), 8)
        self.assertTrue(w.timer.isActive())
        self.tick(4)
        self.assertEqual(w.slider.value(), 8)
        self.assertFalse(w.timer.isActive())

    def test_original_fps_on_60_hz_uses_latest_pose_without_slowing_clock(self):
        w = self.window
        w.project = Path('test-original-project')
        w._original_rate = Fraction(120000, 1001)
        w.info['fps'] = float(w._original_rate)
        w.slider.setRange(0, 119)
        w.slider.set_clip(0, 120)
        w.slider.setValue(0)
        w.toggle_play()
        view = w.motion_view
        view._camera_paint_at = 10.
        with (patch.object(view, 'display_refresh_rate', return_value=60.),
              patch.object(view, 'update') as update,
              patch.object(w, 'publish_presented_stream_frame') as publish,
              patch('mocap.viewport.time.monotonic', return_value=10.004)):
            w.present_frame(1)
            w.present_frame(2)
            self.assertTrue(view._camera_update_timer.isActive())
            update.assert_not_called()
            self.assertEqual(view.index, 2)
            self.assertAlmostEqual(view.scene_time, 2 / w.info['fps'])
            self.assertEqual(publish.call_count, 2)
        self.tick(60)
        self.assertEqual(w.slider.value(), 60)
        w.stop_playback()

    def test_120_fps_on_faster_display_requests_paint_immediately(self):
        view = self.window.motion_view
        with patch.object(view, 'display_refresh_rate', return_value=144.), patch.object(view, 'update') as update:
            view.request_playback_update(120.)
            update.assert_called_once_with()
            self.assertFalse(view._camera_update_timer.isActive())
