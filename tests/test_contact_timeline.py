"""Regression tests for the contact timeline and sparse manual timing."""
import json
import os
from pathlib import Path
import tempfile
import unittest

os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')
from PySide6.QtCore import QPoint, Qt, QTimer
from PySide6.QtGui import QColor, QContextMenuEvent
from PySide6.QtTest import QSignalSpy, QTest
from PySide6.QtWidgets import QApplication, QMenu

from mocap.foot_contacts import read_contact_edits, save_edit, timeline_timing
from mocap.theme import theme_color
from mocap.timeline_editor import TimelineSlider


APP = QApplication.instance() or QApplication([])


class ContactTimelineTests(unittest.TestCase):
    def choose_contact_menu(self, timeline, point, *labels, highlight_y=None):
        results = []

        def row_color():
            snapshot = timeline.grab()
            ratio = snapshot.devicePixelRatio()
            return snapshot.toImage().pixelColor(round(2 * ratio), round(highlight_y * ratio))

        original = row_color() if highlight_y is not None else None

        def choose():
            popup = QApplication.activePopupWidget()
            if not isinstance(popup, QMenu):
                results.append(None)
                return
            try:
                if highlight_y is not None:
                    self.assertEqual(row_color(), QColor(theme_color('#477bb7')))
                menu = popup
                for label in labels:
                    action = next(item for item in menu.actions() if item.text() == label)
                    if action.menu() is not None:
                        menu = action.menu()
                if labels:
                    action.trigger()
                results.append(labels)
            except Exception as error:
                results.append(error)
            finally:
                popup.close()

        QTimer.singleShot(0, choose)
        APP.sendEvent(timeline, QContextMenuEvent(QContextMenuEvent.Mouse, point, timeline.mapToGlobal(point)))
        APP.processEvents()
        self.assertEqual(results, [labels if labels or highlight_y is not None else None])
        if highlight_y is not None:
            self.assertEqual(row_color(), original)

    def test_full_contact_edits_use_the_take_range_and_keep_manual_empty_tracks(self):
        timeline = TimelineSlider()
        self.addCleanup(timeline.close)
        timeline.resize(900, 360)
        timeline.setRange(0, 99)
        timeline.set_clip(12, 73)
        timeline.view_start, timeline.view_span = 24, 35
        automatic = [[(3, 10), (22, 40)], [(2, 5)], [], []]
        timeline.set_contacts(automatic, automatic, editable=True, identity='person')
        timeline.show()
        APP.processEvents()
        edits = QSignalSpy(timeline.contacts_changed)

        foot_label = QPoint(8, timeline._row_y(0) + 8)
        self.choose_contact_menu(timeline, foot_label, highlight_y=foot_label.y())
        self.choose_contact_menu(timeline, foot_label, 'Apply Contact to Entire Track', highlight_y=foot_label.y())
        self.assertEqual(timeline.overrides[:2], [[(0, 100)], None])
        self.assertTrue(timeline.active_contacts(99)[0])
        self.choose_contact_menu(timeline, foot_label, 'Clear Entire Track')
        self.assertEqual(timeline.overrides[0], [])
        self.assertEqual(timeline.contacts[1], automatic[1])
        self.assertEqual(edits.count(), 2)
        self.choose_contact_menu(timeline, foot_label, 'Clear Entire Track')
        self.assertEqual(edits.count(), 2)
        QTest.keyClick(timeline, Qt.Key_Z, Qt.ControlModifier)
        self.assertEqual(timeline.overrides[0], [(0, 100)])
        QTest.keyClick(timeline, Qt.Key_Y, Qt.ControlModifier)
        self.assertEqual(timeline.overrides[0], [])
        self.choose_contact_menu(timeline, foot_label, 'Reset This Track to Automatic')
        self.assertIsNone(timeline.overrides[0])
        self.assertEqual(timeline.contacts[0], automatic[0])

        timeline.contact_track_enabled = (True, True, False, True) + (False,) * 12
        self.choose_contact_menu(timeline, QPoint(8, timeline._row_y(2) + 8))
        self.choose_contact_menu(timeline, QPoint(8, timeline.contact_summary_y() + 8))

    def test_full_contact_edits_target_one_body_region_or_the_object_interval(self):
        timeline = TimelineSlider()
        self.addCleanup(timeline.close)
        timeline.resize(900, 310)
        timeline.setRange(0, 99)
        timeline.contact_track_enabled = (True,) * 16
        tracks = [[] for _ in range(16)]
        tracks[4] = [(10, 20)]
        timeline.set_contacts(tracks, tracks, editable=True, identity='person')
        timeline.show()
        APP.processEvents()
        summary = QPoint(8, timeline.contact_summary_y() + 8)
        self.choose_contact_menu(timeline, summary, 'Head', 'Apply Contact to Entire Track', highlight_y=summary.y())
        self.assertEqual(timeline.overrides[15], [(0, 100)])
        self.assertEqual(timeline.contacts[4], [(10, 20)])
        timeline.contacts_toggle.setChecked(True)
        timeline.contact_scroll.setValue(timeline.contact_scroll.maximum())
        head = QPoint(8, timeline._row_y(15) + 8)
        self.choose_contact_menu(timeline, head, 'Clear Entire Track', highlight_y=head.y())
        self.assertEqual(timeline.overrides[15], [])

        timeline.set_object_contact_bounds((10, 50))
        hands = [[], [], [], [(22, 27)]]
        timeline.set_contacts(hands, hands, editable=True, identity='object')
        hand = QPoint(8, timeline._row_y(2) + 8)
        self.choose_contact_menu(timeline, hand, 'Apply Contact to Entire Track', highlight_y=hand.y())
        self.assertEqual(timeline.contacts[2:4], [[(10, 50)], [(22, 27)]])
        self.choose_contact_menu(timeline, hand, 'Clear Entire Track')
        self.assertEqual(timeline.contacts[2:4], [[], [(22, 27)]])

    def test_object_hands_use_direct_manipulation_and_keep_body_expansion(self):
        timeline = TimelineSlider()
        self.addCleanup(timeline.close)
        timeline.resize(900, 280)
        timeline.setRange(0, 99)
        timeline.contacts_toggle.setChecked(True)
        timeline.set_object_contact_bounds((10, 50))
        hands = [[], [], [], [(22, 27)]]
        timeline.set_contacts(hands, hands, editable=True, identity='object')
        timeline.show()
        APP.processEvents()
        self.assertFalse(timeline.contacts_toggle.isVisible())
        self.assertFalse(timeline.contact_scroll.isVisible())
        row = timeline._row_y(2) + 8
        for frame in (5, 44):
            QTest.mouseDClick(timeline, Qt.LeftButton, pos=QPoint(round(timeline.frame_x(frame)), row))
        self.assertEqual(timeline.contacts[2], [(44, 50)])
        self.assertEqual(timeline.active_object_contacts(46), (True, False))
        self.assertEqual(timeline.active_hand_contacts(46), (False, False))
        QTest.keyClick(timeline, Qt.Key_Delete)
        self.assertEqual(timeline.contacts[2], [])
        QTest.keyClick(timeline, Qt.Key_Z, Qt.ControlModifier)
        self.assertEqual(timeline.contacts[2], [(44, 50)])
        QTest.keyClick(timeline, Qt.Key_Y, Qt.ControlModifier)
        self.assertEqual(timeline.contacts[2], [])
        self.assertEqual(timeline.contacts[3], [(22, 27)])
        timeline.set_object_contact_bounds(None)
        self.assertTrue(timeline.contacts_toggle.isVisible())
        self.assertTrue(timeline.contacts_toggle.isChecked())

    def test_fixed_limb_tracks_and_collapsible_body_tracks_edit_independently(self):
        timeline = TimelineSlider()
        self.addCleanup(timeline.close)
        timeline.resize(900, timeline.minimumHeight())
        timeline.setRange(0, 99)
        timeline.contact_track_enabled = (True,) * 16
        tracks = [[] for _ in range(16)]
        tracks[0], tracks[15] = [(1, 10)], [(7, 15)]
        timeline.set_contacts(tracks, tracks, editable=True)
        timeline.show()
        APP.processEvents()

        self.assertFalse(timeline.contacts_toggle.isChecked())
        self.assertEqual(timeline._summary_intervals()[0], [(7, 15)])
        fixed_rows = [timeline._row_y(row) for row in range(4)]
        self.assertLess(fixed_rows[-1], timeline.contact_summary_y())
        self.assertLessEqual(timeline.contact_detail_y(), timeline.height())
        foot_point = QPoint(round(timeline.frame_x(50)), fixed_rows[0]+8)
        QTest.mouseDClick(timeline, Qt.LeftButton, pos=foot_point)
        self.assertEqual(timeline.overrides[0], [(1, 10), (50, 59)])
        QTest.keyClick(timeline, Qt.Key_Delete)
        self.assertEqual(timeline.overrides[0], [(1, 10)])
        timeline.reset_contact_foot(0)
        self.assertIsNone(timeline.overrides[0])
        QTest.mouseClick(timeline, Qt.LeftButton, pos=QPoint(round(timeline.frame_x(40)), timeline.contact_summary_y()+5))
        self.assertEqual(timeline.value(), 40)

        QTest.mouseClick(timeline.contacts_toggle, Qt.LeftButton)
        self.assertTrue(timeline.contact_scroll.isVisible())
        timeline.contact_scroll.setValue(timeline.contact_scroll.maximum())
        self.assertEqual(fixed_rows, [timeline._row_y(row) for row in range(4)])
        self.assertEqual(timeline.contact_scroll.geometry().top(), timeline.contact_detail_y())
        start = QPoint(round(timeline.frame_x(30)), timeline._row_y(15)+8)
        end = QPoint(round(timeline.frame_x(35)), start.y())
        QTest.mousePress(timeline, Qt.LeftButton, pos=start)
        QTest.mouseMove(timeline, end)
        QTest.mouseRelease(timeline, Qt.LeftButton, pos=end)
        self.assertEqual(timeline.overrides[15], [(7, 15), (30, 36)])
        self.assertIsNone(timeline.overrides[0])
        QTest.keyClick(timeline, Qt.Key_Delete)
        self.assertEqual(timeline.overrides[15], [(7, 15)])
        timeline.reset_contact_foot(15)
        self.assertIsNone(timeline.overrides[15])
        timeline.undo_contact()
        self.assertEqual(timeline.overrides[15], [(7, 15)])
        timeline.redo_contact()
        self.assertIsNone(timeline.overrides[15])
        QTest.mouseClick(timeline.contacts_toggle, Qt.LeftButton)
        self.assertFalse(timeline.contact_scroll.isVisible())

    def test_body_expansion_makes_rows_visible_in_the_workspace(self):
        from mocap.gui import MainWindow
        from mocap.theme import configure_application, current_appearance

        appearance = current_appearance()
        self.addCleanup(configure_application, APP, *appearance)
        configure_application(APP, scale=100)
        window = MainWindow()
        self.addCleanup(window.close)
        window.resize(1100, 700)
        window.show()
        APP.processEvents()
        timeline = window.slider
        detail_start = timeline.contact_detail_y()
        self.assertFalse(timeline.contacts_toggle.isChecked())
        self.assertFalse(window.motion_view.show_body_contact_labels)
        QTest.mouseClick(timeline.contacts_toggle, Qt.LeftButton)
        APP.processEvents()
        self.assertTrue(window.motion_view.show_body_contact_labels)

        # The slider can grow while its enclosing splitter still clips it.
        shown = timeline.visibleRegion().boundingRect().bottom() + 1
        self.assertGreaterEqual(shown - detail_start, 2 * timeline.TRACK_HEIGHT)
        self.assertTrue(timeline.contact_scroll.isVisible())
        self.assertTrue(window.viewport_footer.visibleRegion())
        QTest.mouseClick(timeline.contacts_toggle, Qt.LeftButton)
        self.assertFalse(window.motion_view.show_body_contact_labels)

    def test_viewport_contact_markers_keep_region_labels_and_world_transform(self):
        import numpy as np
        from mocap.body_contact_overlay import track_from_report
        from mocap.viewport import MotionView

        view = MotionView()
        self.addCleanup(view.close)
        track = track_from_report(dict(frames=20, floor=0.0, body_contacts={'segments': [
            dict(kind='shoulder', side=1, start=3, end=6, anchor=[0, 0.1, 2]),
            dict(kind='head', side=0, start=4, end=8, anchor=[1, 0.2, 0]),
        ]}))
        self.assertEqual([label for _, _, label in view.body_contact_markers(3, track)], ['R shoulder'])
        transform = np.eye(4)
        transform[:3, 3] = [3, 1, 0]
        markers = view.body_contact_markers(4, track, transform)
        self.assertEqual([label for _, _, label in markers], ['R shoulder', 'Head'])
        np.testing.assert_allclose(markers[0][0], [3, 1.1, 2])
        self.assertEqual([label for _, _, label in view.body_contact_markers(6, track)], ['Head'])
        view.show_foot_locks = False
        self.assertEqual(view.body_contact_markers(4, track), [])

    def test_missing_and_empty_overrides_round_trip_and_restore_old_projects(self):
        context = dict(frames=40, fps=30, sources={})
        with tempfile.TemporaryDirectory() as directory:
            project = Path(directory)
            legacy = save_edit(project, 'initial', [[(2, 5)], []], context)
            path = project / legacy['file']
            payload = json.loads(path.read_text(encoding='utf-8'))
            del payload['body']
            path.write_text(json.dumps(payload), encoding='utf-8')
            feet, body, _, _ = read_contact_edits(project, 'initial', context)
            self.assertEqual((feet, body), ([[(2, 5)], []], {}))
            record = save_edit(project, 'initial', [None, [], None, None], context,
                               body={'head_0': [], 'knee_0': [(3, 7)]})
            feet, body, revision, _ = read_contact_edits(project, 'initial', context)
            self.assertEqual(revision, record['revision'])
            report = {'body_contacts': {'segments': [
                dict(kind='head', side=0, start=8, end=19),
                dict(kind='shoulder', side=0, start=9, end=20)]}}
            timing = timeline_timing(report, 40, [[] for _ in range(4)], [[(0, 30)]]*4,
                                     feet, body, revision, legacy['revision'])
            self.assertEqual(timing['ranges'][0:2], [[(0, 30)], []])
            self.assertEqual(timing['ranges'][4], [(3, 7)])
            self.assertEqual(timing['ranges'][12], [(9, 20)])
            self.assertEqual(timing['ranges'][15], [])
            self.assertEqual(timing['automatic'][15], [(8, 19)])
            self.assertIsNone(timing['overrides'][12])

    def test_option_tracks_default_to_the_whole_clip_and_save_with_the_body_tracks(self):
        import numpy as np
        from mocap.foot_contacts import body_overrides, range_mask
        context = dict(frames=500, fps=30, sources={})
        with tempfile.TemporaryDirectory() as directory:
            project = Path(directory)
            record = save_edit(project, 'initial', None, context, body={'stay_in_place': [(130, 480)], 'knee_0': [(1, 2)]})
            payload = json.loads((project / record['file']).read_text(encoding='utf-8'))
            # Older versions read only 'body': they skip 'options' and use each option on the whole clip.
            self.assertEqual((payload['body'], payload['options']), ({'knee_0': [[1, 2]]}, {'stay_in_place': [[130, 480]]}))
            feet, body, revision, _ = read_contact_edits(project, 'initial', context)
            self.assertEqual(body, {'stay_in_place': [(130, 480)], 'knee_0': [(1, 2)]})
            self.assertEqual(body_overrides(body), {('knee', 0): [(1, 2)]})
            timing = timeline_timing({}, 500, [[] for _ in range(4)], [[] for _ in range(4)], feet, body, revision, revision)
            self.assertEqual(timing['ranges'][16:], [[(130, 480)], [(0, 500)]])
            self.assertEqual(timing['automatic'][16:], [[(0, 500)], [(0, 500)]])
            self.assertEqual(timing['overrides'][16:], [[(130, 480)], None])
            with self.assertRaises(ValueError):
                save_edit(project, 'initial', None, context, body={'knee_pin': [(0, 5)]})
        np.testing.assert_array_equal(range_mask([(5, 7), (2, 4)], 8), [0, 0, 1, 1, 0, 1, 1, 0])
        np.testing.assert_array_equal(range_mask([], 3), [0, 0, 0])


class OptionTrackCommandLineTests(unittest.TestCase):
    """`contacts set/reset --track`: one option track changes, every other saved track stays; plain refusals."""

    def contacts(self, project, action, track, text=None):
        from types import SimpleNamespace
        from unittest import mock
        from mocap.cli_tools import contacts
        ranges = None
        if text is not None:
            ranges = project / 'ranges.json'
            ranges.write_text(text, encoding='utf-8')
        with mock.patch('mocap.cli_workflows.select_takes', lambda args: (None, None, [(None, project, None)])), \
                mock.patch('mocap.cli_workflows.selected_kind', lambda path, result: 'corrected_initial'), \
                mock.patch('mocap.cli_workflows.manifest', lambda path: {'frames': 40, 'fps': 30}), \
                mock.patch('mocap.motion_tools.result_is_current', lambda path, base: True), \
                mock.patch('mocap.result_artifacts.file_stat', lambda path: None):
            return contacts(SimpleNamespace(model='exmr', result=None, action=action, track=track, ranges=ranges), None)

    def test_track_choice(self):
        from mocap.cli import parser
        args = parser().parse_args(['contacts', 'set', 'project', 'ranges.json', '--track', 'stay-in-place'])
        self.assertEqual(args.track, 'stay-in-place')
        self.assertEqual(parser().parse_args(['contacts', 'reset', 'project', '--track', 'hand-floor-guard']).track,
                         'hand-floor-guard')
        self.assertIsNone(parser().parse_args(['contacts', 'reset', 'project']).track)
        with self.assertRaises(SystemExit):
            parser().parse_args(['contacts', 'set', 'project', 'ranges.json', '--track', 'knee'])

    def test_one_option_track_changes_and_the_others_stay(self):
        from mocap.motion_tools import RESULTS
        receipt = dict(frames=40, fps=30, sources={name: None for name in (RESULTS['initial'][0], 'hmr4d_results.pt')})
        with tempfile.TemporaryDirectory() as folder:
            project = Path(folder)
            save_edit(project, 'initial', [[(0, 5)], [], None, None], receipt,
                      body={'knee_0': [(1, 4)], 'stay_in_place': [(2, 9)], 'hand_floor_guard': [(10, 20)]})
            self.contacts(project, 'set', 'stay-in-place', '[[3, 8]]')
            feet, body, _, _ = read_contact_edits(project, 'initial', receipt)
            self.assertEqual(feet, [[(0, 5)], [], None, None])
            self.assertEqual(body, {'knee_0': [(1, 4)], 'stay_in_place': [(3, 8)], 'hand_floor_guard': [(10, 20)]})
            self.contacts(project, 'reset', 'hand-floor-guard')
            self.assertEqual(read_contact_edits(project, 'initial', receipt)[1], {'knee_0': [(1, 4)], 'stay_in_place': [(3, 8)]})
            self.contacts(project, 'set', 'hand-floor-guard', '[]')
            self.assertEqual(read_contact_edits(project, 'initial', receipt)[1]['hand_floor_guard'], [])
            shape = (r'^Frame ranges for stay-in-place must be pairs of whole numbers \[start, end\], with start before '
                     r'end \(the first frame is 0; the end frame is not included\)\.$')
            for text in ('[[1.5, 3]]', '[[3.0, 5]]', '[[5, 3]]', '[[10, 10]]', '[[-5, 10]]', '[[1, 2, 3]]', '[1, 2]',
                         '[[[0, 5]], [[0, 6]]]', '{"a": 1}', '[[true, 3]]'):
                with self.subTest(text=text), self.assertRaisesRegex(ValueError, shape):
                    self.contacts(project, 'set', 'stay-in-place', text)
            with self.assertRaisesRegex(ValueError, r'^Frame ranges for hand-floor-guard must stay within the clip: '
                                                    r'it has 40 frames, so an end can be at most 40\.$'):
                self.contacts(project, 'set', 'hand-floor-guard', '[[30, 41]]')
            with self.assertRaisesRegex(ValueError, r'^The file for stay-in-place is not JSON\. '):
                self.contacts(project, 'set', 'stay-in-place', 'hello')
            self.assertEqual(read_contact_edits(project, 'initial', receipt)[1],
                             {'knee_0': [(1, 4)], 'stay_in_place': [(3, 8)], 'hand_floor_guard': []})
            listed = self.contacts(project, 'list', None)
            self.assertEqual((listed['stay_in_place'], listed['hand_floor_guard']), ([(3, 8)], []))
            self.contacts(project, 'reset', None)                              # feet and hands only, as before
            feet, body, _, _ = read_contact_edits(project, 'initial', receipt)
            self.assertEqual((feet, body['stay_in_place']), (None, [(3, 8)]))
