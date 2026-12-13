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

        timeline.set_correction_tracks((True, True, False, True) + (False,) * 12)
        self.assertFalse(timeline._row_shown(2))
        self.assertEqual(timeline._row_y(3), timeline._row_y(1) + timeline.TRACK_HEIGHT)
        self.choose_contact_menu(timeline, QPoint(8, timeline.contact_summary_y() + 8))

    def test_full_contact_edits_target_one_body_region_or_the_object_interval(self):
        timeline = TimelineSlider()
        self.addCleanup(timeline.close)
        timeline.resize(900, 310)
        timeline.setRange(0, 99)
        timeline.set_correction_tracks((True,) * 16)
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
        timeline.set_correction_tracks((True,) * 16)
        timeline.contacts_toggle.setChecked(True)
        timeline.set_object_contact_bounds((10, 50))
        timeline.set_correction_tracks((True,) * 16, visible=False)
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
        self.assertEqual(timeline.active_object_contacts(46), (False, False, True, False))
        foot = timeline._row_y(1) + 8  # object foot lanes are editable too
        for frame in (12,):
            QTest.mouseDClick(timeline, Qt.LeftButton, pos=QPoint(round(timeline.frame_x(frame)), foot))
        self.assertEqual(timeline.contacts[1], [(12, 21)])
        self.assertEqual(timeline.active_object_contacts(20), (False, True, False, False))
        QTest.keyClick(timeline, Qt.Key_Z, Qt.ControlModifier)
        self.assertEqual(timeline.contacts[1], [])
        self.assertEqual(timeline.active_hand_contacts(46), (False, False))
        QTest.keyClick(timeline, Qt.Key_Delete)
        self.assertEqual(timeline.contacts[2], [])
        QTest.keyClick(timeline, Qt.Key_Z, Qt.ControlModifier)
        self.assertEqual(timeline.contacts[2], [(44, 50)])
        QTest.keyClick(timeline, Qt.Key_Y, Qt.ControlModifier)
        self.assertEqual(timeline.contacts[2], [])
        self.assertEqual(timeline.contacts[3], [(22, 27)])
        timeline.set_object_contact_bounds(None)
        self.assertFalse(timeline.contacts_toggle.isVisible())
        timeline.set_correction_tracks((True,) * 16)
        self.assertTrue(timeline.contacts_toggle.isVisible())
        self.assertTrue(timeline.contacts_toggle.isChecked())

    def test_fixed_limb_tracks_and_collapsible_body_tracks_edit_independently(self):
        timeline = TimelineSlider()
        self.addCleanup(timeline.close)
        timeline.resize(900, timeline.minimumHeight())
        timeline.setRange(0, 99)
        timeline.set_correction_tracks((True,) * 16)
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
        window.motion_correction.setChecked(True)
        window.body_contact.setChecked(True)
        APP.processEvents()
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
            feet, body, _, _ = read_contact_edits(project, 'initial', receipt)
            self.assertEqual(feet, [[(0, 5)], [], None, None])                 # the feet and hands stay as saved
            self.assertEqual(body, {'knee_0': [(1, 4)], 'stay_in_place': [(3, 8)]})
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
            with self.assertRaisesRegex(ValueError, r'^Use two or four arrays of zero-based \[start,end\) ranges\. For the '
                                                    r'frames of a correction option, add --track stay-in-place or '
                                                    r'--track hand-floor-guard\.$'):
                self.contacts(project, 'set', None, '[[3, 8]]')
            with self.assertRaisesRegex(ValueError, r'^Use two or four arrays of zero-based \[start,end\) ranges\.$'):
                self.contacts(project, 'set', None, '[1, 2]')                  # upstream's words alone otherwise
            listed = self.contacts(project, 'list', None)
            self.assertEqual((listed['stay_in_place'], listed['hand_floor_guard']), ([(3, 8)], []))
            self.contacts(project, 'reset', None)                              # feet and hands only, as before
            feet, body, _, _ = read_contact_edits(project, 'initial', receipt)
            self.assertEqual((feet, body['stay_in_place']), (None, [(3, 8)]))


class OptionsGroupTests(unittest.TestCase):
    """The timeline's Options group above Body: one row per entry of option_tracks.OPTION_TRACKS."""

    def menu_words(self, timeline, point, press=None):
        """The words of the menu a right-click at ``point`` opens; a submenu as (its title, its words). ``press``: the
        words of an action to choose from it."""
        words = []

        def read():
            popup = QApplication.activePopupWidget()
            if isinstance(popup, QMenu):
                for action in popup.actions():
                    if action.menu() is not None:
                        words.append((action.text(), [item.text() for item in action.menu().actions() if item.text()]))
                    elif action.text():
                        words.append(action.text())
                chosen = [action for action in popup.actions() if press is not None and action.text() == press]
                popup.close()
                for action in chosen:
                    action.trigger()

        QTimer.singleShot(0, read)
        APP.sendEvent(timeline, QContextMenuEvent(QContextMenuEvent.Mouse, point, timeline.mapToGlobal(point)))
        APP.processEvents()
        return words

    def option_timeline(self, enabled_options=(True, True)):
        from mocap.footlock_editor import CONTACT_LABELS, OPTION_ROW
        timeline = TimelineSlider()
        self.addCleanup(timeline.close)
        timeline.resize(900, timeline.minimumHeight())
        timeline.setRange(0, 99)
        timeline.set_correction_tracks((True,) * 16 + enabled_options)
        tracks = [[] for _ in CONTACT_LABELS]
        tracks[OPTION_ROW] = tracks[OPTION_ROW + 1] = [(0, 100)]
        timeline.set_contacts(tracks, tracks, editable=True)
        timeline.show()
        APP.processEvents()
        return timeline

    def test_options_group_sits_above_body_and_holds_its_rows_in_order(self):
        from PySide6.QtCore import QPointF
        from mocap.footlock_editor import CONTACT_LABELS, FIXED_CONTACT_ROWS, OPTION_ROW, OPTIONS_TIP
        from mocap.option_tracks import OPTION_TRACKS
        self.assertEqual(CONTACT_LABELS[OPTION_ROW:], ('Stay in Place', 'Hand Floor Guard'))
        self.assertEqual(CONTACT_LABELS[OPTION_ROW:], tuple(track.label for track in OPTION_TRACKS))
        timeline = self.option_timeline()
        track = timeline.TRACK_HEIGHT
        fixed_bottom = timeline._row_y(FIXED_CONTACT_ROWS - 1) + track
        # Closed (the default): one Options row, then Body right under it.
        self.assertFalse(timeline.options_toggle.isChecked())
        self.assertEqual(timeline.options_summary_y(), fixed_bottom)
        self.assertEqual(timeline.contact_summary_y(), timeline.options_summary_y() + track)
        self.assertEqual(timeline.options_toggle.geometry().top(), timeline.options_summary_y())
        # Opened: Stay in Place, then Hand Floor Guard, then Body.
        QTest.mouseClick(timeline.options_toggle, Qt.LeftButton)
        APP.processEvents()
        self.assertEqual(timeline.options_toggle.arrowType(), Qt.DownArrow)
        self.assertEqual(timeline._row_y(OPTION_ROW), timeline.options_summary_y() + track)
        self.assertEqual(timeline._row_y(OPTION_ROW + 1), timeline._row_y(OPTION_ROW) + track)
        self.assertEqual(timeline.contact_summary_y(), timeline._row_y(OPTION_ROW + 1) + track)
        self.assertEqual(timeline.contacts_toggle.geometry().top(), timeline.contact_summary_y())
        self.assertFalse(timeline.contacts_toggle.isChecked())                   # Body stays as it was
        self.assertEqual(timeline._summary_intervals()[0], [])                   # options stay out of Body's summary
        label = lambda row: QPointF(8, timeline._row_y(row) + 8)                # on a row's name
        self.assertEqual(timeline.contact_tooltip(label(OPTION_ROW)), OPTION_TRACKS[0].tip)
        self.assertEqual(timeline.contact_tooltip(label(OPTION_ROW + 1)), OPTION_TRACKS[1].tip)
        self.assertEqual(timeline.contact_tooltip(QPointF(8, timeline.options_summary_y() + 8)), OPTIONS_TIP)
        self.assertEqual(timeline.contact_tooltip(label(0)), '')                 # other rows keep no tooltip
        # Their menus: the app's words, with Range for a contact and the whole clip for automatic timing; no Reset All
        # Locks to Automatic, which leaves the option rows as they are.
        row_y = timeline._row_y(OPTION_ROW) + 8
        self.assertEqual(self.menu_words(timeline, QPoint(round(timeline.frame_x(50)), row_y)),
                         ['Add Range Here', 'Delete Selected Range', 'Undo', 'Redo', 'Reset This Track to Whole Clip'])
        self.assertEqual(self.menu_words(timeline, QPoint(8, row_y)),
                         ['Apply Range to Entire Track', 'Clear Entire Track', 'Undo', 'Redo'])
        self.assertEqual(self.menu_words(timeline, QPoint(8, timeline.options_summary_y() + 8)),   # enabled rows only
                         [('Stay in Place', ['Apply Range to Entire Track', 'Clear Entire Track']),
                          ('Hand Floor Guard', ['Apply Range to Entire Track', 'Clear Entire Track']), 'Undo', 'Redo'])
        timeline._set_full_contact_track(OPTION_ROW, False)                      # Clear Entire Track: Off
        self.assertEqual(timeline.overrides[OPTION_ROW], [])
        self.menu_words(timeline, QPoint(round(timeline.frame_x(50)), row_y), press='Reset This Track to Whole Clip')
        self.assertIsNone(timeline.overrides[OPTION_ROW])                      # no track: the whole clip
        self.assertEqual(timeline.contacts[OPTION_ROW], [(0, 100)])
        timeline._set_full_contact_track(OPTION_ROW, True)                       # Apply Range to Entire Track
        self.assertEqual(timeline.overrides[OPTION_ROW], [(0, 100)])
        # A drag, Delete, Ctrl+Z and Ctrl+Y on an option row.
        QTest.mousePress(timeline, Qt.LeftButton, pos=QPoint(round(timeline.frame_x(0)), row_y))
        QTest.mouseMove(timeline, QPoint(round(timeline.frame_x(30)), row_y))
        QTest.mouseRelease(timeline, Qt.LeftButton, pos=QPoint(round(timeline.frame_x(30)), row_y))
        self.assertEqual(timeline.overrides[OPTION_ROW], [(30, 100)])
        QTest.keyClick(timeline, Qt.Key_Delete)
        self.assertEqual(timeline.overrides[OPTION_ROW], [])
        QTest.keyClick(timeline, Qt.Key_Z, Qt.ControlModifier)
        self.assertEqual(timeline.overrides[OPTION_ROW], [(30, 100)])
        QTest.keyClick(timeline, Qt.Key_Y, Qt.ControlModifier)
        self.assertEqual(timeline.overrides[OPTION_ROW], [])
        QTest.keyClick(timeline, Qt.Key_Z, Qt.ControlModifier)
        # Closing the group drops its selection, so Delete cannot reach a row out of sight.
        QTest.mousePress(timeline, Qt.LeftButton, pos=QPoint(round(timeline.frame_x(60)), row_y))
        QTest.mouseRelease(timeline, Qt.LeftButton, pos=QPoint(round(timeline.frame_x(60)), row_y))
        self.assertEqual(timeline._selected_contact, (OPTION_ROW, 0))
        QTest.mouseClick(timeline.options_toggle, Qt.LeftButton)
        self.assertIsNone(timeline._selected_contact)
        self.assertEqual(timeline.contact_summary_y(), timeline.options_summary_y() + track)
        # Object contacts use their own rows.
        timeline.set_object_contact_bounds((0, 50))
        self.assertFalse(timeline.options_toggle.isVisible())
        self.assertEqual(timeline.contact_summary_y(), timeline.options_summary_y())

    def test_hides_disabled_rows_and_preserves_saved_ranges(self):
        from mocap.footlock_editor import OPTION_ROW
        from mocap.option_tracks import OPTION_TRACKS

        timeline = self.option_timeline()
        timeline.options_toggle.setChecked(True)
        track = timeline.TRACK_HEIGHT
        both_height = timeline.minimumHeight()
        timeline._set_full_contact_track(OPTION_ROW + 1, False)
        enabled = (True, True, False, False) + (False,) * 12 + (False, True)
        timeline.set_correction_tracks(enabled)

        self.assertEqual(timeline._fixed_rows(), (0, 1))
        self.assertEqual(timeline._option_rows(), (OPTION_ROW + 1,))
        self.assertFalse(timeline._row_shown(OPTION_ROW))
        self.assertFalse(timeline.contacts_toggle.isVisible())
        self.assertEqual(timeline._row_y(OPTION_ROW + 1), timeline.options_detail_y())
        self.assertLess(timeline.minimumHeight(), both_height)
        self.assertEqual(self.menu_words(timeline, QPoint(8, timeline.options_summary_y() + 8)),
                         [('Hand Floor Guard', ['Apply Range to Entire Track', 'Clear Entire Track']), 'Undo', 'Redo'])
        y = timeline._row_y(OPTION_ROW + 1) + track // 2
        self.assertEqual(timeline.contact_tooltip(QPoint(8, y)), OPTION_TRACKS[1].tip)
        self.menu_words(timeline, QPoint(8, y), press='Apply Range to Entire Track')
        self.assertEqual(timeline.overrides[OPTION_ROW + 1], [(0, 100)])
        self.assertIsNone(timeline.overrides[OPTION_ROW])

        timeline.set_correction_tracks(enabled, visible=False)
        self.assertFalse(timeline.options_toggle.isVisible())
        self.assertEqual(timeline.minimumHeight(), timeline._fixed_contact_y())
        timeline.set_correction_tracks(enabled)
        self.assertTrue(timeline.options_toggle.isVisible())
        self.assertEqual(timeline.contacts[OPTION_ROW + 1], [(0, 100)])
        self.assertIsNone(timeline.overrides[OPTION_ROW])

    def test_correction_option_bars_have_distinct_colors(self):
        from mocap.footlock_editor import BODY_COLORS, CONTACT_COLORS, OPTION_ROW
        from mocap.option_tracks import OPTION_TRACKS
        from unittest.mock import patch

        timeline = self.option_timeline()
        timeline.options_toggle.setChecked(True)
        with patch.object(timeline, '_paint_intervals', wraps=timeline._paint_intervals) as paint:
            timeline._cache_key = None
            timeline.grab()
        colors = [call.args[2] for call in paint.call_args_list if len(call.args) == 7 and call.args[6] >= OPTION_ROW]
        self.assertEqual(colors, [track.color for track in OPTION_TRACKS])
        self.assertEqual(len(set(colors)), 2)
        self.assertFalse(set(colors) & set((*BODY_COLORS, *CONTACT_COLORS, '#6289ad', '#6aa186')))

    def test_options_open_by_themselves_with_a_project_where_an_option_is_on(self):
        from unittest import mock
        from mocap import paths
        from mocap.gui import MainWindow
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        root = Path(folder.name).resolve()
        home = mock.patch.object(paths, 'HOME', root)                       # settings and recent list: here
        home.start()
        self.addCleanup(home.stop)
        window = MainWindow()

        def close():
            window.close()
            window.deleteLater()
            APP.processEvents()
        self.addCleanup(close)
        for name, correction, opened in (('stay in place', {'stay_in_place': True}, True), ('nothing', {}, False),
                                         ('guard', {'body_contact': True, 'hand_floor_guard': True}, True),
                                         ('guard without Body', {'hand_floor_guard': True}, False)):
            project = root / name
            project.mkdir()
            manifest = dict(source={'path': str(root / 'missing clip.mp4')}, fps=30.0, frames=150, start=0.0, end=5.0,
                            width=640, height=480, pipeline={'model': 'exmr'}, correction=correction)
            (project / 'project.json').write_text(json.dumps(manifest), encoding='utf-8')
            with self.subTest(name):
                self.assertTrue(window.load_project(project))
                self.assertEqual(window.slider.options_toggle.isChecked(), opened)

    def test_body_rows_are_exactly_upstreams(self):
        from mocap.footlock_editor import CONTACT_LABELS, FIXED_CONTACT_ROWS, OPTION_ROW
        body = ('L knee', 'R knee', 'L shin', 'R shin', 'L thigh / seat', 'R thigh / seat',
                'L elbow', 'R elbow', 'L shoulder', 'R shoulder', 'Pelvis', 'Head')
        self.assertEqual(CONTACT_LABELS[FIXED_CONTACT_ROWS:OPTION_ROW], body)
        timeline = self.option_timeline(enabled_options=(True, True))
        tracks = [list(track) for track in timeline.contacts]
        tracks[FIXED_CONTACT_ROWS + 3], tracks[OPTION_ROW - 1] = [(5, 9)], [(20, 30)]
        timeline.set_contacts(tracks, tracks, editable=True, token=object())
        self.assertEqual(timeline._summary_intervals()[0], [(5, 9), (20, 30)])   # the 12 body rows only
        # The Body name offers the 12 regions, never an option row.
        self.assertEqual(self.menu_words(timeline, QPoint(8, timeline.contact_summary_y() + 8)),
                         [*((label, ['Apply Contact to Entire Track', 'Clear Entire Track']) for label in body),
                          'Undo', 'Redo', 'Reset All Locks to Automatic'])
        for options_open in (False, True):
            timeline.options_toggle.setChecked(options_open)
            timeline.contacts_toggle.setChecked(True)
            timeline.resize(900, timeline.contact_detail_y() + 5 * timeline.TRACK_HEIGHT)
            APP.processEvents()
            detail, track = timeline.contact_detail_y(), timeline.TRACK_HEIGHT
            self.assertEqual([timeline._row_y(row) for row in range(FIXED_CONTACT_ROWS, OPTION_ROW)],
                             [detail + index * track for index in range(len(body))])
            self.assertEqual(timeline.contact_scroll.maximum(), len(body) * track - (timeline.height() - detail))
            self.assertEqual(timeline.minimumHeight(), detail + 2 * track)
            timeline.contact_scroll.setValue(timeline.contact_scroll.maximum())   # Head is the last row
            self.assertEqual(timeline._row_y(OPTION_ROW - 1) + track, timeline.height())
            timeline.contact_scroll.setValue(0)
            self.assertEqual(self.menu_words(timeline, QPoint(round(timeline.frame_x(50)), detail + 8)),
                             ['Add Contact Here', 'Delete Selected Lock', 'Undo', 'Redo',
                              'Reset This Track to Automatic', 'Reset All Locks to Automatic'])
            self.assertEqual(self.menu_words(timeline, QPoint(8, detail + 8)),
                             ['Apply Contact to Entire Track', 'Clear Entire Track', 'Undo', 'Redo',
                              'Reset This Track to Automatic', 'Reset All Locks to Automatic'])
            timeline.contacts_toggle.setChecked(False)
            self.assertEqual(timeline.minimumHeight(), timeline.contact_detail_y())

    def test_one_more_entry_in_the_list_is_one_more_row(self):
        """A stand-in third option, added to option_tracks.OPTION_TRACKS only, gets its row, storage and command."""
        import subprocess
        import sys
        payload = r'''
import json, os, sys, tempfile
from pathlib import Path
sys.path[:0] = json.loads(sys.argv[1])
os.environ['QT_QPA_PLATFORM'] = 'offscreen'
import mocap.option_tracks as option_tracks
option_tracks.OPTION_TRACKS = (*option_tracks.OPTION_TRACKS, option_tracks.OptionTrack(
    'knee_pin', 'knee-pin', 'Knee Pin', (('body_contact', True),), 'Frames Knee Pin works on.'))
from types import SimpleNamespace
from PySide6.QtCore import QPoint, QPointF, Qt
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication
app = QApplication([])
from mocap.cli import parser
from mocap.foot_contacts import TRACK_KEYS, read_contact_edits, save_edit, timeline_timing
from mocap.footlock_editor import CONTACT_LABELS, OPTION_ROW
from mocap.gui import MainWindow
from mocap.timeline_editor import TimelineSlider
out = dict(labels=CONTACT_LABELS[OPTION_ROW:], keys=TRACK_KEYS[-3:])
timeline = TimelineSlider(); timeline.resize(900, 300); timeline.setRange(0, 99)
timeline.set_correction_tracks((True,) * len(CONTACT_LABELS))
tracks = [[] for _ in CONTACT_LABELS]
timeline.set_contacts(tracks, tracks, editable=True); timeline.show(); app.processEvents()
timeline.options_toggle.setChecked(True); timeline.resize(900, timeline.minimumHeight()); app.processEvents()
out['row_below_options'] = timeline._row_y(OPTION_ROW + 2) == timeline.options_summary_y() + 3 * timeline.TRACK_HEIGHT
out['body_below_it'] = timeline.contact_summary_y() == timeline._row_y(OPTION_ROW + 2) + timeline.TRACK_HEIGHT
y = timeline._row_y(OPTION_ROW + 2) + 8
QTest.mousePress(timeline, Qt.LeftButton, pos=QPoint(round(timeline.frame_x(10)), y))
QTest.mouseMove(timeline, QPoint(round(timeline.frame_x(20)), y))
QTest.mouseRelease(timeline, Qt.LeftButton, pos=QPoint(round(timeline.frame_x(20)), y))
out['dragged'] = timeline.overrides[OPTION_ROW + 2]
out['tip'] = timeline.contact_tooltip(QPointF(8, y))
with tempfile.TemporaryDirectory() as directory:
    context = dict(frames=100, fps=30, sources={})
    record = save_edit(Path(directory), 'initial', None, context, body={'knee_pin': [(10, 21)]})
    out['stored'] = json.loads((Path(directory) / record['file']).read_text(encoding='utf-8'))['options']
    feet, body, revision, _ = read_contact_edits(Path(directory), 'initial', context)
    out['read'] = body
    out['timing'] = timeline_timing({}, 100, [[]] * 4, [[]] * 4, feet, body, revision, revision)['ranges'][OPTION_ROW:]
out['enabled'] = MainWindow.option_rows_enabled(SimpleNamespace(selected_correction_options=lambda: dict(
    stay_in_place=True, foot_lock=True, hand_floor_guard=False, knee_pin=True, body_contact=True, mode='flat')))
requests = []
window = SimpleNamespace(project=Path('p').resolve(), busy=False, contact_saving=False, active_result='corrected_initial',
    status=SimpleNamespace(setText=lambda text: None), stop_playback=lambda: None, update_readiness=lambda: None,
    contact_writer=SimpleNamespace(request=lambda *args, body: requests.append(body) or 1),
    contact_tracks={'initial': dict(ranges=[[]] * len(CONTACT_LABELS), automatic=[[]] * len(CONTACT_LABELS),
                                    overrides=[None] * len(CONTACT_LABELS), context={})})
MainWindow.save_foot_contacts(window, [None] * (OPTION_ROW + 2) + [[(10, 21)]])
out['window_saves'] = requests
out['saving_words'] = window.contact_save_words[0]
out['command'] = parser().parse_args(['contacts', 'set', 'p', 'r.json', '--track', 'knee-pin']).track
print(json.dumps(out))
'''
        root = Path(__file__).resolve().parents[1]
        run = subprocess.run([sys.executable, '-I', '-X', 'utf8', '-B', '-c', payload, json.dumps(sys.path)],
                             cwd=root, capture_output=True, text=True, timeout=120)
        self.assertEqual(run.returncode, 0, run.stderr[-2000:])
        out = json.loads(run.stdout.strip().splitlines()[-1])
        self.assertEqual(out['labels'], ['Stay in Place', 'Hand Floor Guard', 'Knee Pin'])
        self.assertEqual(out['keys'], ['stay_in_place', 'hand_floor_guard', 'knee_pin'])
        self.assertTrue(out['row_below_options'])
        self.assertTrue(out['body_below_it'])
        self.assertEqual(out['dragged'], [[10, 21]])
        self.assertEqual(out['tip'], 'Frames Knee Pin works on.')
        self.assertEqual(out['stored'], {'knee_pin': [[10, 21]]})
        self.assertEqual(out['read'], {'knee_pin': [[10, 21]]})
        self.assertEqual(out['timing'], [[[0, 100]], [[0, 100]], [[10, 21]]])
        self.assertEqual(out['enabled'], [True, False, True])
        self.assertEqual(out['window_saves'], [{'knee_pin': [[10, 21]]}])
        self.assertEqual(out['saving_words'], 'Saving the frame range...')
        self.assertEqual(out['command'], 'knee-pin')

    def test_window_enables_each_row_with_what_its_option_needs(self):
        from types import SimpleNamespace
        from mocap.correction_settings import correction_options
        from mocap.gui import MainWindow
        enabled = lambda **options: MainWindow.option_rows_enabled(
            SimpleNamespace(selected_correction_options=lambda: correction_options(options)))
        self.assertEqual(enabled(), (False, False))
        self.assertEqual(enabled(stay_in_place=True), (True, False))                   # Foot is on by default
        self.assertEqual(enabled(stay_in_place=True, foot_lock=False), (False, False))
        self.assertEqual(enabled(hand_floor_guard=True), (False, False))               # needs Body
        self.assertEqual(enabled(hand_floor_guard=True, body_contact=True), (False, True))
        self.assertEqual(enabled(hand_floor_guard=True, body_contact=True, mode='multi_level'), (False, False))

    def test_window_saves_the_option_rows_and_names_a_frame_range(self):
        from types import SimpleNamespace
        from unittest import mock
        from mocap.foot_contacts import BODY_KEYS
        from mocap.footlock_editor import CONTACT_LABELS, FIXED_CONTACT_ROWS, OPTION_ROW
        from mocap.gui import MainWindow
        requests = []
        window = SimpleNamespace(
            project=Path('project').resolve(), busy=False, active_result='corrected_initial', status=mock.Mock(),
            contact_writer=SimpleNamespace(request=lambda *args, body: requests.append(body) or len(requests)),
            stop_playback=lambda: None, update_readiness=lambda: None, update_foot_contacts=lambda: None,
            scene_cache={}, preview_data=None)
        empty = [None] * len(CONTACT_LABELS)
        saved = {'project': str(window.project), 'base': 'initial', 'state': {'revision': 'r'}}
        option_rows = list(empty)
        option_rows[OPTION_ROW], option_rows[OPTION_ROW + 1] = [(3, 9)], []
        body_row = list(empty)
        body_row[FIXED_CONTACT_ROWS + 1] = [(3, 9)]
        for overrides, saving, done in ((option_rows, 'Saving the frame range...', 'Frame range saved.'),
                                        (body_row, 'Saving contact-lock timing...', 'Contact-lock timing saved.')):
            window.contact_saving = False
            window.contact_tracks = {'initial': dict(ranges=[[]] * len(empty), automatic=[[]] * len(empty),
                                                     overrides=empty, context={})}
            MainWindow.save_foot_contacts(window, overrides)
            window.status.setText.assert_called_with(saving)
            window.contact_save_token = len(requests)
            MainWindow.foot_contacts_saved(window, len(requests), saved)
            window.status.setText.assert_called_with(done + ' Apply Correction to update the motion and FBX.')
        # Both option rows reach the contact writer (an empty row too: off on every frame), and a body row as before.
        self.assertEqual(requests, [{'stay_in_place': [(3, 9)], 'hand_floor_guard': []}, {list(BODY_KEYS)[1]: [(3, 9)]}])
        # Reset Locks: every contact track back to automatic; the option rows keep their frames, as the command line's
        # `contacts reset` does.
        window.contact_saving = False
        saved_rows = list(option_rows)
        saved_rows[0], saved_rows[FIXED_CONTACT_ROWS + 1] = [(0, 5)], [(3, 9)]
        window.contact_tracks = {'initial': dict(ranges=[[(1, 2)]] * len(empty), automatic=[[]] * len(empty),
                                                 overrides=saved_rows, context={})}
        MainWindow.save_foot_contacts(window, None)
        window.status.setText.assert_called_with('Saving contact-lock timing...')
        self.assertEqual(requests[-1], {'stay_in_place': [(3, 9)], 'hand_floor_guard': []})
        tracks = window.contact_tracks['initial']
        self.assertEqual(tracks['overrides'], [None] * OPTION_ROW + [[(3, 9)], []])
        self.assertEqual(tracks['ranges'], [[]] * OPTION_ROW + [[(1, 2)]] * 2)
