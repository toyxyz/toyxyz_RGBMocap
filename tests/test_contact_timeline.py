"""Regression tests for the contact timeline and sparse manual timing."""
import json
import os
from pathlib import Path
import tempfile
import unittest

os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')
from PySide6.QtCore import QPoint, Qt
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication

from mocap.foot_contacts import read_contact_edits, save_edit, timeline_timing
from mocap.timeline_editor import TimelineSlider


APP = QApplication.instance() or QApplication([])


class ContactTimelineTests(unittest.TestCase):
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
