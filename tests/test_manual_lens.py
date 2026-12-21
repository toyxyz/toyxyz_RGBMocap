"""Per-clip intrinsics and independent 3D cameras. Run Qt tests with QT_QPA_PLATFORM=offscreen."""
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from mocap.manual_lens import ENV, calibrated, configure, matrix


LENS = dict(width=1920, height=1080, f=1200, cx=921, cy=550)
K = np.array([[1200, 0, 921], [0, 1200, 550], [0, 0, 1]], np.float32)


class LensTests(unittest.TestCase):
    def test_auto_manual_scale_and_reset(self):
        for model in ('gvhmr', 'flowhmr', 'exmr'):
            state = dict(width=960, height=540)
            with patch.dict(os.environ, {ENV: json.dumps(LENS)}):
                configure(state, model)
                np.testing.assert_array_equal(calibrated(state), np.diag([.5, .5, 1]) @ K)
                os.environ[ENV] = 'null'
                configure(state, model)
                self.assertNotIn('manual_lens', state)
                self.assertIsNone(calibrated(state))

    def test_invalid_inputs(self):
        for bad in [dict(f=0), dict(cx=-1), dict(cy=float('nan')), dict(height=800)]:
            with self.assertRaises(ValueError):
                matrix({**LENS, **bad}, 1920, 1080)

    def test_flow_camera(self):
        from mocap import flow_backend
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            state = dict(frames=4, width=1920, height=1080, manual_lens=LENS,
                         flow_options={'camera_interval': -1})
            (root/'project.json').write_text(json.dumps(state), encoding='utf8')
            flow_backend.camera(root, lambda *a, **kw: None)
            with np.load(root/'flow_camera.npz') as data:
                np.testing.assert_array_equal(data['K'], np.repeat(K[None], 4, axis=0))
            state['flow_options']['camera_interval'] = 0
            np.savez(root/'flow_camera.npz', K=np.repeat(np.eye(3)[None], 4, axis=0))
            np.testing.assert_array_equal(flow_backend._moving_camera_intrinsics(root, state), K)
            del state['manual_lens']
            np.testing.assert_array_equal(flow_backend._moving_camera_intrinsics(root, state), np.eye(3))


@unittest.skipUnless(os.environ.get('QT_QPA_PLATFORM') == 'offscreen', 'Use offscreen Qt')
class WidgetTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from PySide6.QtWidgets import QApplication
        cls.app = QApplication.instance() or QApplication([])

    def test_dialog(self):
        from mocap.lens_ui import LensDialog
        dialog = LensDialog(None, (1920, 1080), LENS)
        self.assertEqual(dialog.value(), LENS)
        dialog.reset()
        self.assertIsNone(dialog.value())
        self.assertFalse(dialog.focal.isEnabled())
        from PySide6.QtWidgets import QDialogButtonBox
        ok = dialog.findChild(QDialogButtonBox).button(QDialogButtonBox.Ok)
        self.assertTrue(ok.isEnabled())
        dialog.manual.setChecked(True)
        self.assertFalse(ok.isEnabled())
        from PySide6.QtCore import Qt
        from PySide6.QtTest import QTest
        from PySide6.QtWidgets import QLabel
        dialog.show()
        self.app.processEvents()
        QTest.mouseClick(dialog.focal, Qt.LeftButton)
        QTest.keyClicks(dialog.focal, '0')
        self.assertFalse(ok.isEnabled())
        dialog.focal.selectAll()
        decimal = dialog.focal.validator().locale().decimalPoint()
        QTest.keyClicks(dialog.focal, '1234' + decimal + '5')
        self.assertTrue(ok.isEnabled())
        self.assertEqual(dialog.value()['f'], 1234.5)
        fields = (dialog.focal, dialog.cx, dialog.cy)
        units = [label for label in dialog.findChildren(QLabel) if label.text() == 'px']
        self.assertEqual(len(units), 3)
        for field, unit in zip(fields, units):
            self.assertNotIn('px', field.text())
            self.assertGreater(unit.x(), field.geometry().right())
        dialog.reset()
        self.assertEqual(dialog.focal.text(), '')
        dialog.deleteLater()

    def test_camera_button_for_each_model(self):
        from mocap.gui import MainWindow
        window = MainWindow()
        try:
            window.show()
            for key in ('gvhmr', 'flowhmr', 'exmr'):
                window.model_choice.setCurrentIndex(window.model_choice.findData(key))
                window.lens_size = (1280, 720)
                window.camera_tools.sync()
                self.app.processEvents()
                visible = [b for b in window.camera_tools.lens_buttons if b.isVisible()]
                self.assertEqual(len(visible), 1, key)
                self.assertTrue(visible[0].isEnabled())
                window.lens_size = None
                window.camera_tools.sync()
                self.assertFalse(visible[0].isEnabled())
        finally:
            window.close()
            self.app.processEvents()

    def test_split(self):
        from PySide6.QtWidgets import QComboBox, QHBoxLayout, QStackedWidget, QWidget
        from mocap.split_view import MotionView, Viewports
        stack, left, header = QStackedWidget(), MotionView(), QHBoxLayout()
        stack.addWidget(left)
        views = Viewports(stack, left)
        bar = QWidget()
        bar.setLayout(header)
        choice = QComboBox()
        header.addWidget(choice)
        views.add_controls(header, choice)
        views.resize(1000, 480)
        views.show()
        for _ in range(2):
            views.toggle.click()
            self.app.processEvents()
            right = views.secondary
            self.assertIsNotNone(right)
            left.set_view('Back')
            views.direction.setCurrentText('Top')
            left.index = 3
            left.update()
            self.app.processEvents()
            self.assertEqual(right.index, 3)
            self.assertEqual((left.view_name, right.view_name), ('Back', 'Top'))
            self.assertIsNot(left.pan, right.pan)
            views.toggle.click()
            self.assertIsNone(views.secondary)
            self.assertIsNone(left.companion)
        views.close()
        views.deleteLater()
