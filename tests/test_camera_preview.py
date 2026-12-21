"""Camera and MP4 presentation, with no inference or OpenGL context required."""
import os
from pathlib import Path
import tempfile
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
    def test_tracked_face_and_floor_use_presented_motion_frame(self):
        import numpy as np
        from mocap.face_overlay import draw_faces
        from mocap.viewport import MotionView
        view = MotionView()
        self.addCleanup(view.close)
        view.shot = SimpleNamespace(index=lambda t:2)
        view.tracking = True
        view.index,view.mesh_presented_index = 4,2
        view.show_correction_floor,view.correction_floor = True,0.
        view.joints = np.zeros((5,22,3))
        view.joints[2,0] = [3.,1.,7.]
        corners,_,_ = view.correction_floor_geometry()
        np.testing.assert_allclose(corners.mean(axis=0),[3.,0.,7.])
        view.path = Path('take')/'joints.npz'
        view.face_archive = Mock(root=view.path.parent)
        view.face_archive.resolve.return_value = (0,-1,0)
        view.face_manifests = {view.path.parent:{}}
        view.mesh_asset,view.mesh_frames = {},view.joints
        draw_faces(view,None,Mock())
        view.face_archive.resolve.assert_called_once_with(view.path.parent,2,None,{})

    def test_sport_camera_does_not_wait_for_unrelated_character_draws(self):
        job = SimpleNamespace(mannequin=None,window=SimpleNamespace(
            motion_view=SimpleNamespace(tracking=True,camera_style='Sport'),
            characters=[dict(visible=True)],character_draws=lambda:[]))
        self.assertTrue(PreviewExport.characters_ready(job))
        PreviewExport.character_failed(job,"ignored","unrelated")
        job.window.motion_view.camera_style = None
        self.assertFalse(PreviewExport.characters_ready(job))

    def camera_window(self):
        import numpy as np
        from mocap.camera_tracks import record
        from mocap.gui import MainWindow
        from mocap.shot_camera import Shot
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        root = Path(temp.name)
        w = MainWindow()
        self.addCleanup(w.close)
        w.source_offset = 1.
        w.info = dict(fps=60.,duration=3.)
        slider = w.slider
        slider.setRange(0,179)
        slider.set_media(60.)
        slider.resize(1200,300)
        top = slider._fixed_contact_y()
        cam = record('test',[[320,0,160],[0,320,90],[0,0,1]],(320,180),np.eye(4),2.,30.,'')
        shot = Shot(cam,None,root,dict(start=2.,fps=30.,frames=30),root/'shot.json',{})
        w.motion_view.scene_time = 2.
        w.camera_tools.bind_shot(shot)
        self.assertEqual(slider._fixed_contact_y(),top+slider.TRACK_HEIGHT)
        return w,shot

    def test_motion_dialog_and_camera_handles(self):
        from PySide6.QtCore import QPoint,Qt,QTimer
        from PySide6.QtTest import QTest
        from PySide6.QtWidgets import QDoubleSpinBox,QSpinBox
        w,shot = self.camera_window()
        slider = w.slider
        controls = w.shot_controls.sequence
        controls.add.click()
        controls.edit('cut',1,index=10)
        def configure():
            dialog = APP.activeModalWidget()
            try:
                dialog.findChild(QSpinBox).setValue(4)
                dialog.findChild(QDoubleSpinBox).setValue(-120)
            finally:
                dialog.accept()
        QTimer.singleShot(0,configure)
        controls.edit_motion(12)
        self.assertEqual(shot.sequence.moves,{10:(4,-120)})
        y = slider._fixed_contact_y()-slider.TRACK_HEIGHT//2
        before = slider.value(),slider.clip_in,slider.clip_out
        def drag(edge,target,cancel=False,offset=0):
            def point(i):
                return QPoint(round(slider.frame_x(60+2*i)),y)
            saved = shot.path.read_bytes()
            QTest.mousePress(slider,Qt.LeftButton,pos=point(edge+offset))
            QTest.mouseMove(slider,point(target+offset))
            current = slider.camera_track.drag
            self.assertEqual((current.edge,current.target),(edge,target))
            self.assertFalse(slider.grab().isNull())
            self.assertEqual(saved,shot.path.read_bytes())
            if cancel:
                QTest.keyClick(slider,Qt.Key_Escape)
            QTest.mouseRelease(slider,Qt.LeftButton,pos=point(target+offset))
            self.assertIsNone(slider.camera_track.drag)
        drag(10,7,True)
        self.assertEqual(shot.sequence.cuts,{0:1,10:1})
        drag(10,7)
        drag(0,2)
        drag(30,26)
        self.assertEqual(shot.sequence.moves,{7:(4,-120)})
        self.assertEqual(shot.sequence.cuts,{2:1,7:1,26:0})
        drag(7,9,offset=5)
        self.assertEqual(shot.sequence.cuts,{2:1,9:1,28:0})
        self.assertEqual(shot.sequence.moves,{9:(4,-120)})
        self.assertEqual(before,(slider.value(),slider.clip_in,slider.clip_out))
        QTest.mouseClick(slider,Qt.LeftButton,pos=QPoint(round(slider.frame_x(88)),y))
        self.assertEqual(slider.value(),88)
        shot.guide_error = 'Read only'
        QTest.mousePress(slider,Qt.LeftButton,pos=QPoint(round(slider.frame_x(78)),y))
        self.assertIsNone(slider.camera_track.drag)
        QTest.mouseRelease(slider,Qt.LeftButton,pos=QPoint(round(slider.frame_x(78)),y))

    def test_virtual_camera_toolbar_and_timeline_menu(self):
        from PySide6.QtCore import QPoint,QTimer
        from PySide6.QtGui import QContextMenuEvent
        w,shot = self.camera_window()
        slider = w.slider
        top = slider._fixed_contact_y()-slider.TRACK_HEIGHT
        style = w.shot_controls.style_choice
        self.assertEqual(style.currentText(),'Sport')
        self.assertEqual([style.itemText(i) for i in range(style.count())],['Original','Sport'])
        style.setCurrentText('Sport')
        self.assertEqual(w.motion_view.camera_style,'Sport')
        self.assertFalse(w.motion_view.tracking)
        self.assertTrue(w.motion_view.show_bones)
        self.assertFalse(shot.path.exists())
        style.setCurrentText('Original')
        self.assertFalse(w.motion_view.camera_style)
        controls = w.shot_controls.sequence
        shot.guide_error = 'Read only'
        w.shot_controls.refresh()
        self.assertTrue(style.isEnabled())
        self.assertFalse(controls.isEnabled())
        shot.guide_error = None
        w.shot_controls.refresh()
        stale = shot.sequence
        controls.add.click()
        controls.edit('remove_cut',index=0,sequence=stale)
        self.assertEqual(shot.sequence.cuts,{0:1})
        self.assertEqual(controls.camera.currentText(),'Cam 1')
        controls.mm.setValue(42.57)
        controls.set_lens.click()
        self.assertEqual(shot.sequence.lenses[0],(42.57,'Step'))
        self.assertEqual(slider.camera_track.media_frame(10,60.),80)
        self.assertFalse(slider.grab().isNull())
        point = QPoint(round(slider.frame_x(80)),top+10)
        def cut_to_video():
            menu = QApplication.activePopupWidget()
            try:
                cut = menu.actions()[0]
                submenu = cut.menu()
                submenu.actions()[0].trigger()
            finally:
                menu.close()
        QTimer.singleShot(0,cut_to_video)
        APP.sendEvent(slider,QContextMenuEvent(QContextMenuEvent.Mouse,point,slider.mapToGlobal(point)))
        self.assertEqual(shot.sequence.cuts,{0:1,10:0})
        self.assertEqual(slider.value(),80)
        w.video_view.frame_presented.emit(80)
        self.assertEqual(controls.camera.currentText(),'Video')
        self.assertEqual(controls.mm.value(),36)
        w.camera_tools.bind_shot(None)
        self.assertIsNone(slider.camera_track)
        self.assertEqual(slider._fixed_contact_y(),top)

    def test_destination_created_while_waiting_for_first_frame_is_preserved(self):
        from mocap.gui import MainWindow
        w = MainWindow()
        self.addCleanup(w.close)
        w.info = dict(fps=30.,frames=1,duration=1/30)
        w.video_view.frame = image('red')
        with tempfile.TemporaryDirectory() as root:
            path = Path(root)/'preview.mp4'
            with patch.object(PreviewExport,'audio_source',return_value=(None,0.)):
                job = PreviewExport(w,path,viewport_only=True)
            path.write_bytes(b'new file')
            with patch.object(job,'capture_viewport',return_value=image('blue')), \
                    patch.object(job,'cancel'),patch('mocap.preview_export.PreviewEncoder.start') as start:
                job.check()
            start.assert_not_called()
            self.assertIn('destination changed',job.error)
            self.assertEqual(path.read_bytes(),b'new file')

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
