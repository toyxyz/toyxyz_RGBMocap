"""Regression for the SOMA-X button in a workspace saved with Track Face."""
import unittest
from unittest.mock import Mock, patch

try:
    from mocap.flow_soma.ui import FlowBodyWorkspace
    from mocap.face_ui import FaceWorkspace
except ModuleNotFoundError as error:
    if error.name != 'PySide6':
        raise
    raise unittest.SkipTest('Requires the GUI runtime') from error


class FaceSupportTests(unittest.TestCase):
    def test_body_switch_reuses_face_capture_without_rewriting_it(self):
        import numpy as np
        from mocap.face_surface import FaceSurface
        saved = Mock(binding_type='smplh', indices=np.array([[0, 1, 2]]), weights=np.eye(3)[:1])
        updated = ('soma', np.array([[9001, 9002, 9003]]), np.eye(3)[1:2])
        with patch('mocap.face_surface.flow_binding', return_value=updated) as bind:
            result = FaceSurface(saved, {'vertex_count': 18056}, True)
            bind.assert_called_once_with('soma_x')
            np.testing.assert_equal(result.used, updated[1][0])
            original = FaceSurface(saved, {'vertex_count': 6890}, True)
            np.testing.assert_equal(original.used, [0, 1, 2])
            self.assertEqual(saved.binding_type, 'smplh')

    def test_saved_face_preference_permits_soma_and_face(self):
        w = Mock()
        w.model_choice.currentData.return_value = 'flowhmr'
        w.flow_body.currentData.return_value = 'soma_x'
        w.flow_camera_model.currentData.return_value = 'vggt_commercial'
        w.flow_sampling.currentData.return_value = 0
        w.soma_active.return_value = True
        w.people_state = w.people_root = None
        w.fast_sam.isChecked.return_value = True
        w.flow_hamer.isChecked.return_value = False
        w.track_face.isChecked.return_value = True
        with patch('mocap.flow_soma.assets.calibration_issue', return_value=''):
            self.assertEqual(FlowBodyWorkspace.flow_limit(w), '')
            w.flow_hamer.isChecked.return_value = True
            self.assertEqual(FlowBodyWorkspace.flow_limit(w), '')
        w.people_state = None
        w.selected_face_options.return_value = {}
        from pathlib import Path
        w.face_project.return_value = Path('project')
        stage, arguments = FaceWorkspace.face_job(w)
        self.assertEqual(stage, 'face_track')
        self.assertEqual(arguments[arguments.index('--body-model')+1], 'soma_x')
        w.face_project.return_value = 'project'
        FaceWorkspace.update_face_overlay(w, refresh=True)
        self.assertIs(w.motion_view.face_archive, w.face_playback_archive.return_value)
