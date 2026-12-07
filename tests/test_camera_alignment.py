import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from mocap.camera_alignment import (
    FILENAME, SCENE_FILENAME, SOURCE, read, read_scene, save, save_scene, scene_source,
)
from mocap.camera_tracks import load
from mocap.people_store import media_receipt, save_people
from mocap.scene_camera import VERSION, camera_sources
from mocap.scene_export import context
from mocap.scene_floor import binding, current_resolution, read_config, resolve, save_config
from mocap.result_artifacts import file_stat
from mocap.storage import atomic_json


class CameraAlignmentTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.project = Path(directory.name)
        atomic_json(self.project / 'project.json', {'pipeline': {'model': 'exmr'}})
        self.source = self.project / SOURCE
        self.source.write_bytes(b'original motion')
        self.stamp = file_stat(self.source)
        self.transform = np.array([[1., 0., 0., 0.],
                                   [0., 0., -1., .12],
                                   [0., 1., 0., .3],
                                   [0., 0., 0., 1.]])

    def test_apply_and_reset_are_opt_in_and_preserve_inference(self):
        self.assertIsNone(read(self.project))
        self.assertFalse((self.project / FILENAME).exists())
        self.assertFalse(save(self.project, np.eye(4), self.stamp, None))
        self.assertFalse((self.project / FILENAME).exists())
        self.assertTrue(save(self.project, self.transform, self.stamp, None))
        self.assertEqual(read(self.project), self.transform.tolist())
        self.assertTrue(save(self.project, np.eye(4), self.stamp, self.transform.tolist()))
        self.assertIsNone(read(self.project))
        self.assertEqual(self.source.read_bytes(), b'original motion')

    def test_new_reconstruction_ignores_previous_adjustment(self):
        save(self.project, self.transform, self.stamp, None)
        self.source.write_bytes(b'reconstructed motion')
        self.assertIsNone(read(self.project))
        with self.assertRaisesRegex(ValueError, 'changed'):
            save(self.project, self.transform, self.stamp, None)

    def test_stale_edit_cannot_replace_a_more_recent_adjustment(self):
        save(self.project, self.transform, self.stamp, None)
        with self.assertRaisesRegex(ValueError, 'changed'):
            save(self.project, np.eye(4), self.stamp, None)
        self.assertEqual(read(self.project), self.transform.tolist())

    def test_flowhmr_single_person_can_save_adjustment(self):
        atomic_json(self.project / 'project.json', {'pipeline': {'model': 'flowhmr'}})
        self.assertTrue(save(self.project, self.transform, self.stamp, None))
        self.assertEqual(read(self.project), self.transform.tolist())

    def test_unsupported_take_and_scaling_are_rejected(self):
        with self.assertRaisesRegex(ValueError, 'rigid'):
            save(self.project, np.diag([2., 1., 1., 1.]), self.stamp, None)
        atomic_json(self.project / 'project.json', {'pipeline': {'model': 'exmr'}, 'people_root': '../..'})
        with self.assertRaisesRegex(ValueError, 'single-person'):
            save(self.project, self.transform, self.stamp, None)
        self.assertFalse((self.project / FILENAME).exists())


class SharedCameraAlignmentTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name).resolve()
        # This fixture tests the scene transforms without installed model assets.
        for name in ('mocap.paths.MODELS', 'mocap.models.MODELS'):  # models.py copies it on import
            models = patch(name, self.root / 'empty-models')
            models.start()
            self.addCleanup(models.stop)
        state = dict(pipeline={'model': 'gvhmr'}, width=720, height=1280, start=0., fps=30.)
        atomic_json(self.root / 'project.json', state)
        (self.root / 'input.mp4').write_bytes(b'camera source')
        people = []
        self.actors = []
        self.world_to_camera = np.diag([-1., -1., 1., 1.])
        angle = .233
        self.world_to_camera[:2, :2] = [[-np.cos(angle), np.sin(angle)], [-np.sin(angle), -np.cos(angle)]]
        self.world_to_camera[:3, 3] = [.134, 1.123, 3.52]
        self.K = [[730., 0., 360.], [0., 730., 640.], [0., 0., 1.]]
        for ident, x in ((1, .0), (2, .6)):
            name = f'take-{ident}'
            take = self.root / name
            atomic_json(take / 'project.json', dict(state, people_root='..'))
            (take / SOURCE).write_bytes(b'original motion')
            people.append(dict(id=ident, color='#aaaaaa', checked=ident == 1,
                               preview=name+'/thumb.png', takes=[{'project': name}]))
            camera = self.world_to_camera.copy()
            camera[0, 3] += x
            atomic_json(take / 'scene_camera.json', dict(version=VERSION, source_model='gvhmr', model=None,
                        sources=camera_sources(take), world_to_camera=camera.tolist(), K=self.K))
            self.actors.append(take)
        input_stamp = media_receipt(self.root)
        save_people(self.root, dict(version=1, input=input_stamp, people=people))
        self.reference = dict(version=VERSION, input=input_stamp, anchor='take-1',
                              sources=camera_sources(self.actors[0]), K=self.K, floor=0.,
                              world_to_camera=self.world_to_camera.tolist())
        atomic_json(self.root / 'people_scene.json', self.reference)
        self.source = scene_source(self.root, self.reference)
        self.alignment = np.array([[1., 0., 0., -.3], [0., 0., -1., .2],
                                  [0., 1., 0., .15], [0., 0., 0., 1.]])

    def test_scene_camera_projection_and_all_take_placements_are_consistent(self):
        xyz = np.array([0., 1., 2., 1.])
        before = [np.asarray(context(self.root, take)['transform']) for take in self.actors]
        self.assertFalse((self.root / SCENE_FILENAME).exists())
        self.assertTrue(save_scene(self.root, self.alignment, self.source, None))
        reference_camera = load(self.actors[0], self.root)['cameras'][0]['matrices'][0]
        for take, original in zip(self.actors, before):
            transform = np.asarray(context(self.root, take)['transform'])
            camera = load(take, self.root)['cameras'][0]['matrices'][0]
            np.testing.assert_array_equal(camera, reference_camera)
            np.testing.assert_allclose(transform, self.alignment @ original)
            np.testing.assert_allclose(camera @ transform @ xyz, self.world_to_camera @ original @ xyz)
            self.assertFalse((take / FILENAME).exists())
        self.assertTrue(save_scene(self.root, np.eye(4), self.source, self.alignment.tolist()))
        self.assertIsNone(read_scene(self.root))
        for take, original in zip(self.actors, before):
            np.testing.assert_allclose(context(self.root, take)['transform'], original)

    def test_alignment_invalidates_floor_and_stale_editor(self):
        save_config(self.root, dict(auto_floor=False, floor=.15))
        floor = resolve(self.root)
        self.assertEqual(floor['options'], read_config(self.root))
        self.assertTrue(save_scene(self.root, self.alignment, self.source, None))
        self.assertIsNone(current_resolution(self.root))
        with patch('mocap.scene_camera.prepare_cameras'):
            for take in self.actors:
                result = binding(take, dict(people_root='..'), None)
                np.testing.assert_allclose(result['local_to_shared'], context(self.root, take)['transform'])
                self.assertEqual(result['floor'], floor['floor'])
                self.assertNotEqual(result['signature'], floor['signature'])
        with self.assertRaisesRegex(ValueError, 'shared camera changed'):
            save_scene(self.root, np.eye(4), self.source, None)

    def test_preparing_preview_keeps_adjusted_floor_current(self):
        save_scene(self.root, self.alignment, self.source, None)
        save_config(self.root, dict(auto_floor=False, floor=.15))
        floor = resolve(self.root)
        (self.actors[0] / 'initial_joints.npz').write_bytes(b'derived preview')
        self.assertEqual(read_scene(self.root), self.alignment.tolist())
        self.assertEqual(current_resolution(self.root), floor)
        (self.actors[0] / SOURCE).write_bytes(b'new reconstruction')
        self.assertIsNone(current_resolution(self.root))

    def test_reset_blocks_export_of_an_outdated_corrected_character(self):
        from mocap.retarget.worker import main as export_character
        take = self.actors[0]
        animation = self.root / 'animation'
        atomic_json(animation / 'take' / 'receipt.json', {'result': 'corrected_initial'})
        request = self.root / 'export-character.json'
        atomic_json(request, dict(mode='export', output=str(self.root / 'export'),
                    animation=str(animation), files=[str(self.root / 'character.fbx')],
                    source_name='Character', takes=[dict(folder='take', source=str(take))]))
        save_scene(self.root, self.alignment, self.source, None)
        save_scene(self.root, np.eye(4), self.source, self.alignment.tolist())
        self.assertIsNone(read_scene(self.root))
        with (patch('mocap.motion_tools.result_is_current', return_value=False) as current,
              patch('mocap.retarget.worker.invoke') as invoke):
            with self.assertRaisesRegex(ValueError, 'Retarget the character again'):
                export_character(['--request', str(request)])
            current.assert_called_once_with(take, 'corrected_initial')
            invoke.assert_not_called()

    def test_contact_bake_restores_take_coordinates_for_one_scene_transform(self):
        from mocap.retarget.pipeline import restore_take_space
        from mocap.retarget.solver import local_from_world

        rotation, translation = self.alignment[:3, :3], self.alignment[:3, 3]
        points = np.arange(66, dtype=float).reshape(1, 22, 3) * .01
        world = np.broadcast_to(np.eye(3), (1, 22, 3, 3)).copy()
        world[:, 0] = rotation
        origin = np.array([.7, -.2, 1.1])
        data = dict(root=points[:, 0] @ rotation.T + translation - origin,
                    points=points @ rotation.T + translation - origin,
                    world=rotation @ world)
        restore_take_space(data, dict(origin=origin, contact_world=self.alignment))
        np.testing.assert_allclose(data['root'], points[:, 0], atol=1e-10)
        np.testing.assert_allclose(data['points'], points, atol=1e-10)
        np.testing.assert_allclose(data['world'], world, atol=1e-10)
        np.testing.assert_allclose(data['local'], local_from_world(world), atol=1e-10)

    def test_rejects_legacy_avatar_baked_against_the_wrong_floor(self):
        from mocap.retarget.worker import main as export_character
        take = self.actors[0]
        animation = self.root / 'animation'
        atomic_json(animation / 'take' / 'receipt.json', {'result': 'corrected_initial'})
        atomic_json(take / 'corrected_initial_correction.json', {'shared_floor': {'camera_aligned': True}})
        request = self.root / 'export-character.json'
        atomic_json(request, dict(mode='export', output=str(self.root / 'export'),
                    animation=str(animation), files=[str(self.root / 'character.fbx')],
                    source_name='Character', takes=[dict(folder='take', source=str(take))]))
        save_scene(self.root, self.alignment, self.source, None)
        with (patch('mocap.motion_tools.result_is_current', return_value=True),
              patch('mocap.retarget.worker.invoke') as invoke):
            with self.assertRaisesRegex(ValueError, 'outdated adjusted floor'):
                export_character(['--request', str(request)])
            invoke.assert_not_called()
