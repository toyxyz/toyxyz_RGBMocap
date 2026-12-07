"""Regression coverage for object playback, local edits and contact timing."""

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
from scipy.spatial.transform import Rotation

from mocap.object_tracks import (commit_track, contact_candidates, frame_at, identity_offset, interpolate_object_gaps,
                                 load_object_camera, load_track, pose_at, pose_points_ready, read_objects, remove_track, surface_point,
                                 track_folder)
from mocap.object_tracking_worker import query_pixels, rigid_rotation, rod_axes, seed_pixels, snap_to_mask, tracking_windows
from mocap.rod_contact import fit_grips, grip_observations, project, suggest_grips


class ObjectTrackTests(unittest.TestCase):
    def setUp(self):
        self.track = dict(position=np.zeros((6, 3)), valid=np.ones(6, bool), size=np.ones(3),
                          rotation=Rotation.from_euler('z', [0, 0, 90, 90, 90, 90], degrees=True).as_quat())
        self.row = dict(start=2., fps=60., kind='Box', offset=identity_offset())

    def test_object_parent_and_scene_alignment_apply_once(self):
        self.row['offset']['position'] = [1, 0, 0]
        self.row['offset']['scale'] = [2, 1, 3]
        alignment = np.eye(4)
        alignment[:3, 3] = [1, 2, 3]
        center, axes, size = pose_at(self.track, 2, self.row['offset'], alignment)
        np.testing.assert_allclose(center, [1, 3, 3])
        np.testing.assert_allclose(axes @ [1, 0, 0], [0, 1, 0], atol=1e-8)
        np.testing.assert_allclose(size, [2, 1, 3])

    def test_interpolate_internal_gap_for_display_without_changing_observations(self):
        self.track['valid'][:] = [False, True, False, False, True, False]
        self.track['position'][4] = [3, 6, 9]
        self.track['rotation'][4] *= -1  # Equivalent orientation in the opposite quaternion hemisphere.
        display = interpolate_object_gaps(self.track)

        self.assertIsNone(frame_at(self.row, display, 2))
        self.assertEqual(frame_at(self.row, display, 2 + 2/60), 2)
        self.assertEqual(frame_at(self.row, display, 2 + 3/60), 3)
        self.assertIsNone(frame_at(self.row, display, 2 + 5/60))
        self.assertIsNone(frame_at(self.row, display, 2 + 6/60))
        np.testing.assert_allclose(display['position'][1:5], [[0, 0, 0], [1, 2, 3], [2, 4, 6], [3, 6, 9]])
        angles = Rotation.from_quat(display['rotation'][1:5]).as_euler('xyz', degrees=True)
        np.testing.assert_allclose(angles[:, 2], [0, 30, 60, 90], atol=1e-7)
        np.testing.assert_array_equal(self.track['valid'], [False, True, False, False, True, False])
        np.testing.assert_array_equal(self.track['position'][2:4], np.zeros((2, 3)))
        np.testing.assert_array_equal(display['rotation'][[1, 4]], self.track['rotation'][[1, 4]])

    def test_single_observation_does_not_fill_gaps(self):
        self.track['valid'][:] = [False, False, True, False, False, False]
        self.assertIs(interpolate_object_gaps(self.track), self.track)

    def test_second_incomplete_object_cannot_replace_first(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)/'project'
            staging = Path(folder)/'staging'
            staging.mkdir()
            np.savez_compressed(staging/'track.npz', **self.track)
            np.savez_compressed(staging/'masks.npz', packed=np.zeros((6, 1), np.uint8), shape=[1, 1])
            first = commit_track(root, staging, self.row)
            (staging/'masks.npz').unlink()
            with self.assertRaises(FileNotFoundError):
                commit_track(root, staging, self.row)
            self.assertEqual([first], read_objects(root))
            np.testing.assert_array_equal(load_track(track_folder(root, first['id']))['valid'], self.track['valid'])

    def test_remove_commits_before_cleanup_and_preserves_other_objects(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)/'project'
            staging = Path(folder)/'staging'
            staging.mkdir()
            np.savez_compressed(staging/'track.npz', **self.track)
            np.savez_compressed(staging/'masks.npz', packed=np.zeros((6, 1), np.uint8), shape=[1, 1])
            first, second = (commit_track(root, staging, self.row) for _ in range(2))
            first_folder = track_folder(root, first['id'])
            second_folder = track_folder(root, second['id'])
            with patch('mocap.object_tracks.write_objects', side_effect=PermissionError):
                with self.assertRaises(PermissionError):
                    remove_track(root, first['id'])
            self.assertEqual(read_objects(root), [first, second])
            self.assertTrue((first_folder/'track.npz').is_file())
            self.assertIsNone(remove_track(root, first['id']))
            self.assertFalse(first_folder.exists())
            self.assertTrue((second_folder/'track.npz').is_file())
            self.assertEqual(read_objects(root), [second])
            third = commit_track(root, staging, self.row)
            self.assertNotEqual(third['name'], second['name'])
            with self.assertRaises(ValueError):
                remove_track(root, first['id'])

    def test_contacts_use_adjusted_surface_and_split_at_missing_frame(self):
        self.row.update(kind='Sphere', fps=30.)
        self.row['offset']['scale'] = [2., 2., 2.]
        self.track['rotation'][:] = [0., 0., 0., 1.]
        self.track['valid'][3] = False
        hands = np.tile([[1.04, 0, 0], [8, 0, 0]], (6, 1, 1))
        self.assertEqual(contact_candidates(self.row, self.track, hands, None), [[(0, 3), (4, 6)], []])
        pose = pose_at(self.track, 0, self.row['offset'])
        np.testing.assert_allclose(surface_point('Sphere', pose, hands[0, 0]), [1, 0, 0])

    def test_box_rotation_preserves_orientation(self):
        points = np.array([[0., 0., 0.], [1., 0., 0.], [1., 1., 0.], [0., 1., .25]])
        turn = Rotation.from_euler('zyx', [25, -16, 52], degrees=True).as_matrix()
        np.testing.assert_allclose(rigid_rotation(points, points @ turn.T + [1, 2, 3]), turn, atol=1e-8)
        mask = np.zeros((20, 20), dtype=bool)
        mask[4:16, 8:12] = True
        x, y = seed_pixels(mask).T
        self.assertTrue(mask[y, x].all())

    def test_manual_point_requirements_and_mask_snap(self):
        mask = np.zeros((100, 100), dtype=bool)
        mask[48:52, 20:80] = True
        self.assertIsNone(snap_to_mask(mask, [.1, .2]))
        grip = snap_to_mask(mask, [.20, .47])
        tip = snap_to_mask(mask, [.78, .50])
        self.assertTrue(pose_points_ready('Sphere', [grip]))
        self.assertFalse(pose_points_ready('Rod', [grip]))
        self.assertTrue(pose_points_ready('Rod', [grip, tip]))
        self.assertFalse(pose_points_ready('Box', [[.1, .1], [.2, .2], [.3, .3]]))
        self.assertTrue(pose_points_ready('Box', [[.1, .1], [.2, .2], [.1, .3]]))
        middle = snap_to_mask(mask, [.33, .50])
        self.assertTrue(pose_points_ready('Rod', [grip, tip, middle]))
        points = query_pixels('Rod', mask, [grip, tip, middle])
        np.testing.assert_array_equal(points[:2], (np.asarray([grip, tip])*100).astype(int))
        np.testing.assert_array_equal(points[2], (np.asarray(middle)*100).astype(int))
        self.assertGreater(len(points), 2)
        self.assertTrue(mask[points[:, 1], points[:, 0]].all())
        windows = tracking_windows(61, 19, [23, 25, 60])
        self.assertEqual([frame for _, frame in windows if frame is not None], [23, 25, 60])
        self.assertTrue(all(start <= frame < start+19 for start, frame in windows if frame is not None))

    def test_rod_uses_directed_axis_and_cylindrical_surface(self):
        axes = rod_axes(np.array([[-1., 0., 0.], [1., 0., 0.], [-1., 0., 0.]]),
                        [False, True, False], np.array([True, True, True]))
        np.testing.assert_allclose(axes[:, :, 1], [[1., 0., 0.]]*3, atol=1e-8)
        pose = (np.zeros(3), np.eye(3), np.array([2., 6., 2.]))
        np.testing.assert_allclose(surface_point('Rod', pose, [2., 4., 0.]), [1., 3., 0.])
        np.testing.assert_allclose(surface_point('Rod', pose, [.2, 4., 0.]), [.2, 3., 0.])

    def test_rod_contact_uses_image_overlap_and_preserves_free_frames(self):
        count = 30
        positions = np.tile([0., 0., 4.], (count, 1))
        rot = np.tile([0., 0., 0., 1.], (count, 1))
        track = dict(position=positions, rotation=rot, valid=np.ones(count, dtype=bool), size=np.array([.06, .8, .06]))
        hands = np.tile([[[.8, 0., 3.], [-.9, 0., 3.]]], (count, 1, 1))
        hands[:19, 0] = [.01, 0., 3.]
        hands[25, 0] = [.01, 0., 3.]  # One-frame overlap during flight.
        intrinsic = np.array([[220.,0.,50.], [0.,220.,50.], [0.,0.,1.]])
        extrinsic = np.eye(4)
        mask = np.zeros((100,100), dtype=bool)
        mask[20:80,48:52] = True
        with TemporaryDirectory() as directory:
            folder = Path(directory)
            packed = np.tile(np.packbits(mask.ravel()), (count, 1))
            np.savez_compressed(folder/'masks.npz', packed=packed, shape=mask.shape)
            observations = grip_observations(track, folder, hands, intrinsic, extrinsic, (100,100))
        ranges = suggest_grips(observations, 30., (100,100))
        self.assertEqual(ranges, [[(0, 19)], []])
        fitted = fit_grips(track, observations, ranges, intrinsic, extrinsic, 30.)
        # Keep both sides of the release boundary identical to the raw motion.
        np.testing.assert_array_equal(fitted['position'][18:], positions[18:])
        np.testing.assert_array_equal(fitted['rotation'][18:], rot[18:])
        np.testing.assert_array_equal(fitted['size'], track['size'])
        np.testing.assert_array_equal(track['position'], np.tile([0., 0., 4.], (count,1)))
        self.assertLess(np.linalg.norm(fitted['position'][0]-hands[0,0]), .04)
        axis = Rotation.from_quat(fitted['rotation'][0]).apply([0., .4, 0.])
        pixels = project(fitted['position'][0]+np.array([-axis,axis]), intrinsic)
        np.testing.assert_allclose(pixels, observations[0][0], atol=3.)
        self.assertIs(fit_grips(track, observations, [[], []], intrinsic, extrinsic, 30.), track)
        # The same local hand observations stay valid on a moving world-camera path.
        camera = np.tile(extrinsic, (count,1,1))
        shift = np.column_stack((np.linspace(0.,.8,count), np.zeros((count,2))))
        camera[:,:3,3] = -shift
        moved = dict(track, position=positions+shift)
        fitted_moving = fit_grips(moved, observations, ranges, intrinsic, camera, 30.)
        np.testing.assert_allclose(fitted_moving['position']-shift, fitted['position'], atol=1e-7)

    def test_moving_camera_scale_includes_rotation_and_translation(self):
        from mocap.object_camera_motion import camera_scale_sample, displacement_scale
        intrinsic = np.array([[320.,0.,128.], [0.,320.,128.], [0.,0.,1.]])
        points = np.column_stack((np.linspace(-1,1,30), np.sin(np.arange(30))*.3, np.linspace(3.,5.,30)))
        first = np.eye(4)
        last = np.eye(4)
        last[:3,:3] = Rotation.from_euler('y', .12).as_matrix()
        guess = np.array([.2,.01,.03])
        original_scale = 2.5
        a = project(points, intrinsic)
        b = project((points-guess*original_scale) @ last[:3,:3], intrinsic)
        sample = camera_scale_sample((a,b), points[:,2], first, last, guess, intrinsic)
        self.assertAlmostEqual(sample[3], original_scale)
        scale, fixed_error, moving_error = displacement_scale([sample]*8, intrinsic)
        self.assertAlmostEqual(scale, original_scale, delta=.07)
        self.assertLess(moving_error, fixed_error*.05)

    def test_moving_object_camera_is_saved_and_removed_with_its_track(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)/'project'
            staging = Path(folder)/'staging'
            staging.mkdir()
            np.savez_compressed(staging/'track.npz', **self.track)
            np.savez_compressed(staging/'masks.npz', packed=np.zeros((6, 1), np.uint8), shape=[1, 1])
            moving = np.tile(np.eye(4), (6,1,1))
            moving[:,0,3] = np.linspace(0.,-1.,6)
            np.savez_compressed(staging/'camera.npz', world_to_camera=moving, K=np.eye(3))
            row = commit_track(root, staging, {**self.row, 'camera_stamp':[1,2]})
            path = track_folder(root, row['id'])
            np.testing.assert_array_equal(load_object_camera(path,6)[0], moving)
            self.assertIsNone(remove_track(root, row['id']))
            self.assertFalse(path.exists())

    def test_box_size_prior_preserves_projection_and_ignores_clipped_masks(self):
        from mocap.object_camera_motion import stabilize_rigid_depth
        count = 18
        camera = np.tile(np.eye(4), (count,1,1))
        cursor = np.arange(count)
        position = np.column_stack((.1*np.linspace(4.,7.,count), np.zeros(count),np.linspace(4.,7.,count)))
        mask = np.zeros((80,80), dtype=bool)
        mask[25:55,25:55] = True
        clipped = np.roll(mask, -25, axis=0)
        before = position.copy()
        stabilize_rigid_depth(position, cursor >= 0, camera,
                              ((int(j), mask if j < 14 else clipped) for j in cursor), 0, 30)
        np.testing.assert_allclose(position[:14,0]/position[:14,2], .1)
        np.testing.assert_array_equal(position[14:], before[14:])
        self.assertLess(position[8,2]-4., .3)
