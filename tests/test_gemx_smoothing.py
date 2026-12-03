"""Model-free tests for optional GEM-X body motion smoothing."""

import unittest

import numpy as np
from scipy.spatial.transform import Rotation

from mocap.gemx_options import DEFAULTS, options
from mocap.gemx_smoothing import LEG, LEVELS, smooth_parameters

NAMES = ['Hips', 'Spine1', 'Spine2', 'Chest', 'Neck1', 'Head', 'LeftArm', 'LeftForeArm', 'LeftHand',
         *('Left' + part for part in LEG), *('Right' + part for part in LEG)]


def motion(n=90, noise=0., seed=0):
    """A slow swing on every joint and a walk forward, plus optional per-frame rotation and translation noise."""
    rng = np.random.default_rng(seed)
    t = np.arange(n)[:, None] / 30.
    joints = len(NAMES) - 1
    pose = np.zeros((n, joints, 3))
    pose[..., 0] = .6 * np.sin(2 * np.pi * .4 * t + np.arange(joints))
    pose[..., 2] = .2
    pose += noise * rng.standard_normal(pose.shape)
    orient = np.zeros((n, 3))
    orient[:, 1] = .3 * np.sin(2 * np.pi * .2 * t[:, 0])
    orient += noise * rng.standard_normal(orient.shape)
    transl = np.c_[.5 * t[:, 0], .9 + .05 * np.sin(2 * np.pi * t[:, 0]), np.zeros(n)]
    transl += noise * .02 * rng.standard_normal(transl.shape)
    return dict(global_orient=orient.astype(np.float32), body_pose=pose.reshape(n, -1).astype(np.float32),
                transl=transl.astype(np.float32), identity_coeffs=np.zeros((n, 4), np.float32))


def jitter(rotvec):
    """Mean angle between each frame and the midpoint of its neighbours."""
    r = Rotation.from_rotvec(rotvec.reshape(-1, 3)).as_matrix().reshape(rotvec.shape[:-1] + (3, 3))
    step = Rotation.from_matrix((r[:-2].swapaxes(-1, -2) @ r[2:]).reshape(-1, 3, 3)).as_rotvec().reshape(r[2:].shape[:-1])
    middle = r[:-2] @ Rotation.from_rotvec(.5 * step.reshape(-1, 3)).as_matrix().reshape(step.shape + (3,))
    return np.linalg.norm(Rotation.from_matrix((middle.swapaxes(-1, -2) @ r[1:-1]).reshape(-1, 3, 3)).as_rotvec(), axis=1).mean()


class GemXSmoothingTest(unittest.TestCase):
    def test_options_default_off_and_reject_unknown_levels(self):
        self.assertEqual(options(), {'smoothing': 'off'})
        self.assertEqual(options(DEFAULTS), DEFAULTS)
        self.assertEqual(options({'smoothing': 'strong', 'other': 1}), {'smoothing': 'strong'})
        self.assertEqual(set(LEVELS), {'weak', 'normal', 'strong'})
        with self.assertRaises(ValueError):
            options({'smoothing': 'global'})

    def test_constant_pose_is_unchanged(self):
        value = motion()
        n = len(value['transl'])
        value.update(body_pose=np.tile(value['body_pose'][:1], (n, 1)), global_orient=np.tile(value['global_orient'][:1], (n, 1)),
                     transl=np.tile(value['transl'][:1], (n, 1)))
        for level in LEVELS:
            out = smooth_parameters(value, NAMES, level, 30.)
            for key in out:
                np.testing.assert_allclose(Rotation.from_rotvec(out[key].reshape(-1, 3)).as_matrix() if key != 'transl' else out[key],
                                           Rotation.from_rotvec(value[key].reshape(-1, 3)).as_matrix() if key != 'transl' else value[key],
                                           atol=1e-5)

    def test_reduces_jitter_keeps_height_and_shape(self):
        value = motion(noise=.03)
        clean = motion()
        n = len(value['transl'])
        legs = [NAMES.index(side + part) - 1 for side in ('Left', 'Right') for part in LEG]
        upper = [j for j in range(len(NAMES) - 1) if j not in legs]
        previous = None
        for level in ('weak', 'normal', 'strong'):
            out = smooth_parameters(value, NAMES, level, 30.)
            self.assertEqual(set(out), {'global_orient', 'body_pose', 'transl'})
            self.assertTrue(all(out[key].dtype == np.float32 and out[key].shape == value[key].shape for key in out))
            pose = out['body_pose'].reshape(n, -1, 3)
            raw = value['body_pose'].reshape(n, -1, 3)
            leg = jitter(pose[:, legs])
            self.assertLess(leg, .5 * jitter(raw[:, legs]))
            self.assertLess(jitter(pose[:, upper]), jitter(raw[:, upper]))
            self.assertLess(jitter(out['global_orient'][:, None]), .5 * jitter(value['global_orient'][:, None]))
            # Root height stays as inferred; horizontal travel is filtered.
            np.testing.assert_array_equal(out['transl'][:, 1], value['transl'][:, 1])
            self.assertLess(np.abs(np.diff(out['transl'][:, [0, 2]], 2, axis=0)).mean(),
                            np.abs(np.diff(value['transl'][:, [0, 2]], 2, axis=0)).mean())
            # The underlying slow motion is kept.
            error = Rotation.from_rotvec(pose.reshape(-1, 3)).inv() * Rotation.from_rotvec(clean['body_pose'].reshape(-1, 3))
            self.assertLess(np.degrees(np.median(error.magnitude())), 3.)
            if previous is not None:
                self.assertLess(leg, previous)
            previous = leg

    def test_rejects_other_hierarchies_and_shapes(self):
        value = motion()
        with self.assertRaises(ValueError):
            smooth_parameters(value, ['Root', *NAMES[1:]], 'normal', 30.)
        with self.assertRaises(ValueError):
            smooth_parameters(value, NAMES[:-1], 'normal', 30.)
        with self.assertRaises(KeyError):
            smooth_parameters(value, NAMES, 'off', 30.)


if __name__ == '__main__':
    unittest.main()
