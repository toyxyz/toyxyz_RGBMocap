import unittest

import numpy as np
from scipy.spatial.transform import Rotation

from mocap import object_attach as attach

N = 60
FPS = 30.


def hand_path():
    """(N, 4, 4, 4) lane frames: only the right hand (lane 3) moves and turns; the other parts are missing."""
    frames = np.full((N, 4, 4, 4), np.nan)
    for i in range(N):
        frames[i, 3] = np.eye(4)
        frames[i, 3, :3, :3] = Rotation.from_rotvec((0., .03 * i, .01 * i)).as_matrix()
        frames[i, 3, :3, 3] = (.02 * i, 1. + .01 * np.sin(i / 5), .3)
    return frames


def held_track(frames, local, turn, noise=0.):
    rng = np.random.default_rng(3)
    parts = frames[:, 3]
    position = parts[:, :3, 3] + np.einsum('fij,j->fi', parts[:, :3, :3], local) + rng.normal(0, noise, (N, 3))
    rotation = (Rotation.from_matrix(parts[:, :3, :3]) * turn).as_quat()
    return dict(position=position, rotation=rotation, valid=np.ones(N, bool), size=np.ones(3))


class ObjectAttachTest(unittest.TestCase):
    def setUp(self):
        self.frames = hand_path()
        self.local, self.turn = np.array((0., .05, .04)), Rotation.from_rotvec((.4, 0., 0.))
        self.truth = held_track(self.frames, self.local, self.turn)

    def test_held_frames_follow_the_hand_and_others_keep_the_track(self):
        track = held_track(self.frames, self.local, self.turn, noise=.02)
        track['valid'][25:31] = False  # the hand hides the object
        out = attach.attach_track(track, self.frames, [[], [], [], [(10, 50)]], FPS)
        ramp = 3
        inside = np.arange(10 + ramp, 50 - ramp)
        error = np.linalg.norm(out['position'][inside] - self.truth['position'][inside], axis=1)
        self.assertLess(error.max(), .01)  # tracking noise was 2 cm per axis
        self.assertTrue(out['valid'][25:31].all())
        turns = (Rotation.from_quat(out['rotation'][inside]) * Rotation.from_quat(self.truth['rotation'][inside]).inv()).magnitude()
        self.assertLess(np.degrees(turns.max()), .5)
        outside = np.r_[0:10, 50:N]
        np.testing.assert_array_equal(out['position'][outside], track['position'][outside])
        np.testing.assert_array_equal(out['rotation'][outside], track['rotation'][outside])
        # The edges blend between the track and the held pose.
        edge = out['position'][10]
        self.assertTrue(0 < np.linalg.norm(edge - track['position'][10]) < np.linalg.norm(self.truth['position'][10] - track['position'][10]))

    def test_no_contact_or_no_tracked_frame_leaves_the_track(self):
        track = held_track(self.frames, self.local, self.turn)
        self.assertIs(attach.attach_track(track, self.frames, [[], [], [], []], FPS), track)
        track['valid'][:] = False
        self.assertIs(attach.attach_track(track, self.frames, [[], [], [], [(5, 20)]], FPS), track)

    def test_a_part_without_orientation_keeps_the_offset_and_the_track_rotation(self):
        frames = self.frames.copy()
        frames[:, 3, :3, :3] = np.nan
        track = held_track(self.frames, self.local, self.turn)
        out = attach.attach_track(track, frames, [[], [], [], [(0, N)]], FPS)
        offsets = out['position'][5:-5] - frames[5:-5, 3, :3, 3]
        np.testing.assert_allclose(offsets - offsets[0], 0., atol=1e-9)
        np.testing.assert_allclose(out['rotation'], track['rotation'], atol=1e-9)

    def test_part_frames_from_a_skeleton(self):
        points = np.zeros((52, 3))
        points[[4, 5]] = ((.1, .5, 0.), (-.1, .5, 0.))     # knees
        points[[7, 8]] = ((.1, .1, 0.), (-.1, .1, 0.))     # ankles
        points[[10, 11]] = ((.1, 0., .15), (-.1, 0., .15))  # toes
        points[[18, 19]] = ((.4, 1.2, 0.), (-.4, 1.2, 0.))
        points[[20, 21]] = ((.6, 1.2, 0.), (-.6, 1.2, 0.))
        for first, sign in ((22, 1.), (37, -1.)):
            for finger, z in enumerate((.03, 0., -.03, -.015, .05)):  # index, middle, little, ring, thumb
                points[first + 3 * finger:first + 3 * finger + 3] = (sign * .7, 1.2, z)
        frames = attach.part_frames(points)
        self.assertTrue(np.isfinite(frames).all())
        for lane in range(4):
            np.testing.assert_allclose(frames[lane, :3, :3] @ frames[lane, :3, :3].T, np.eye(3), atol=1e-9)
        np.testing.assert_allclose(frames[0, :3, 1], np.array((0., -.1, .15)) / np.hypot(.1, .15), atol=1e-9)
        np.testing.assert_allclose(frames[2, :3, 1], (1., 0., 0.), atol=1e-9)  # wrist to middle finger
        np.testing.assert_allclose(frames[2, :3, 0], (0., 0., 1.), atol=1e-9)  # little to index finger
        turns = Rotation.from_rotvec(np.random.default_rng(1).normal(0, 1, (22, 3))).as_matrix()
        oriented = attach.part_frames(points[:22], turns)
        for lane, joint in enumerate((10, 11, 20, 21)):
            np.testing.assert_allclose(oriented[lane, :3, :3], turns[joint], atol=1e-9)
        np.testing.assert_allclose(oriented[:, :3, 3], attach.contact_points(points[:22]), atol=1e-9)
        without_fingers = attach.part_frames(points[:22])
        self.assertTrue(np.isnan(without_fingers[2:, :3, :3]).all())
        self.assertTrue(np.isfinite(without_fingers[2:, :3, 3]).all())

    def test_track_space_inverts_the_alignment(self):
        alignment = np.eye(4)
        alignment[:3, :3] = Rotation.from_rotvec((0., .7, .2)).as_matrix()
        alignment[:3, 3] = (1., 2., 3.)
        world = self.frames.copy()
        world[:, 3] = np.einsum('ij,fjk->fik', alignment, self.frames[:, 3])
        np.testing.assert_allclose(attach.track_space(world, alignment)[:, 3], self.frames[:, 3], atol=1e-9)


if __name__ == '__main__':
    unittest.main()
