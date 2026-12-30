"""Which faces Track Face takes, with drawn faces and a stand-in for MediaPipe."""
from dataclasses import dataclass
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

try:
    import cv2
except ModuleNotFoundError as error:
    raise unittest.SkipTest('Requires OpenCV') from error

from mocap import face_runtime, face_surface
from mocap.face_capture import belongs, capture, duplicates
from mocap.face_data import CHANNELS, FILE, POINTS

SIZE = (480, 640)  # height, width
FACE, WEAK = (0, 0, 255), (0, 255, 0)  # BGR; a weak face, or a curtain, only passes below MediaPipe's default confidence


def picture(*shapes):
    """shapes: (color, left, top, width, height)"""
    image = np.zeros((*SIZE, 3), np.uint8)
    for color, x, y, w, h in shapes:
        image[max(0, y):y+h, max(0, x):x+w] = color
    return image


@dataclass
class Options:
    base_options: object = None
    running_mode: str = 'IMAGE'
    num_faces: int = 1
    output_face_blendshapes: bool = False
    min_face_detection_confidence: float = .5
    min_face_presence_confidence: float = .5
    min_tracking_confidence: float = .5


class Landmarker:
    """Finds the largest drawn face that lies in the picture as a whole."""

    def __init__(self, options):
        self.options = options

    create_from_options = classmethod(lambda cls, options: cls(options))
    __enter__ = lambda self: self
    __exit__ = lambda self, *error: None

    def detect_for_video(self, image, timestamp):
        return self.detect(image)

    def detect(self, image):
        rgb = image.data.astype(int)
        found = []
        for channel in (0, 1) if self.options.min_face_detection_confidence < .5 else (0,):
            mask = (rgb[..., channel] > 128) & (rgb.sum(-1)-rgb[..., channel] < 100)
            count, _, boxes, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8))
            h, w = mask.shape
            found += [b for b in boxes[1:count] if b[0] > 0 and b[1] > 0 and b[0]+b[2] < w and b[1]+b[3] < h and b[3] > 20]
        if not found:
            return SimpleNamespace(face_landmarks=[], face_blendshapes=[])
        x, y, width, height, _ = max(found, key=lambda b: b[4])
        points = np.random.default_rng(0).random((478, 2))
        points[:3] = (.5, .5), (0, 0), (1, 1)
        points[[1, 0]] = points[[0, 1]]  # landmark 1 is the nose
        points = (points*[width, height]+[x, y])/[w, h]
        # jawOpen tells which look a face came from: the height of the face in that look.
        scores = [SimpleNamespace(category_name=name, score=height/h if name == 'jawOpen' else 0.)
                  for name in [*CHANNELS, '_neutral'] if name != 'tongueOut']
        return SimpleNamespace(face_landmarks=[[SimpleNamespace(x=a, y=b, z=0.) for a, b in points]], face_blendshapes=[scores])


MEDIAPIPE = SimpleNamespace(
    Image=lambda image_format, data: SimpleNamespace(data=data), ImageFormat=SimpleNamespace(SRGB=1),
    tasks=SimpleNamespace(BaseOptions=type('BaseOptions', (SimpleNamespace,), {'Delegate': SimpleNamespace(CPU=0)}),
                          vision=SimpleNamespace(FaceLandmarker=Landmarker, FaceLandmarkerOptions=Options,
                                                 RunningMode=SimpleNamespace(VIDEO='VIDEO', IMAGE='IMAGE'))))


class FaceSearchTest(unittest.TestCase):
    def track(self, frames, boxes=None, **options):
        """Run capture() on drawn frames; the nose of each person per frame, or None."""
        pictures, noses = iter(frames), {}
        video = SimpleNamespace(read=lambda: (True, next(pictures).copy()), release=lambda: None)

        def offsets(samples, neutral, canonical):
            return np.zeros((len(samples), len(POINTS), 2), np.float32)

        with TemporaryDirectory() as folder:
            root = Path(folder)
            (root/'input.mp4').write_bytes(b'video')
            tracks = {1: None}
            for person, box in (boxes or {}).items():
                tracks[person] = root/f'{person}.npz'
                np.savez(tracks[person], boxes=np.tile(np.array(box, np.float32), (len(frames), 1)), observed=np.ones(len(frames), bool))
            info = dict(frames=len(frames), fps=30., start=0., width=SIZE[1], height=SIZE[0])
            with (patch.dict(sys.modules, mediapipe=MEDIAPIPE), patch('cv2.VideoCapture', return_value=video),
                  patch.object(face_runtime, 'setup', return_value=root),
                  patch('mocap.face_capture.capture_inputs', return_value=(root/'input.mp4', info, tracks)),
                  patch.object(face_surface, 'read_canonical'), patch.object(face_surface, 'expression_offsets', offsets),
                  patch.object(face_surface, 'surface_binding', return_value=('test', np.zeros(1), np.zeros(1))),
                  patch('mocap.face_capture.duplicates', side_effect=self.keep(noses))):
                capture(root, set(), lambda *a, **k: None, options=options)
            with np.load(root/FILE) as saved:
                self.jaw = saved['values'][:, :, CHANNELS.index('jawOpen')]
                return {int(person): [tuple(noses[frame][slot].round()) if seen else None for frame, seen in enumerate(saved['valid'][slot])]
                        for slot, person in enumerate(saved['ids'])}

    @staticmethod
    def keep(noses):
        def look(candidates, np):
            noses[len(noses)] = {slot: raw[1, :2] for slot, raw in candidates.items()}
            return duplicates(candidates, np)
        return look

    def assertNose(self, nose, x, y):
        self.assertIsNotNone(nose)
        np.testing.assert_allclose(nose, (x, y), atol=4)

    def test_close_up_with_a_person_box(self):
        # Head and shoulders: the face fills most of the box, and crop() ends at the eyes.
        found = self.track([picture((FACE, 220, 100, 200, 300))]*3, {1: (120, 20, 520, 476)})
        for nose in found[1]:
            self.assertNose(nose, 320, 250)

    def test_forehead_is_not_taken_for_the_face_of_a_close_up(self):
        # Something in the upper part passes for a small face; the look at the whole box finds the real one.
        found = self.track([picture((FACE, 220, 140, 200, 300), (FACE, 290, 60, 60, 60))], {1: (120, 20, 520, 476)})
        self.assertNose(found[1][0], 320, 290)

    def test_turned_neighbor_does_not_get_the_face_of_a_close_up(self):
        # Person 2 stands behind person 1 and looks away. Both boxes hold the whole face.
        boxes = {1: (60, 60, 460, 476), 2: (150, 40, 600, 476)}
        found = self.track([picture((FACE, 170, 120, 180, 250))], boxes)
        self.assertNose(found[1][0], 260, 245)
        self.assertIsNone(found[2][0])

    def test_person_behind_the_shoulder_of_a_close_up(self):
        boxes = {1: (60, 20, 460, 476), 2: (330, 200, 500, 476)}
        found = self.track([picture((FACE, 160, 140, 200, 300), (FACE, 395, 215, 40, 50))], boxes)
        self.assertNose(found[1][0], 260, 290)
        self.assertNose(found[2][0], 415, 240)

    def test_two_close_ups_side_by_side(self):
        found = self.track([picture((FACE, 90, 120, 150, 210), (FACE, 400, 120, 150, 212))], {1: (10, 30, 310, 476), 2: (320, 30, 630, 476)})
        self.assertNose(found[1][0], 165, 225)
        self.assertNose(found[2][0], 475, 226)

    def test_large_face_beside_a_standing_person(self):
        # A dancer seen from behind, with feet at the edge of the picture. The large face reaches out of the box.
        self.assertEqual(self.track([picture((FACE, 180, 60, 120, 150))], {1: (230, 10, 400, 476)})[1], [None])

    def test_small_face_low_in_the_box_of_a_standing_person(self):
        self.assertEqual(self.track([picture((FACE, 290, 140, 40, 50))], {1: (220, 10, 400, 476)})[1], [None])

    def test_neighbor_of_a_standing_person_does_not_get_the_face(self):
        found = self.track([picture((FACE, 245, 40, 40, 50))], {1: (200, 20, 330, 400), 2: (260, 20, 390, 400)})
        self.assertNose(found[1][0], 265, 65)
        self.assertIsNone(found[2][0])

    def test_only_a_box_cut_off_by_the_picture_is_searched_as_a_whole(self):
        self.assertEqual(self.track([picture((FACE, 270, 120, 110, 150))], {1: (220, 20, 430, 400)})[1], [None])

    def test_standing_person_keeps_the_first_look(self):
        found = self.track([picture((FACE, 290, 40, 40, 50))], {1: (240, 20, 380, 476)})
        self.assertNose(found[1][0], 310, 65)

    def test_face_that_both_looks_find_comes_from_the_first(self):
        # Waist-up: the face fits into crop(), which shows it larger than the look at the whole box.
        found = self.track([picture((FACE, 270, 60, 100, 137))], {1: (120, 20, 520, 476)})
        self.assertNose(found[1][0], 320, 128)
        self.assertGreater(self.jaw[0, 0], .45)

    def test_curtain_is_no_close_up(self):
        for sensitive in (False, True):
            with self.subTest(sensitive=sensitive):
                found = self.track([picture((WEAK, 250, 170, 110, 150))], {1: (120, 20, 520, 476)}, sensitive_detection=sensitive)
                self.assertEqual(found[1], [None])

    def test_curtain_does_not_hold_the_search_after_a_cut(self):
        # No person boxes. A large face, a cut to an empty room, then the person comes in far from the curtain.
        room = (WEAK, 30, 330, 40, 50)
        frames = [picture((FACE, 300, 60, 160, 200))]*2 + [picture(room)]*2 + [picture(room, (FACE, 420, 60, 100, 130))]*2
        for sensitive in (False, True):
            with self.subTest(sensitive=sensitive):
                found = self.track(frames, sensitive_detection=sensitive)[1]
                for nose in found[4:]:
                    self.assertNose(nose, 470, 125)

    def test_weak_face_is_followed_with_sensitive_detection_only(self):
        frames = [picture((WEAK, x, 100, 100, 130)) for x in (300, 310, 320)]
        self.assertEqual(self.track(frames)[1], [None]*3)
        for nose, x in zip(self.track(frames, sensitive_detection=True)[1], (350, 360, 370)):
            self.assertNose(nose, x, 165)

    def test_clear_face_keeps_the_search_near_it(self):
        # Another person at the far side of the picture does not get the track while the first one looks away.
        frames = [picture((FACE, 40, 60, 60, 80))]*2 + [picture((FACE, 530, 60, 60, 80))]*2
        for sensitive in (False, True):
            with self.subTest(sensitive=sensitive):
                found = self.track(frames, sensitive_detection=sensitive)[1]
                self.assertNose(found[1], 70, 100)
                self.assertEqual(found[2:], [None, None])

    def test_weak_find_does_not_hand_the_track_to_another_person(self):
        # The first person turns around: the back of the head passes for a weak face. Another one is far away.
        other = (FACE, 530, 60, 60, 80)
        found = self.track([picture((FACE, 40, 60, 60, 80))]*2 + [picture((WEAK, 40, 60, 60, 80), other)]*3, sensitive_detection=True)[1]
        for nose in found:
            self.assertNose(nose, 70, 100)

    def test_weak_find_after_a_gap_does_not_move_the_search(self):
        # The weak shape leads away, one step at a time, from where the clear face was and comes back.
        frames = [picture((FACE, 40, 60, 60, 80)), picture()]
        frames += [picture((WEAK, x, 60, 60, 80)) for x in range(60, 540, 40)]
        found = self.track(frames + [picture((FACE, 90, 60, 60, 80))], sensitive_detection=True)[1]
        self.assertNose(found[-2], 530, 100)
        self.assertNose(found[-1], 120, 100)

    def test_followed_person_is_preferred_to_one_at_the_old_place(self):
        # The person walks away as a weak face and becomes clear there; another one stands at the old place.
        frames = [picture((FACE, 40, 60, 60, 80)), picture()]
        frames += [picture((WEAK, x, 60, 60, 80)) for x in range(60, 540, 40)]
        found = self.track(frames + [picture((FACE, 530, 60, 60, 80), (FACE, 40, 60, 60, 80))], sensitive_detection=True)
        self.assertNose(found[1][-1], 560, 100)

    def test_sensitive_detection_does_not_change_the_reading_of_a_clear_face(self):
        frames, readings = [picture((FACE, 280, 60, 60, 80)), picture(), picture((FACE, 280, 60, 60, 80))], []
        for sensitive in (False, True):
            self.assertNose(self.track(frames, sensitive_detection=sensitive)[1][2], 310, 100)
            readings.append(self.jaw)
        np.testing.assert_array_equal(*readings)

    def test_belongs_is_unchanged_without_a_close_up(self):
        own, other = (100, 0, 200, 400), (160, 0, 260, 400)
        self.assertTrue(belongs((150, 40), own, [other], np))
        self.assertFalse(belongs((150, 160), own, [], np))
        self.assertFalse(belongs((200, 44), (100, 0, 204, 400), [(180, 0, 220, 400)], np))


if __name__ == '__main__':
    unittest.main()
