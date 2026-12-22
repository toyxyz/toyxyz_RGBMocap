"""GEM-X SAM selection and cache guards, independent of model runtimes."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from mocap.gemx_models import reconstruction_keys
from mocap.gemx_tracking import actor_boxes, resolve_track
from mocap.people_store import media_receipt
from mocap.storage import sha256


class GemXTrackingTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.video = self.root / 'source.mp4'
        self.video.write_bytes(b'input')
        self.group = self.root / 'gemx/discovery/test'
        self.group.mkdir(parents=True)
        self.clip = self.group / 'input.mp4'
        self.clip.write_bytes(b'working clip')
        self.state = dict(pipeline=dict(model='gemx'), fps=30, frames=30, start=0, end=1,
                          source_sha256=sha256(self.video), gemx_discovery=True)
        self.people = [dict(id=i, color='#123456', preview=f'actor{i}') for i in (1, 2)]
        self.ref = dict(project=str(self.group), fingerprint='abc', person=2)
        self.save_state()
        data = dict(version=1, method='SAM 3.1', fingerprint='abc',
                    people=self.people, input=media_receipt(self.group))
        (self.group/'people.json').write_text(json.dumps(data))

    def save_state(self):
        (self.group/'project.json').write_text(json.dumps(self.state))

    def resolve(self, **changes):
        args = dict(root=self.root, ref=self.ref, video=self.video, start=0, end=1, interpolation='')
        return resolve_track(**{**args, **changes})

    def test_only_detector_changes(self):
        self.assertEqual(set(reconstruction_keys(False)) - set(reconstruction_keys(True)), {'gemx_detector'})
        self.assertEqual(len(reconstruction_keys(True)), 8)

    def test_second_actor_and_stale_selection(self):
        clip, track, _, source = self.resolve()
        self.assertEqual((clip, track, source['person']), (self.clip, self.group/'actor2/tracking.npz', 2))
        for change in [dict(start=.1), dict(end=.5), dict(interpolation='rife49-v1'),
                       dict(ref=dict(self.ref, fingerprint='changed')), dict(ref=dict(self.ref, person=3)),
                       dict(ref=dict(self.ref, project=str(self.root.parent)))]:
            with self.subTest(change=change), self.assertRaises(ValueError):
                self.resolve(**change)
        self.video.write_bytes(b'different video')
        with self.assertRaises(ValueError):
            self.resolve()

    def test_saved_track_is_self_contained(self):
        path = self.group/'gemx_face_boxes.npz'
        path.write_bytes(b'boxes')
        self.state.pop('gemx_discovery')
        self.state['gemx_tracking'] = dict(method='SAM 3.1', person=2,
                                           boxes_sha256=sha256(path), clip_sha256=sha256(self.clip))
        self.save_state()
        ref = dict(project=str(self.group))
        self.assertEqual(self.resolve(ref=ref)[1], path)
        path.write_bytes(b'changed')
        with self.assertRaises(ValueError):
            self.resolve(ref=ref)

    def test_missing_frames_and_invalid_boxes(self):
        path = self.group/'tracking.npz'
        boxes = np.tile([10., 25., 50., 90.], (30, 1))
        seen = np.ones(30, dtype=bool)
        seen[3:18] = False
        boxes[~seen] = np.nan
        np.savez(path, boxes=boxes, observed=seen)
        np.testing.assert_array_equal(actor_boxes(path, 30, 100, 100)[1], seen)
        for args in [(29, 100, 100), (30, 40, 100)]:
            with self.assertRaises(ValueError):
                actor_boxes(path, *args)
        seen[18] = False
        np.savez(path, boxes=boxes, observed=seen)
        with self.assertRaisesRegex(ValueError, '0.5 s'):
            actor_boxes(path, 30, 100, 100)
