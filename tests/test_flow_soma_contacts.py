"""Contact and selection regression checks for the developer SOMA-X worker."""
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
from mocap.flow_soma.selection import variants, export_selected
from mocap.storage import sha256


class SelectionTests(unittest.TestCase):
    def test_preview_export_identity(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            results = {}
            pair = dict(version=1, results=results, source_id='source', frames=30, fps=30.)
            for key in ('initial', 'corrected'):
                folder = root / key
                folder.mkdir()
                file = folder / 'motion.fbx'
                file.write_bytes(key.encode())
                receipt = folder / 'receipt.json'
                receipt.write_text(json.dumps(dict(source_id='source', variant=key, frames=30, fps=30.,
                                                    outputs={file.name: sha256(file)})))
                results[key] = sha256(receipt)
            (root / 'comparison.json').write_text(json.dumps(pair))
            snapshot = variants(root)
            for key in ('corrected', 'initial'):
                dest = root / (key + '.fbx')
                export_selected(root, snapshot, key, dest)
                self.assertEqual(dest.read_bytes(), key.encode())
                with self.assertRaises(FileExistsError):
                    export_selected(root, snapshot, key, dest)
            file.write_bytes(b'changed')
            with self.assertRaises(ValueError):
                export_selected(root, snapshot, 'corrected', root/'new.fbx')
            self.assertFalse((root/'new.fbx').exists())
            receipt.write_text('{}')
            with self.assertRaises(ValueError):
                variants(root)


class ContactTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from mocap.flow_soma.assets import BASE
        if not BASE.is_dir():
            raise unittest.SkipTest('No calibration installed')
        from mocap.flow_soma import contacts, skeleton as sk
        from mocap.flow_soma.surface import fit_surface, skin_block, SURFACE_ASSETS
        from mocap.paths import MODELS, ROOT
        assets = MODELS / 'gemx'
        if not all((assets / name).is_file() for name in SURFACE_ASSETS):
            raise unittest.SkipTest('No SOMA neutral assets')
        if not list((ROOT/'third_party/KimodoMotionCorrection/bin').glob('_motion_correction*.pyd')):
            raise unittest.SkipTest('No native solver')
        cls.sk, cls.contacts = sk, contacts
        n = 45
        xyz = np.tile(sk.B, (n, 1, 1))
        xyz[:, :, 0] += np.linspace(0, .04, n)[:, None]
        rot = np.broadcast_to(np.eye(3), (n, 77, 3, 3)).copy()
        cls.pose = dict(rotations=rot, positions=xyz, bind=sk.B.copy(), parents=sk.q.copy())
        cls.fitted = fit_surface(sk.B, assets)
        cls.surface = skin_block(*cls.fitted[:2], sk.B, xyz, rot)
        cls.scores = np.ones((n, 4), dtype=np.float32)

    def solve(self, **config):
        return self.contacts.solve(self.pose, self.scores, 30., self.fitted, self.surface, config)[:2]

    def test_all_none_and_stay(self):
        n = len(self.scores)
        original = self.pose['positions'].copy()
        raw, report = self.solve(ranges=[[], []])
        self.assertIs(raw, self.pose)
        self.assertEqual(report['contacts'], 0)
        both = [[[0, n]], [[0, n]]]
        new, report = self.solve(ranges=both, options=dict(stay_in_place=True))
        self.assertEqual(report['contacts'], 2*n)
        self.assertGreater(report['stay_in_place']['max_offset_m'], .035)
        self.assertLess(np.ptp(new['positions'][:, 0, 0]), .001)
        ids = self.sk.m[[7, 8, 20, 21]]
        np.testing.assert_array_equal(new['rotations'][:, ids], self.pose['rotations'][:, ids])
        np.testing.assert_array_equal(original, self.pose['positions'])
        self.assertFalse(np.shares_memory(original, new['positions']))
        plain, _ = self.solve(ranges=both)
        empty, _ = self.solve(ranges=both, options=dict(stay_in_place=True), tracks={'stay_in_place': []})
        np.testing.assert_array_equal(plain['positions'], empty['positions'])

    def test_reject_invalid(self):
        for item in (dict(ranges=[[[0, 46]], []]), dict(options={'foot_lock': 'off'}),
                     dict(options={'hand_floor_guard': True}), dict(tracks={'misspelled': []})):
            with self.assertRaises(ValueError):
                self.solve(**item)
        with self.assertRaises(ValueError):
            self.contacts.solve(self.pose, self.scores[:, :3], 30., self.fitted, self.surface, {})
