"""No assets needed. Verify publication, invalidation and timeline isolation."""
import tempfile
from pathlib import Path
import unittest

from mocap.flow_soma import session
from mocap.storage import atomic_json, sha256


class SessionTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.project = p = Path(tmp.name)
        atomic_json(p/'project.json', dict(frames=5, fps=30, pipeline=dict(model='flowhmr')))
        for name in ('input.mp4','tracking.npz'):
            (p/name).write_bytes(b'input')
        self.key = 'a'*32
        self.dest = dest = session.folder(p, self.key)
        self.source = dest/'source'
        self.source.mkdir(parents=True)
        atomic_json(self.source/'receipt.json', dict(version=1))
        self.root = root = dest/'pair'
        root.mkdir()
        atomic_json(root/'correction.json', {})
        header = dict(frames=5, fps=30, source_id=sha256(self.source/'receipt.json'))
        results = {}
        for variant in ('initial','corrected'):
            (root/variant).mkdir()
            path = root/variant/'receipt.json'
            atomic_json(path, dict(**header, variant=variant))
            results[variant] = sha256(path)
        atomic_json(root/'comparison.json', dict(**header, version=1, results=results,
                                                 report=sha256(root/'correction.json')))
        atomic_json(dest/'ready.json', dict(version=1, previous=None, generation=self.key,
                    stamp=session.stamp(p), source=self.key, revision=None, sha256=sha256(root/'comparison.json')))

    def test_no_automatic_publish_and_no_stale_publish(self):
        self.assertIsNone(session.saved(self.project))
        session.publish(self.project, self.key)
        info = session.saved(self.project)
        self.assertEqual(session.resolve(self.project, info)[0], self.source)
        with self.assertRaises(ValueError):
            session.publish(self.project, self.key)
        (self.root/'correction.json').write_text('changed')
        with self.assertRaises(ValueError):
            session.resolve(self.project, info)
        (self.project/'tracking.npz').write_bytes(b'new track')
        with self.assertRaises(ValueError):
            session.saved(self.project)

    def test_character_selection_integrity(self):
        from mocap.flow_soma import character
        path = self.root/'comparison.json'
        pair = session.read(path)
        for variant in pair['results']:
            folder = self.root/variant
            for name in character.INPUTS:
                (folder/name).write_bytes(variant.encode())
            receipt = folder/'receipt.json'
            atomic_json(receipt, dict(session.read(receipt), body_model='soma_x',
                        limb_alignment='soma-surface-v3', preview='soma-lbs-v1',
                        outputs={name:sha256(folder/name) for name in character.INPUTS}))
            pair['results'][variant] = sha256(receipt)
        atomic_json(path, pair)
        ready = self.dest/'ready.json'
        atomic_json(ready, dict(session.read(ready), sha256=sha256(path)))
        session.publish(self.project, self.key)
        info = session.saved(self.project)

        def resolve(result, ref):
            return character.resolve_take(self.project, result, ref)[0]

        original = character.reference(info, pair, 'initial')
        fixed = character.reference(info, pair, 'corrected_initial')
        self.assertEqual(resolve('corrected_initial', fixed), self.root/'corrected')
        with self.assertRaises(ValueError):
            resolve('initial', fixed)
        with self.assertRaises(ValueError):
            resolve('initial', dict(original, source='b'*32))
        atomic_json(session.timing.state_path(self.source, 'initial'), dict(revision='pending'))
        with self.assertRaisesRegex(ValueError, 'Apply SOMA-X'):
            resolve('corrected_initial', fixed)
        self.assertEqual(resolve('initial', original), self.root/'initial')
        (self.root/'initial/limb-axes.npz').write_bytes(b'changed')
        with self.assertRaisesRegex(ValueError, 'limb-axes'):
            resolve('initial', original)

    def test_character_refresh_isolation(self):
        from mocap.flow_soma.character import reference, refresh_plans
        from mocap.retarget.refresh import correction_refreshes
        info = session.read(self.dest/'ready.json')
        pair = session.read(self.root/'comparison.json')
        def actor(result):
            ref = reference(info, pair, result)
            return dict(id=result, source_name='Person', result=result,
                        takes=[dict(source=str(self.project), start=2.5, flow_soma=ref)])
        actors = [actor('initial'), actor('corrected_initial')]
        legacy = dict(id='legacy', result='initial', takes=[dict(source=str(self.project), start=0)])
        actors.append(legacy)
        jobs = [('correct', ['--result', 'corrected_initial'])]
        self.assertEqual([p['id'] for p in correction_refreshes(actors, jobs, self.project)], ['legacy'])
        self.assertEqual(refresh_plans(actors, self.project, info, pair), ([], set()))
        pair['results']['corrected'] = 'new'
        plans, stale = refresh_plans(actors, self.project, info, pair)
        self.assertFalse(stale)
        self.assertEqual([p['id'] for p in plans], ['corrected_initial'])
        self.assertEqual(plans[0]['takes'][0]['start'], 2.5)
        self.assertEqual(plans[0]['takes'][0]['flow_soma']['receipt'], 'new')
        self.assertEqual(refresh_plans(actors, self.project, dict(info, source='b'*32), pair),
                         ([], {'initial', 'corrected_initial'}))

    def test_invalid_path(self):
        for bad in ('../other', 'a/b', 'A'*32, '1'*31):
            with self.assertRaises(ValueError):
                session.folder(self.project, bad)

    def test_edited_during_job(self):
        p = self.project
        legacy = p/'footlock_initial_state.json'
        legacy.write_bytes(b'unchanged')
        context = session.context(session.variants(self.root))
        session.timing.save_edit(self.source, 'initial', [[(0,3)], []], context)
        with self.assertRaises(ValueError):
            session.publish(p, self.key)
        self.assertIsNone(session.saved(p))
        self.assertEqual(legacy.read_bytes(), b'unchanged')

    def test_reject_multiple_people(self):
        (self.project/'people.json').write_text('{}')
        with self.assertRaises(ValueError):
            session.stamp(self.project)
