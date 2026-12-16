"""Check the Windows worker payload and selection-specific model dependencies."""
from pathlib import Path
import hashlib
import sys
import tempfile
import unittest
from unittest.mock import patch

from mocap.flow_soma.assets import required_models
from mocap.models import BY_KEY
from mocap.model_manager import workflow_catalog


class SomaDeploymentTests(unittest.TestCase):
    def test_checkout_contains_verified_calibration(self):
        from mocap.flow_soma.assets import BUNDLED, HASHES
        for name, digest in HASHES.items():
            with self.subTest(name=name):
                self.assertEqual(hashlib.sha256((BUNDLED / name).read_bytes()).hexdigest(), digest)

    def test_model_sets(self):
        base = set(required_models('static'))
        self.assertEqual(base, {'yolo', 'flowhmr', 'flow_config', 'flow_sam', 'flow_sam_config',
                                'flow_mhr', 'gemx_soma_neutral', 'gemx_soma_rig'})
        self.assertEqual(set(required_models('static', tracked=True)), base - {'yolo'})
        catalog = workflow_catalog()['flowhmr']
        for camera, model in [('vggt_commercial','flow_vggt_commercial'), ('vggt_omega','flow_vggt')]:
            files = required_models(camera)
            self.assertEqual(set(files), base | {model})
            self.assertTrue(set(files) <= catalog)
            self.assertTrue(all(BY_KEY[k].expected_sha256 for k in files))
        with self.assertRaises(ValueError):
            required_models('unsupported')

    def test_release_workers_and_filtered_assets(self):
        root = Path(__file__).resolve().parents[1]
        with patch.object(sys, 'path', [str(root / 'tools'), *sys.path]):
            import build_release as build
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            source = folder / 'source'
            app = folder / 'app'
            private = source / 'mocap/flow_soma/calibration'
            private.mkdir(parents=True)
            (private / 'review14.json').write_text('{}')
            (private / 'common.npz').write_bytes(b'private')
            (private.parent / 'assets.py').write_text('# worker')
            with patch.object(build, 'ROOT', source), patch.object(build, 'source_resources', return_value=set()):
                build.copy_tree(source / 'mocap', app / 'mocap')
            self.assertFalse((app / 'mocap/flow_soma/calibration').exists())
            self.assertTrue((app / 'mocap/flow_soma/assets.py').is_file())
            expected = build.stage_flow_soma(app)
            rows = [dict(path=p.relative_to(app).as_posix(), sha256=build.sha(p))
                    for p in app.rglob('*') if p.is_file()]
            build.verify_calibration_manifest(rows, expected)
            for key in ('tools/flow_soma_job.py', 'tools/flow_soma_static.py', 'tools/flow_soma_correct.py',
                        'tools/install_flow_soma.py', 'tools/pinned_download.py', 'installer/gemx-models.json'):
                self.assertEqual((root / key).read_bytes(), (app / key).read_bytes())

    def test_only_complete_pinned_files_are_bundled(self):
        from mocap.flow_soma import assets
        root = Path(__file__).resolve().parents[1]
        with patch.object(sys, 'path', [str(root / 'tools'), *sys.path]):
            import build_release as build
        hashes = {key: hashlib.sha256(key.encode()).hexdigest()
                  for key in ('common.npz', 'review14.json')}
        with tempfile.TemporaryDirectory() as tmp, patch.object(assets, 'HASHES', hashes), \
                patch.object(build, 'ROOT', Path(tmp).resolve()):
            app = build.ROOT / 'app'
            source = build.ROOT / build.CALIBRATION
            self.assertEqual(build.stage_calibration(app), {})
            source.mkdir(parents=True)
            (source / 'unrelated.json').write_bytes(b'ignore')
            (source / 'common.npz').write_bytes(b'common.npz')
            with self.assertRaises(ValueError):
                build.stage_calibration(app)
            (source / 'review14.json').write_bytes(b'changed')
            with self.assertRaises(ValueError):
                build.stage_calibration(app)
            (source / 'review14.json').write_bytes(b'review14.json')
            expected = build.stage_calibration(app)
            self.assertEqual({p.name for p in (app / build.CALIBRATION).iterdir()}, set(hashes))
            rows = [dict(path=p.relative_to(app).as_posix(), sha256=build.sha(p))
                    for p in app.rglob('*') if p.is_file()]
            build.verify_calibration_manifest(rows, expected)
            with self.assertRaises(ValueError):
                build.verify_calibration_manifest(rows[:-1], expected)
            with self.assertRaises(ValueError):
                build.verify_calibration_manifest(rows + [dict(path=build.CALIBRATION + '/extra', sha256='')], expected)
            rows[0]['sha256'] = 'changed'
            with self.assertRaises(ValueError):
                build.verify_calibration_manifest(rows, expected)
