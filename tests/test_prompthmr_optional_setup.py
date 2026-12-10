import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from mocap import prompthmr_models


class PromptHMRCameraAssetsTests(unittest.TestCase):
    def test_gravity_and_camera_dependencies_are_independent(self):
        from mocap.prompthmr_pipeline import options

        for camera in ('static', 'moving'):
            for gravity in ('spec', 'geocalib'):
                with self.subTest(camera=camera, gravity=gravity):
                    settings = options({'camera': camera, 'gravity': gravity, 'fastcam': True})
                    keys = set(prompthmr_models.required_keys(settings))
                    self.assertEqual(prompthmr_models.CAMCALIB_KEY in keys, gravity == 'spec')
                    self.assertEqual(prompthmr_models.GEO_CALIB_KEY in keys, gravity == 'geocalib')
                    self.assertEqual(set(prompthmr_models.CAMERA_KEYS) <= keys, camera == 'moving')
                    self.assertEqual(keys, set(prompthmr_models.required_keys({**settings, 'fastcam': False})))


@unittest.skipUnless(os.name == 'nt', 'Windows setup commands')
class FastCamSetupTests(unittest.TestCase):
    def setUp(self):
        from tools import setup_fastcam

        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.setup = setup_fastcam
        self.target = setup_fastcam.managed_source_folder(self.root)
        self.record = self.root / '.setup/fastcam-source.json'

    def test_base_install_skips_a_fresh_fastcam_setup(self):
        with patch.object(self.setup, '_install_source') as install:
            self.assertFalse(self.setup.repair_if_configured(self.root))
        install.assert_not_called()
        self.assertFalse(self.target.parent.exists())
        self.assertFalse(self.record.exists())

    def test_explicit_setup_retains_opt_in_for_subsequent_repair(self):
        with patch.object(self.setup, '_install_source', return_value=self.target) as install:
            self.assertEqual(self.setup.setup(self.root), self.target)
            self.assertTrue(self.setup.repair_if_configured(self.root))
        self.assertEqual(install.call_count, 2)
        self.assertEqual(json.loads(self.record.read_text(encoding='utf8'))['license_sha256'],
                         self.setup.SOURCE_HASHES['LICENSE'])

    def test_legacy_managed_install_must_verify_before_adoption(self):
        self.target.mkdir(parents=True)
        with patch.object(self.setup, 'source_files', side_effect=ValueError('bad file')):
            with patch.object(self.setup, '_install_source') as install:
                with self.assertRaisesRegex(RuntimeError, 'Setup_FastCam.cmd'):
                    self.setup.repair_if_configured(self.root)
        install.assert_not_called()
        self.assertFalse(self.record.exists())

        with patch.object(self.setup, 'source_files') as verify:
            with patch.object(self.setup, '_install_source', return_value=self.target):
                self.assertTrue(self.setup.repair_if_configured(self.root))
        verify.assert_called_once_with(self.target)
        self.assertTrue(self.record.exists())

    def test_changed_license_does_not_download_during_update(self):
        self.record.parent.mkdir()
        self.record.write_text(json.dumps({'version': 1, 'license_sha256': 'old'}), encoding='utf8')
        with patch.object(self.setup, '_install_source') as install:
            with self.assertRaisesRegex(RuntimeError, 'license'):
                self.setup.repair_if_configured(self.root)
        install.assert_not_called()
