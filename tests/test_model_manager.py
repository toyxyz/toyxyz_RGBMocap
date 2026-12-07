import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from mocap import model_manager as manager, models
from mocap.storage import atomic_json


class InstalledModelTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        base = Path(tmp.name).resolve()
        self.root = base / 'installation'
        self.root.mkdir()
        self.external = base / 'original.ckpt'
        self.external.write_bytes(b'Keep the original')
        paths = dict(HOME=self.root, ROOT=self.root, MODELS=self.root / 'models',
                     UPSTREAM=self.root / 'third_party')
        for target in (patch.multiple(manager, **paths), patch.object(models, 'MODELS', paths['MODELS'])):
            target.start()
            self.addCleanup(target.stop)
        self.model = models.BY_KEY['flow_sam']
        self.payload = self.model.path
        self.payload.parent.mkdir(parents=True)
        self.payload.write_bytes(b'Example installed model')
        self.receipt = self.model.receipt
        self.receipt.write_bytes(b'Record')
        self.keys = [self.model.key]
        self.alias = next(path for path, _ in manager.runtime_aliases(self.model)
                          if 'FlowHMR' in path.parts)
        self.alias.parent.mkdir(parents=True)

    def test_shared_workflows_use_actual_dependencies(self):
        catalog = manager.workflow_catalog()
        users = manager.model_consumers(catalog)
        self.assertEqual(users['flow_sam'], ('flowhmr', 'exmr'))
        self.assertEqual(users['flowhmr'], ('flowhmr',))
        self.assertEqual(set(users['flow_vggt']), {'flowhmr', 'mamma', 'vidihand2'})
        self.assertEqual(users['vidihand2_vdm'], ('vidihand2',))
        self.assertEqual(users['vidihand2_projector'], ('vidihand2',))
        self.assertIn('vidihand2', users['mano_right'])
        self.assertEqual(catalog['vidihand2'], {
            'vidihand2_vdm', 'vidihand2_projector', 'mano_right', 'flow_vggt'})
        self.assertEqual(users['pear_geocalib'], ('mamma', 'prompthmr'))
        self.assertTrue({'pear', 'pear_geometry', 'pear_yolo'}.isdisjoint(users))
        self.assertEqual(set(users['sam31_people']), {'flowhmr', 'exmr', 'gvhmr'})
        self.assertEqual(users['mose3'], ('flowhmr',))
        self.assertEqual(users['mose3_config'], ('flowhmr',))
        self.assertTrue(all(set(models.MOSE3_KEYS).isdisjoint(required)
                            for required in models.STAGE_REQUIREMENTS.values()))

    def test_mose3_download_pairs_config_and_verifies_existing_weights_in_place(self):
        from dataclasses import replace
        from hashlib import sha256

        content = dict(mose3=b'example safetensors', mose3_config=b'{"example":"config"}')
        fixtures = {key: replace(models.BY_KEY[key], minimum_bytes=len(value),
                                 expected_sha256=sha256(value).hexdigest())
                    for key, value in content.items()}
        weights = fixtures['mose3'].path
        weights.parent.mkdir(parents=True)
        weights.write_bytes(content['mose3'])
        stamp = (weights.stat().st_ino, weights.stat().st_mtime_ns)
        calls = []

        def receive(model, part, progress):
            calls.append(model.key)
            part.write_bytes(content[model.key])
            return model.download_url, model.expected_sha256

        with patch.dict(models.BY_KEY, fixtures), patch.object(models, '_receive_model', side_effect=receive):
            self.assertFalse(models.ready(fixtures['mose3']))
            self.assertEqual(models.download('mose3'), weights)
            self.assertEqual(calls, ['mose3_config'])
            self.assertEqual(stamp, (weights.stat().st_ino, weights.stat().st_mtime_ns))
            self.assertTrue(all(models.ready(model) for model in fixtures.values()))
            models.import_model_file('mose3', weights)
            self.assertEqual(stamp, (weights.stat().st_ino, weights.stat().st_mtime_ns))
            weights.write_bytes(b'wrong weights' * 3)
            with self.assertRaises(ValueError):
                models.import_model_file('mose3', weights)
            self.assertFalse(models.ready(fixtures['mose3']))

    def test_vidihand2_official_checkpoints_require_verified_import(self):
        from dataclasses import replace
        from hashlib import sha256
        from mocap.first_person.runtime import command

        key = "vidihand2_projector"
        model = models.BY_KEY[key]
        payload = b"example projector"
        fixture = replace(model, minimum_bytes=len(payload),
                          expected_sha256=sha256(payload).hexdigest())
        source = self.external
        source.write_bytes(payload)
        settings = dict(mode="native", python="python", upstream=str(self.root))
        with patch.dict(models.BY_KEY, {key: fixture}):
            self.assertNotIn("--managed-models", command(settings, "input", None, "out", "cancel"))
            models.import_model_file(key, source)
            self.assertTrue(models.ready(fixture))
            args = command(settings, "input", None, "out", "cancel")
            import json
            self.assertEqual(json.loads(args[args.index("--managed-models")+1]),
                             {key: str(fixture.path)})
            fixture.path.write_bytes(payload+b"!")
            self.assertFalse(models.ready(fixture))
        self.assertIn("/blob/", models.manual_download_page(key))
        self.assertIn("projector.safetensors", models.manual_instructions_html(key))

    def test_removes_known_links_but_keeps_import_source_and_unrelated_files(self):
        atomic_json(self.receipt, {'source': str(self.external)})
        os.link(self.payload, self.alias)
        held_by_user = self.external.with_name('outside-hardlink.ckpt')
        os.link(self.payload, held_by_user)
        other = self.payload.with_name('custom.ckpt')
        other.write_bytes(b'Other model')
        plan = manager.removal_plan(self.keys)
        self.assertEqual({item.path for item in plan}, {self.payload, self.receipt, self.alias})
        self.assertEqual(manager.physical_bytes(plan), self.payload.stat().st_size + self.receipt.stat().st_size)
        self.assertEqual(manager.physical_bytes(plan, reclaim=True), self.receipt.stat().st_size)
        manager.remove_models(self.keys, plan)
        self.assertTrue(all(not item.path.exists() for item in plan))
        self.assertEqual(held_by_user.read_bytes(), b'Example installed model')
        self.assertEqual(self.external.read_bytes(), b'Keep the original')
        self.assertEqual(other.read_bytes(), b'Other model')
        self.assertFalse(manager.journal_path().exists())
        self.payload.write_bytes(b'Reimported model')
        self.assertIn(self.model, manager.installed_models())

    def test_refuses_a_model_changed_after_confirmation(self):
        plan = manager.removal_plan(self.keys)
        self.payload.write_bytes(b'New version')
        with self.assertRaisesRegex(ValueError, 'changed after confirmation'):
            manager.remove_models(self.keys, plan)
        self.assertEqual(self.payload.read_bytes(), b'New version')
        self.assertFalse(manager.journal_path().exists())

    def test_interrupted_removal_rolls_back_from_journal(self):
        plan = manager.removal_plan(self.keys)
        rename = Path.rename

        def interrupt(path, destination):
            if path == self.receipt:
                raise KeyboardInterrupt
            return rename(path, destination)

        with patch.object(Path, 'rename', interrupt), self.assertRaises(KeyboardInterrupt):
            manager.remove_models(self.keys, plan)
        self.assertFalse(self.payload.exists())
        self.assertTrue(manager.journal_path().exists())
        self.assertTrue(manager.recover_removal())
        self.assertEqual(self.payload.read_bytes(), b'Example installed model')
        self.assertEqual(self.receipt.read_bytes(), b'Record')
        self.assertFalse(manager.journal_path().exists())

    def test_recovery_purges_committed_staging_without_touching_replacement(self):
        plan = manager.removal_plan(self.keys)
        with patch.object(manager, 'recover_removal', side_effect=KeyboardInterrupt), self.assertRaises(KeyboardInterrupt):
            manager.remove_models(self.keys, plan)
        self.payload.write_bytes(b'Replacement')
        self.assertTrue(manager.recover_removal())
        self.assertEqual(self.payload.read_bytes(), b'Replacement')
        self.assertFalse(self.receipt.exists())

    def test_recovers_interrupted_legacy_pear_removal(self):
        from mocap.legacy_pear_removal import GEOMETRY_ASSETS

        pear = manager.MODELS / 'pear'
        relative = sorted(GEOMETRY_ASSETS)[0]
        payload = pear / 'geometry-active' / 'assets' / relative
        pointer = pear / 'geometry.json'
        checkpoint = pear / 'pear_model.pt'
        untouched = pear / 'geometry-old' / 'assets' / relative
        untouched.parent.mkdir(parents=True)
        untouched.write_bytes(b'Old generation')
        payload.parent.mkdir(parents=True)
        txid = 'a' * 32
        files = []
        for i, path in enumerate((payload, pointer, checkpoint)):
            stage = path.with_name(f'.rgbmocap-remove-{txid}-{i}')
            stage.write_bytes(b'Interrupted removal')
            files.append(dict(path=str(path), fingerprint=manager.fingerprint(manager.entry(stage, manager.HOME))))
        atomic_json(manager.journal_path(), dict(
            version=1, id=txid, committed=False, keys=['pear_geometry', 'pear'], files=files))

        self.assertTrue(manager.recover_removal())
        self.assertEqual(payload.read_bytes(), b'Interrupted removal')
        self.assertEqual(pointer.read_bytes(), b'Interrupted removal')
        self.assertEqual(checkpoint.read_bytes(), b'Interrupted removal')
        self.assertEqual(untouched.read_bytes(), b'Old generation')
        self.assertFalse(manager.journal_path().exists())

    def test_relocated_models_folder_keeps_its_own_removal_journal(self):
        relocated = self.root.parent / 'model-storage'
        with patch.object(manager, 'MODELS', relocated), patch.object(models, 'MODELS', relocated):
            payload = self.model.path
            payload.parent.mkdir(parents=True)
            payload.write_bytes(b'Relocated model')
            self.model.receipt.write_bytes(b'Relocated receipt')
            plan = manager.removal_plan(self.keys)
            self.assertEqual({item.path for item in plan}, {payload, self.model.receipt})
            self.assertEqual(manager.journal_path().parent, relocated)
            manager.remove_models(self.keys, plan)
            self.assertFalse(payload.exists())
            self.assertFalse(manager.journal_path().exists())
        self.assertTrue(self.payload.is_file())

    def test_in_place_registration_protects_a_file_in_the_models_folder(self):
        with patch.dict(manager.MODEL_FILES, {self.model.key: self.payload}, clear=True):
            self.assertIn(self.model, manager.installed_models())
            self.assertEqual(manager.installed_files(self.model), ())
            with self.assertRaisesRegex(ValueError, 'registered in place'):
                manager.removal_plan(self.keys)
        self.assertEqual(self.payload.read_bytes(), b'Example installed model')

    def test_another_in_place_registration_protects_its_link_target(self):
        self.external.unlink()
        try:
            self.external.symlink_to(self.payload)
        except OSError as error:
            self.skipTest(f'File symlinks unavailable on this system: {error}')
        with patch.dict(manager.MODEL_FILES, {'flow_config': self.external}, clear=True):
            with self.assertRaisesRegex(ValueError, 'shares its storage path'):
                manager.removal_plan(self.keys)
        self.assertTrue(self.external.is_symlink())
        self.assertEqual(self.payload.read_bytes(), b'Example installed model')

    def test_rejects_unrecognized_path_in_recovery_record(self):
        custom = manager.MODELS / 'my-model.ckpt'
        custom.write_bytes(b'Separate model')
        atomic_json(manager.journal_path(), dict(
            version=1,id='0'*32,committed=True,keys=self.keys,files=[
                dict(path=str(custom),fingerprint=manager.fingerprint(manager.entry(custom, manager.HOME)))
            ]))
        with self.assertRaisesRegex(ValueError, 'leaves managed storage'):
            manager.recover_removal()
        self.assertEqual(custom.read_bytes(), b'Separate model')

    def test_external_symlink_cannot_be_removed_as_a_managed_model(self):
        self.payload.unlink()
        try:
            self.payload.symlink_to(self.external)
        except OSError as error:
            self.skipTest(f'File symlinks unavailable on this system: {error}')
        self.assertIn(self.model, manager.installed_models())
        with self.assertRaisesRegex(ValueError, 'stored externally'):
            manager.removal_plan(self.keys)
        self.assertEqual(self.external.read_bytes(), b'Keep the original')


class PromptHMRCamCalibDownloadTests(unittest.TestCase):
    def setUp(self):
        from dataclasses import replace
        from hashlib import sha256
        from mocap import paths
        from mocap.prompthmr_models import CAMCALIB_KEY

        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.key = CAMCALIB_KEY
        self.payload = b'verified SPEC camera calibration'
        self.model = replace(models.BY_KEY[self.key], minimum_bytes=len(self.payload),
                             expected_sha256=sha256(self.payload).hexdigest())
        for target in (patch.object(models, 'MODELS', self.root / 'models'),
                       patch.object(paths, 'HOME', self.root),
                       patch.dict(models.BY_KEY, {self.key: self.model})):
            target.start()
            self.addCleanup(target.stop)
        self.archive = self.root / 'spec-github-data.zip'

    def write_zip(self, payload):
        from zipfile import ZipFile
        from mocap.prompthmr_models import SPEC_ARCHIVE_ENTRY

        with ZipFile(self.archive, 'w') as data:
            data.writestr(SPEC_ARCHIVE_ENTRY, payload)
            data.writestr('data/spec/other.ckpt', b'unrelated archive entry')

    def test_prefers_the_existing_prompt_hmr_download(self):
        def primary(*, output, **kwargs):
            self.assertEqual(kwargs['id'], self.model.drive_id)
            Path(output).write_bytes(self.payload)
            return output

        with (patch('gdown.download', side_effect=primary) as drive,
              patch('tools.pinned_download.download') as fallback):
            self.assertEqual(models.download(self.key), self.model.path)
            self.assertTrue(models.ready(self.model))
            models.download(self.key)
            drive.assert_called_once()
            fallback.assert_not_called()

    def test_falls_back_to_the_official_spec_zip(self):
        from gdown.exceptions import FileURLRetrievalError
        from mocap.prompthmr_models import SPEC_ARCHIVE

        self.write_zip(self.payload)
        with (patch('gdown.download', side_effect=FileURLRetrievalError('Drive access denied')) as drive,
              patch('tools.pinned_download.download', return_value=self.archive) as fallback):
            self.assertEqual(models.download(self.key), self.model.path)
        drive.assert_called_once()
        self.assertEqual(fallback.call_args.args[2], SPEC_ARCHIVE)
        self.assertEqual(self.model.path.read_bytes(), self.payload)
        self.assertTrue(models.ready(self.model))
        self.assertFalse(self.archive.exists())
        import json
        receipt = json.loads(manager.receipt_path(self.model).read_text(encoding='utf-8'))
        self.assertEqual(receipt['source'], SPEC_ARCHIVE['url'])
        self.assertCountEqual(list(self.model.path.parent.iterdir()),
                              [self.model.path, manager.receipt_path(self.model)])

    def test_rejects_invalid_zip_without_replacing_existing_data(self):
        self.write_zip(b'!' * len(self.payload))
        self.model.path.parent.mkdir(parents=True)
        self.model.path.write_bytes(b'Previously saved model')
        with (patch('gdown.download', return_value=None),
              patch('tools.pinned_download.download', return_value=self.archive),
              self.assertRaisesRegex(ValueError, 'checkpoint checksum')):
            models.download(self.key)
        self.assertEqual(self.model.path.read_bytes(), b'Previously saved model')
        self.assertFalse(manager.receipt_path(self.model).exists())

    def test_manual_help_lists_both_downloads_and_the_zip_member(self):
        from mocap.prompthmr_models import SPEC_ARCHIVE_ENTRY, SPEC_ARCHIVE_PAGE

        help_text = models.manual_instructions_html(self.key)
        self.assertIn(models.manual_download_page(self.key), help_text)
        self.assertIn(SPEC_ARCHIVE_PAGE, help_text)
        self.assertIn(SPEC_ARCHIVE_ENTRY, help_text)


if __name__ == '__main__':
    unittest.main()
