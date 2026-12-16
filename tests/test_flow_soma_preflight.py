"""No real models or calibration data needed."""
import hashlib
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from mocap.flow_soma import assets


class CalibrationTests(unittest.TestCase):
    def test_missing_damaged_repaired(self):
        expected = hashlib.sha256(b'valid').hexdigest()
        with tempfile.TemporaryDirectory() as tmp, patch.object(assets, 'BASE', Path(tmp)), \
                patch.object(assets, 'HASHES', {'test.npz':expected}):
            path = Path(tmp)/'test.npz'
            self.assertIn('missing', assets.calibration_issue())
            path.write_bytes(b'bad')
            self.assertIn('Invalid', assets.calibration_issue())
            path.write_bytes(b'valid')
            self.assertEqual(assets.calibration_issue(), '')
            self.assertEqual(assets.asset('test.npz'), path)
            path.write_bytes(b'changed')
            self.assertIn('Invalid', assets.calibration_issue())
            with self.assertRaises(ValueError):
                assets.asset('test.npz')
            path.unlink()
            self.assertIn('missing', assets.calibration_issue())

    def test_unreadable(self):
        with patch.object(Path, 'stat', side_effect=PermissionError):
            self.assertIn('Cannot read', assets.calibration_issue())
