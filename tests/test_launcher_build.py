"""Git launcher: RGBMoCap.exe compiles from installer/Launcher.cs with the app icon."""
from contextlib import redirect_stdout
from io import StringIO
import os
from pathlib import Path
import shutil
import tempfile
import unittest

from tools import build_launcher

ROOT = Path(__file__).resolve().parents[1]
COMPILER = Path(os.environ.get('SystemRoot', 'C:/Windows')) / 'Microsoft.NET/Framework64/v4.0.30319/csc.exe'


@unittest.skipUnless(COMPILER.is_file(), 'Windows .NET Framework C# compiler not available')
class LauncherBuildTest(unittest.TestCase):
    LOCALIZED_FOLDER = 'Café Łódź Київ 日本語 中文 한글'

    def test_builds_windows_executable(self):
        with tempfile.TemporaryDirectory() as work:
            root = Path(work) / self.LOCALIZED_FOLDER
            for name in ('installer/Launcher.cs', 'assets/rgbmocap.ico'):
                (root / name).parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(ROOT / name, root / name)
            output = build_launcher.build(root)
            self.assertEqual(output, root / 'RGBMoCap.exe')
            self.assertEqual(output.read_bytes()[:2], b'MZ')

    def test_prepare_reports_failure_without_raising(self):
        with tempfile.TemporaryDirectory() as work:
            root = Path(work) / self.LOCALIZED_FOLDER
            (root / 'installer').mkdir(parents=True)
            shutil.copy2(ROOT / 'installer/Launcher.cs', root / 'installer/Launcher.cs')
            output = StringIO()
            with redirect_stdout(output):
                build_launcher.prepare(root)  # Missing icon forces a compiler diagnostic.
            self.assertIn('RGBMoCap.exe could not be built; use RGBMoCap.cmd.', output.getvalue())
            self.assertIn('CS1567', output.getvalue())
            self.assertIn(self.LOCALIZED_FOLDER, output.getvalue())
            self.assertFalse((root / 'RGBMoCap.exe').exists())


if __name__ == '__main__':
    unittest.main()
