import subprocess
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

# install() patches torch for the whole process, so each check runs in its own interpreter.
SETUP = '''
import sys
sys.path.insert(0, sys.argv[1])
import torch
from mocap import mps_compat
assert mps_compat.install()
'''

OOM = SETUP + '''

class Big(torch.nn.Module):
    def forward(self, x):
        return torch.empty(1 << 28, device='cuda') + x

class Outer(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.inner = Big()
    def forward(self, x):
        return self.inner(x)

class Broken(torch.nn.Module):
    def forward(self, x):
        raise RuntimeError('shape mismatch')

torch.cuda.set_per_process_memory_fraction(0.01)
try:
    Outer()(torch.ones(1, device='cuda'))
except torch.cuda.OutOfMemoryError as error:
    assert 'MPS backend out of memory' in str(error)
else:
    raise SystemExit('no OutOfMemoryError')
try:
    Broken()(None)
except RuntimeError as error:
    assert type(error) is RuntimeError and str(error) == 'shape mismatch'
print('ok')
'''

DEFAULT_DEVICE = SETUP + '''
with torch.device('cuda'):
    assert torch.empty(1).device.type == 'mps'
    assert torch.nn.Linear(2, 2).weight.device.type == 'mps'
assert torch.empty(1).device.type == 'cpu'
torch.set_default_device('cuda')
assert torch.get_default_device().type == 'mps' and torch.empty(1).device.type == 'mps'
torch.set_default_device(None)
# FlowHMR keeps SAM 3D Body in BF16 only on capability 8 or newer.
assert torch.cuda.get_device_capability() == ((8, 0) if torch.cuda.is_bf16_supported() else (0, 0))
assert torch.cuda.get_device_properties(0).major == torch.cuda.get_device_capability()[0]
print('ok')
'''

CUDA_CHECKPOINT = SETUP + '''
import io
buffer = io.BytesIO()
torch.save({'weight': torch.ones(3)}, buffer)
for location in ({'cpu': 'cuda:0'}, 'cuda', torch.device('cuda'), lambda storage, saved: None):
    buffer.seek(0)
    loaded = torch.load(buffer, map_location=location, weights_only=True)['weight']
    expected = 'cpu' if callable(location) else 'mps'
    assert loaded.device.type == expected and loaded.sum().item() == 3, (location, loaded.device)
print('ok')
'''


@unittest.skipUnless(sys.platform == 'darwin', 'macOS only')
class MpsCompatTests(unittest.TestCase):
    def run_snippet(self, code):
        import torch
        if not torch.backends.mps.is_available():
            self.skipTest('no MPS device')
        result = subprocess.run([sys.executable, '-I', '-c', code, str(ROOT)],
                                capture_output=True, text=True, timeout=120)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(result.stdout.strip(), 'ok')

    def test_mps_out_of_memory_reaches_cuda_handlers(self):
        self.run_snippet(OOM)

    def test_cuda_default_device_runs_on_mps(self):
        self.run_snippet(DEFAULT_DEVICE)

    def test_cuda_checkpoint_loads_on_mps(self):
        self.run_snippet(CUDA_CHECKPOINT)


if __name__ == '__main__':
    unittest.main()
