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

STAGE_OOM = SETUP + '''
from mocap import memory_mode
calls = []

def operation(low_memory):
    calls.append(low_memory)
    if not low_memory:
        raise RuntimeError('MPS backend out of memory (MPS allocated: 6 GiB)')
    return 'done'

assert memory_mode.run('test', operation, 0.01, lambda *args, **kwargs: None) == 'done'
assert calls == [False, True], calls
try:
    memory_mode.run('test', lambda low_memory: 1 / 0, 0.01, lambda *args, **kwargs: None)
except ZeroDivisionError:
    pass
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

FREE_MEMORY = SETUP + '''
import psutil, subprocess
level = int(subprocess.run(['sysctl', '-n', 'kern.memorystatus_level'], capture_output=True, text=True).stdout)
free, total = torch.cuda.mem_get_info()
expected = min(total - torch.mps.driver_allocated_memory(), psutil.virtual_memory().total * level // 100)
assert 0 < free <= total and abs(free - expected) < 1 << 30, (free, expected)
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

    def test_mps_out_of_memory_outside_modules_retries_the_stage(self):
        self.run_snippet(STAGE_OOM)

    def test_cuda_default_device_runs_on_mps(self):
        self.run_snippet(DEFAULT_DEVICE)

    def test_free_memory_follows_the_macos_pressure_level(self):
        self.run_snippet(FREE_MEMORY)

    def test_cuda_checkpoint_loads_on_mps(self):
        self.run_snippet(CUDA_CHECKPOINT)


if __name__ == '__main__':
    unittest.main()
