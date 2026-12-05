"""Switch the shared runtime to the Intel GPU (XPU) build of the same PyTorch release.

Experimental. Replaces torch/torchvision 2.7.1+cu128 in ``runtime`` with the
hash-pinned 2.7.1+xpu wheels and Intel's runtime libraries, adds a startup file
that loads the runtime's own 64-bit ``libmmd.dll`` first, and verifies the GPU.
GVHMR, HTD Refine, FootMR and HandFlow then run through ``mocap/xpu_compat.py``.
ExMR, FlowHMR, MAMMA, PromptHMR, GEM-X, SAM 3.1 and PEAR still require NVIDIA CUDA.

``install.cmd --verify-all`` restores the CUDA wheels; ``update.cmd`` may too, so
rerun this setup after updating.
"""

import os
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from tools.session_lock import app_lock

INDEX = 'https://download.pytorch.org/whl/xpu'
# Same torch release as runtime-lock.json's shared group, built for Intel GPUs.
# Torch's own Intel dependencies are pinned here because --no-deps keeps every
# other shared-runtime package untouched.
PACKAGES = (
    'torch==2.7.1+xpu --hash=sha256:2591228dc2cb73c78daf24277c4449ba9474f94cd31938147249269fe89d05d6',
    'torchvision==0.22.1+xpu --hash=sha256:ecae9a02de769e2070d37388116beb407c3f0d60b8e65c1da1423f4eafee361a',
    'pytorch-triton-xpu==3.3.1 --hash=sha256:a5c16dcf449a9cb62bc3788f7ec45782bb3ead6edc2637a12b60ef0f8f45dc55',
    'intel-sycl-rt==2025.0.5 --hash=sha256:10a322b5bb9a180cbeea45fe2c8603bff55f4dedf6302fff7f66dafc191ff580',
    'intel-cmplr-lib-rt==2025.0.5 --hash=sha256:928395dc2dc6e423439ff72e52cd02fc5e79686d5b14ce20f58461d8ed7d950a',
    'intel-cmplr-lib-ur==2025.0.5 --hash=sha256:d792c1cafada93aee1ab387e85ecd906a6bb0c0fc5d5fb9b2986c1dcaf301aae',
    'intel-cmplr-lic-rt==2025.0.5 --hash=sha256:2a37b5be844790664b7bf67aef33058103368face8ce1ff72643d6e2ffc3efbf',
    'intel-pti==0.10.1 --hash=sha256:bf9418aff05dd6807f3130eaae874ab2c5f79bcbfa1eaae7ba9b5c8ff8290038',
    'tcmlib==1.2.0 --hash=sha256:f751e005fd815ed0efeb87d4523f6a0938c5671e59ac935614f42d8ebb6489c9',
    'umf==0.9.1 --hash=sha256:9d1336d63c7a6b36af1f76dab942a760168da519a1bfe6941fc6418198b10820',
)

# Some Windows installations carry an old 32-bit libmmd.dll in System32. Windows
# then resolves torch's dependency to it and `import torch` fails with WinError
# 193, so every process in this runtime loads the bundled 64-bit copy first.
PRELOAD_NAME = 'rgbmocap_intel_libmmd.pth'
PRELOAD = ("import os, sys, ctypes; _p = os.path.join(sys.prefix, 'Library', 'bin', 'libmmd.dll'); "
           "os.path.isfile(_p) and ctypes.WinDLL(_p)\n")

VERIFY = r'''
import sys
sys.path.insert(0, sys.argv[1])
import torch
assert torch.__version__ == "2.7.1+xpu", torch.__version__
if not torch.xpu.is_available():
    raise RuntimeError("PyTorch cannot see an Intel GPU. Update the Intel Arc driver and retry.")
from mocap.runtime_registry import activate
activate(sys.argv[1], "shared")
from mocap import xpu_compat
assert xpu_compat.ACTIVE and torch.cuda.is_available()
x = torch.randn(256, 256, device="cuda")
assert x.device.type == "xpu" and torch.isfinite(x @ x).all().item()
print("Intel GPU verified:", torch.cuda.get_device_name(), "%.1f GiB" % (torch.xpu.get_device_properties(0).total_memory / 2**30))
'''


def intel_gpus():
    try:
        output = subprocess.check_output(
            ['powershell.exe', '-NoProfile', '-Command',
             '(Get-CimInstance Win32_VideoController).Name'], text=True, timeout=60)
    except (OSError, subprocess.SubprocessError):
        return None
    return [line.strip() for line in output.splitlines() if 'intel' in line.lower()]


def verify():
    subprocess.run([sys.executable, '-I', '-X', 'utf8', '-B', '-c', VERIFY, str(ROOT)], check=True, timeout=300)


def install():
    if Path(sys.executable).resolve() != (ROOT / 'runtime' / 'python.exe').resolve():
        raise RuntimeError('Run Setup_IntelArc.cmd so the shared runtime is updated.')
    gpus = intel_gpus()
    if gpus == []:
        raise RuntimeError('No Intel GPU was found. This setup only applies to Intel Arc graphics.')
    if gpus:
        print('Intel GPU:', ', '.join(gpus))
    site = ROOT / 'runtime' / 'Lib' / 'site-packages'
    (site / PRELOAD_NAME).write_text(PRELOAD, encoding='utf-8')
    import importlib.metadata as metadata
    if metadata.version('torch') == '2.7.1+xpu':
        try:
            verify()
        except subprocess.CalledProcessError:
            print('Existing Intel runtime failed verification; reinstalling.')
        else:
            print('Verified Intel GPU runtime retained.')
            return
    with tempfile.TemporaryDirectory(prefix='.intel-arc-', dir=ROOT / '.setup') as name:
        requirements = Path(name) / 'requirements.txt'
        requirements.write_text('\n'.join(PACKAGES) + '\n', encoding='utf-8')
        env = dict(os.environ, PIP_CONFIG_FILE=os.devnull)
        # The runtime is a private uv-managed Python; replace only these packages.
        subprocess.run([sys.executable, '-I', '-m', 'pip', '--isolated', '--disable-pip-version-check', 'install',
                        '--no-deps', '--require-hashes', '--only-binary=:all:', '--break-system-packages',
                        '--index-url', INDEX, '-r', str(requirements)], check=True, env=env, timeout=1800)
    verify()
    print('Intel GPU runtime installed. GVHMR, HTD Refine, FootMR and HandFlow can now run on this GPU.')


def main():
    with app_lock(ROOT):
        install()
    return 0


if __name__ == '__main__':
    try:
        raise SystemExit(main())
    except (RuntimeError, subprocess.CalledProcessError) as error:
        print('Intel Arc setup failed:', error, file=sys.stderr)
        raise SystemExit(1)
