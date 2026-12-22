"""Run the CUDA-written PyTorch pipelines on an Intel GPU (PyTorch XPU backend).

Experimental Intel Arc support, enabled by Setup_IntelArc.cmd. The app and its third-party
models address the GPU as ``cuda`` in hundreds of places. Instead of editing each
one, ``install()`` rewrites CUDA device requests to ``xpu`` at runtime:

* a global TorchFunctionMode maps ``device='cuda'``, ``.to('cuda')`` and
  ``Tensor.cuda()`` to the XPU device, in every thread;
* ``torch.cuda.*`` queries (availability, memory, streams, seeds) are pointed at
  their ``torch.xpu`` equivalents;
* ``torch.autocast('cuda')`` and ``torch.load(map_location='cuda')`` are remapped.

runtime_registry.activate() calls ``install()``; it does nothing unless the runtime
has an XPU build of PyTorch, so the stock NVIDIA install behaves exactly as before.
Set ``RGB_MOCAP_DEVICE=cuda`` to disable it explicitly.
"""
from __future__ import annotations

import ctypes
import os
import re
import sys
import threading

ACTIVE = False
_CUDA_STR = re.compile(r'^cuda(:\d+)?$')


def _preload_runtime_dlls():
    """Load the runtime's own Intel compiler DLLs before torch does.

    Some Windows machines carry an old 32-bit libmmd.dll in System32 (left by
    other installers). Windows resolves torch's dependency to that copy and the
    import fails with WinError 193, so load the 64-bit copy shipped with the
    runtime first; later lookups by name then reuse the loaded module.
    """
    if os.name != 'nt':
        return
    folder = os.path.join(sys.prefix, 'Library', 'bin')
    for name in ('libmmd.dll', 'svml_dispmd.dll', 'libircmd.dll'):
        path = os.path.join(folder, name)
        if os.path.isfile(path):
            try:
                ctypes.WinDLL(path)
            except OSError:
                pass


def xpu_build_present():
    """True when the active runtime holds an XPU PyTorch build (no torch import)."""
    try:
        import importlib.metadata as metadata
        return metadata.version('torch').endswith('+xpu')
    except Exception:
        return False


def _wanted():
    return os.environ.get('RGB_MOCAP_DEVICE', 'auto').lower() in ('auto', 'xpu') and xpu_build_present()


def install():
    """Activate the CUDA->XPU redirection. Safe to call more than once."""
    global ACTIVE
    if ACTIVE or not _wanted():
        return ACTIVE
    _preload_runtime_dlls()
    import torch
    if torch.version.cuda or not hasattr(torch, 'xpu') or not torch.xpu.is_available():
        return False
    _patch_cuda_namespace(torch)
    _patch_autocast(torch)
    _patch_load(torch)
    _install_device_mode(torch)
    ACTIVE = True
    return True


# --------------------------------------------------------------------------
# Device rewriting

def _fix_device(torch, value):
    if isinstance(value, torch.device):
        if value.type == 'cuda':
            return torch.device('xpu', value.index) if value.index is not None else torch.device('xpu')
        return value
    if isinstance(value, str) and _CUDA_STR.match(value):
        return 'xpu' + value[4:]
    return value


def _install_device_mode(torch):
    from torch.overrides import TorchFunctionMode

    tensor_cuda = torch.Tensor.cuda

    class CudaToXpu(TorchFunctionMode):
        def __torch_function__(self, func, types, args=(), kwargs=None):
            kwargs = dict(kwargs or {})
            if func is tensor_cuda:
                device = args[1] if len(args) > 1 else kwargs.pop('device', None)
                if isinstance(device, int):
                    device = torch.device('xpu', device)
                device = _fix_device(torch, device) if device is not None else torch.device('xpu')
                return args[0].to(device, non_blocking=kwargs.get('non_blocking', False))
            if 'device' in kwargs:
                kwargs['device'] = _fix_device(torch, kwargs['device'])
            args = tuple(_fix_device(torch, a) for a in args)
            return func(*args, **kwargs)

    if not getattr(torch.xpu.get_device_properties(0), 'has_fp64', True):
        CudaToXpu = _with_fp64_downcast(torch, CudaToXpu)

    mode = CudaToXpu()
    mode.__enter__()  # the main thread keeps it for the life of the process

    # Torch function modes are thread-local: enter the mode in every new thread too.
    original = threading.Thread._bootstrap_inner

    def bootstrap_inner(self):
        with CudaToXpu():
            original(self)

    threading.Thread._bootstrap_inner = bootstrap_inner
    torch.Tensor.is_cuda = property(lambda self: self.device.type in ('cuda', 'xpu'))


def _with_fp64_downcast(torch, base):
    """Keep float64 data off GPUs without FP64 hardware (Arc A-series).

    CUDA code often moves NumPy float64 arrays straight to the GPU. Kernels for
    float64 are missing on these GPUs, so convert to float32 on the CPU side of
    the transfer, where it is cheap and always supported.
    """
    narrow = {torch.float64: torch.float32, torch.complex128: torch.complex64}
    transfers = {torch.Tensor.to, torch.Tensor.cuda, torch.Tensor.xpu}
    creators = {torch.tensor, torch.as_tensor}

    def on_xpu(value):
        if isinstance(value, torch.device):
            return value.type == 'xpu'
        return isinstance(value, str) and value.startswith(('xpu', 'cuda'))

    class Downcast(base):
        def __torch_function__(self, func, types, args=(), kwargs=None):
            kwargs = dict(kwargs or {})
            if func in transfers and args and isinstance(args[0], torch.Tensor):
                target = kwargs.get('device', args[1] if len(args) > 1 else None)
                if func is not torch.Tensor.to or on_xpu(target) or args[0].device.type == 'xpu':
                    source = args[0]
                    if source.dtype in narrow and source.device.type != 'xpu':
                        source = source.to(narrow[source.dtype])
                    args = (source, *(narrow.get(a, a) if isinstance(a, torch.dtype) else a for a in args[1:]))
                    if kwargs.get('dtype') in narrow:
                        kwargs['dtype'] = narrow[kwargs['dtype']]
            elif func in creators and on_xpu(kwargs.get('device')):
                dtype = kwargs.get('dtype')
                if dtype in narrow:
                    kwargs['dtype'] = narrow[dtype]
                elif dtype is None:
                    device = kwargs.pop('device')
                    value = func(*args, **kwargs)
                    if value.dtype in narrow:
                        value = value.to(narrow[value.dtype])
                    return value.to(_fix_device(torch, device))
            elif kwargs.get('dtype') in narrow and on_xpu(kwargs.get('device')):
                kwargs['dtype'] = narrow[kwargs['dtype']]
            return super().__torch_function__(func, types, args, kwargs)

    return Downcast


# --------------------------------------------------------------------------
# torch.cuda namespace

def _patch_cuda_namespace(torch):
    cuda, xpu = torch.cuda, torch.xpu

    def alias(name, target=None):
        value = getattr(xpu, target or name, None)
        if value is not None:
            setattr(cuda, name, value)

    for name in ('is_available', 'device_count', 'current_device', 'set_device',
                 'get_device_name', 'get_device_properties', 'synchronize', 'empty_cache',
                 'memory_allocated', 'max_memory_allocated', 'memory_reserved',
                 'max_memory_reserved', 'reset_peak_memory_stats', 'mem_get_info',
                 'memory_stats', 'manual_seed', 'manual_seed_all', 'seed', 'seed_all',
                 'initial_seed', 'get_rng_state', 'set_rng_state', 'get_rng_state_all',
                 'set_rng_state_all', 'is_initialized', 'init', 'Stream', 'Event',
                 'current_stream', 'stream', 'device', 'device_of', 'StreamContext',
                 'is_bf16_supported'):
        alias(name)
    cuda._lazy_init = getattr(xpu, '_lazy_init', lambda: None)
    if not hasattr(xpu, 'reset_peak_memory_stats'):
        cuda.reset_peak_memory_stats = lambda device=None: None
    cuda.reset_max_memory_allocated = getattr(xpu, 'reset_peak_memory_stats', lambda device=None: None)
    # The XPU allocator has no per-process cap; remember the requested fraction so
    # callers that size batches from it keep the app's intended headroom.
    fraction = {'value': 1.0}

    def set_per_process_memory_fraction(value, device=None):
        fraction['value'] = float(value)

    cuda.set_per_process_memory_fraction = set_per_process_memory_fraction
    cuda.get_per_process_memory_fraction = lambda device=None: fraction['value']
    cuda.ipc_collect = lambda: None

    def get_device_capability(device=None):
        # Callers use this to decide on bfloat16 paths; Ampere (8.0) is the usual threshold.
        return (8, 0) if xpu.is_bf16_supported() else (7, 5)

    cuda.get_device_capability = get_device_capability
    cuda.get_arch_list = lambda: ['xpu']
    cuda.OutOfMemoryError = torch.OutOfMemoryError


def _patch_autocast(torch):
    from torch.amp import autocast_mode

    original = autocast_mode.autocast.__init__

    def __init__(self, device_type, *args, **kwargs):
        if device_type == 'cuda':
            device_type = 'xpu'
        original(self, device_type, *args, **kwargs)

    autocast_mode.autocast.__init__ = __init__
    for name in ('is_autocast_enabled', 'get_autocast_dtype'):
        fn = getattr(torch, name, None)
        if fn is None:
            continue

        def wrapper(device_type='cuda', _fn=fn):
            return _fn('xpu' if device_type == 'cuda' else device_type)

        setattr(torch, name, wrapper)


def _patch_load(torch):
    from torch.serialization import default_restore_location
    original = torch.load

    def restore(storage, location):
        # Checkpoints saved on an NVIDIA GPU tag their storages 'cuda:N'.
        if location.startswith('cuda'):
            location = 'xpu' + location[4:]
        return default_restore_location(storage, location)

    def load(*args, **kwargs):
        location = kwargs.get('map_location', args[1] if len(args) > 1 else None)
        if location is None:
            kwargs['map_location'] = restore
        elif not callable(location) and not isinstance(location, dict):
            location = _fix_device(torch, location)
            if len(args) > 1:
                args = (args[0], location, *args[2:])
            else:
                kwargs['map_location'] = location
        return original(*args, **kwargs)

    torch.load = load
