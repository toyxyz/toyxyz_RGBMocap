"""Apple Silicon: let CUDA-written inference code run on PyTorch MPS.

The models and their vendored sources address the GPU as CUDA. On a Mac without
CUDA, install() redirects device moves (.cuda(), .to('cuda')) and tensors created
with device='cuda' (factories, *_like, new_*, Module.to_empty), a CUDA default device
and autocast('cuda') to MPS, and answers the torch.cuda memory and BF16 queries used
for batch plans, Resource Safety and precision choices from torch.mps. Nothing changes where CUDA
exists. There is no CPU fallback here.

Limits: MPS has no peak-memory counters (current figures are reported instead).
MPS raises a plain RuntimeError when memory runs out; it becomes torch.OutOfMemoryError
(what torch.cuda.OutOfMemoryError names) at module calls, so CUDA OOM recovery runs
for running out inside a model, not for bare tensor operations between models.
"""
import contextlib
import functools
import sys

ACTIVE = False
DEVICE = 'cuda'
LIBRARY = None  # keeps the MPS kernel registrations alive


def detector_device():
    """Ultralytics device argument: the first CUDA device, or MPS when this layer is active."""
    return DEVICE if ACTIVE else 0


def install():
    """Idempotent; a no-op off macOS, with CUDA, or without MPS."""
    global ACTIVE, DEVICE
    if ACTIVE or sys.platform != 'darwin':
        return ACTIVE
    import torch
    if torch.cuda.is_available() or not torch.backends.mps.is_available():
        return False
    import ctypes
    import types
    import psutil
    mps = torch.device('mps')

    def fix(value):
        if isinstance(value, str) and value.startswith('cuda'):
            return mps
        if isinstance(value, torch.device) and value.type == 'cuda':
            return mps
        return value

    # MPS non_blocking copies are unsafe: a CPU read returns before the copy lands, and a CPU
    # source freed right after .to() is read as garbage (SAM 3.1 box scales stall roi_align).
    def blocking(args, kwargs):
        if kwargs.get('non_blocking'):
            kwargs['non_blocking'] = False
        # The first positional bool of every .to() overload is non_blocking.
        for index, arg in enumerate(args):
            if isinstance(arg, bool):
                return (*args[:index], False, *args[index + 1:]), kwargs
        return args, kwargs

    for cls in (torch.Tensor, torch.nn.Module):
        def to(self, *args, _to=cls.to, **kwargs):
            args, kwargs = blocking(tuple(map(fix, args)), {key: fix(value) for key, value in kwargs.items()})
            return _to(self, *args, **kwargs)
        cls.to = to
        cls.cuda = lambda self, *args, **kwargs: self.to(mps)
    copy = torch.Tensor.copy_
    torch.Tensor.copy_ = lambda self, src, non_blocking=False: copy(self, src)

    # Low Memory retries and batch halving catch torch.cuda.OutOfMemoryError, which MPS never raises.
    def converting(function):
        @functools.wraps(function)
        def call(*args, **kwargs):
            try:
                return function(*args, **kwargs)
            except RuntimeError as error:
                if type(error) is not RuntimeError or not str(error).startswith('MPS backend out of memory'):
                    raise
                raise torch.OutOfMemoryError(str(error)).with_traceback(error.__traceback__) from None
        return call
    torch.nn.Module.__call__ = converting(torch.nn.Module.__call__)

    # Stage retries also see it when it is raised outside any module call (a bare Tensor.to in
    # SAM 3D Body's ray conditioning stopped ExMR's body features instead of retrying).
    from . import memory_mode
    stage_run = memory_mode.run
    memory_mode.run = functools.wraps(stage_run)(
        lambda stage, operation, fast_gib, emit=None: stage_run(stage, converting(operation), fast_gib, emit))

    def remap(function):
        @functools.wraps(function)
        def call(*args, **kwargs):
            if 'device' in kwargs:
                kwargs['device'] = fix(kwargs['device'])
            return function(*args, **kwargs)
        return call

    # Factories such as torch.zeros(..., device='cuda') never pass through .to().
    from torch.utils._device import _device_constructors
    from torch.jit import _builtins
    builtins = _builtins._get_builtin_table()
    likes = ('zeros_like', 'ones_like', 'empty_like', 'full_like', 'rand_like', 'randn_like', 'randint_like')
    for function in (*_device_constructors(), *(getattr(torch, name) for name in likes)):
        name = getattr(function, '__name__', None)
        if name and getattr(torch, name, None) is function:
            wrapper = remap(function)
            # TorchScript (timm's scripted activations) must still see the ATen op.
            if id(function) in builtins:
                _builtins._register_builtin(wrapper, builtins[id(function)])
            setattr(torch, name, wrapper)
    for name in ('new_zeros', 'new_ones', 'new_empty', 'new_full', 'new_tensor'):
        setattr(torch.Tensor, name, remap(getattr(torch.Tensor, name)))
    torch.nn.Module.to_empty = remap(torch.nn.Module.to_empty)
    # `with torch.device('cuda'):` and set_default_device('cuda') (SAM 3D Body loading in ExMR).
    from torch.utils import _device
    context_init = _device.DeviceContext.__init__
    _device.DeviceContext.__init__ = lambda self, device: context_init(self, fix(device))
    # Unified memory: pinned host buffers buy nothing, and pinning for MPS fails (DataLoader pin_memory=True).
    torch.Tensor.pin_memory = lambda self, *args, **kwargs: self

    # MPS convolution rejects some strided views (the models crop with x[:, :, :, 32:-32]).
    conv_forward = torch.nn.Conv2d._conv_forward
    torch.nn.Conv2d._conv_forward = lambda self, input, weight, bias: conv_forward(self, input.contiguous(), weight, bias)

    # MPS grid_sample has no border padding (RIFE warps with it). Clamping the grid to the
    # outermost pixel centers and sampling with zero padding reads the same edge pixels.
    functional = torch.nn.functional
    grid_sample = functional.grid_sample

    def border_grid_sample(input, grid, mode='bilinear', padding_mode='zeros', align_corners=None):
        if input.device.type == 'mps' and grid.numel() == 0:
            # MPS asserts on an empty grid (SAM 3 with no point prompts); nothing to sample.
            return input.new_zeros((*input.shape[:2], *grid.shape[1:-1]))
        if padding_mode == 'border' and input.device.type == 'mps':
            if align_corners:
                grid = grid.clamp(-1, 1)
            else:
                limit = 1 - 1 / torch.tensor(input.shape[:1:-1], dtype=grid.dtype, device=grid.device)
                grid = torch.maximum(torch.minimum(grid, limit), -limit)
            padding_mode = 'zeros'
        return grid_sample(input, grid, mode=mode, padding_mode=padding_mode, align_corners=align_corners)
    functional.grid_sample = border_grid_sample

    # MPS attention materializes the whole score matrix (VGGT's global attention over 51 frames
    # asks for 54 GB). Query chunks bound it; softmax rows are independent, so results match.
    sdpa = functional.scaled_dot_product_attention
    seen, allowance, retained = set(), 2 << 30, [0]

    def plain_attention(query, key, value, attn_mask=None, dropout_p=0.0, is_causal=False, scale=None, enable_gqa=False):
        if enable_gqa and key.shape[-3] != query.shape[-3]:
            key = key.repeat_interleave(query.shape[-3] // key.shape[-3], -3)
            value = value.repeat_interleave(query.shape[-3] // value.shape[-3], -3)
        scores = (query @ key.transpose(-2, -1)).float() * (query.shape[-1] ** -0.5 if scale is None else scale)
        if is_causal:
            attn_mask = torch.ones(query.shape[-2], key.shape[-2], dtype=torch.bool, device=query.device).tril()
        if attn_mask is not None:
            scores = scores.masked_fill(~attn_mask, float('-inf')) if attn_mask.dtype == torch.bool else scores + attn_mask
        weights = torch.softmax(scores, dim=-1)
        if dropout_p:
            weights = functional.dropout(weights, dropout_p)
        return weights.to(value.dtype) @ value

    def query_rows(mask, length, start, step):
        return mask[..., start:start + step, :] if mask is not None and mask.dim() >= 2 and mask.shape[-2] == length else mask

    def unfused(query, key, value, attn_mask, dropout_p, is_causal, scale, kwargs):
        # Plain attention holds fp32 scores, their softmax and a cast at once; 64 MiB query pieces
        # keep that small beside the caller's chunk (VGGT's are 1 GiB and ran out at 10 GiB).
        length = query.shape[-2]
        step = max(1, (64 << 20) // (query.numel() // query.shape[-1] // length * key.shape[-2] * 4))
        if is_causal or step >= length:
            return plain_attention(query, key, value, attn_mask, dropout_p, is_causal, scale, **kwargs)
        return torch.cat([plain_attention(query[..., start:start + step, :], key, value, query_rows(attn_mask, length, start, step),
                                          dropout_p, False, scale, **kwargs) for start in range(0, length, step)], dim=-2)

    def attend(query, key, value, attn_mask, dropout_p, is_causal, scale, kwargs):
        # MPS keeps scratch memory for every new attention shape (about 1.5x its fp32 scores) and
        # never frees it, so a growing memory bank (SAM 3.1) exhausts memory. Past a fixed
        # allowance, new shapes use plain matmul and softmax (slower, nothing retained).
        signature = (query.shape, key.shape, value.shape, query.dtype, is_causal, scale, dropout_p > 0,
                     None if attn_mask is None else (attn_mask.shape, attn_mask.dtype))
        if signature not in seen:
            cost = query.numel() // query.shape[-1] * key.shape[-2] * 6
            if retained[0] + cost > allowance:
                return unfused(query, key, value, attn_mask, dropout_p, is_causal, scale, kwargs)
            seen.add(signature)
            retained[0] += cost
        return sdpa(query, key, value, attn_mask=attn_mask, dropout_p=dropout_p, is_causal=is_causal, scale=scale, **kwargs)

    def chunked_attention(query, key, value, attn_mask=None, dropout_p=0.0, is_causal=False, scale=None, **kwargs):
        if query.device.type != 'mps':
            return sdpa(query, key, value, attn_mask=attn_mask, dropout_p=dropout_p, is_causal=is_causal, scale=scale, **kwargs)
        rows, length, width = query.numel() // query.shape[-1], query.shape[-2], key.shape[-2]
        # Memory banks change length every frame. Padding keys to a coarse bucket (masked out)
        # reuses shapes, so the fused kernel stays within the allowance.
        bucket = 1 << max(6, width.bit_length() - 7)
        if (width > 4096 and width % bucket and not is_causal
                and (attn_mask is None or attn_mask.shape[-1] == width)):
            pad = bucket - width % bucket
            key, value = functional.pad(key, (0, 0, 0, pad)), functional.pad(value, (0, 0, 0, pad))
            if attn_mask is None:
                attn_mask = query.new_zeros(width + pad)
                attn_mask[width:] = float('-inf')
            else:
                attn_mask = functional.pad(attn_mask, (0, pad), value=False if attn_mask.dtype == torch.bool else float('-inf'))
            width += pad
        # 64 MiB score chunks; huge calls (VGGT over many frames) take up to 128 chunks of <= 1 GiB.
        scores = rows * width * 4
        budget = min(1 << 30, max(1 << 26, scores >> 7))
        if is_causal or scores <= budget:
            return attend(query, key, value, attn_mask, dropout_p, is_causal, scale, kwargs)
        step = max(1, budget * length // scores)
        return torch.cat([attend(query[..., start:start + step, :], key, value, query_rows(attn_mask, length, start, step),
                                 dropout_p, False, scale, kwargs) for start in range(0, length, step)], dim=-2)
    functional.scaled_dot_product_attention = chunked_attention

    # MPS has no fused linear + activation (SAM 3's ViT MLP calls it). CUDA's epilogue uses tanh GELU.
    def addmm_activation(bias, mat1, mat2, *, beta=1, alpha=1, use_gelu=False):
        y = torch.addmm(bias, mat1, mat2, beta=beta, alpha=alpha)
        return functional.gelu(y, approximate='tanh') if use_gelu else torch.relu(y)
    global LIBRARY
    LIBRARY = torch.library.Library('aten', 'IMPL')
    LIBRARY.impl('_addmm_activation', addmm_activation, 'MPS')

    # Device-side asserts (SAM 3 checks box shapes): evaluate on the host instead.
    def assert_async(value, message='Expected a nonzero value'):
        if not bool(value.item()):
            raise RuntimeError(message)
    LIBRARY.impl('_assert_async', assert_async, 'MPS')
    LIBRARY.impl('_assert_async.msg', assert_async, 'MPS')

    fraction = [1.0]

    def total():
        return torch.mps.recommended_max_memory()

    libc = ctypes.CDLL(None)

    def reclaimable():
        # What macOS can hand out without swapping (memory_pressure's free percentage). psutil
        # counts only free and inactive pages: half of that, which capped ExMR below its need.
        level, size = ctypes.c_int(0), ctypes.c_size_t(ctypes.sizeof(ctypes.c_int))
        if libc.sysctlbyname(b'kern.memorystatus_level', ctypes.byref(level), ctypes.byref(size), None, 0):
            return psutil.virtual_memory().available
        return psutil.virtual_memory().total * level.value // 100

    def mem_get_info(*args):
        # Unified memory: other applications' use of system RAM also limits the GPU.
        return max(0, min(total() - torch.mps.driver_allocated_memory(), reclaimable())), total()

    def set_fraction(value, *args):
        fraction[0] = float(value)
        torch.mps.set_per_process_memory_fraction(max(0.0, min(2.0, fraction[0])))

    cuda = torch.cuda
    cuda.is_available = lambda: True
    cuda.is_initialized = lambda: True
    cuda.device_count = lambda: 1
    cuda.current_device = lambda: 0
    cuda.get_device_name = lambda *args: 'Apple MPS'
    cuda.get_device_properties = lambda *args: types.SimpleNamespace(
        name='Apple MPS', total_memory=total(), major=cuda.get_device_capability()[0], minor=0)
    cuda.mem_get_info = mem_get_info
    cuda.memory_allocated = lambda *args: torch.mps.current_allocated_memory()
    cuda.memory_reserved = lambda *args: torch.mps.driver_allocated_memory()
    cuda.max_memory_allocated = lambda *args: torch.mps.current_allocated_memory()
    cuda.max_memory_reserved = lambda *args: torch.mps.driver_allocated_memory()
    cuda.reset_peak_memory_stats = lambda *args: None
    cuda.get_per_process_memory_fraction = lambda *args: fraction[0]
    cuda.set_per_process_memory_fraction = set_fraction
    cuda.empty_cache = torch.mps.empty_cache
    cuda.synchronize = lambda *args: torch.mps.synchronize()
    # One in-order MPS queue: waiting on the "current stream" waits on the device.
    cuda.current_stream = lambda *args, **kwargs: types.SimpleNamespace(synchronize=torch.mps.synchronize)
    # One GPU: device selection is a no-op. A class, because torch's loaders isinstance-check it.
    class device(contextlib.nullcontext):
        def __init__(self, *args, **kwargs):
            super().__init__()
    cuda.device = device

    class Float64OnCpu(torch.nn.Module):
        """A CUDA-loaded TorchScript module, moved to the CPU for good at its first float64
        failure (SAM 3D Body's MHR skeleton always uses double precision)."""

        def __init__(self, module):
            super().__init__()
            self.module, self.on_cpu = module, False

        def _apply(self, fn, recurse=True):
            return self if self.on_cpu else super()._apply(fn, recurse)

        def forward(self, *args, **kwargs):
            if not self.on_cpu:
                try:
                    return self.module(*args, **kwargs)
                except RuntimeError as error:
                    if 'float64' not in str(error):
                        raise
                    self.module, self.on_cpu = self.module.cpu(), True
            device = next(value.device for value in (*args, *kwargs.values()) if torch.is_tensor(value))
            args, kwargs = torch.utils._pytree.tree_map(
                lambda value: value.cpu() if torch.is_tensor(value) else value, (args, kwargs))
            return torch.utils._pytree.tree_map(
                lambda value: value.to(device) if torch.is_tensor(value) else value, self.module(*args, **kwargs))

    # Tensors saved on CUDA restore to MPS whatever map_location says (HaMeR's checkpoint gives none).
    serialization = torch.serialization
    restore = serialization.default_restore_location
    serialization.default_restore_location = lambda storage, location: restore(
        storage, 'mps' if location.startswith('cuda') else location)

    # map_location='cuda' loads onto MPS instead.
    for owner in (torch, torch.jit):
        def load(*args, _load=owner.load, _script=owner is torch.jit, **kwargs):
            location = kwargs.get('map_location', args[1] if len(args) > 1 else None)
            if len(args) > 1:
                args = (args[0], fix(args[1]), *args[2:])
            if 'map_location' in kwargs:
                kwargs['map_location'] = fix(kwargs['map_location'])
            result = _load(*args, **kwargs)
            return Float64OnCpu(result) if _script and fix(location) is mps else result
        owner.load = functools.wraps(owner.load)(load)
    cuda.set_device = lambda *args: None

    @functools.lru_cache(maxsize=1)
    def bf16(*args, **kwargs):
        try:
            one = torch.ones(2, 2, device=mps, dtype=torch.bfloat16)
            return (one @ one).sum().item() == 8
        except (RuntimeError, TypeError):
            return False
    cuda.is_bf16_supported = bf16
    # CUDA code reads capability 8 as native BF16. Below it FlowHMR runs SAM 3D Body in FP16,
    # whose tokens on MPS drift far from the CPU's (cosine 0.8) and flatten the motion.
    cuda.get_device_capability = lambda *args: (8, 0) if bf16() else (0, 0)

    # autocast('cuda') would be disabled without CUDA; run it on MPS so models keep their
    # CUDA precision (VGGT-Omega OPT needs BF16 autocast with its BF16 weights).
    from torch.amp import autocast_mode
    autocast_init = autocast_mode.autocast.__init__

    def autocast_on_mps(self, device_type, *args, **kwargs):
        autocast_init(self, 'mps' if device_type == 'cuda' else device_type, *args, **kwargs)
    autocast_mode.autocast.__init__ = autocast_on_mps
    ACTIVE, DEVICE = True, 'mps'
    return True
