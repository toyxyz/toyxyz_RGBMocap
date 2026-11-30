"""GPU smoke test for the ROCm spike: compares float32 ops on the GPU against the CPU.

Exit code 0 = GPU usable and all float32 comparisons within tolerance.
Half and bfloat16 results are informational (GVHMR's body path is float32).
"""
import json
import sys
import time

import torch
import torch.nn.functional as F

report = dict(torch=torch.__version__, hip=getattr(torch.version, 'hip', None), cuda=torch.version.cuda)
print(json.dumps(report))
if not torch.cuda.is_available():
    print('FAIL: torch.cuda.is_available() is False')
    sys.exit(2)

device = torch.device('cuda:0')
free, total = torch.cuda.mem_get_info()
report.update(device=torch.cuda.get_device_name(0), capability=list(torch.cuda.get_device_capability(0)),
              total_gib=round(total / 1024**3, 2), free_gib=round(free / 1024**3, 2),
              bf16_reported=bool(torch.cuda.is_bf16_supported()))
print(json.dumps(report))

torch.manual_seed(0)
x_img = torch.randn(2, 3, 224, 224)
weight = torch.randn(64, 3, 7, 7) * 0.05
tokens = torch.randn(2, 8, 197, 64)
grid = torch.rand(2, 56, 56, 2) * 2 - 1
a, b = torch.randn(1024, 1024), torch.randn(1024, 1024)

CASES = {
    'matmul': (lambda a, b: a @ b, (a, b)),
    'conv2d': (lambda x, w: F.conv2d(x, w, stride=2, padding=3), (x_img, weight)),
    'attention': (lambda t: F.scaled_dot_product_attention(t, t, t), (tokens,)),
    'layer_norm_gelu': (lambda t: F.gelu(F.layer_norm(t, t.shape[-1:])), (tokens,)),
    'interpolate': (lambda x: F.interpolate(x, scale_factor=2, mode='bilinear', align_corners=False), (x_img,)),
    'max_pool2d': (lambda x: F.max_pool2d(x, 3, 2, 1), (x_img,)),
    'grid_sample': (lambda x, g: F.grid_sample(x, g, align_corners=False), (x_img, grid)),
    'svd': (lambda m: torch.linalg.svdvals(m[:64, :64]), (a,)),
}

failed = []
with torch.inference_mode():
    for name, (fn, args) in CASES.items():
        expected = fn(*args)
        try:
            gpu_args = [arg.to(device) for arg in args]
            start = time.perf_counter(); first = fn(*gpu_args); torch.cuda.synchronize()
            first_s = time.perf_counter() - start
            start = time.perf_counter(); again = fn(*gpu_args); torch.cuda.synchronize()
            second_s = time.perf_counter() - start
            diff = (first.cpu() - expected).abs().max().item()
            scale = expected.abs().max().item()
            repeat = (first - again).abs().max().item()
            ok = diff <= 1e-4 + 1e-3 * scale
            print(f'{"ok  " if ok else "FAIL"} {name}: max|gpu-cpu|={diff:.3e} (scale {scale:.3e}), '
                  f'gpu repeat diff={repeat:.3e}, first call {first_s:.2f}s, second {second_s:.4f}s')
            if not ok:
                failed.append(name)
        except Exception as exc:  # report every op instead of stopping at the first
            print(f'FAIL {name}: {type(exc).__name__}: {exc}')
            failed.append(name)

    for label, dtype in (('half', torch.float16), ('bfloat16', torch.bfloat16)):
        try:
            with torch.autocast('cuda', dtype=dtype):
                out = F.conv2d(x_img.to(device), weight.to(device), stride=2, padding=3)
                out = F.scaled_dot_product_attention(tokens.to(device), tokens.to(device), tokens.to(device)) + out.mean()
            torch.cuda.synchronize()
            print(f'info {label} autocast conv2d+attention: ran, finite={bool(torch.isfinite(out.float()).all())}')
        except Exception as exc:
            print(f'info {label} autocast conv2d+attention: {type(exc).__name__}: {exc}')

try:
    torch.cuda.set_per_process_memory_fraction(0.9)
    print('ok   set_per_process_memory_fraction(0.9)')
except Exception as exc:
    print(f'FAIL set_per_process_memory_fraction: {type(exc).__name__}: {exc}')
    failed.append('memory_fraction')

print('RESULT:', 'PASS' if not failed else 'FAIL ' + ', '.join(failed))
sys.exit(1 if failed else 0)
