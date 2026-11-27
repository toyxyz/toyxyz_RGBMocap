# Intel Arc GPUs (experimental)

RGB MoCap targets NVIDIA CUDA. `Setup_IntelArc.cmd` lets the GVHMR pipeline run on
Intel Arc graphics through PyTorch's Intel GPU (XPU) backend instead.

## What runs

| Works on Intel Arc | Still requires NVIDIA CUDA |
| --- | --- |
| GVHMR, Find person (Default tracker), HTD Refine, FootMR, HandFlow, Motion Correction, FBX/BVH/Blender export | ExMR, FlowHMR, MAMMA, PromptHMR, GEM-X, SAM 3.1, PEAR, camera alignment |

The CUDA-only models use locally built CUDA kernels, CUDA graphs, CUDA-only
libraries or native CUDA bfloat16, or need more memory than typical Arc cards provide.
ExMR, MAMMA, PromptHMR, GEM-X and SAM 3.1 keep their own CUDA runtimes and report
that an NVIDIA GPU is required. FlowHMR shares the switched runtime, so it attempts
to run on the Intel GPU; it is untested there and needs 10–15 GiB of VRAM.

## Install

1. Run the normal `install.cmd` and prepare GVHMR's files in **Model Manager**.
2. Update the Intel Arc graphics driver.
3. Close RGB MoCap and run `Setup_IntelArc.cmd`.

The setup replaces the shared runtime's `torch 2.7.1+cu128` and `torchvision 0.22.1+cu128`
with the `+xpu` builds of the same releases and Intel's runtime libraries, all
hash-pinned from `download.pytorch.org/whl/xpu`. No other package changes. It then
checks that PyTorch can use the GPU.

`install.cmd --verify-all` restores the CUDA wheels. `update.cmd` may also restore
them, so rerun `Setup_IntelArc.cmd` after updating.

## How it works

The app and its third-party models address the GPU as `cuda` throughout.
When the shared runtime holds the XPU build, `runtime_registry.activate()` accepts
it in place of the pinned CUDA build and calls `mocap/xpu_compat.py`, which:

- maps `device='cuda'`, `.to('cuda')`, `.cuda()` and `torch.load` CUDA locations to the Intel GPU in every thread;
- points `torch.cuda` queries (availability, memory, streams, seeds, autocast) at `torch.xpu`;
- converts float64 data to float32 when it moves to the GPU, because Arc A-series GPUs have no FP64 kernels.

It does nothing with the CUDA build, so NVIDIA installations are unchanged.
Set `RGB_MOCAP_DEVICE=cuda` to switch it off.

The setup also adds `rgbmocap_intel_libmmd.pth` to the runtime. Some Windows systems
carry an old 32-bit `libmmd.dll` in `System32` that makes `import torch` fail with
`WinError 193`; the startup file loads the runtime's own 64-bit copy first.

## Limitations

- Resource Safety's VRAM allocator cap is not enforced: the XPU allocator has no
  per-process memory fraction. Out-of-memory recovery still works.
- The first run of each stage is slower while the driver compiles GPU kernels.
- Processing times and memory heuristics were measured on an RTX 5090.
- Only the configuration below has been tested.

## Tested configuration

Intel Arc A750 (8 GB), Windows 10 Home 22H2 (19045), Intel graphics driver
32.0.101.8861, 32 GB RAM. 23-second bundled sample (`docs/samples/motion-capture.mp4`,
690 frames at 30 fps), fresh project:

| Stage | Time | Peak GPU allocation |
| --- | ---: | ---: |
| Find person | 72 s | 0.42 GiB |
| Track | 49 s | 0.41 GiB |
| 2D features | 78 s | 2.79 GiB |
| GVHMR | 15 s | 0.23 GiB |
| HTD Refine: PVA-Net | 84 s | 5.05 GiB |
| HTD Refine: optimization | 208 s | 0.22 GiB |
| FootMR | 59 s | 2.79 GiB |
| HandFlow | 110 s | 2.76 GiB |
| BVH export | 27 s | 0 |

Times are from one run and vary between runs; an earlier run of the same stages
took 127 s for the HTD optimization and 65 s for HandFlow. In one of three runs,
tracking stopped partway with no error and succeeded when rerun; the cause was not
identified.

The reconstructed skeleton was checked against the video frames, FootMR changed only
the ankles, HandFlow animated the fingers without changing the body, and the export
contained all 690 frames with finger joints.
