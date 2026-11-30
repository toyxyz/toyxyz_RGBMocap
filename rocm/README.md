# ROCm spike: GVHMR on an AMD RX 9070 XT

Throwaway test of whether GVHMR (static camera) runs on a Radeon RX 9070 XT
(gfx1201) with a ROCm build of PyTorch. Nothing here is part of the installer.
It hand-patches one installed checkout; the dual-backend `--rocm` design is only
worth building if this passes.

Nothing in this folder has been run on AMD hardware. The script was syntax-checked
and its helper tested on a machine without an AMD GPU.

**Budget:** 4-6 hours of hands-on time in total. Stop when it runs out and fill
in the results below either way.

## What the script changes

`rocm/spike.sh swap a|b` works on a checkout where `./install.sh` already succeeded:

- Deletes `torch` and `torchvision` from `runtime/` (the shared Python 3.10
  runtime used by GVHMR) and installs the ROCm wheels from the official PyTorch
  index, checked against pinned SHA-256 hashes.
- Rewrites the torch pin in `mocap/runtime_registry.py`, because the app rejects
  any torch whose version string differs from the pin.
- Updates `registry_sha256` in `.setup/git-runtime-state.json`, because the
  launcher refuses to start when the registry hash differs from the install state.

Originals are kept in `.setup/rocm-spike/`. The ExMR runtime (`runtime_exmr/`) and
the generic `triton` package are left untouched; `torch.compile` is not tested.
The working tree is dirty afterwards, so `./update.sh` will refuse to run until
`rocm/spike.sh restore`.

| Attempt | torch | torchvision | Bundled ROCm | Status on this card |
| --- | --- | --- | --- | --- |
| `a` | 2.7.1+rocm6.3 | 0.22.1+rocm6.3 | 6.3.0 | Upstream's exact torch version. Contains gfx1201 kernels, but AMD does not list the card for ROCm 6.3. |
| `b` | 2.9.0+rocm6.4 | 0.24.0+rocm6.4 | 6.4.2 | First wheel on a ROCm release that officially supports the RX 9070 series. Moves torch two minor versions. |

## Steps

1. Install the host tools. Upstream documents Ubuntu packages only
   (`docs/LINUX.md`). On Fedora the equivalents should be roughly the following;
   this mapping is not verified on Fedora 45, so trust `preflight` over this list:

   ```sh
   sudo dnf install git curl gcc-c++ make cmake ffmpeg-free glx-utils \
     mesa-libGL mesa-libEGL mesa-libGLU libxkbcommon-x11 xcb-util-cursor \
     xcb-util-wm xcb-util-image xcb-util-keysyms xcb-util-renderutil
   ```

2. Clone this branch into a dedicated folder and check the host:

   ```sh
   rocm/spike.sh preflight
   ```

   `/dev/kfd` must be accessible to your user (usually the `render` group; log
   out and back in after adding yourself).

3. Run the normal install. It downloads the CUDA wheels first (about 8.1 GiB,
   32.3 GiB free space required); the spike replaces only torch afterwards.

   ```sh
   ./install.sh
   ```

4. Attempt `a`, then the smoke test. Give this attempt about an hour.

   ```sh
   rocm/spike.sh swap a
   rocm/spike.sh smoke
   ```

   The smoke test compares float32 operations on the GPU against the CPU and
   prints `RESULT: PASS` or `RESULT: FAIL`. If the GPU is not usable or it fails,
   run `rocm/spike.sh swap b` and `rocm/spike.sh smoke` again.

5. Launch the app with `./RGBMoCap.sh`, select **GVHMR** and open **Model
   Manager**. For the first run turn **HTD Refine**, **FootMR** and **HandFlow**
   off, so only the body model files are needed: the GVHMR, HMR2 and ViTPose
   checkpoints and `SMPLX_NEUTRAL.npz`. SMPL-X v1.1 needs a registration with its
   provider and a manual import; allow time for that.

6. Open a short clip (5-10 s, one person, fixed camera), run **Find person** and
   **Reconstruct 3D**, then export. For scale, upstream measured about 2 minutes
   for a 7 s clip on an RTX 5090 with every add-on enabled.

7. Repeat step 6 in a second new project with the same clip and compare the two
   exports. If the second run finishes almost instantly it reused cached stages
   and proves nothing; rename the checkout's `cache/` folder and run it again.
   (How the app shares caches between projects was not checked.)

If a job is stopped after about 3 minutes with a stall message, the app's guard
(180 s without output or CPU activity) probably fired while MIOpen compiled
kernels on first use. Retry once, since compiled kernels are cached, then try
`MIOPEN_FIND_MODE=FAST ./RGBMoCap.sh`. Record which was needed.

## Pass bar

- The exported motion looks right against the video.
- Two runs of the same clip agree.

This does not show numeric parity with CUDA; there is no reference run.

## Undo

```sh
rocm/spike.sh restore        # registry and install state
./install.sh --verify-all    # should detect the changed runtime and reinstall the CUDA wheels
```

## Results

Fill in and keep; this becomes the compatibility report.

- Date:
- Fedora version / kernel (`uname -r`):
- Checkout commit (`git rev-parse --short HEAD`):
- `preflight` output:
- Attempt `a` smoke output (paste, including the two JSON lines):
- Attempt `b` needed? Smoke output:
- GVHMR run: clip length and resolution / completed? / wall time / errors:
- Stall guard fired? What fixed it:
- First-run versus second-run time (MIOpen warm-up):
- Peak VRAM if observed:
- Export looks right against the video (which format was exported):
- Two runs agree (how compared):
- Add-ons tried afterwards (HTD Refine, FootMR, HandFlow) and outcome:
- Hours spent:
- Verdict: works / works with caveats / does not work
