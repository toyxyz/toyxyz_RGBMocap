# macOS on Apple Silicon (experimental)

The macOS installer uses the same pinned runtime profiles as Windows and
Linux, with separate hash-checked wheels for Apple Silicon and no CUDA
packages. Models run on the GPU through PyTorch MPS. This port lives on the
`macos_support` branch, which extends `linux_support`, and has been tested on
one machine only. Treat it as a preview and compare important results with a
Windows or Linux run.

## Status

Tested on an Apple M5 Max (36 GiB) with macOS 26.6. Each stage below completed
without errors through the app's worker on a 300-frame, 1080x1920 clip. The
results were not compared numerically with a CUDA run.

| Feature | Status | Time for 300 frames |
| --- | --- | --- |
| Installation and `--verify-all` | Works | About 6 minutes |
| App, timeline, video preview with audio | Works | |
| 3D viewport: SMPL-X mesh and bone overlay | Works | Real time |
| GVHMR reconstruction | Works | 17 s tracking, 44 s reconstruction |
| Find person | Works | 22 s |
| HTD Refine | Works | 35 s and 136 s |
| FootMR | Works | 24 s |
| HandFlow | Works | 33 s |
| RIFE frame interpolation before reconstruction | Works | 6 s for a 4-second range |
| Contact correction (native module) | Runs | 1 s |
| ExMR keypoint preprocessing | Works | 54 s |
| ExMR with a moving camera | Works | About 9 minutes for 16 s at 720p |
| FlowHMR with a moving camera | Works | 10 minutes for 16 s at 720p |
| FBX and BVH export | Works | Under 1 s |
| Compatibility FBX and Blender project export, one or several people | Works with Blender 5.1.2 | 1 to 3 s |
| Character import | Works with Blender 5.2.0 | A rigged, textured Mixamo-style FBX |
| Imported character preview | Works | NumPy skinning on OpenGL 4.1 |
| Character retargeting to a Mixamo-style FBX | Works with Blender 5.2.0 | 6 s; the FBX has the mesh, 27 bones and a 300-frame action |
| Preview MP4 (`preview` command) | Works | 7 s; video beside the 3D viewport |
| Live bone stream to Blender | Works with Blender 5.2.0 | Real time; 300 poses at 30 Hz |
| Track Face | Works | 38 s for 480 frames at 720p, on the CPU |
| MAMMA, PromptHMR, GEM-X, Unreal Live Link sender | Not available (Windows tooling) | |

The retargeting, preview and stream rows used a GVHMR take made with a
stand-in SMPL-X model, so they check the pipeline, not the motion.

Reconstruction was also run from the app's own controls: one person with
GVHMR, FootMR and HandFlow, and several people after **Find person** on a
four-dancer clip.

### After merging main (December 2026)

The branch was merged with `main` at 90f5a4f and checked again on an Apple M5
(24 GiB) with macOS 27.0, using runtimes that were already installed.

| Check | Result |
| --- | --- |
| Unit tests | 221 run, none fail |
| App start | Starts without errors |
| GVHMR reconstruction, FBX export and preview MP4, 2.3-second clip | Works |
| Body Contact, Stay in Place, GEM-X smoothing, Original FPS, ViDiHand2, object tracking | Not tested |
| Camera alignment (MAMMA gravity), VGGT-Omega OPT | Not available (Windows tooling) |

### Apple GPU support (December 2026)

ExMR, FlowHMR, SAM 3.1, SAM 3D Body, VGGT-Omega and Track Object were then run
on the GPU on the same Mac, with SAM 3D Body, VGGT-Omega, SMPL-X, MANO and
SMPL-H installed. The network rows compare MPS with the CPU on seeded synthetic
inputs. The camera rows use synthetic rotations of a fixed-camera clip, so the
true camera is known.

| Check | Result |
| --- | --- |
| Unit tests | 231 run, none fail |
| Installation and `--verify-all` | Works |
| FlowHMR motion network, 300 frames, 20 steps | 8.3 s on MPS, 12.5 s on CPU; outputs agree within 1e-6 |
| ExMR network, 240 frames | 1.2 s on MPS (2 s for the first run), 0.3 s on CPU; within 0.004 rad |
| ExMR tracking and Sapiens2 keypoints, 690 frames at 1080p | About 1 minute and 8 minutes; 6.5 GiB of GPU memory |
| ExMR Moving Camera (SimpleVO) on a synthetic ±15° pan, 400 frames | 4.7 s; 0.7° RMS error |
| Same pan through the app's camera stage, then Refine Camera Rotation | 1.2° RMS error, 0.7° after refinement (10 s, CPU) |
| FlowHMR moving camera (VGGT-Omega), 51 sampled frames | 56 s and 7.2 GiB with VGGT-Ω OPT; 249 s and 19 GiB without (random weights) |
| FlowHMR moving camera through the app on a synthetic 30° rotation, 6 s at 720p | 0.53° RMS yaw error; 522 s with tracking and SAM 3D Body features (VGGT in Low Memory mode) |
| FlowHMR SAM 3D Body features, 180 frames | Works; 119 s with tracking. Its MHR body model runs on the CPU |
| FlowHMR end to end with a moving camera (tracking, VGGT camera, SAM 3D Body features, motion, correction, export) on a synthetic ±15° yaw and ±6° pitch rotation, 16 s at 720p | Works; 620 s. Camera error 0.40° RMS in yaw and 0.76° in pitch. Knee angles follow ExMR's on the same clip (correlation 0.92 and 0.94, mean difference 5-6°), and so does pelvis height (0.91); the pelvis travels 1.6 m against ExMR's 1.5 m. Before the BF16 fix the run finished but the body barely moved |
| SAM 3D Body features on MPS against the CPU in FP32, 8 frames | BF16: cosine similarity 1.000. FP16: 0.81-0.89 for the body and as low as 0.64 for the hands |
| ExMR end to end with a moving camera (tracking, camera, body and hand features, reconstruction, export) on the same clip | Works; about 9 minutes. Camera error 0.41° RMS in yaw and 0.58° in pitch; knees bend from 163° down to 83° in the lunges |
| SAM 3.1 setup (`./Setup_SAM31.sh`) and Find person with SAM 3.1 on the rotation clip, 150 frames at 720p | Works; 8 minutes (3.2 s per frame), 8.8 GiB of GPU memory. The archer is one track over all 150 frames, plus a 39-frame track of their legs |
| GVHMR end to end: tracking, reconstruction, Motion Correction with Body Contact and Stay in Place, BVH export; 10 s at 1080p | 124 s; 2.5 GB peak memory |
| Track Object (MoSE3) on the same rotation clip, 60 frames: SAM 3.1 masks of a bow, then MoSE3 3D tracking | Works; the bow is masked in all 60 frames (195 s), 3D tracking takes 121 s at 8.8 GB. MoSE3 on MPS matches the CPU (BF16 within 0.4%). The person joints were a stand-in, so object scale was not checked |
| GEM-X smoothing, Original FPS, ViDiHand2 | Not tested |
| Camera alignment (MAMMA gravity) | Not available (Windows tooling) |

## Requirements

- An Apple Silicon Mac. Intel Macs are refused by the installer.
- macOS 14 or newer. This is the minimum of the pinned wheels; macOS 26 and
  27 were tested.
- Xcode command line tools, CMake 3.24 or newer, FFmpeg and FFprobe, and Git:

  ```sh
  xcode-select --install
  brew install cmake ffmpeg git
  ```

- About 7.3 GiB of free space for the runtimes (about 1 GiB of downloads),
  plus the models for your pipeline. The GVHMR set with all add-ons is about
  15 GiB.
- Blender for compatibility FBX, Blender project export and retargeting. No
  managed Blender is installed on macOS. `Blender.app` in `/Applications` or
  `~/Applications` is found automatically; otherwise set `RGBMOCAP_BLENDER`
  to the application or its executable. The project is validated with
  Blender 4.5 LTS. On macOS only 5.1.2 was tried: the exported FBX files and
  Blender project opened there with the armature upright, 300 animated frames,
  the camera and the linked video. Plain FBX and BVH export do not use
  Blender.

## Install and launch

Until the branch is merged upstream it is available from this fork:

```sh
git clone --branch macos_support --single-branch https://github.com/lvalics/toyxyz_RGBMocap.git
cd toyxyz_RGBMocap
./install.sh
./RGBMoCap.sh
```

`./RGBMoCapCLI.sh` runs the command-line interface, like `RGBMoCapCLI.cmd` on
Windows.

The installer verifies the pinned uv executable, installs private Python 3.10
and 3.12 under `.setup/python/`, installs the six runtime groups from
`installer/runtime-lock-macos.json` with required hashes, and compiles the
native motion correction module for arm64. Use `./install.sh --verify-all` for
a full runtime check. Installation and repair preserve models and projects.

`update.sh` is not adapted to this branch yet. To update, run
`git pull --ff-only` and then `./install.sh`.

Use **Model Manager** to check or download models for the selected pipeline.
Automatic Google Drive downloads can be refused with a public download limit;
use the row's **Manual Download...** and **Import...** actions in that case.
Registered files (SMPL-X, MANO, SMPL-H) and gated Hugging Face files need your
own account, as on other platforms.

## How it works

- **GPU.** `mocap/mps_compat.py` is installed when a worker starts. If CUDA is
  available it does nothing. Otherwise, on a Mac with MPS, it redirects
  `.cuda()`, `.to('cuda')` and tensors created with `device='cuda'` to MPS,
  and answers the `torch.cuda` memory queries used for batch plans and
  Resource Safety from `torch.mps`. `autocast('cuda')` runs on MPS, so models
  keep their CUDA precision, and BF16 is reported as the Mac supports it, which
  turns on VGGT-Ω OPT. Where BF16 works the GPU also reports CUDA capability
  8.0, so FlowHMR keeps SAM 3D Body in BF16: in FP16 its features on MPS
  drift far from the CPU's and FlowHMR's motion collapses to a standing pose.
  A CUDA default device (`with torch.device('cuda')`) and checkpoints saved on
  CUDA also load onto MPS, and MPS out-of-memory errors inside a model reach
  the CUDA recovery paths. Attention over long sequences is computed in query
  chunks, because MPS would allocate the whole score matrix (54 GB for VGGT's
  global attention over 51 frames). Pinned memory and device selection become
  no-ops. Windows and Linux behavior is unchanged.
- **Vendored sources.** FlowHMR's `get_module_device` returned the CPU for any
  device other than CUDA; it now returns the parameter's device. ExMR's
  rotation smoothing projects onto SO(3) in 64-bit floats, so on MPS that
  step runs on the CPU.
- **Manual lens input.** GVHMR, ExMR and FlowHMR accept [known pixel intrinsics](USER_GUIDE.md#use-known-lens-parameters).
  In ExMR Moving Camera mode, manual input skips the automatic lens measurement below.
- **ExMR camera lens (macOS only).** ExMR's camera estimate (SimpleVO) assumes
  a 24 mm full-frame lens. On a Mac it first measures the lens from how the
  background moves between frames: the focal length that makes that motion a
  pure rotation. Below 30° of total camera turn the lens cannot be told and
  24 mm is kept. It measured 23.9 mm on a synthetic pan made with 24 mm, and
  39-40 mm on two zoomed follow pans of real footage, where FlowHMR's VGGT
  found 42-43 mm and 24 mm had made the camera turn about 60% as far as the
  background showed. Windows keeps 24 mm, so ExMR's camera can differ between
  the platforms on such clips.
- **FFmpeg.** Homebrew installs FFmpeg 9, which rejects the `-vsync` option.
  ExMR frame extraction and FlowHMR video conversion use `-fps_mode`, which
  FFmpeg has supported since 5.1.
- **macOS 27.** Its loader refuses Mach-O files that record no SDK version and
  give a zero-fill section a file offset. SciPy 1.15's Fortran extensions in
  the `flow` and `exmr` runtimes are built that way. After installing a
  runtime, the installer clears those offsets, signs the files again ad hoc
  and updates their wheel RECORD hashes, so `--verify-all` still checks them.
- **Viewport.** macOS provides OpenGL 4.1 without compute shaders. Below
  OpenGL 4.3 the mesh, bone and imported character renderers evaluate the
  same skinning and normals with NumPy; textured characters draw from a
  per-corner vertex buffer instead of a storage buffer. With 4.3 the
  compute-shader path is used as before.
- **Motion correction.** The C++ math layer is written with SSE intrinsics.
  On arm64 the build fetches the pinned
  [sse2neon](https://github.com/DLTcollab/sse2neon) v1.8.0 header (MIT) to
  translate them to NEON.
- **Track Face.** The optional MediaPipe overlay installs from
  `installer/face-macos.lock`: the same pins as the Linux and Windows locks,
  with the hashes of their macOS arm64 wheels for CPython 3.12.
- **Locks.** `tools/macos_lock.py` derives the macOS runtime lock from the
  Windows pins by reusing `tools/linux_lock.py`. Regenerate it after changing
  pins or `mocap/runtime_registry.py`.

## Known limitations

- Results can differ slightly from CUDA. In one test, GVHMR on MPS and on the
  CPU of the same Mac agreed to within 0.001 radians and 0.05 mm.
- MPS reports running out of memory as a plain error. It is turned into the
  CUDA out-of-memory error inside a model and around every stage, so the
  automatic Low Memory retry and smaller batches run. Free memory is shared
  with other applications, and the budget is set when a stage starts: close
  heavy ones before long clips. The budget is what macOS can reclaim without
  swapping (the free percentage `memory_pressure` shows); free and inactive
  pages alone were half of that after a restart, and capped ExMR's body
  features below what even Low Memory needs. With about 12 GB held by other apps and swap
  full, a 5.6 s FlowHMR take took 50 minutes instead of about 5.
- Motion correction output was not compared with the x86 build. A few
  approximate reciprocal and square-root instructions round differently on
  arm64.
- MPS has no 64-bit floats. ExMR's Sapiens2 heatmap decoder and rotation
  smoothing therefore run on the CPU. Other models may need the same
  treatment where they are untested.
- The first run of a model on MPS compiles its GPU kernels and can take
  several seconds longer than later runs.
- The Dock shows the interpreter's name, because the app is not packaged as
  an application bundle. The menu bar shows "RGB MoCap".
- Messages for features that are not available on macOS (MAMMA, PromptHMR,
  GEM-X, Unreal Live Link) still name their Windows setup commands.
- SAM 3.1 tracking takes about 3 seconds per frame at 1008 pixels, so a
  16-second clip takes about 25 minutes. Most of the time goes to its memory
  attention. Do not run another GPU job at the same time: MPS memory is
  capped from free RAM when a job starts.
- PyTorch's non-blocking copies between the CPU and MPS can return before the
  data arrives, or read a CPU buffer that was already freed. The compatibility
  layer makes every copy blocking; before that, SAM 3.1 box prompts could
  stall the GPU indefinitely.
- MPS keeps scratch memory for every new attention shape. The compatibility
  layer pads key lengths to fixed steps and splits large attention calls, so
  shapes repeat; beyond a fixed allowance it uses a slower plain attention,
  split into 64 MiB pieces so it fits beside VGGT's large calls.
- SAM 3D Body's MHR body model computes its skeleton in 64-bit floats, so it
  runs on the CPU (about 7 ms per frame); the rest of the model runs on MPS.
- Low Memory mode moves tracking state to "CPU RAM", which on Apple Silicon is
  the same memory, so it saves little. For the same reason, when FlowHMR's
  automatic camera sampling would not fit the GPU budget, the camera samples
  fewer frames instead (the log says how many); otherwise VGGT thrashed swap
  for over 40 minutes on a 17 s clip with 8 GiB free. A fixed interval
  chosen in the settings is kept.
- The registry change for macOS updated a hash in the Windows and Linux
  runtime locks. Existing installations on those platforms are asked to run
  their install command once; their packages are unchanged. Neither platform
  was retested with these changes.
