# RGB MoCap: agent operating and development guide

This guide is for agents helping users operate or modify RGB MoCap. It describes the Git/CMD version. User requests and newer verified behavior take precedence over historical benchmarks. The Windows distribution offers the English desktop interface and a command line for automation. Avoid asking for the user's videos or model weights if the existing local project is sufficient.

See the [command-line guide](CLI.md) for offline models, export formats,
project and model management, face capture, retargeting, preview rendering,
streaming and batch jobs. The CLI uses the same installed
runtimes and installation lock as the desktop. Keep worker arguments, event
order and saved state in sync in `mocap/workflow_jobs.py` and
`mocap/offline_jobs.py`. The latter builds requests for GEM-X, MAMMA and
PromptHMR. Keep Qt viewport rendering in the preview helper. Do not introduce
GUI dependencies into model workers or change their numerical defaults.

## Lens input and split viewport

- Follow [known lens parameters](USER_GUIDE.md#use-known-lens-parameters) for GVHMR, FlowHMR and ExMR. Check the clip dimensions and the selected take before changing calibration. Keep Auto when calibration is unknown. Use Reconstruct 3D after changes.
- The GUI snapshots `RGB_MOCAP_MANUAL_LENS` for workers. An explicit JSON `null` selects Auto. A missing variable preserves saved settings. `mocap/manual_lens.py` validates the resolution and produces the camera matrix. Check `tracking.npz`, `camera.pt` and the FlowHMR `flow_placement.json` intrinsics when diagnosing a mismatch. Reconstruct all affected takes of a shared camera.
- [Split view](USER_GUIDE.md#split-the-3d-viewport) shares playback and motion data. Each pane owns its camera controls and OpenGL renderers. Keep export and camera editing on the primary view. Test switching projects, playing retargeted characters and closing a split view with an active GL context. Run `tests/test_manual_lens.py` with offscreen Qt for input and layout checks.

## Shared camera adjustment

**Adjust Camera** for ExMR, GVHMR and FlowHMR saves one optional placement at
the root of a shared **Find person** scene. A scene can hold one or more actors.
The saved placement is tied to the original camera reference. Keep raw
reconstruction and per-take transforms intact. Apply the same placement to the
camera path, all reconstructed takes, and downstream preview and export paths.
When Motion Correction is enabled, resolve the common floor and recompute
contacts in the adjusted world. Solve linked character contacts in that same
space, then write the bake in take coordinates for preview and export. Existing
adjustments remain valid when Prepare Preview replaces derived joints or meshes.
Tie placement validity to the saved camera reference and its reconstruction.
See the [manual camera guide](USER_GUIDE.md#adjust-the-camera-and-motion-together).

## Start and update

Use the Windows commands on `main`. For platform-specific setup and current
support scope, read the guide in [linux_support](https://github.com/toyxyz/toyxyz_RGBMocap/blob/linux_support/docs/LINUX.md)
or [macos_support](https://github.com/toyxyz/toyxyz_RGBMocap/blob/macos_support/docs/MACOS.md).

- Verify `git --version` from the shell used for cloning, updating or optional
  Git-based setup. An installation from a ZIP can launch the base installer
  without proving Git is available on PATH. For an updater refusal, inspect
  `git status --short` and the tracked diff before making changes. Preserve
  staged and unstaged work as well as untracked user data. A plain source
  archive needs a Git checkout to use `update.cmd`.
- Windows 64-bit, compatible NVIDIA GPU/driver and OpenGL 4.3 are required for the documented inference workflow. Other systems and GPUs were not comprehensively verified; see [validation](VALIDATION.md).
- In a writable checkout, run `install.cmd` once. It sets up separate pinned profiles for ExMR, FlowHMR and GVHMR and their supported add-ons, MAMMA camera alignment support over the Flow runtime, Blender 4.5, FFmpeg and the prebuilt native motion-correction module. It does not install only the selected model's runtime or obtain AI weights/body data. Downloading and disk space are required. Models are obtained separately. MAMMA, PromptHMR, GEM-X and ViDiHand2 have separate setup commands.
- Setup builds the console-free `RGBMoCap.exe` launcher. Use `RGBMoCap.cmd` from an open Command Prompt for startup diagnostics. Processing messages and app Console output are also sent there, but long messages can be truncated and a saturated output queue can drop messages. Use **Help > Check System** to check the installed runtimes.
- On Windows 11, Smart App Control in **On** mode can block the unsigned app-local Python at setup or launch. Check the blocked filename and CodeIntegrity events **3077** and **3089**. See the [installation troubleshooting guide](USER_GUIDE.md#smart-app-control-on-windows-11).
- Base worker commands use explicit `-X utf8`, including isolated `-I` launches. Isolated mode ignores `PYTHONIOENCODING`/`PYTHONUTF8` from the parent environment. Any redirected/discarded text log stream must also specify UTF-8.
- Close the app before `update.cmd`. The updater requires a clean tracked worktree and the `main` branch, uses `git pull --ff-only`, then verifies/repairs runtime configuration. It refuses tracked local edits. A plain `git pull` does not perform runtime repair; use `install.cmd` after dependency changes when needed. Do not discard local edits or force an update.
- `update.cmd` buffers its final command block before Git can replace it. Reporting/pause belongs to `tools/git_update.py`; failures preserve the subprocess status (ordinary exceptions use 1, Python-intercepted cancellation uses 130). Keep delayed expansion off for paths/arguments. The final `CALL` expands only a numeric exit status after clearing an environment shadow; never reparse paths or arguments with `CALL`. Already-running older launchers remain vulnerable during their first transition. From an open CMD in the app folder, `runtime\python.exe -I -X utf8 -B tools\git_update.py` bypasses the old wrapper. A stray command error after reported installation completion calls for rerunning the updated launcher, not deleting setup markers or models. See [update recovery](USER_GUIDE.md#installation-verification-and-repair) and the preceding transition note. Forced console termination/deletion of the running launcher is outside this guarantee.
- For setup failure, read the message, check connectivity and free space, then retry `install.cmd`. Preserve models, projects and `.setup` state. Do not repeatedly reinstall or redownload models without evidence.
- If installation fails with `WinError 3` or `WinError 206`, inspect the full
  path in the traceback. A path near or above 260 characters under
  `.setup\staging` can indicate the Windows path limit. Try a short, writable
  checkout first. If the user wants to keep their path, use the documented
  `LongPathsEnabled` steps and retry from a new process. The setting is
  system-wide and requires administrator privileges. See
  [Windows path length troubleshooting](USER_GUIDE.md#windows-path-length-during-installation).
- Base completion and optional MAMMA camera-alignment readiness are separate. A post-commit support failure reports completion with warnings; it must not recreate the global base pending marker. Inspect `.setup/git-components.json` and the actual capability configuration. The support check requires CUDA. For GPU warnings, check driver detection with `nvidia-smi` and verify CUDA in **Help > Check System** before retrying `install.cmd`. Camera-alignment preparation supports MAMMA automatic gravity. Mandatory base failures and unresolved promotion journals remain blocking. Never delete a pending marker blindly.
- Recent full runtime checks are reused for up to seven days with matching group/verifier identities and an unchanged bounded file inventory, including additions/removals. Reuse does not refresh the full-check date. `install.cmd --verify-all` or `update.cmd --verify-all` forces the existing RECORD hashes/import checks. Missing/expired metadata, dependency changes and detected file changes trigger full checks for affected groups/dependents. Metadata is a change-detection heuristic, not an authenticity guarantee. Do not mark a runtime verified without an actual successful check.
- `tools/pinned_download.py` supplies bounded HTTPS retries/resume for support archives. Keep certificate verification, HTTPS redirects, exact size and SHA-256, validated Content-Range, cancellation propagation and finite attempt/time limits. Ordinary base wheel downloads and optional package fetching retain their own paths; do not claim this replaces every network call. Source contracts are frozen/rechecked during base installation. A failed Git pull must preserve any pre-existing incomplete-install marker.
- Base installation currently estimates at least 32.4 GiB free before models; ExMR/FlowHMR/GVHMR and add-ons were previously measured around 29 GiB of weights. MAMMA, PromptHMR and GEM-X add optional runtime and model files. The measured **72.46 GiB (77.8 GB)** total covers the six full-body workflows with GEM-X CUDA sharing, before optional PromptHMR moving-camera support and ViDiHand2. It excludes caches, projects, downloads and compiler tools and counts shared files once. Camera support adds about **1.57 GiB** (18.6 MiB modules and 1.55 GiB weights). See the [installed-size table](USER_GUIDE.md#installed-size); installed size and temporary setup headroom are different. Measurements are not guarantees.

Multi-person reconstruction groups supported ExMR, FlowHMR and GVHMR phases
into sequential, bounded worker requests. `mocap/queue_groups.py` builds the queue;
`batch_worker.py` validates explicit project paths and runs one `ModelSession`
per phase. ExMR connects its keypoint, body-feature, hand-feature and motion
phases in one worker, for one or multiple actors. FlowHMR connects features and
motion for one actor; its existing multi-person phase grouping remains separate.
GVHMR runs its phases in one worker with a new closed scope for each.
The session retains at most one model and clears transient tokens.
It closes on completion/error; cancellation terminates the worker tree. Keep
per-actor receipts and pending markers, separate runtimes, precision, full temporal
context and optional add-on behavior intact. A fresh CUDA OOM recovery discards
the cached model before its one supported Low Memory retry. Do not replace this
with an indefinite global pool or parallel GPU workers.

`mocap/batch_prefetch.py` overlaps CPU image preparation with inference using
one producer thread and at most two prepared batches. Automatic enables it only
with sufficient CPU/RAM headroom; Low Memory disables it. Prepared batch storage
is additionally bounded by a 256 MiB estimate. Always close the producer before
closing its video capture or retrying an operation. ExMR body feature extraction
skips only the final unused pose readouts after the collected token is complete;
keep intermediate pose feedback, keypoint-token updates and the generic SAM path.
HaMeR's normal decoder/readout path remains intact. Do not change precision,
batch size, resolution or temporal context to claim further speedups.

This overlaps existing reads/crops; it does not introduce a persistent disk
cache. The two prepared batches are in addition to the batch being consumed.
The 256 MiB prepared-storage estimate is not a hard cap on whole-process RAM;
retain actual memory monitoring and deterministic producer cleanup.

For FlowHMR query-batch before/after time, allocated VRAM, worker RAM and
precision limits, use the [measured comparison table](PERFORMANCE.md#flowhmr-query-batches-and-four-frame-hands-2026-11-03).
Keep warm generator measurements separate from fresh feature jobs and the
additional HaMeR child pass. HaMeR is an optional finger-accuracy refinement,
not a guarantee of better results for every video.

FlowHMR with VGGT-Omega and automatic MAMMA calibration expose
**VGGT-Ω OPT**, on by default. `mocap/vggt_camera_opt.py` uses BF16 and PyTorch
SDPA with the same checkpoint and input samples. Keep the standard path
available for an explicit opt-out and GPUs without native CUDA BF16. Camera
receipts distinguish the active inference mode. The option needs no additional packages.
**Resource Mode > Low Memory** can be combined with either VGGT mode. It
offloads transformer blocks while keeping the selected precision and samples.
Use the paired camera-stage measurements when describing VRAM savings.
[VGGT OPT measurements in both resource modes](PERFORMANCE.md#vggt-camera-memory-with-opt)

## ViDiHand2 first-person capture

Select ViDiHand2 in the standard workspace. ExMR is the first-launch default.
`Setup_ViDiHand2.cmd` uses Git on PATH to fetch the pinned source into
`.setup/vidihand2-source/` and exercises CUDA BF16 attention. Check `git --version`
in a fresh terminal if source setup reports WinError 2. An existing global or
local PyTorch import alone is insufficient to verify this setup. The default
worker activates the installed FlowHMR profile in its own process. Keep the Chumpy compatibility aliases
scoped to that process and leave installed package files intact. Explicit
external Windows or WSL settings take precedence and survive this setup.
[ViDiHand2 setup and workflow](FIRST_PERSON_ARMS.md)
Model Manager verifies the pinned ViDiHand2 video backbone and projector.
ViDiHand2 shares MANO Right with the body workflows and requires the shared
VGGT-Omega checkpoint in Automatic / Moving mode. The worker reads managed
assets directly on Windows and WSL, with a per-file fallback to an external
installation's existing checkpoints. Keep these
weights, MANO files, generated caches and optional shoulder-prior weights local.
**Arm IK** is optional. It uses the saved camera and hands, applies image
guidance, joint limits and elbow swivel smoothing, then atomically records
the arm track in the same take. Auto Arm Length compares candidate fits
across the take with fixed lengths shared by both arms. Prioritize valid
elbow coverage, honor anatomical limits and preserve the tracked wrist
positions. Check the solver without the optional local shoulder prior.
The viewport and native FBX use the saved ViDiHand2 hands and camera-driven
head. Version 1 caches already contain hand observations. Hold each
hand's last world-space pose through tracking gaps. Validate the FBX by
reimporting in Blender, including wrist keys and the hierarchy on missing-arm
frames. BVH, body retargeting, portable Blender bundles and streaming are
full-body workflows.
The viewport skins the locally prepared MANO template to the same hand bones.
Keep the preview template in the local setup cache and out of saved takes.
Adjust Camera rigidly moves the saved camera, world-space hands and any arms together.
Keep camera-space observations unchanged when aligning the first camera pose.

## Models and model files

The unified Model Manager builds its workflow tabs and **Used by** labels from
the stage requirements plus shared discovery and optional features.
**Installed Models > Dedicated only** filters to assets used by one workflow.
Every workflow tab and **Installed Models** open the same confirmation for
**Delete Selected**. **Cancel** is the default.
Removal identifies exact catalog paths and confirmed runtime hardlinks or
symbolic links. It stages the files on the same volume and records the work for
recovery when the manager next opens. Keep projects, external source files and
unverified runtime copies out of removal. For troubleshooting, check the
affected workflows and planned paths shown in the confirmation first.

ExMR's integrated v0.1.5 uses public `pipeline.hand_boxes`, `model_inputs` and
`ExMR.from_pretrained` with direct model forward. Keep stage-scoped model reuse
and the existing Low Memory/prefetch paths. Its upstream toe IK limits target
displacement to 0.03 m per axis. RGB MoCap passes `normalize_world=False` through
an explicit local option to preserve the existing world/camera frame. SimpleVO
uses a documented frame-reader/count adapter over the canonical working video;
do not switch it to JPEG pixels or extract duplicate frames just for camera
enumeration. If SIFT descriptors or matches are insufficient, keep the previous
camera transform for that frame and preserve the frame count. Keep the app's
shared contact policy and manual timing precedence:
upstream `foot_contacts` is not connected to correction. API/solver source hashes
and provenance are part of stage receipts. Model Manager also downloads the
official `models/exmr/config.json` (180 bytes) from the same pinned Hugging Face
revision as the weights, with SHA-256 validation and a separate import row.
It is checkpoint metadata, not app settings. Existing weight and runtime pins
are unchanged. See [validation](VALIDATION.md#exmr-public-api-and-bounded-toe-ik-2026-10-31).

FlowHMR Model Manager also exposes `models/flowhmr/config.json` (25 bytes),
downloaded with the checkpoint from the same pinned Hugging Face revision and
SHA-256 checked. It is download-accounting metadata, separate from the inference
`config.yml`; it is not a new weight, runtime dependency or inference receipt
input. Do not replace the YAML or invalidate motion to add this metadata.

| Model | Practical use | Hands / options |
| --- | --- | --- |
| ExMR | Default; generally fast, good quality in the project's subjective tests. SMPL-X. | Fingers included; static/moving camera and smoothing options. |
| FlowHMR | SMPL-H by default or experimental SOMA-X. | Fingers included. Moving camera uses VGGT-Omega or VGGT-1B-Commercial. See [commercial motion outputs](#flowhmr-commercial-motion-outputs). |
| GVHMR | Lower overall quality in those tests but sometimes better for unusual poses such as backflips. SMPL-X. | Fingers via optional HandFlow. HTD refines body motion; FootMR refines ankles. Both are separate from contact correction. |
| MAMMA | Optional multi-view SMPL-X capture from two or more synchronized fixed cameras, without a fixed camera-count maximum. Practical capacity depends on RAM/VRAM. Not part of the single-video quality ranking. | Fingers included; separate setup and locked-head body assets. VGGT-Omega + GeoCalib or compatible manual calibration. |
| PromptHMR | Multiple people reconstructed jointly from one video; can improve relative placement and interactions. Overall motion quality was lower than ExMR in our subjective tests. Fixed/moving-camera Windows paths, up to eight people; placement can still be wrong. | No finger tracking; fixed neutral fingers. Setup_PromptHMR.cmd; People defaults to 2, Interaction Prompt on. |
| GEM-X | One fixed-camera video and one automatic or SAM-selected person. Fast processing with relatively low overall motion quality in the project tests. Native77 SOMA at 30 fps for trims up to 60 seconds. | Body and fingers, foot and hand correction, native FBX/BVH and Blender export, and character retarget. [Setup_GEMX.cmd](models/GEMX.md#setup), then Model Manager. |

Start with the [model guide index](models/README.md), then [ExMR](models/EXMR.md), [FlowHMR](models/FLOWHMR.md), [GVHMR](models/GVHMR.md), [MAMMA](MAMMA.md), [PromptHMR](models/PROMPTHMR.md) or [GEM-X](models/GEMX.md) for exact setup and controls. The [user guide](USER_GUIDE.md#recorded-processing-time-and-vram) includes observed timings, conditions and VRAM; these are historical measurements, not minimum specifications. FlowHMR has a 5,000-frame per-take limit and available memory may require less. MAMMA retains its 4–1,800-frame common trim and eight-person limits; there is no fixed camera-count maximum. Four-column thumbnails are a layout, not admission control. Do not change numerical precision, temporal context or model settings merely to improve a benchmark.

The [Motion FPS](USER_GUIDE.md#motion-fps) selector defaults to the legacy 30 fps grid. Original FPS validates decoded presentation timestamps, records the exact CFR numerator and denominator, and prepares an independent result for each model and trim. Preserve both workspace result pointers when saving a copy. Keep the 30 fps inference and RIFE paths compatible with existing projects. Test high-FPS live delivery separately from the offline bake, which preserves every sample.

Use **Model Manager** for the selected model and add-ons. Automatic download may fail, especially on Google Drive. Gated models require the user to register, accept upstream terms and obtain files; use **Manual Download...** and **Import...**. Do not handle provider passwords or redistribute licensed weights. Imports validate files; several model receipts tie validity to file size, timestamp and expected hash. If a copied file is not marked ready, import it again rather than assuming it is missing or editing receipts.

### FlowHMR commercial motion outputs

When the deliverable is animation data for a commercial project, follow the
[README settings table](../README.md#flowhmr-motion-for-commercial-projects)
and [FlowHMR model guide](models/FLOWHMR.md#commercial-motion-outputs).
The [FlowHMR model card](https://huggingface.co/fafsaf1/flowhmr-0.46B#license)
allows commercial use of generated motion. Its non-commercial restrictions on
pretrained weights still apply. Do not promise that paid inference, a hosted
service, model redistribution or every third-party asset is covered.

1. Select **FlowHMR**, then **Body Model > SOMA-X (Experimental)**. Leave **HaMeR Finger
   Refinement** off to avoid adding the ExMR hand pass and MANO. Keep the
   existing SMPL-H and VGGT-Omega defaults available for other workflows.
2. For moving or uncertain footage use **Moving / Unknown - Auto** and
   **Camera Model > VGGT-1B-Commercial**. For a locked shot without zoom use
   **Static Camera**. It bypasses both camera models. **VGGT-Ω OPT** only
   changes Omega inference. Never substitute Omega when Commercial is missing.
3. Check **Model Manager** for the selected combination. Respect gated downloads.
   See `mocap/flow_soma/assets.py` for required assets and calibration hashes.
   The SOMA-X reconstruction worker in `tools/flow_soma_static.py` guards against
   loading SMPL and GVHMR modules. Preserve that isolation and the separate
   SMPL-H results. The two bodies can coexist in one project.
4. Verify each existing take before reusing it. In the take's `flow_soma/current.json`,
   follow the `source` ID to `flow_soma/<source>/source/receipt.json`.
   Check `body_model = soma_x`, `hamer = false` and `camera = vggt_commercial`
   or `static`. Static can retain an unused camera selection in the UI.
   Use `mocap.flow_soma.session.saved` and `resolve` to validate the saved
   generation. `settings.json` stores preferences and cannot verify provenance.
5. If the receipt is missing, stale or inconsistent, preserve the original take
   and flag it as unverified. To generate a replacement, confirm the intended
   settings and run **Reconstruct 3D** on a copy. **Apply Correction** and
   **Prepare Preview** cannot change the source models. Review the selected
   result before **File > Export...**. For automation, pass `--body-model soma_x`
   explicitly on [CLI commands](CLI.md#flowhmr-body-and-camera-models) that select a take.

### Installation routes

| Command | Scope | Additional prerequisites |
| --- | --- | --- |
| `install.cmd` | Base GUI, ExMR/FlowHMR/GVHMR and supported add-ons, MAMMA camera alignment support, Blender, FFmpeg, native correction | See the base installation guide; no PromptHMR/MAMMA native build |
| `Setup_MAMMA.cmd` | Optional independent MAMMA runtime | VS 2022 C++ tools/Windows SDK, CUDA Toolkit 12.8, provider license review |
| `Setup_PromptHMR.cmd` | Optional independent PromptHMR runtime | Same build tools, separate provider license review; MAMMA/SDF not required |
| `Setup_FastCam.cmd` | Optional PromptHMR world optimization | Git on PATH and separate license acceptance. Can also be selected in PromptHMR setup. |
| `Setup_GEMX.cmd` | Optional GEM-X Windows runtime | Reuses the pinned ExMR CPython and compatible CUDA DLLs, keeps its own inference packages, verifies CUDA. No compiler required. |
| `Setup_SAM31.cmd` | Optional SAM 3.1 Find person tracker for ExMR, FlowHMR, GVHMR and GEM-X on Windows | Base ExMR profile, Git, internet, upstream terms review and NVIDIA CUDA with native bfloat16. Uses pinned wheels and a separate overlay. |
| `Setup_MoSE3.cmd` | Optional MoSE3 source for FlowHMR object tracking | Git on PATH and the installed ExMR runtime. SAM 3.1 setup and Model Manager downloads are separate. |
| `Setup_ViDiHand2.cmd` | Optional first-person tracking source | Installed FlowHMR profile, Git on PATH, Internet access for the source and working CUDA BF16 attention. Checkpoints are managed separately. |
| `Setup_UnrealStream.cmd` | Optional sender for saved-motion streaming | Matching Win64 prebuilt sender and stock engine BuildId, or a supported installed engine and C++/Windows SDK tools for a local build. |
| `update.cmd` | Windows `main` source update and base runtime verification | Close the app. Preserve tracked edits and use the setup commands for optional components. |

### GEM-X support

Follow the [GEM-X model guide](models/GEMX.md). Use the app's pinned setup
and Model Manager. Review the upstream terms before downloading. Keep
`runtime_exmr/` and `runtime_gemx/` in the same installation. A new setup
checks the wheel hashes and tests CUDA before registering a generation.
`install.cmd` and `update.cmd` keep GEM-X optional.

`mocap/gemx_pipeline.py` publishes a native generation only after the clip,
77 joint transforms, shaped rig and evaluated SOMA surface are complete.
Optional **Smoothing** (`gemx_options.py`, default off) filters the inferred SOMA
parameters in `gemx_smoothing.py` before that evaluation, so preview, correction
and export share one motion. Off leaves the parameters and outputs unchanged.
`mocap/gemx_result.py` loads the numeric cache in the GUI without a Torch
dependency on GEM-X. Use native joint names for retargeting and preserve
the original target rest skeleton. `gemx_correct.py` derives support geometry
from native SOMA and uses `gemx_contact_solver.py` in the base CPU runtime.
The GEM-X runtime rebakes the corrected bones and surface and publishes a
separate generation. Keep GEM-X out of SMPL preview preparation.
`gemx_skeleton_export.py` sends the selected native result to the FBX and BVH
workers, using the shaped SOMA bind and Generic / Blender BVH profile.
Its portable Blender export
uses relative paths for the exact surface cache and input video. Test
project reopening and both native and character export when changing this
adapter.

Optional Runtime Setup buttons display instructions/copy a command; they do not
install inside the running app. After updates, rerun the relevant optional setup
when requested by its dependency/runtime notice. Keep verified installed packages
isolated even when Torch versions match. Models are obtained separately.

PromptHMR supporting downloads use `cache/prompthmr/torch/hub/` and
`cache/prompthmr/hf/`, independently of video/result generations. The first empty
cache may need internet access. `prompthmr_cache.py` checks known old project
locations with bounded directory/hash work and imports only the exact verified
DeepLab weights; it preserves old files and does not copy executable Hub code.
Use the printed shared-cache location to diagnose repeated downloads. The 14 base files and two optional Moving Camera files are scoped separately. The Model Manager count excludes supplementary download caches. A reviewed exact
pipeline-hash pair preserves valid existing inference receipts for this cache-only
fix; do not extend that exception to numerical/weight changes. No optional-runtime
rebuild is required. See [supporting downloads](models/PROMPTHMR.md#shared-supporting-model-download-cache).

Model files are in `<installation>/models/` by default. To reuse a legitimate installation, close both apps, copy the complete models folder and its receipt/license files beside `RGBMoCap.cmd`, and check readiness in Model Manager. Do not copy old `runtime*` folders. SMPL Neutral is required by PromptHMR, although it is not required for ExMR/FlowHMR/GVHMR. Standard SMPL-X Neutral is shared by ExMR/GVHMR/PromptHMR; MAMMA uses its separate locked-head bodies. Exact requirements are defined by `mocap/models.py` and the chosen stages, not by guessed filenames.

### SAM 3.1 person discovery

1. Verify the base installation and ExMR runtime. Review the linked upstream
   terms with the user. Close RGB MoCap, then run `Setup_SAM31.cmd`. Setup
   stages the pinned Meta source and SHA-256-pinned wheels in a separate
   `runtime_sam31/` overlay and tests native CUDA bfloat16 attention before
   activation. It uses the base ExMR Python and Torch. Keep the ExMR pins and
   the locked base runtime registry intact.
2. In the app, choose ExMR, FlowHMR, GVHMR or GEM-X, then **SAM 3.1** next to
   **Find person**. Open **Model Manager** and use **Auto Download** on the
   optional SAM 3.1 row. For a manual import use the exact public Comfy-Org
   FP16 safetensors file in the [tracker guide](models/SAM31.md#setup).
   **Download All** skips this optional checkpoint.
3. Test a short video with `person` and no markers, then seek to a clear frame
   in the trim, mark a person and click **Track**. Markers select candidates
   found by text in that frame. Check the desired People rows and run
   **Reconstruct 3D**. Check **Default** separately when troubleshooting
   detector behavior. A setup error and a missing checkpoint require different fixes.

SAM 3.1 uses more VRAM than Default (YOLOv8x + OSNet). Treat the
[measured VRAM peaks](models/SAM31.md#vram-use) as observations from specific
clips. Exact overhead relative to Default remains unmeasured on matching
inputs. Find person and 3D reconstruction run in separate stages.

`mocap/sam31_discovery.py` uses the canonical 30 fps working video, the
shared People publishing code and a discovery identity covering the media,
tracker implementation, checkpoint, prompt and relevant frame/markers. Preserve
the previous People result if a prompt or marker fails. Retain source trim
validation and the nearest valid working frame, including the final frame of a
high-FPS source. Keep the detector's final forward batch within the trim.
Preserve detector batching for reproducible tracks. Postprocess each frame
separately and evict delivered output masks from both propagation directions.
Resource Mode can offload tracker state and mask caches to CPU RAM. The SAM 3.1
entry point retries a fast CUDA OOM once in a fresh ExMR process and publishes
only the completed result. Preserve Resource Safety and retain OOM recovery
when its limits are disabled. SAM 3.1 applies to offline discovery for the four
listed models. MAMMA and PromptHMR keep their reconstruction trackers.
GEM-X Default uses YOLOX. In SAM mode, check one actor. Keep the 30 fps
discovery clip separate from Native77 results. `mocap/gemx_tracking.py`
validates the saved track and bypasses YOLOX and ByteTrack in the pinned
worker. Preserve the observed mask, crop smoothing and single-actor output.
See the [recorded checks](VALIDATION.md#sam-31-person-discovery-2026-11-10).

## Standard GUI workflow

The People take selector shows the saved frame range and the readiness of the
selected motion result. Export can select exact take paths across people. Validate
the chosen paths before opening the destination picker and again in the worker.
Whole-scene MAMMA Blender exports and their optional face files resolve the
same take paths. Legacy scene requests specifying only people include all of
those people's takes.

### Face capture

**Track Face** starts the isolated ExMR-Python worker after successful body
processing or when enabled on a prepared project. `face_runtime.py` stages
hash-pinned MediaPipe wheels and model assets into the optional app cache.
`face_capture.npz` is a project-local derived file keyed to the working video
and Person track generations. The project view stores **Track Face** separately
from the archive. Restore the checkbox with its signal blocked so opening a
project can reuse the archive without launching capture. **Save Project As**
copies the archive and preserves the timestamps used to validate it.
Track Face keeps enabled options in the model folder's `project.json` after
a successful job. The face archive records the applied capture options with
the arrays so it stays readable if saving the preferences is interrupted.
Sensitive Detection (MediaPipe confidences 0.1) and Jaw from Lips (jawOpen
raised to the inner-lip gap over eye width) join the capture fingerprint only
when enabled. Captures with both off keep the existing identity and format
version. Recomputing a capture includes previously archived people alongside
the checked people. Steady Blinks affects smoothed curves and reuses the
existing face capture. The GUI restores saved options or local defaults.
Face Reader set to GNM replaces MediaPipe for a capture (`face_gnm.py`). It runs
in the same worker: `face_gnm.setup` adds hash-pinned LiteRT wheels and
Microsoft's shader compiler as a second overlay beside the MediaPipe one. A
first pass over the video finds each face: GLR's landmarks in the person's head
square, with its own crop refined twice. The face squares are then steadied
within each camera shot, because a square that jumps shakes the face read from
it, and a second pass reads every face with GMR. `gnm_to_arkit.py` turns GMR's
numbers into the 52 values for the whole clip at once, because it compares each
frame with the person's median. GNM reads every frame alone, so `steady`
averages neighbouring frames. On a blurred face the lids flicker; `steady_lids`
puts them on a slow line there, and keeps blinks. The person checks (`belongs`,
`duplicates`), smoothing, holds and exports are the same for both readers. With
GNM, the fingerprint holds only `gnm_reader`, since the other two adjust
MediaPipe. `tools/build_gnm_tables.py` made the two `.npz` tables from Google's
files.
Per-person validity determines a deterministic
last-observation hold on the viewport and in exports, including backward seeks.
Keep capture off the GUI thread and never feed it into body inference or contact
correction. MAMMA and PromptHMR locate faces in the primary camera with saved
initial joints and the take camera. The viewport binds expression contours to
the installed mesh surface in the same per-take transform. GEM-X retains its primary person boxes
for new results; legacy single-person projects use CPU face search and tracking.
Face sidecars use the selected export’s FPS and timeline offsets. The default
TXT includes source timing and tracking status. `face_export.py` writes optional
Live Link Face CSV in the recorded iOS ARKit column order with a 30 fps timecode
clock and fractional frames for other export rates. The Unreal importer infers
30 or 60 fps from the largest frame field, so keep the CSV timecode base at 30.
Verify per-person associations, hold behavior, zero placeholders, leading frames
and imported Level Sequence timing. For playback, open the imported sequence
in Sequencer and bind the assembled MetaHuman actor to its Live Link subject.
The user guide lists the controls verified in Unreal Engine 5.7. The export
UI enables **Smooth Face** by default. The worker uses an adaptive One Euro
filter on each actor's valid capture samples before resolving export frames.
Keep unfiltered captures reusable and use the same filtered values for TXT and
CSV. Missing and held frame behavior follows the existing export rules.
Character export supports `shape_keys` for FBX with the mesh and `pmx_morphs`
for VMD. The character worker writes each take's weights with
`face_export.character_weights` (same filtering, neutral frame and hold rules,
plus the first expression before the first detection) and
`retarget/blender_face.py` keys the target's ARKit or mapped PMX vertex-morph
shape keys with the layered action API used by `ue5_fbx_scene.py`.
`retarget/pmx_face.py` resolves native morph names and `retarget/pmx_gaze.py`
converts look coefficients for compatible eye bones. Embedded face output
writes no sidecar. The CLI equivalent is `character --face`, with
`--raw-face` for unsmoothed weights.
The Blender worker bypasses non-armature modifiers on meshes with baked
ARKit keys and mutes drivers targeting their baked values for the export.
It checks the temporary FBX for the expected blend shape channels and changing
curves before passing it to the character worker. The character worker checks
face data for every take, stages all FBX or VMD files with embedded faces
beside their destinations, and restores existing outputs if publication fails.

### PromptHMR setup and verification

Follow [the detailed setup/workflow guide](models/PROMPTHMR.md). It is a
separate pinned Python 3.11 runtime, not a MAMMA overlay or part of install.cmd.
Setup_PromptHMR.cmd downloads restricted upstream source, builds SAM2 with
Visual Studio 2022/CUDA Toolkit 12.8 and verifies actual CUDA operations. It
reuses standard registered SMPL-X/SMPL bodies, not MAMMA's locked-head body.
Fixed Camera is the default. Optional Moving Camera uses DroidCalib + Metric3D after a separately verified camera build. Find person is hidden; actors retain one
shared inferred world. The adapter accepts 4–1,800 working frames at 30 fps and
up to eight people. Both resource modes keep one-image batches and full temporal
context; extra offloading is not implemented. Preserve actual memory monitoring.

On the test PC its runtime used 6.32 GiB and specific weights/support data
6.09 GiB, excluding shared bodies and compiler tools. Allow about 18 GiB free
for setup before models/tools. The MAMMA and PromptHMR locks share 147 verified
package download archives (about 3.39 GiB); this saves downloads, not installed
runtime isolation.

1. Verify base `install.cmd` completed, check the documented C++/CUDA tools and
   free space, and close RGB MoCap. Do not install the optional runtime if the
   user only needs ExMR, FlowHMR or GVHMR.
2. Show the provider license requirement and follow the user's permitted-use
   decision. Run `Setup_PromptHMR.cmd` from the app folder; never bypass its
   license review or overwrite another profile's packages.
3. Read `.setup/logs/prompthmr-*.log` if setup fails. Verification must exercise
   SAM2 connected components, torchvision CUDA NMS and native attention; package
   import or a successful cached inference alone does not validate a GPU build.
4. Setup registers a successful environment through
   `.setup/prompthmr-runtime.json`; `.setup/prompthmr-install-report.json` records
   the initial installed size/checks. Never manually mark a failed environment
   Ready. Setup retains a matching verified runtime or prepares a new generation
   before activation. Preserve the previous runtime/models/projects on failure.
5. Reopen the app, select PromptHMR and prepare all 14 scoped model/support/body
   rows in Model Manager. Use the exact hashes; Google Drive can require manual
   download/import. A Missing weight is not a reason to rebuild Python.
6. Test a short fixed-camera video, with People = 2 and Interaction Prompt on
   for two-person interaction. Confirm both people, shared-world playback and
   original/corrected selection before export. No animated fingers are inferred.
7. After a GPU architecture change or runtime dependency notice, rerun the same
   setup and actual CUDA checks. Do not copy arbitrary native modules, edit
   receipts or replace package versions to suppress an error.

Native inference, published actors, corrections and exports have separate
generations/receipts. Never load untrusted cached pickles or independently
reposition actors. Valid native hands use the flat-hand-mean representation conversion. Zero-matrix
hand placeholders from the untracked video path use fixed registered-neutral
hands instead of the invalid 120-degree conversion. Preserve body/root/wrist
motion and the native raw result. Older published finger poses need Reconstruct
3D with a verified inference cache; Prepare Preview alone does not republish them. Optional contact
correction is a subsequent intentional pose change. Preserve other runtimes.

### PromptHMR GeoCalib and FastCam

The two GeoCalib variants use the verified shared camera-alignment support and
`pear_geocalib` checkpoint. The SPEC variants retain CamCalib. Moving Camera
uses DroidCalib and Metric3D with either gravity source.

FastCam is an optional world stage for PromptHMR. The setup saves the pinned
license hash after opt-in, and `install.cmd` and `update.cmd` verify or repair
that managed source after committing the base runtime. A license change needs
a new confirmation. A verified earlier managed copy can be adopted. Report
an optional repair failure in `.setup/git-components.json` and keep the base
installation ready. Keep the native PromptHMR result as the default, preserve
previous generations on failure, and verify pose cache reuse only for matching
video, trim, people, camera, gravity, model and runtime inputs.
[PromptHMR guide](models/PROMPTHMR.md#optional-fastcam-world-correction)

### PromptHMR moving-camera extension

`Setup_PromptHMR.cmd` asks separately whether to prepare camera support. Keep
the base runtime usable when that optional build fails. The camera setup reuses
the verified base Python/Torch; `tools/setup_prompthmr_camera.py` stages pinned
Eigen/LieTorch sources and torch-scatter, restores build-only Torch/Python link
libraries from the verified archives/bootstrap, builds for the actual GPU,
and exercises LieTorch forward/backward, scatter and DroidCalib CUDA operations.
Only then atomically register `.setup/prompthmr-camera-runtime.json`. Preserve
previous registrations, packages, projects and weights on any failure.

`installer/prompthmr_camera_adapters.py` prefixes CUDA kernel names to avoid
MSVC merging CPU templates with GPU launch stubs, uses int64 tensor indices,
and relative compilation source paths to avoid duplicated long object paths.
Do not revert these compatibility fixes or mark imports alone as validation.
Compiler tools and temporary build data are not installed runtime size.

`mocap/prompthmr_camera.py` loads the two SHA-256 checked camera weights,
invokes the pinned masked DroidCalib/Metric3D equations, uses Torch SDPA for
Metric3D attention and one-image depth batches. Keep full temporal context and
the Resource Safety-controlled limits and actual OOM handling. Invalid tracking must fail, not silently switch modes.
The camera module identity/weights are included only for moving inference.
`prompthmr_publish.py` preserves the common world, derives each frame's incam
body transform with the registered pelvis pivot, and commits the native camera
track for overlays/gizmos/Blender export. The common scene/floor anchor remains
constant; never independently rotate/space actors or derive camera motion from
the corrected pose. Older projects without a camera option stay fixed.
Publish partial actor clips through the shared CFR writer at 30 fps or the
saved Original FPS rate. Verify frame count and rate before replacing the
take clip. Recheck any existing partial clip before reusing it after a retry.

### MAMMA setup and verification

MAMMA runs an optional complete multi-view pipeline using a separate pinned
Python 3.11 Windows runtime installed with Setup_MAMMA.cmd. The current app
adapter accepts two or more synchronized fixed-camera views, with one common
trim and thumbnail preview switching. There is no fixed camera-count maximum;
retain Resource Safety control over RAM/Windows allocation-headroom stops and
CUDA allocator budgets, plus actual OOM failure handling in either setting. Do not replace the removed camera-count cap
with another arbitrary count limit. See [MAMMA scope](MAMMA.md).
VGGT-Omega plus GeoCalib is the automatic default; compatible manual calibration is optional.
GeoCalib supplies background gravity before MAMMA 3D fitting, replacing the
initial person's head-to-sole vertical axis. Run it in the pinned Flow/Python 3.10
alignment overlay from `install.cmd`, never inside MAMMA's Python 3.11 process.
Model Manager exposes the Scene Gravity / GeoCalib checkpoint. Manual camera data
bypasses both VGGT-Omega and GeoCalib; do not rotate supplied calibration.
Unreliable gravity must fail clearly rather than silently reverting to a person's
pose. The initial reference-height scale and sole height are still estimates.
Keep support/model/code identities in inference receipts and preserve old results
until the user explicitly reconstructs. Original and
corrected native actors feed the usual contact editing and FBX paths. See
[MAMMA.md](MAMMA.md) for the exact environment, registered assets, scale/world
assumptions and adapter limits. The optional setup downloads official restricted source and builds native
modules locally; Visual Studio 2022 C++ Build Tools and CUDA Toolkit 12.8 are
prerequisites. Model Manager shows its runtime readiness and setup instructions.
Do not claim clean-Windows or other-GPU validation for MAMMA. MAMMA uses SAM 2.1 masks. Keep restricted upstream code, weights and derived bodies private.

For prerequisite checks, automatic setup, independent SAM 2/SDF builds, kernel
verification, registration and rollback, use the
[MAMMA agent setup runbook](MAMMA_AGENT_SETUP.md). Registration alone does not
validate actual native CUDA operations. Do not overwrite a working runtime to
test a new native module, or use cached inference as evidence of a new build.

MAMMA's SAM 2.1 input uses `mocap/mamma_sam_frames.py` to decode the already
prepared video directly, without intermediate RGB PNGs or empty index files.
Keep the same PIL resize, float64 pixel division into FP32 frame storage,
in-place normalization and CPU frame/state offload. Final masks and existing
matching/fitting settings remain unchanged. The adapter is worker-scoped,
restores upstream hooks even on exceptions, and holds only the current camera's
frame-source reference; it owns no new captures or background queues. Other
frame-source types keep the upstream path. Include the helper in the MAMMA code
identity; never reuse a mixed/incomplete generation. Existing completed results
remain readable and are not automatically reprocessed on open. No runtime setup
change is needed. Paired 7/14.2-second mask tests cut time 17–21%, changed RAM by
+23/−3 MiB and retained all masks; these are stage-only results. See
[performance and measurement limits](PERFORMANCE.md#mamma-direct-sam-video-input-2026-11-03).

### Capture, correction and export

The optional **RIFE Frame Interpolation** control under Movie Clip defaults
off. Enable it before **Find person** or **Reconstruct 3D** on footage below
30 fps in a full-body workflow. ViDiHand2 hides this control and uses standard
video preparation. Confirm the shared RIFE 4.9 checkpoint in Model Manager.
It is verified separately and **Download All** skips it. The
converter uses source presentation timestamps, avoids interpolating across
detected cuts and streams adjacent frames. Keep the original media and its
timeline intact. Key prepared clips and detection caches by the interpolation
recipe. An existing person selection must be detected again on the new working
clip after changing modes. PromptHMR and MAMMA use separate inference identities
for RIFE. MAMMA keeps a common 30 fps grid for mixed camera rates. See
[the user guide](USER_GUIDE.md#rife-frame-interpolation).

1. Select an AI Motion Model and prepare its models, then **File > Open Video** and optionally trim the Video track. Select MAMMA before opening multiple videos. New sessions start on the last offline model picked in the selector, otherwise ExMR.
2. For ExMR, FlowHMR and GVHMR with multiple people, use **Find person** and check the desired rows; without it, automatic tracking selects one person and can switch identity on overlap. GEM-X selects one person automatically by default. For explicit selection, choose **SAM 3.1**, run **Find person** and check one row. PromptHMR tracks people jointly during reconstruction; its People setting is a maximum count and Interaction Prompt is optional. MAMMA instead detects and matches people during reconstruction; Find person is hidden and its People setting controls the count. A checked row controls visibility and ExMR/FlowHMR/GVHMR processing targets; the selected row controls the current timeline and contact edits.
3. Choose camera and processing settings, then **Reconstruct 3D**. Processing runs on a 30 fps working clip, without changing the original video. Progress and cancellation are in the app. **Prepare Preview** rebuilds previews from existing motion without rerunning inference.
4. Review motion and contacts. **Enable Correction** selects corrected output; Foot defaults on and Hand off for new work. Flat Ground uses a common floor; Multi Level retains inferred contact heights and does not reconstruct terrain. Inspect automatic contacts; hand contacts represent support, not hanging/object tracking.
5. Edit the fixed foot and hand tracks or expand **Body** to edit its 12 regions, then **Apply Correction**. Pending changes are not applied until then; stale corrected export is blocked. Applying also refreshes linked retargeted characters. Correction and preview do not require fresh AI inference.
6. Open **File > Export...** and select FBX, BVH or Blender. Use **Export scope** to choose the current take, all takes for checked people, or individual takes through **Choose takes…**. A blocked export lists each affected person and frame range with the cause and next action. FBX and BVH save separate files for separate takes. Blender can also combine the selected takes in one file; MAMMA whole-scene export keeps the original timeline and all calibrated cameras. The BVH profile renames joints in the exported copy when Biped is selected. An optional leading reference frame shifts the exported motion by one frame and follows the FBX A/T reference-pose choice. Character exports have their own FBX/VMD dialog.

Trim shortcuts use the same boundary clamp as the Video track handles. `[` sets
the start and `]` includes the playhead frame as the end, so the internal
exclusive end is one frame after the playhead. `Alt+[` and `Alt+]` restore the
corresponding timeline edge. Keep the minimum duration and the conversion from
selected frame bounds to source timestamps. See [timeline trimming](USER_GUIDE.md#trim-the-clip-from-the-timeline).

The empty Movie Clip opens the video picker while it is idle. **Open Recent
Projects** validates each stored workspace when building the menu and uses
the same project open path as **Open Project...**. Its paths belong to local
preferences.

See [the full workflow and controls](USER_GUIDE.md#start-here). Viewport toggles
affect display. Automatic detection supplies timing that **Apply Correction**
uses to update the motion.

**Object tracking and object FBX export are experimental and may be removed
in a future release.** Tracking accuracy is limited, and results can be unstable.
Objects that appear small or move quickly in the video are particularly difficult to track.
`Setup_MoSE3.cmd` fetches the pinned source and checks that it imports in ExMR
Python before publishing it under `third_party/MoSE3`. Keep source setup outside
`install.cmd` and `update.cmd`. Model Manager handles weights and configuration.
Use **Track > object context menu > Export Object FBX…**. The shared worker uses
Blender to export the complete viewport primitive mesh and its committed world
poses, including saved offsets and active Rod hand fitting. The display
track interpolates 3D position and rotation across internal tracking gaps
after any Rod fit. Automatic contacts use the original observations. FBX
shares the interpolated track, holds edge poses outside that interval and
retains the object's frame rate. Publish the file only after Blender finishes. Check mesh dimensions and transforms
after reimport. **Delete Object…** removes the saved object and its hand
contact edits after confirmation. See [Object Tracking](USER_GUIDE.md#object-tracking).

Contact correction v9 joins free-foot transitions to the final planned root
and evaluates floor clearance continuously inside the bounded trajectory plan.
Keep stance anchors/timings and source ankle frames fixed; do not smooth final
leg quaternions or add a second IK pass. The native anatomical solver remains
the only publisher of leg rotations. Planning-limit warnings are real residual
notices. Existing saved previews are not automatically replaced; use Apply
Correction to recompute without inference. See the v9 measurements and limits
in [validation](VALIDATION.md#contact-correction-v9-coherent-root-and-swing-transitions-2026-10-30).

Body Contact (`body_contact`, default off) uses skin regions from SMPL-X,
SMPL-H and SOMA in Flat Ground. Knee, shin, upper thigh and buttock, pelvis,
and elbow and forearm probes feed the existing hooks in
`correct_arrays(..., body=...)`. They use the selected Lock Preset. Body
Contact off must preserve the v9 result bit for bit.

After the elbow and palm passes, `body_contacts.finish()` checks the head and
left and right shoulders. SMPL-X and SMPL-H resample their skin in bounded
batches. The SOMA bridge carries the sampled points with their joint frames
until the native bake. The upper-body lift changes only root Y and caps
the addition at 18 cm and 3 cm per frame at 30 fps. Applied hand and foot
intervals have a zero lift budget. Preserve their root and joint poses when
changing this pass.

The correction report stores `body_contacts` segments and upper-body
clearance statistics. The preview loaders read sparse segments once and
use them to display red points and discs on the correction floor under
**Lock**. Keep contact overlays tied to the applied result and source frame
of each take. Manual timing stores foot, hand and body tracks in the same
contact revision. A missing lane uses automatic timing and an empty override
suppresses that lane. The **Body** timeline toggle also controls viewport
region names. See the [user workflow](USER_GUIDE.md#body-contact) and the
[FlowHMR roll comparison](VALIDATION.md#body-contact-roll-comparison).

Body Contact has two optional settings, `hand_floor_guard` and `knee_pin`
(experimental). Both default off and act only while Body Contact is used. With
both off, the result must stay bit-identical to Body Contact alone.
`body_contacts.options_config()` passes them to `BodyContacts`, and `finish()`
calls them. `pin_legs()` runs before the elbow goals, and `hand_floor()` runs
after the upper-body clearance.

- Hand Floor Guard: each adapter supplies hand surface points in the wrist
  frames. For SMPL-X and SMPL-H they are constant, taken from the correction's
  hand pose. For SOMA they are per frame (`gemx_correct.hand_plan`), with the
  inferred fingers. The wrist goal rises by the penetration, changes by at
  most 2 cm per frame at 30 fps, and is solved by
  `hand_lock.solve(..., continuous=True)`. The elbow branch then stays
  continuous in time. The guard caps frame-to-frame changes in the added elbow
  displacement at the same rate, with less lift when needed. Hand Lock keeps
  `continuous=False`.
- Knee Pin: per contact range, one knee or shin patch point is held on one
  floor point through the hip and the native 160 degree knee hinge. The
  free ankle keeps its world rotation. Foot Lock frames keep their solved leg
  pose. Only automatic gaps can be bridged, and only while the solved knee stays
  within 5 cm. Edited knee/shin timings keep their gaps and ease inside the
  selected intervals. Frames that worsen sampled knee/shin floor penetration or
  turn the local ankle more than 25 degrees keep their incoming pose. The
  report adds `pin_segments` and `pin_*` statistics.
- Finger Smoothing is handled by export-skeleton preparation after correction.
  `mixamo_data.prepare` reads it from the corrected report and passes
  `finger_smoothing.smoothed_hands` to `apply_fingers` for ExMR, MAMMA and
  GVHMR with HandFlow. Use a 50 ms Gaussian standard deviation on sign-aligned
  quaternions of the full 45-D hand rotations before neutral frame transport.
  Keep the source motion, corrected tensors and mesh intact. Exclude the
  option from the correction identity when off or unsupported and include the
  filter source in the skeleton receipt when applied.

Stay in Place and Hand Floor Guard can be limited to frame ranges. Their
tracks, `stay_in_place` and `hand_floor_guard`, are saved in the same contact
revision under `options`, so older versions, which read only `body`, ignore
them; an older version that saves a contact edit writes the revision without
`options`, and the tracks fall back to the whole clip. They are read and edited
with the body tracks (stored after the 12 body rows, from
`footlock_editor.OPTION_ROW`) and drawn in the timeline's Options group above
Body, which leaves Body as it was. The group's rows come from one list,
`option_tracks.OPTION_TRACKS`: each entry gives the option's key (its track's
key under `options`), its `--track` name, the row's label, the settings it
needs to act (the row is enabled only with them) and the row's tooltip. A
further option limited to frame ranges is one entry there plus its own
correction code reading its track with `body_ranges.get(key)`; the row, its
enabling, saving and reading under `options`, and `contacts set --track <its
name>` follow from the entry. `option_tracks.py` is part of the correction's
code identity (worker.py's correction sources, `flow_correction.code_identity`),
so editing the list marks corrections stale. **Reset Locks** and `contacts
reset` without `--track` reset contact timing only and keep the option tracks.
Unlike a contact lane, a missing option track means the whole clip and `[]`
means no frame, so an option without a track must stay bit-identical to the
unlimited option.

- Stay in Place: `stay_in_place.horizontal_offset(..., track)` counts only the
  drift edges with both frames inside an interval, so the offset is zero
  before the first interval and held after each one. An empty track returns
  no plan, as with the option off. The report adds the intervals as `ranges`.
  For a partial track, keep the original anchors of stances established
  before the offset begins and the original pelvis shift before that boundary.
  A stance that spans the boundary retains its anchor without changing foot
  lock timing. The temporal pose solver can still affect earlier frames.
- Hand Floor Guard: `hand_floor()` spreads the required lift at `hand_step`
  independently within each selected interval and keeps the input arm outside.
  `edge_ease()` fits each edge separately from heights in that interval. The
  cosine ease lasts at least `ramp` (0.2 s), with a longer ramp for deeper
  penetration and a cap of 8 x `ramp`. The `hand_edge_step` target is 5 mm
  per frame at 30 fps. An absent track uses the whole clip, and
  `hand_floor_residual_max_m` counts only frames inside the track.

### Treadmill and walking-pad root motion

FlowHMR and ExMR use the sequence of body observations to estimate root
velocity. A visible gait on a moving belt can produce forward travel even
when the performer remains in roughly the same place in the camera view.
FlowHMR's **Static Camera** mode skips both VGGT models and continues to infer root
motion. Preserve that behavior when changing camera inputs or contact correction.

The walking-pad and sprint examples were verified with FlowHMR. The original
reconstruction already contains the forward travel. When investigating a
report, compare the original and corrected trajectories and record the selected
camera mode. Use independently measured belt speed to assess speed accuracy.
See [the sample previews and measurements](USER_GUIDE.md#treadmill-and-walking-pad-motion).

### Movie Clip preview audio

The **Audio** checkbox beside **Hide video** in the Movie Clip header defaults on and saves `preview_audio`
in `config/local.json`. Off releases the Qt player and bypasses playback audio
at all speeds. Unknown output channel layouts suspend audio away from 1x to
avoid a native FFmpeg resampler failure (#162). Keep this preference out of
projects and export. `preview_export_ui.py` uses `source_for_preview` independently.

### Preview-video export

**Pixelate / Hide video** applies only when drawing workspace previews and
source thumbnails. Keep the decoded frames unchanged for **Find person**,
object tracking, 3D reconstruction and preview export.

**File > Export Preview...** saves one MP4 pairing the selected input-camera
video with the actual current 3D viewport over the timeline trim. Preserve the
user's camera/framing, visibility, overlays and Follow Actor choice. The output uses timeline FPS and selected-source audio when present;
it does not run inference, correction or skeleton export. See
[Preview video](USER_GUIDE.md#preview-video).

`preview_export_ui.py` waits for matching decoded video/3D frame indices and
character matrices, captures the existing framebuffer on the GUI thread and
restores frame/camera/playback afterward. `preview_export.py` composes and encodes
off the GUI thread with a one-frame handoff, bounded FFmpeg logs and existing
FFmpeg. Keep the window/viewport geometry fixed during capture, reject changing
input generations and atomically replace only a finished destination. Cancel
and window close must reap the encoder before destroying its QThread. Keep test
projects and ordinary input and output media outside the public source package.
Register approved documentation samples in `installer/source-resources.json`.

### Blender bone streaming

See the [installation steps and controls](USER_GUIDE.md#stream-bones-to-blender). Install `blender_addon/rgbmocap_bone_stream.zip` from Blender's **Add-ons > Install from Disk** menu. The ZIP contains the adjacent Python source as `rgbmocap_bone_stream/__init__.py` and the MIT license. Keep the packaged source and the hash in `installer/source-resources.json` synchronized when the add-on changes.

`mocap/stream_ui.py` samples ready frames for checked offline people, independently of People visibility. The Stream list retains people with saved takes even if their stream skeletons are unavailable. **Prepare Stream Previews** queues the existing rig preparation jobs for missing or stale previews and reloads the shared scene. Live snapshots still require a valid rig on the take selected for that time. Multi-person streams use each take's shared scene transform. `mocap/bone_stream.py` sends Blender Z-up rest and pose matrices on a background thread and keeps only the latest live snapshot. The listener binds to `127.0.0.1` on the port selected in the Stream tab, default `49168`. The port is a session setting and **Reset** restores the default when available. Bind the replacement listener before closing an active stream so a port conflict leaves the current connection intact. The receiver must use the same port and reconnect after a successful change. Selection metadata is requested by compatible receivers.

`blender_addon/rgbmocap_bone_stream.py` applies poses on Blender's main thread, within the scene and view layer chosen at Connect. The stream collection stores references to its original armatures, keyed by person and rest skeleton. Keep those references when reusing rigs. Clean checks selection and scene references again at confirmation and skips armatures used by other objects. Bake reads the recorded takes on the sender thread, writes a separate Action in Blender, and detaches only after the action is assigned successfully. The app unchecks that person after Blender acknowledges completion.

### Unreal Live Link body streaming

RGB MoCap Connect 0.6.1 supports MetaHuman and UE5 mannequin targets. The
[Unreal installation and controls guide](UNREAL_LIVE_LINK.md) covers both
connection types. The main README links to the prebuilt Windows receiver
and sender bundles for stock UE 5.6.1, 5.7.4 and 5.8.4.
The inline
[MetaHuman streaming demo](../README.md#unreal-engine-metahuman-live-streaming)
lives under Sample videos. Use the [plugin guide](../unreal_plugin/RGBMoCapMetaHuman/README.md)
for receiver installation and connection. The Unreal guide also covers the
manual reference FBX and IK Retargeter workflow.

The selected editor target type applies to the next connection. Each
URGBMoCapConnectComponent persists its own type and defaults to MetaHuman
for older maps and Blueprint callers. Resolve the primary Character mesh or
one compatible mannequin mesh. Share validation between the editor and runtime.
Keep source-qualified body and reference sampling unchanged. For mannequins,
read the target rest skeleton, use a shared horizontal ankle offset and drive
the stock hand and foot IK guides. In `RGBMoCapSolver.cpp`, calibrate the two
clavicle references at solver initialization from rest clavicle and upper-arm
vectors. Keep the source clavicle delta relative to its own chest. Transfer it
onto the calibrated target reference in target parent space. Verify editor save and disconnect restore
the target's original animation and preview tick settings.

In Connect 0.6.0, **Bake...** requests the active prepared take on a
token-scoped loopback endpoint advertised by the sender's body subject.
Keep the live-subject and reference pairing, immutable take selection and
regular axis/scale conversion. Retarget offline with the same solver and
connection settings, then create an Animation Sequence on the editor
thread for the connected mesh's Skeleton. Validate the payload and save a
new Content Browser asset without overwriting an existing package.
Connect 0.6.1 requests optional per-frame ARKit samples from the same immutable
take through the loopback endpoint. Keep the original body payload for older
receivers and for body-only requests. Reuse the verified, smoothed and
neutral-calibrated FaceArchive and its source-time resolution. The editor uses
the same target ARKit mapping as live preview, stores the mapped float curves
in a separate `<AnimationName>_Face` asset on the MetaHuman Face Skeleton, and
leaves head motion in Body. Keep face failures and missing samples visible
while preserving the body bake, and check both assets after reopening.
Validate both the saved face curves and Sequencer playback. On UE 5.8.4, the
stock MetaHuman Face Animation Blueprint can ignore a standard animation
section's default slot. Enable **Force Custom Mode** on the `_Face` section
so Sequencer evaluates its curves while the Face post-process runs RigLogic.

Stream target 2 is Unreal Live Link. Target 0 is None and target 1 is Blender.
`Setup_UnrealStream.cmd` / `tools/setup_unreal_stream.py` verify commandlet
startup before keeping a receipt in `runtime_unreal_stream`. Verify that the
normal `install.cmd` runtime exists and close RGB MoCap before either route.

- Run `.\Setup_UnrealStream.cmd --prebuilt <sender.zip>` in PowerShell with the
  inner sender ZIP from the [matching bundle](UNREAL_LIVE_LINK.md#prebuilt-downloads).
  Setup selects the exact Epic Launcher Win64 version and BuildId. It checks the
  archive hashes and the app's sender source identity before starting the provider.
- Run `.\Setup_UnrealStream.cmd` to build the module in
  `developer-build/unreal-live-link` against the user's installed UE 5.6+.
  Check Visual Studio **Desktop development with C++**, MSVC and the Windows SDK
  for this route. In CMD, omit the leading `.\` from either command.

Match the receiver to the project's engine BuildId. Use `--engine` to specify
the Unreal installation root containing `Engine` for a custom install path.
Automatic discovery checks `Program Files\Epic Games\UE_5.*`. The last
successful setup selects the app's active sender.

Read the exit status and the **Live Link support is ready** completion line. The
wrapper's final pause is not proof of success. Setup verifies the actual local
provider handshake before accepting its receipt. On failure, resolve the stated
runtime/compiler/engine error and retry; preserve user projects and previous
receipts, and redact logs before sharing. Reopen the app after success. Rerun
setup with a corresponding build or sender ZIP after provider source or engine
changes.
`install.cmd`/`update.cmd` do not run this optional setup, and installing the
receiver ZIP does not replace it. See [Prepare once](UNREAL_LIVE_LINK.md#prepare-once).

`mocap/unreal_stream.py` shares the prepared StreamRig/playhead source contract,
converts off the GUI thread, and retains a bounded latest snapshot. The bridge
uses official ILiveLinkProvider and stock Message Bus reception. Do not replace
the verified cm/parent-local quaternion basis with Blender matrices directly:
rest and animation must use the same handedness/facing conversion. Preserve
multi-person scene transforms, reference/leaf lengths, removal on missing motion,
reference refresh on rest changes, and actual Provider HasConnection status.

Default paused pose refresh is 30 Hz and reference 10 Hz. Switching targets or exiting closes only this app's owned bridge. Window close/aboutToQuit
explicitly closes the transport; its non-daemon thread reaps the owned process off
the GUI thread. Do not rely on the thread flag to initiate shutdown; a lost IPC heartbeat
also stops the native bridge. Keep Blender's port rollback, packets and Bake
commands on its own path. Test numeric round trips, real native reception and
GUI selection/seek/scope changes. Receipt/build success alone does not verify
MetaHuman retarget quality. Do not copy test MetaHuman assets into the repository.

The Stream **Export Reference FBX...** button freezes the highlighted person's
current stream rig, independently of its checkbox/connection. With only one
listed person, export selects that row if no row is current. Do not silently
choose among multiple people. Report missing selection, unavailable playhead
motion and export errors with a visible message box as well as status/log text;
checkbox-only selection must not look like a dead Export button. `stream_reference`
is dispatched by `worker_progress.py` in the shared CPU runtime; do not put this
presentation-only operation in the inference fingerprint worker. The reference
writer derives the same Unreal local rest transforms as `rig_schema`, attaches
a procedural weighted mesh to every joint, then uses the installed Blender
writer to produce a standard FBX with no animation/extra leaf bones. Preserve
the verified cm/unit-scale and Z/X bone-axis options in
`mocap/stream_reference_scene.py`. Raw intermediate FBX is private to Blender.
Final files are atomically published; owned staging/requests are cleaned on
success, failure or cancellation. Failed export must retain an existing target.
A reference-only completion must not reload the people scene or change playback
placement. Window/app shutdown must close the stream even when no job is busy.

The final reference display mesh is rebuilt in the imported armature's local
space inside Blender, with weight-1 named groups and a standard Armature modifier.
Do not reuse the intermediate display skin's bind matrices or change the verified
reference/pose basis to compensate for geometry errors. Validate displayed skin
separately from skeleton matrices. Keep Unicode label/name limits consistent with
Unreal FString UTF-16 lengths; truncate labels without splitting a code point,
and reject overlong bone identities rather than truncating them.

### Saved camera display and source export implementation

`mocap/camera_tracks.py` adapts committed camera receipts without inference or
body-based camera refitting. Single-person SMPL-H FlowHMR may have no
`scene_camera.json`; use its validated `flow_world.json` basis/height and native
`flow_camera.npz` without creating a scene receipt or fitting the corrected pose. Moving FlowHMR
uses one shared median of valid original-pixel VGGT intrinsics for SAM feature
extraction and scene placement. FlowHMR's motion generator receives relative
camera rotations. Static FlowHMR bypasses VGGT and retains the focal estimate
from frame dimensions. Keep camera and feature receipts consistent. MAMMA native Z-up calibration is transported to the
app's Y-up world. FlowHMR/ExMR use saved rotation tracks. Flow gizmos additionally display
unscaled VGGT displacement; moving-camera ExMR gizmos use estimated displacement
from ORIGINAL paired world/camera root positions, never corrected poses.
Motion x defaults to 1, with 0 retaining a fixed center. Video overlay projection
remains unchanged when this display scale changes. PromptHMR Moving Camera uses
its native saved per-frame DroidCalib/Metric3D trajectory for world fitting,
overlays and Blender camera animation, without a gizmo-only translation scale.
MAMMA/GVHMR and PromptHMR Fixed Camera remain fixed. Do not interpret
an extrinsic translation vector as the camera center: use `-R.T @ t`.

Single-person ExMR/GVHMR may also have no shared-scene camera receipt.
`mocap/camera_reference.py` reads the original paired global/camera parameters
in a cancellable shared-runtime CPU subprocess, with weights-only memory-mapped
tensor loading. It derives the shape-dependent pelvis pivot from the committed
original joint cache and never fits to corrected bodies. Camera references are
kept in a maximum-eight-entry in-memory loader cache, validated against original
source stamps. Do not import Torch into the editor, write scene/floor receipts,
run inference or change motion to display a missing camera.

`mocap/camera_ui.py` owns one coalescing camera loader and a Camera Preview canvas
sharing the existing source QImage. Its video paint callback also projects the
reconstructed skeleton into the left video view when **Overlays** is on,
independently of the right Bone Overlay/Camera switches. Keep image, camera and actor skeletons paired
at frame delivery, including camera switches and rapid seeks. Do not load camera
files in painting, add a decoder, run Torch in the GUI or alter source camera
receipts, floor or poses when a display checkbox changes. Camera gizmos/path samples are bounded;
missing/stale inputs must be visible.

FlowHMR/ExMR's default-off **Refine Camera Rotation** is an explicit exception
for derived camera display matrices, not source processing. `camera_background.py`
adapts PR #18's masked first-frame feature tracking, held-out validation, 2-degree
limit and sampled interpolation. Failed/rejected observations retain the saved
rotation, and static-camera results skip the operation. Preserve its acceptance
thresholds rather than forcing a correction when texture or parallax is unsuitable.

`camera_background_worker.py` uses the existing shared runtime in an isolated
CPU-only process; `worker_progress.py` routes the stage before inference/cache
fingerprinting. One coalescing camera loader owns it, cancels/reaps it on toggle,
replacement or close, and never imports Torch into the GUI. Windows progress is
read from a bounded, atomically replaced transient file at no more than 5 Hz plus
phase/final updates. Opaque startup remains active with elapsed time. Temporary
input/output files live under `cache/camera_background/job-*` and are cleaned
when the request ends; stale directories after an abrupt application termination
are disposable with the app closed.

The session refinement cache is limited to four entries and 32 MiB of changed
matrices, validated against input stamps and the camera/core/worker code digest.
Unchanged results do not store another matrix copy. Matrix payloads are limited
to 32 MiB, reports to 1 MiB, captured logs to 512 KiB, fitting samples to 600 and
worker runtime to 180 seconds. Known actors must have usable tracking boxes.
Temporary preparation can use additional bounded memory beyond the cache limit.
No new model/runtime packages, inference signatures, source camera receipts,
source poses, contacts or FBX/BVH animation may change. Checkbox state belongs
only in workspace view metadata (`camera_background`). Test accepted and rejected
cases, exact off restoration, cache invalidation, cancellation, source preservation
and frame/image/camera pairing separately.

`mocap/source_export_dialog.py` supplies source export options.
`biped_bvh.py` adapts PR #18's Character Studio naming and uniform ZXY
conversion for all 52 joints, including fingers. `bvh_profile` propagates through
every person/take export request. Generic output can stream original motion
rows when only the rest offsets change. Biped uses bounded 128-frame batches
and a temporary intermediate when rest, floor, placement or first-frame options
change the exported copy. Close the intermediate on success, failure and
cancellation. Preserve units, timing, physical keyed rotations and source caches. Uniform Euler order can
change fractional interpolation; do not claim identical between-key motion or
verified 3ds Max behavior from the Blender/numerical checks alone.

`source_export_worker.py` routes BVH saves through the cancellable worker without
changing AI worker/cache fingerprints. Keep selected-result, pending contact and
shared-scene guards, generation checks and atomic destination replacement in
`fbx_export.py`/`export_copy.py`. Unchecked FBX output must remain identical.
**FBX Compatibility (Maya)** is default-off and applies to source FBX, including
GEM-X Native77. The worker prepares the selected take with the existing export
options, then runs `fbx_compatibility_scene.py` in the included Blender runtime.
Reuse the existing rest-pose sampler so the final FBX keeps the original bind
pose and writes animation keys to bones. Verify the source generation again
before publishing the converted file. The worker owns and cleans its staging
folder using the Blender export marker.
Source FBX requests may set `fbx_rest_pose` to `t` or `a`, including Native77.
Apply the pose after any symmetrical-rest geometry changes. Rotate the entire
upper-arm subtree about the shoulder so child offsets and terminal tip offsets
stay fixed in parent space. Write the choice to the bind-pose table and static
arm rotations. Keep the same PreRotation and motion key values so FBX tracks
keep their interpolation between keys. The optional first frame follows the
selected reference. Older requests without the field use the legacy writer
behavior. Validate the bind and keyed/fractional poses after reimport, including
the Blender compatibility pass.

### UE5 Mannequin FBX export implementation

The `ue5_mannequin` FBX profile selects `ue5_target` (`manny` or `quinn`)
and `ue5_in_place`. The default-off `ue5_include_mesh` sends the chosen
stock skin to the Blender worker. The profile uses the same committed take
and generation checks as Generic FBX and supports mapped SMPL and SOMA
Native77 inputs. `mocap/ue5_reference.py` loads the bundled reference and skin
under `third_party/ue5_mannequin`. Keep the Epic notice with the 5.7.4 Third
Person template data. Match the skin and reference to the same template build
and update their byte counts and hashes in `installer/source-resources.json`
and `SOURCE_MANIFEST.json` after regeneration. Follow the
[bundle notice](../third_party/ue5_mannequin/NOTICE.md) for provenance and build
commands. Export needs the character Blender runtime. The Live Link sender
and MetaHuman receiver are separate from this export path. See the
[user workflow](USER_GUIDE.md#ue5-mannequin-fbx) for Unreal import settings.

`mocap/ue5_retarget.py` uses source pose deltas, target lengths, a fixed-length
leg solve and target-oriented IK helper tracks. The stock root carries planar
translation only. Keep one horizontal offset for both ankle targets so the
source stance width scales with the target leg length.
`mocap/ue5_fbx_scene.py` writes the optional skin and animation with Blender in
the owned export staging directory. The rig-only path emits an explicit FBX
`BindPose` record. Preserve the stock rest transforms in both output modes,
including a unit-scale root and centimetre bone offsets. Match the elbow and wrist
directions from source joint positions. Calibrate palm and finger axes from
both rigs' geometry, including the source's registered terminal tip offsets.
Test Manny and Quinn against Epic's existing `SK_Mannequin`. Compare the
evaluated elbow plane, palm and all digit directions to the source alongside
timing, scale and skeleton-asset preservation. With the skin enabled, verify
mesh deformation in Blender and test Legacy and Interchange imports in a fresh
Unreal project with no mannequin assets. Check that each importer creates a
Skeletal Mesh, Skeleton and Animation Sequence with the stock hierarchy.
Compare bind transforms and evaluated poses against the rig-only export.
Use a take whose first motion frame differs from the stock pose. An importer
can use frame 0 as the reference when it rejects the FBX bind pose. Check a
take with varied ankle spacing and verify root travel with `ue5_in_place`
both enabled and disabled. See the
[bind pose and foot spacing checks](VALIDATION.md#ue5-mannequin-bind-pose-and-foot-spacing-2026-11-20)
and [original mesh export checks](VALIDATION.md#ue5-mannequin-fbx-with-optional-mesh-2026-11-20).

### SMPL floor alignment for export and streaming

`fbx_bind.prepare` anchors the static FBX/streaming source bind to the rest
sole. Rebuild older prepared previews after this bind change. At publish time,
`export_options.recorded_auto_floor` reads the applied correction result.
For flat automatic floors, subtract this height once from the outgoing
motion's Y translation. Use the shared height after actor placement in a
people scene, and the take-local height for standalone export. Keep explicit
manual, multilevel and raw motion placement. Blender and Unreal live and baked
streams use the same `StreamRig.pose` path and keep the reference rig identity
independent of the motion offset.

Apply the offset to standalone FBX and BVH and to character FBX/VMD,
including UE5 Mannequin retargeting's source motion. In `export_copy.py`, use
the toe clearance from the committed `fbx_rest` to raise the root OFFSET of
the exported BVH hierarchy. Apply this clearance after building symmetrical
rest offsets and before Biped conversion. Keep exact Euler keys for shifts
without rotation, and revalidate source files and the correction report before
publishing. Keep the internal BVH cache and native SOMA path independent.
Portable Blender bundle motion uses its recorded coordinates with the matching
mesh and camera. Verify positive and negative automatic floor heights against
fixed zero, frames, bind transforms and shared actor offsets.

### Portable Blender export implementation

Source FBX/BVH requests accept default-off `place_at_origin` and `symmetric_rest`.
`gui.py` attaches a stable `origin_group` for each person, distinct from display
names. Within an export batch, each actor's first exported take determines one
constant XZ offset; later takes retain their relative travel and Y is untouched.
This intentionally discards placement between different people.

`export_options.py` constructs mirrored averaged-length rest offsets and a
vertical central chain. BVH changes exported hierarchy offsets; a rest-only
Generic export preserves MOTION bytes. FBX uses the same canonical reference
geometry with new proper display/rest bases and corresponding terminal markers.
Validate input rigid offsets against the original committed bind, not the new
lengths. Do not materialize a full new animation or rerun inference/contacts.
Changed proportions intentionally change animated endpoints. With both options
off, preserve the source proportions and horizontal placement. The standard
sole and automatic floor rules still apply. `blend_export.py` explicitly clears both flags
before its nested FBX export; MAMMA whole-scene requests never propagate them.
Keep source results/receipts immutable, stream bounded BVH blocks, and validate
ordinary Blender imports, profiles, T-pose combinations and independent actors.

`blend_export_ui.py` constructs requests and selects new, collision-free bundle
folders. `blend_export_worker.py` routes `save_blend`/`save_blend_scene` through
`worker_progress.py` before inference fingerprinting. Keep the existing runtime
registry and inference worker untouched. General bundles in `blend_export.py`
reuse `camera_tracks.load` and the isolated original-reference loader; never
re-estimate the camera from a corrected body. Export only the requested take
interval, transport the skeleton once through its existing shared placement, and
use cameras already in that common world without applying the placement twice.
Optional camera tracking, movement scale and background refinement affect only
exported cameras. T-pose shifts both motion and video by one frame.
One-file requests use a single staging bundle and assign take offsets from the
earliest selected source start at the common export frame rate. The Blender
builder offsets each armature action, keys take visibility and binds background
cameras to timeline markers. Reuse identical video files and keep paths relative
to the bundle. When enabled, the leading T-pose occupies one shared frame.

For ordinary Blender exports, propagate `include_body_mesh` through
`workflow_jobs.export_row`. An absent key keeps SMPL meshes off and native
SOMA meshes on. `blend_surface.py` streams the selected SMPL-H vertices,
evaluated SMPL-X preview or native SOMA vertices to relative PC2 caches.
Apply shared placement once before converting to Z-up. The editable rig and
baked surface are independent. Start the mesh on the first motion sample
(SMPL frame 0 plus offset and any lead-in, native SOMA frame 1 plus offset).
Check both visibility and evaluated coordinates after reopening the bundle.

`blend_multicam_export.py` adapts PR #18's full-scene pipeline: current checked
MAMMA people/takes, full selected SMPL-X LBS surfaces streamed one frame at a
time into PC2, source skeleton FBX, saved fixed calibration and working videos.
`blend_multicam_scene.py` builds an overview plus per-camera linked scenes.
Preserve half-open take visibility and the original shared timeline. Body meshes
use caches, not armature deformation. Keep model-derived asset inputs private;
do not distribute body files or model assets with application source. Only the
user-requested animated scene is exported. Registered assets retain their terms.

The builders `blend_export_scene.py`/`blend_multicam_scene.py` run only in the
existing Blender 4.5 runtime, with autoexec disabled and bounded CPU threads.
They install no frame handlers/scripts. Movies and PC2 use relative paths; test
relocation including Unicode folders. Verify imported bone matrices, actual
PC2 evaluated vertices, camera projection (including unequal fx/fy and shifted
principal point), frame timing and object-transform key exclusion.

`blend_support.py` owns exclusive sibling staging directories, bounded video
copying and log reads, free-space checks, progress forwarding, and native-process
termination on errors/cancellation. Remove only exact owned staging paths with
the matching request marker; never remove completed bundles or existing user
folders. GUI cancellation terminates the worker tree and cleans its known staging
directory. Revalidate source/stat/generation/scene receipts before publishing.
MAMMA currently bounds the common trim to 1800 frames/eight people; geometry
baking must not accumulate whole mesh sequences in RAM. No new inference,
runtime dependency, source motion or contact change is part of export.

**File > Settings...** stores `ui_theme` and `ui_scale` in the installation-local
`config/local.json`. Dark and 100% are the defaults. The app updates the
Qt palette, fonts, widget styles, and timeline geometry when the user clicks
**OK**. The system display scale still applies.

## Character retargeting and export

- **File > Import Character...** accepts Mixamo- or Unreal Mannequin-named FBX, VRM and PMX, and adds the character in rest pose below people. Up to eight characters per project are supported.
- Right-click the character and choose **Retarget > [source person]**. Review via timeline; row checkboxes control visibility. Custom bone mapping is not implemented. Unsupported or incomplete mappings must not be silently relabeled.
- GUI retargeting bakes a take's smoothed Track Face coefficients and matching relative vertex deltas into its optional `preview-face.npz`. The character GPU pass applies those deltas before bone skinning. PMX uses the same mapping for viewport, FBX and VMD face output. The VMD writer samples face and body on the same 30 fps clock and writes only unambiguous native morph names that fit the CP932 field. Older takes and characters without compatible face data can still play body motion. Rerun **Retarget** after updating Track Face or its neutral frame.
- Use the independent PMX eye bones' rest axes to apply bounded rotations from the tracked look coefficients. Existing directional ARKit morphs drive their matching channels. Generate eye curves in the preview or face export process while keeping the saved body bake independent of face tracking.
- `mapping.fbx_roles` resolves FBX rigs by Mixamo names, or by UE4/UE5 Mannequin names without case. The Unreal torso roles take the first, middle and last bone between `pelvis` and the clavicles; a two-bone torso gives Spine and Spine1 its lower bone, and the SMPL-family pipeline rejects that rig. Unreal fingers map `*_01` to `*_03` and skip metacarpals. The FBX `kind` stays `mixamo` so saved characters keep their file names.
- For GEM-X, `gemx_retarget.rest_swings` aligns the mapped bind segments before applying the captured rotation. Final finger segments inherit the preceding correction. A wrist without a mapped middle finger inherits the forearm correction. Verify both A- and T-pose targets.
- FlowHMR SOMA-X uses the separate `flow_fps is not None` path in `blender_soma.py`. Preserve its hand offsets, signed limb axes, PMX knee handling and camera placement. Both Native77 paths accept two-spine Unreal rigs. The SMPL pipeline requires three distinct spine roles.
- Standard SMPL-family retargeting computes clavicle motion relative to the chest in `mocap/retarget/calibration.py`. The rig-based A-pose correction measures the source and target rest geometry once per take. For PMX A-pose rigs, compute the clavicle lift and elevation gain once from the source and target rest geometry. Apply the same calibration throughout the clip while transferring the captured chest-relative rotation. Keep the target bind and source caches intact. Verify a T-pose, an A-pose, a torso rotation and an asymmetric shrug. Rerun **Retarget** to update existing baked characters.
- The PMX importer accepts `上半身3` or the supported full-width aliases for the middle slot when the actual hierarchy places that bone directly between `上半身` and `上半身2`. Preserve native names and the three-slot torso mapping.
- The SMPL-family PMX pipeline initializes the pelvis in the captured pelvis orientation before solving contacts. The PMX pelvis and first torso bone can be siblings with nearly coincident pivots, so their position difference is unreliable as a pelvis axis. Use the same pelvis rotation when preserving the hip joint positions during characterization. Verify a standing pose, a jump and a landing with correction enabled, plus a take without foot contacts. Measure the baked foot mesh against the source floor and confirm the source contact timings.
- The source's applied contact timings are used. **Apply Correction** refreshes linked characters; after other source changes retarget again. Targets that cannot be reached do not cause bone stretching. Different limb lengths can change travel distance, and editing may be required in a 3D tool.
- The app defaults to **Automatic** for VMD **Root Motion Bone**. With Foot IK enabled, Automatic tries **Center (センター)** on rigs with foot IK goals outside the Center hierarchy. A Center compatibility failure falls back to **Current root**. Explicit selections and the CLI's Current root default are preserved. **Center** applies the final placed root transform at the native Center pivot and omits the original root track. Preserve Center's existing motion, and reject incompatible hierarchy, weights, constraints or PMX grants. Verify that the new VMD preserves the body transform and composes with each **Position** preset. Check the native VMD bone and IK records, then reimport on a fresh PMX. MMD Tools can reuse an existing Blender Action and retain an earlier master-root F-Curve.
- **Export Character...** offers FBX with or without character mesh, and VMD for PMX characters. VMD is sampled at 30 fps for the same PMX model and can include **PMX Face and Eye Motion (VMD)** through **Export Face**. VMD **Position** changes the final root's planar translation after applying take placement and PMX waist-grant compensation. Keep height, root rotation and the original PMX bone names and hierarchy. **Place at origin** uses a constant offset per VMD. **In Place** removes planar root translation per sample. Character FBX preserves its imported rest hierarchy and keys body bones, not the armature object. The character viewport uses original-resolution base-color textures with simplified lighting. Texture caches are prepared off the GUI thread, independently of motion; existing characters prepare them on first display.
- A separate Blender runtime is used for character import, rig evaluation and baking/export; the user need not open Blender for the app workflow. Mixamo FBX import uses Blender 4.5's `bpy.ops.wm.fbx_import` for both binary and ASCII files, including FBX 6.1. Preserve upstream licenses and the bundled Blender environment. See [character retargeting](USER_GUIDE.md#character-retargeting) and [FBX/Blender](USER_GUIDE.md#fbx-and-blender).
- Mixamo FBX exports with a mesh map the existing Principled BSDF specular tint image to FBX `SpecularColor` during export. The legacy Blender importer restores the texture. The newer Blender importer may skip it in Blender-written FBX files.
- MAMMA retargeting must use `mocap.mamma_body.body_path(project)`, including its actor-specific folded shape data. Never substitute the standard SMPL-X body used by ExMR/GVHMR, or require that extra model for a MAMMA-only workflow.

## Projects, state and protection

**Save Project As** counts shared hardlinked files once and creates any new
links entirely inside the copy. If a destination cannot create a hardlink,
recheck the space budget before falling back to copying. Keep project manifests
independent so staging can rewrite location metadata. Character index writes
preserve unreadable input files before committing a replacement.

- Default projects live under `<installation>/projects/`; **Save Project As** creates and switches to a copy at a user-selected location. Open the saved `project.json` using **File > Open Project**. A project may contain `exmr`, `flowhmr`, `gvhmr`, `mamma`, `prompthmr`, `gemx` and `vidihand2` result folders; model switching loads existing results when available. For MAMMA, **Save Project As** copies the original camera inputs into the saved project. People, takes, contact edits and imported characters are project data.
- A saved MAMMA take restores camera thumbnails and switching from the prepared clips in the project, including when originals are missing. Keep camera order and the saved take offset. Disable a view when both its prepared clip and original are unavailable. Keep original input paths and metadata for reconstruction. See [MAMMA playback](MAMMA.md#reconstruct-and-export).
- `models/`, `projects/`, `cache/`, `character_scenes/`, `runtime*/` and `.setup/` are local data, not source artifacts. User project folders can also be outside the checkout. Never assume `.gitignore` protects a path that was already tracked or will be force-added. Check `git status` and tracked files before committing; do not upload model weights, video, personal data, credentials, generated motion or caches. Explicitly approved README sample assets are exceptions.
- Preserve source videos, registered weights and project data. Do not delete project subfolders, results or receipts to fix a problem: they can be referenced by saved metadata. Cache cleanup and setup-download cleanup are distinct from deleting saved work; see [storage and cleanup](USER_GUIDE.md#storage-and-cleanup). Obtain authorization for destructive cleanup.
- `mocap/paths.py` defines `ROOT`, `RGB_MOCAP_DATA`, models and projects; normal portable startup sets its own data location. When diagnosing an actual run inspect the effective environment rather than assuming a path.

## Resources and performance

`sidebar_scroll.py` routes ordinary wheel events over closed combo boxes and
number inputs into the right settings scroll area. Do not let scrolling mutate
inference/correction options and trigger model checks or viewport repainting.
Preserve native high-resolution deltas, open popup scrolling, keyboard/text/button
edits and deliberate focused Ctrl+wheel. This is scoped UI input routing, not a
model/cache/precision change or an application-wide wheel filter.

**Resource Safety** defaults on below Resource Mode. Off skips the measured
RAM/commit-headroom stop and sets the PyTorch allocator fraction to 1 (no app
VRAM cap). Keep adaptive batch/path selection, actual OOM backoff/recovery,
the independent stall check, cancellation and generation protection in both
settings. Do not describe this option as disabling every memory check or as a
guarantee that a workload fits. See [behavior and thresholds](PERFORMANCE.md#resource-safety).

It is an installation preference in ignored `config/local.json`, not a project
or inference option. Preserve other local settings when writing it. GUI jobs
snapshot the preference and pass `RGB_MOCAP_RESOURCE_SAFETY=1` or `0` into all
worker runtimes, including isolated launches; only explicit `0` disables it.
Never remove actual OOM handling or
change model equations/precision when extending this control. Model result
identity must not include this local checkbox value.

`mocap/local_choices.py` keeps window conveniences in the same file through
`resource_safety.update`. `source_export` and `character_export` hold the last
choices confirmed in each export window, under the request option names; take
scope, chosen takes and Blender project settings are excluded. `motion_model`
holds the last offline model picked in the selector. Only user picks are saved. Opening a project restores its own model without
writing the file. Missing, malformed or unoffered values fall back to the window
defaults. A saved optional model falls back to ExMR when its configured runtime
is unavailable, including when ViDiHand2 source setup is missing. The choices
are local to the installation and independent of project or inference identity. **Defaults** restores each
dialog's initial export controls, including the Blender controls in the source
dialog. Preserve the current take selection and scope. Discard retained
unavailable choices on reset and persist the restored preferences only when
the dialog is accepted.

`default_settings` holds the starting settings saved explicitly with **File > Save
Settings as Default** and removed with **Reset Default Settings**. Each command
lists the proposed values and updates local settings only after **OK**.
`project_workspace_ui.DEFAULT_SETTINGS` maps the stored keys to the editor controls
and display labels. Starting options include GVHMR add-ons, FlowHMR and ExMR
options and camera rotation refinement, PromptHMR camera and interaction,
VGGT-Ω OPT for FlowHMR with Omega and MAMMA, correction mode/preset/locks, Track Face and its options and
Resource Mode. MainWindow startup and new single- or multi-camera inputs apply
these preferences after the built-in resets. An explicit reset restores **Automatic** for the next clip alongside the
other built-in values. Resource Mode stays local and is passed to workers as
`RGB_MOCAP_COMPUTE_MODE`. Resource Safety has its own local preference.
Trim, floor, pelvis offset, people counts and MAMMA calibration belong to the
capture. In an existing project, restore saved result and camera view selections.
Use local model defaults only for absent settings groups in models without a saved
result. Track Face uses the local default when a project has no saved Track Face
setting.

Use **Resource Mode > Automatic** by default. It keeps the fast path when the current GPU budget is sufficient and selects supported Low Memory paths per operation when needed. A supported fast operation that raises CUDA OOM is released and retried once in Low Memory. ExMR Low Memory uses CPU-first body/hand loading and converts Sapiens' existing FP16 layers before GPU transfer; ExMR body/hand batches stay 8. FlowHMR offloads SAM/VGGT blocks; MAMMA offloads VGGT camera blocks while retaining its pinned masks/landmark/fitting settings. GVHMR/add-ons retain adaptive image batches and full-context attention. The saved Automatic selection is not changed. Resource decisions and memory advice appear in the app Console and CMD. Model precision, frame count, resolution and iterations are not reduced. CPU loading/offloading can be slower and use more RAM; it is not a promise every clip will fit. Estimates select a path, never reject a job. With Resource Safety enabled, the desktop checks actual RAM and Windows allocation headroom every 0.5 seconds and stops workers when these become low. Preserve completed stages, genuine model limits and original motion. Do not rerun inference for operations that can use existing results.

PromptHMR retains the same one-image batch/full temporal context in Automatic
and Low Memory; extra block offloading is not implemented. Do not promise a
mode-dependent VRAM saving or an unsupported offload retry for this path. Actual
allocation failures are still reported; proactive limits follow Resource Safety. Its 422-frame/two-person run took 236.2 s, with peak
allocated VRAM 4.61 GiB (7.83 GiB reserved) and worker working set 8.74 GiB; see
[scope and stage times](models/PROMPTHMR.md#recorded-validation).

With Resource Safety enabled, GPU allocator limits share ComfyUI's external-use margin: 600 MiB on Windows, 700 MiB above 15 GiB GPU capacity (400 MiB on other systems). Subtract it from actual free VRAM without an additional percentage cap or fixed FlowHMR/ExMR 3/2 GiB reserve. This margin is separate from inference working space. Keep offloading in the app's validated `memory_mode.py` / `gpu_offload.py` adapters, without importing ComfyUI or changing model precision. Offload is inference-only, synchronous and unpinned; close hooks/models on success and failure. Actual RAM pressure remains a stop condition when Resource Safety is enabled because offloading can increase host memory.

### Measured savings and acceleration

`gpu_offload.load_vggt` uses meta initialization plus `assign=True` only for the
camera-only fast path. Preserve copy loading for Low Memory (including Automatic
fallback/retry) and generic depth loading. The Low Memory assign experiment
increased Windows private allocation despite slightly lower working set. Require
all checkpoint tensors to be materialized before device transfer; do not fill
missing meta tensors with guessed values. Camera outputs must remain unchanged.
This is a loader optimization for FlowHMR/MAMMA VGGT, not a new precision mode or
a global loading policy for the other models. See [its measurements](PERFORMANCE.md#vggt-camera-checkpoint-loading).

Use [PERFORMANCE.md](PERFORMANCE.md) for recorded conditions and current applied
methods, and [older processing records](USER_GUIDE.md#recorded-processing-time-and-vram)
for historical long-clip observations. Do not present old timings as a current
release forecast. On the documented RTX 5090 PC:

| Observation | Result and scope |
| --- | --- |
| ExMR Automatic → Low Memory | Allocated VRAM **5.68 → 3.87 GiB**, RAM working set **11.88 → 11.94 GiB**, **89.01 → 94.78 s**; earlier 60-frame app-mode check. |
| FlowHMR Automatic → Low Memory | Allocated VRAM **6.10 → 2.77 GiB**, RAM **8.42 → 8.75 GiB**, **95.24 → 96.15 s**; earlier 60-frame app-mode check. |
| GVHMR + add-ons, same short mode check | No meaningful whole-job saving: **4.204 → 4.203 GiB** allocated VRAM. Low Memory need not benefit a short job that already fits. |
| MAMMA | Whole-pipeline paired VRAM saving was not recorded. Shared VGGT component offload saved **52%** allocated VRAM but took **3.3×** as long in warm inference; it is not whole-MAMMA offloading. |
| Connected phase workers | One-person / 60-frame worker time fell **44% for ExMR**, **24% for FlowHMR**, with unchanged measured peak VRAM. Excludes discovery, cameras, correction and export. |
| Bounded prefetch / warm feature stages | Flow Fast SAM about **5% less time**; ExMR Sapiens/hand about **25% less**, body with unused readouts omitted **29% less**. Similar VRAM, sometimes slightly more RAM. |

The mode checks predate the latest acceleration. Low Memory saves GPU memory,
not necessarily RAM; individual CPU-loaded models can add several GiB of host
working set. Automatic selects a path per operation, not from a guaranteed
whole-job capacity prediction. FlowHMR's Low Memory SAM batch is one even when
the saved Adaptive Batching box is on; its GPU Hand Crops selection is retained.
The three Fast SAM switches default on for new work, preserve saved off settings,
and only apply with Fast SAM. See [their separate measurements and output differences](PERFORMANCE.md#flowhmr-fast-sam-switches).

FlowHMR additionally uses the reviewed 256-query attention implementation for
every clip length, with FP32, unchanged visibility/RoPE and full sequence context.
Do not substitute temporal chunking or change steps/precision. Network sources
are recorded in `third_party/FlowHMR/RGB_MOCAP_PROVENANCE.json` and motion receipts.
No runtime package changes or additional compilation are needed.

The default-on `sam_hand_stride4` setting controls **4-Frame Hand Sampling**.
It is distinct from the spatial `sam_batch4` key: body features stay per frame,
hands use indices 0,4,8,... plus the last frame, and bounded CPU linear feature
interpolation fills all output frames. Keep the same indices across OOM splits,
one-frame Low Memory batches and people/take jobs. `flow_hand_sampling.py` holds
the schedule/interpolation; `flow_fast_sam.py` also supports body-only sub-batches.
The body decoder provides the first placement hips without requiring hand fusion.
Saved off is respected; an absent setting defaults on for future reconstruction,
without automatically replacing cached motion. Include the option and sampling
code in feature identities; never alias this numerical change to an older cache.
Publish no partially interpolated tokens.
Tests measured 41–49% less warm SAM feature time and 5.43→4.21 GiB allocated VRAM
at batch 16, but body/wrist positions and contacts can change too. See
[the model guide](models/FLOWHMR.md#query-batched-motion-attention-and-sparse-hands).

FlowHMR's optional `hamer` flag defaults **false** and forces `fast_sam` and
`sam_hand_stride4` true. The UI locks those dependent switches while enabled.
SAM publishes per-frame body-derived hand boxes with its feature receipt.
`flow_hamer.py` runs `flow_hamer_entry.py` in the existing **ExMR** runtime, never
imports its incompatible packages into FlowHMR, and reuses shared HaMeR/MANO
assets. It applies ExMR crops/mirroring and Gaussian rotation smoothing to
direct HaMeR finger predictions; this is not ExMR's learned HandMR inference.
HaMeR itself uses every frame, eight hand crops per batch (one with CPU-first
loading in Low Memory), without another detector. Keep invalid-hand fallback,
bounded capture/prefetch, child cancellation and atomic cache receipts intact.
Release the parent GPU model before launching the child. Preserve
`flow_prediction.pt` as the untouched FlowHMR output; optional fingers go to
`flow_hamer_prediction.pt`. `flow_placement.py` selects the source recorded by
the committed generation, not a draft checkbox value. Preserve root/body/wrist,
shape, camera and native contact tensors exactly before subsequent correction.
HaMeR's local matrix predictions map directly to SMPL-H's 15 joints per side;
mirror the left local matrices but do not add/subtract a MANO/SMPL hand mean.
Do not promise better accuracy for every video or ExMR-equivalent temporal stability. See
[HaMeR details and requirements](models/FLOWHMR.md#optional-hamer-fingers).

FlowHMR's `flow_sam_batch.py` selects 1/2/4/8/16 frames from current allocation
headroom, free RAM and resolution after loading. Preserve the legacy
`sam_batch4` boolean key so saved off values stay off. The 16-frame ceiling is
a measured efficiency choice, not an upstream model limit. Recheck memory
between prepared batches; retry an unpublished chunk at a smaller batch only
after releasing its OOM traceback. Keep one-frame failures connected to the
existing scoped Low Memory retry. Do not grow queues, change precision, drop
frames or lose the first 30 placement anchors. Include the helper in feature
cache identities; metadata downloads must not invalidate other AI stages.
The 2026-11-02 tests found 16–23% less warm feature time than batch 4, allocated
VRAM 3.84 → 5.43 GiB and about 0.20 GiB more warm RAM. Fresh short app jobs
benefited much less because loading dominated. Official Lite SAM and the combined
GPU body/hand-crop trial were slower here and remain experimental; body-only
cropping was not isolated. Do not silently replace the active
Fast SAM package. See [the full scope](PERFORMANCE.md#flowhmr-adaptive-batches-2026-11-02).

The selected Fast SAM batch upper bound, GPU Hand Crops state, Low Memory
single-frame choice and OOM batch-retry messages are shown in Console and CMD.
Available-memory checks and a final partial batch can lower the effective size;
cached features do not select a new batch. Keep worker `info` events routed through
the console mirror without replacing processing progress or changing inference.

When reporting new tests, keep inputs, model files, settings and timing scope
fixed. Separate cold worker startup from warm inference, allocated from reserved
VRAM, and working set from private/system RAM. Do not sum speedups from different
baselines or use sampled worker peaks as whole-PC usage/minimum requirements.
Fixed-feature motion was exact in the latest validation; fresh preprocessing
had maximum joint differences below 0.9 mm, with baseline repeats also varying.
The GPU-crop comparison is separate and reached 4.8 mm maximum. Neither measures
accuracy against ground truth. Preserve these distinctions and numerical paths.
Keep private benchmark projects, raw logs, account details, machine paths and
licensed assets out of public documentation; publish only curated measurements.

The app uses separate runtime profiles to maintain compatibility, with bounded batches, previews and background workers. Keep video decoding, large I/O and numerical work off the GUI thread. Playback responsiveness, synchronization and resource cleanup are correctness requirements. If changes affect these, measure frame-time outliers and repeated open/close behavior; do not infer universal performance from a short test.

## Code map and verification

- GUI, people, controls and logging: `mocap/gui.py`, `workspace_ui.py`, `people_ui.py`, `character_ui.py`, `console_log.py`, `tooltips.py`; remembered window choices: `local_choices.py`.
- Model selection and loading: `mocap/motion_tools.py`, `models.py`, `model_guide.py`; worker routing and runtimes: `worker.py`, `worker_progress.py`, `runtime_registry.py`, `compute_policy.py`.
- MAMMA inputs/UI: `mocap/mamma_inputs.py`, `mamma_ui.py`; processing: `mamma_pipeline.py`, `mamma_camera.py`, `mamma_publish.py`, `mamma_body.py`; runtime/assets: `mamma_runtime.py`, `mamma_manager.py`, `mamma_models.py`, `installer/mamma-runtime-lock.json`, `tools/setup_mamma.py`. Follow [the native-build runbook](MAMMA_AGENT_SETUP.md) instead of guessing module build commands.
- PromptHMR UI/pipeline: `mocap/prompthmr_ui.py`, `prompthmr_pipeline.py`, `prompthmr_cache.py`, `prompthmr_publish.py`, `prompthmr_scene.py`; runtime/assets: `prompthmr_runtime.py`, `prompthmr_manager.py`, `prompthmr_models.py`, `prompthmr_worker_boot.py`, `installer/prompthmr-runtime-lock.json`, `installer/prompthmr_adapters.py`, `installer/verify_prompthmr.py`, `tools/setup_prompthmr.py`. Follow the separate setup/verification steps above.
- ViDiHand2: `mocap/first_person/` owns runtime configuration, tracking, arm IK, camera alignment and the saved rig. Check the regular workspace, Model Manager and native FBX when changing the take format. [ViDiHand2 verification guidance](#vidihand2-first-person-capture)
- Project storage: `project_storage.py`, `project_workspace.py`, `project_save.py`; contact correction: `correction.py`, `contact_trajectory.py`, `contact_pose_plan.py`, `contact_arm_plan.py`, `body_contacts.py`, `stay_in_place.py`; manual timing and option tracks: `foot_contacts.py`, `option_tracks.py`, `footlock_editor.py`.
- Source mesh / bone fit and preview: `source_animation.py`, `source_surface.py`, `surface_roll.py`, `preview_data.py`, `viewer.py`, `viewport.py`; source export: `fbx_export.py`, `fbx_writer.py`, `scene_export.py`.
- Character pipeline: `mocap/retarget/` plus `character_data.py` and `character_ui.py`; Blender backend and model-specific constraints must be considered separately from source-person export.
- Installation/update: `install.cmd`, `update.cmd`, `tools/git_bootstrap.ps1`, `tools/git_managed_install.py`, `tools/git_update.py`, `installer/runtime-lock.json`. Native correction source/build instructions: [developer-build/motion-correction](../developer-build/motion-correction/README.md).

Inspect [BUILD.md](BUILD.md), [VALIDATION.md](VALIDATION.md) and relevant code before edits. The developer `.venv` workflow is separate from ordinary Git/CMD installation. Run targeted checks for modified behavior; real model inference, real GPU use, Blender/MMD import and clean-install compatibility must only be reported when actually tested. This public checkout may not include private regression tests or licensed assets.

## Real-time tracking and updates

[RGB MoCap Live](https://github.com/toyxyz/rgbmocap_live) now provides PEAR real-time
tracking. Existing RGB MoCap installations use `update.cmd`. Setup preserves local
models, projects and former live assets. A saved `pear` startup choice falls back to
ExMR. The retired CLI command reports the migration link. The Stream tab and CLI
`stream` command still send saved motion to Blender or Unreal Live Link.

MAMMA retains GeoCalib over the Flow runtime. A valid legacy receipt can still
point at the overlay under `runtime_pear/`. Preserve that overlay, its receipt,
and the installed checkpoint key and path during updates. Fresh setup uses
`runtime_camera_alignment/`. See [camera alignment support](BUILD.md#mamma-camera-alignment-support)
and the [separation validation record](VALIDATION.md#rgb-mocap-live-separation).

## International Windows filenames and text output

Use UTF-8 explicitly for application JSON, text logs and subprocess text pipes.
Launch every isolated/development Python worker and setup verifier with
`-X utf8`; `-I` ignores the parent's `PYTHONUTF8` and `PYTHONIOENCODING` settings.
The GUI uses separate incremental UTF-8 decoders for each worker channel and
character job. Preserve decoder state between pipe chunks and flush at EOF;
never decode each arbitrary chunk independently. Keep existing buffer limits.
Single and batch workers report the original failure even if writing an error log
fails. Use the Windows path diagnostic for the console and preview messages.
A GUI handler exception stops the pending queue, drains logs and releases the
finished process. Invalid protocol lines are logged as malformed.

Use `mocap.image_io.read_image` / `write_image` for filesystem-backed OpenCV
images on Windows. They retain the existing codec and pixels, while Python
handles Unicode filenames. MAMMA's upstream-script calls and PromptHMR's isolated
worker use the temporary `unicode_image_paths` scope. It restores OpenCV entry
points even on errors. Do not apply this process-wide scope in the GUI or in a
process running concurrent unrelated jobs. Include this helper in affected
inference receipts; never bypass generation validation.

Pass filesystem paths as argument-list elements rather than shell fragments.
Keep delayed expansion disabled in entry-point CMD files so exclamation marks
in installation paths survive. Generated UTF-8 native-build CMD files must
select code page 65001 before reading non-ASCII command lines. Do not change
model versions, regional Windows settings or source motion to repair text.
VMD's specified CP932 fields remain CP932; an international file path does not
make that legacy file format capable of storing every Unicode label.

The 2026-11-02 checks covered English, Western European accents, Japanese,
Cyrillic, Korean, Chinese, combining accents and emoji paths on one Windows PC.
Hostile parent encodings were simulated; different OS languages, clean installs
and fresh CUDA compilation in every such path were not independently tested.
See the [validation record](VALIDATION.md#international-windows-paths-and-output-2026-11-02).


### Unreal face stream contract

`StreamWorkspace.stream_face_at_playhead` reads only a verified FaceArchive.
Resolve each person/take through FaceArchive.resolve and its source-time/FPS
mapping; use held valid samples and send no face before the first success.
Keep person IDs scoped to the body actor identity. Archive errors must not stop
body streaming. Face Overlay and the new-capture Track Face toggle do not hide
already recorded coefficients. Do not perform MediaPipe inference on this path.
The optional face packet has 52 finite values, integer sample/source_frame and
tracked metadata. The bridge publishes a separate Animation-role `_Face` Subject
with the canonical capitalized ARKit names, BodySubject metadata and matching
provider identity, and repeats paused expressions. Remove it when unavailable;
body FaceAvailable metadata distinguishes no sample from a stale connection.
Keep the default body-only packet and Blender protocol unchanged.

RGB MoCap Connect has per-source Face switches for MetaHuman targets. Scope
the switch to MetaHuman connections even when the same source drives a mannequin.
Skip face sampling and mapping entirely for mannequins. For MetaHumans, the
plugin applies the target's additive ARKit mapping curves to the native face preview,
preserves postprocess/RigLogic and restores the prior face class. Do not toggle
the MetaHuman actor's global UseLiveLink/UseARKit construction-script settings:
those can replace Body animation. Validate jaw/blink deformation, person
isolation, no-face/held samples, seeks, toggle/disconnect restoration and editor
save/Undo/reconstruction. Enable and restore the face mesh editor-update/visibility tick flags as well as
its animation class; receiving values or a Streaming status alone do not prove deformation.
The optional sender runtime uses Bridge-<source hash> projects and validates
receipt-relative paths. Keep older active modules intact during setup and roll
back a previous receipt if startup verification fails.


The MetaHuman Face initialization callback can disable editor updates on Body
and its followers. Reapply the connection's owned preview tick settings after
face initialization or restoration, and retain the original recovery baseline.
Validate body transforms and facial deformation across seeks and continuous
Face-enabled playback.

For a new receiver/sender installation, use the paired release for the exact
engine build. When the app reports stale sender support, update the app and
rerun `Setup_UnrealStream.cmd` with the matching build or bundle. Close Unreal
before replacing the project plugin folder.


### Shared face playback smoothing

`face_smoothing.py` owns the channel profiles and causal valid-sample One Euro
sequence computation; `face_export.py` re-exports smooth_face_values to retain
its existing API and output numerics. Eye/gaze and lip landmark offsets use
responsive profiles; per-point XY vectors share a cutoff to avoid axis skew.
`face_playback.py` prepares a private FaceArchive copy on a single cancellable
QThread with one latest pending request. Replace only its in-memory values and
offsets, then expose read-only arrays. Never rewrite face_capture.npz or modify
FaceArchive's raw-loading/export behavior. The overlay and stream use the same
FaceWorkspace cache; when ready it repaints and invalidates the paused stream
snapshot. Do not send raw values while preparation is pending.
Archive/source manifests identify each cache generation; discard stale replies
after project/file changes. GUI shutdown cancels and waits for this worker.
Resolve smoothed samples through the original held/valid arrays and source-time
mapping. Compute once from capture start so seek order cannot alter smoothing.
Keep export smoothing optional, avoid double filtering, and test raw preservation,
export equality, detection gaps, multiple people, reverse seeks, background
cancellation and actual Unreal-received coefficients.


### Neutral face calibration

`face_neutral.py` stores person IDs and valid capture-frame indices in a separate
versioned face_neutral.json, scoped to FaceArchive.identity. Do not add this file
to the capture fingerprint or mutate captured arrays/files. Save Project As
already copies project-local files with timestamps; no model/runtimes are needed.
Reject held/missing frames, map a selected take through FaceArchive.resolve, and
apply only to the currently selected People row (not every checked person or a
selected imported character). Reset preserves other people's entries.

Calibrate AFTER smoothing so the chosen smoothed frame is exactly neutral:
coefficients = clamp((value - baseline) / max(1 - baseline, 0.1), 0, 1).
The gain cap avoids amplifying near-saturated neutral channels without bound;
decreases below baseline do not invent an inverse ARKit expression. Subtract
the same-frame filtered landmark offsets from the filtered landmark sequence.
For unsmoothed export, derive the baseline from the raw sequence at that same
saved frame instead. Use expression_values on raw FaceArchive inputs only;
do not calibrate an already prepared playback archive twice.

FacePlayback.archive_key includes the neutral sidecar. Set/Reset invalidates
the shared preview/stream cache, and the existing ready callback repaints and
resends a paused frame. Keep preparing off the GUI thread. Do not change body
motion, Live Link subject identity, frame/timecode or the receiver plugin for
neutral calibration. Verify per-person isolation, exact zero at the chosen
frame, raw preservation, valid/held rejection, offset take timing, reset/reload,
and TXT/Live Link Face CSV with Smooth Face both on and off.


### Public Unreal Live Link packages

Authored receiver source is in unreal_plugin/RGBMoCapMetaHuman. The release ZIP
is built by tools/package_unreal_plugin.py from that source and matching locally
compiled modules. Pass `--engine-version` for the exact stock Win64 build
(5.6.1, 5.7.4 or 5.8.4). The packager stamps the receiver descriptor for
that engine series and requires the matching BuildId and C++ source bytes.
Keep the explicit allowlist, archive CRC/SHA-256 and a clean extracted-package load.
See the [receiver ZIP build steps](BUILD.md#rgb-mocap-connect-receiver-zip).
Use [the sender packager](BUILD.md#rgb-mocap-prebuilt-sender-zip) to build the
matching sender ZIP. Publish paired ZIPs and checksums through Releases.
Exercise the exact public bundle in a clean app copy and Unreal project. Check
that the sender startup authenticates, the editor loads the receiver, body,
reference and face subjects connect, and the prebuilt sender invokes no UBT.
Keep version-specific build/load checks distinct from actual actor bake and
Sequencer tests.
No engine/MetaHuman assets, private diagnostic modules, PDBs, screenshots of
private projects, personal paths, capture arrays or local logs belong in the
source or package. Logical #line filenames keep authored assertion diagnostics
portable without embedding the build directory. Scan both ASCII and UTF-16 DLL
strings and the full new Git diff before publishing.

The bridge now takes its per-launch nonce from RGB_MOCAP_STREAM_TOKEN in the
owned child environment, clears it there and authenticates only the loopback
application hop. Never claim stock UDP Message Bus is authenticated/encrypted.
The receiver evaluates exact source-qualified subjects and requires matching
body/reference RigId plus body/face RigId/MotionFrame metadata. A Face checkbox
is a receiver application setting, not an outgoing privacy control. Target None
and app person checkboxes stop publication. Keep the network boundary explicit.
On source changes rerun Setup_UnrealStream.cmd; it freezes and rechecks source
identity excluding generated build outputs and rolls back a previous receipt if
startup verification fails. Do not publish local receipts or process logs.
