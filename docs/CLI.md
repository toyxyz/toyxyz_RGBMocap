# RGB MoCap command line

Run `RGBMoCapCLI.cmd` from the installed Windows distribution. It uses the
desktop's workers, saved settings and project results. Run `install.cmd`
first for ExMR, FlowHMR and GVHMR. GEM-X, PromptHMR, MAMMA, SAM 3.1 and Unreal
Live Link have separate setup commands. Run ViDiHand2 reconstruction in the
desktop after its optional source setup. See the [user guide](USER_GUIDE.md)
and [model guides](models/README.md) for setup and required files.

## Reconstruct and inspect

```powershell
.\RGBMoCapCLI.cmd check --model flowhmr --json
.\RGBMoCapCLI.cmd models list --workflow flowhmr --json
.\RGBMoCapCLI.cmd reconstruct "D:\clips\walk.mp4" --model flowhmr --project "D:\projects\walk" --camera moving
.\RGBMoCapCLI.cmd reconstruct "D:\clips\duet.mp4" --model exmr --project "D:\projects\duet" --find-person --person 1 --person 2
.\RGBMoCapCLI.cmd project inspect "D:\projects\duet" --model exmr --json
.\RGBMoCapCLI.cmd open "D:\projects\walk"
```

| Model key | Reconstruction options |
| --- | --- |
| `exmr` | Static or moving camera, smoothing and motion correction. |
| `flowhmr` | SMPL-H or experimental SOMA-X, static or moving camera, automatic or explicit camera sampling, Fast SAM and HaMeR finger refinement. |
| `gvhmr` | Fixed camera, with optional HTD, FootMR and HandFlow. |
| `gemx` | Native SOMA reconstruction and motion correction in the dedicated runtime. `--gemx-smoothing off`, `weak`, `normal` or `strong` sets optional body motion smoothing; off by default. |
| `prompthmr` | People count, interaction, camera mode and `--gravity spec` or `--gravity geocalib`. Moving camera requires the optional camera runtime. |
| `mamma` | Synchronized camera views with repeated `--camera-video`. Supply saved camera calibration with `--calibration`, or use automatic alignment. |

Run ViDiHand2 reconstruction in the desktop workspace. Its checkpoints
are available under `models list --workflow vidihand2`. [ViDiHand2 guide](FIRST_PERSON_ARMS.md)
The [Track Object dialog](USER_GUIDE.md#object-tracking) and its object FBX export
also use the desktop workspace.

Without `--project`, reconstruction uses the desktop's default project
location. An existing workspace must match the source video. `--start` and
`--end` use source-video seconds. `--rife` enables interpolation for eligible
lower-frame-rate input. See `reconstruct --help` for model, correction and
compute options. Omitted options use saved project settings, saved user
defaults or built-in defaults, as applicable.

For ExMR, FlowHMR and GVHMR, `--find-only` saves detected people without
reconstructing them. Use `--find-person` and repeat `--person` with numeric
IDs to select people for reconstruction. Add `--tracker sam31` for optional
SAM 3.1 tracking. Set `--sam31-prompt` for a text prompt, `--sam31-time` for
the marker time and repeat `--sam31-point X Y` for normalized image points.

### FlowHMR body and camera models

For the [commercial motion output settings](models/FLOWHMR.md#commercial-motion-outputs),
use the following moving-camera example after preparing the files in Model Manager.
The first command checks the required files. It does not verify usage rights.

```powershell
.\RGBMoCapCLI.cmd check --model flowhmr --body-model soma_x --camera-model vggt_commercial --json
.\RGBMoCapCLI.cmd reconstruct "D:\clips\walk.mp4" --model flowhmr --project "D:\projects\walk-soma" --body-model soma_x --camera moving --camera-model vggt_commercial --no-hamer
.\RGBMoCapCLI.cmd project inspect "D:\projects\walk-soma" --model flowhmr --body-model soma_x --json
```

For a fixed camera without zoom, replace `--camera moving --camera-model vggt_commercial`
with `--camera static` on **reconstruct**. The **check** command assumes a
moving camera. Keep `--body-model soma_x` when selecting the take for correction,
preview or export. Omitting the body flag selects SMPL-H.

## Correct, edit contacts and export

```powershell
.\RGBMoCapCLI.cmd correct "D:\projects\walk" --model flowhmr --preset strong
.\RGBMoCapCLI.cmd correct "D:\projects\roll" --model flowhmr --mode flat --auto-floor --foot-lock --hand-lock --body-contact
.\RGBMoCapCLI.cmd contacts list "D:\projects\walk" --model flowhmr --json
.\RGBMoCapCLI.cmd contacts set "D:\projects\lift" "D:\lift_frames.json" --track stay-in-place --model flowhmr
.\RGBMoCapCLI.cmd export "D:\projects\duet" --all-takes --output-dir "D:\out" --dry-run
.\RGBMoCapCLI.cmd export "D:\projects\duet" --all-takes --format blend --combined --output "D:\out\duet"
.\RGBMoCapCLI.cmd export "D:\projects\walk" --model flowhmr --fbx-profile ue5_mannequin --ue5-target quinn --output "D:\out\walk.fbx"
```

- Commands that operate on saved takes accept a workspace, model folder or
  take. Use `project inspect` to find take IDs and readiness. Select a group
  with `--take ID`, `--person ID` or `--all-takes`. Group correction updates
  available takes against the shared floor and applies explicit actor
  settings to the selected takes.
- `contacts set PROJECT RANGES.json` accepts two arrays for feet or four
  arrays for feet and hands, ordered left foot, right foot, left hand and
  right hand. Each range is a zero-based, end-exclusive `[start, end)` pair.
  CLI contact edits and reset affect the foot and hand tracks. Use the
  desktop **Body** tracks to edit body timing. Run `correct` after setting
  or resetting manual contacts.
- `contacts set PROJECT RANGES.json --track stay-in-place` sets the frames
  **Stay in Place** works on, from one array of `[start, end)` pairs such as
  `[[130, 480]]`. `[]` turns the option off on every frame. `--track
  hand-floor-guard` does the same for **Hand Floor Guard**. Every other saved
  track is kept. A file that is not one array of whole-number pairs with the
  start before the end, or that ends past the clip, is refused with a message
  that names the track. `contacts reset PROJECT --track ...` returns that
  option to the whole clip. `contacts reset` without `--track` resets the foot
  and hand tracks and keeps both option tracks, as the desktop **Reset Locks**
  does. A file of ranges given without `--track` is refused with the names of
  the `--track` values. `contacts list` shows both as
  `stay_in_place` and `hand_floor_guard`; `null` means the whole clip. The
  option itself is still turned on with `correct --stay-in-place` or
  `--hand-floor-guard`.
- `export` uses the saved motion result unless you specify `--result`.
  `--output` names one output and `--output-dir` generates filenames for
  individual takes. `--format blend --output D:\out\walk.blend` creates a
  new `D:\out\walk\` bundle containing `walk.blend` and its companion files.
  Use `--body-mesh` to include a baked body or `--no-body-mesh` to omit it.
  SMPL-H and SMPL-X default to off. FlowHMR SOMA-X and GEM-X default to on.
  Keep the `.pc2` files in the bundle. Neither flag applies to `--whole-scene`,
  which always includes the bodies.
  Use `--combined` for a shared timeline or `--whole-scene` for a native MAMMA
  scene. Both require `--output`. `--overwrite` is for existing FBX and BVH
  files. A Blender bundle always needs a new directory. Use `--dry-run` to
  check planned paths and resolve unavailable takes.
- `prepare-preview` refreshes saved rig and scene data. `preview PROJECT
  --output PREVIEW.mp4` renders the desktop viewport. It needs an
  OpenGL-capable Windows session and accepts an optional `--frames` limit.
  `project copy PROJECT --output NEW_FOLDER` copies the workspace and media.

## Camera estimation and rotation refinement

CLI reconstruction uses the standard 30 fps workflow. In the desktop app,
choose [Original FPS](USER_GUIDE.md#motion-fps) to reconstruct at the source
rate. CLI export follows the sample rate of the selected prepared take.

For FlowHMR, `--camera static` or `--camera-interval -1` skips both VGGT camera models.
Use `--camera-interval 0` for automatic moving-camera sampling, or select
`1`, `2`, `5`, `10` or `30`. This sets the camera sample interval. Motion
reconstruction still uses every working frame.

Use `--vggt-opt` or `--no-vggt-opt` to set the lower-memory VGGT-Omega camera
path for FlowHMR and MAMMA. The built-in default is on. FlowHMR Static Camera
and MAMMA manual calibration bypass VGGT-Omega.
Combine this with `--compute low_memory` for CPU block offload.
[VGGT memory measurements](PERFORMANCE.md#vggt-camera-memory-with-opt)

FlowHMR and ExMR support `--refine-camera-rotation` and
`--no-refine-camera-rotation`. On `reconstruct`, either flag saves the
choice in the workspace. The refinement runs on the CPU when the saved
camera is used. It skips static cameras and keeps the original rotation for
samples that fail validation.

```powershell
.\RGBMoCapCLI.cmd reconstruct "D:\clips\walk.mp4" --model flowhmr --camera moving --refine-camera-rotation --project "D:\projects\walk"
.\RGBMoCapCLI.cmd preview "D:\projects\walk" --model flowhmr --refine-camera-rotation --output "D:\out\walk.mp4"
.\RGBMoCapCLI.cmd export "D:\projects\walk" --model flowhmr --format blend --no-refine-camera-rotation --output "D:\out\walk-original.blend"
```

Preview and animated Blender exports use the workspace setting when the
flag is omitted. On those commands, either flag overrides the saved choice
for that output. An explicit preview flag also shows the camera in the 3D
viewport. Blender bundles record accepted samples in `camera_report.json`.
Camera centers, body motion, and the source camera files stay unchanged.

## Face, character and live output

```powershell
.\RGBMoCapCLI.cmd face track "D:\projects\walk" --model flowhmr
.\RGBMoCapCLI.cmd face track "D:\projects\dance" --model exmr --sensitive-detection --jaw-from-lips --steady-blinks
.\RGBMoCapCLI.cmd face track "D:\projects\dance" --model exmr --reader gnm
.\RGBMoCapCLI.cmd face neutral "D:\projects\walk" --model flowhmr --person 1 --frame 5
.\RGBMoCapCLI.cmd export "D:\projects\walk" --model flowhmr --face livelink_csv --output "D:\out\walk_face.fbx"
.\RGBMoCapCLI.cmd character "D:\projects\walk" --model flowhmr --asset "D:\rigs\character.fbx" --face --output "D:\out\character.fbx"
.\RGBMoCapCLI.cmd character "D:\projects\walk" --model flowhmr --asset "D:\rigs\character.pmx" --face --output "D:\out\character.vmd"
.\RGBMoCapCLI.cmd reference-fbx "D:\projects\walk" --model flowhmr --output "D:\out\reference.fbx"
.\RGBMoCapCLI.cmd stream "D:\projects\walk" --model flowhmr --target unreal --face --wait 15 --loop
```

- `face inspect` reports tracking coverage. Frame numbers for `face neutral`
  start at 1. `face reset-neutral` clears the selected person's neutral frame.
  `export --face txt` or `export --face livelink_csv` adds facial data to the
  export. Facial export and Unreal streaming use smoothed curves by
  default. `export --raw-face` selects raw curves. The export result lists
  face files and reports any face-export errors alongside saved body files.
- `face track --sensitive-detection`, `--jaw-from-lips` and `--steady-blinks`
  turn on the Track Face options; the `--no-` forms turn them off. Omitted
  options keep the project's saved choice, and a new project starts with all
  of them off. The first two track faces again; Steady Blinks only changes
  smoothed curves. `--reader gnm` reads faces with Google GNM and needs the
  models `gnm_landmarks` and `gnm_regressor`. `--reader mediapipe` goes back.
- `character` retargets one take to an FBX, VRM or PMX character. The output
  extension selects FBX or, for a PMX character, VMD. Use a new filename in
  an existing directory. For VMD, use
  `--vmd-placement origin` to center the start and keep travel, or
  `--vmd-placement in-place` to remove horizontal travel. The default keeps the
  original placement. Use `--vmd-root-bone center` to put root translation and
  rotation on センター and leave the master root free for placement in MMD.
  This requires a compatible PMX hierarchy. The default is `root`.
  `--vmd-foot-ik` adds experimental foot IK position and rotation keys to the
  VMD. Foot IK stays enabled for the whole take on compatible PMX legs.
  Incompatible legs use baked FK throughout. Review any pose warnings from
  the export before editing in MMD.
  See the [VMD import notes](USER_GUIDE.md#character-retargeting) when verifying
  the master root in Blender.
  `character --face` bakes the take's tracked face into **Character shape keys
  (FBX)** or **PMX Face and Eye Motion (VMD)**. FBX requires the mesh and uses ARKit
  names or mapped PMX vertex morphs. VMD uses the original PMX names at 30 fps.
  Both formats include supported PMX eye bone animation. Face export is off by
  default and requires Track Face for the person.
  Curves are smoothed and use the saved
  neutral frame. Add `--raw-face` with `--face` to skip smoothing. A detection
  gap holds the last tracked expression. Earlier frames use the first valid
  expression. FBX face baking skips non-armature modifiers on meshes receiving
  face weights to preserve their shape keys. For separate TXT or CSV files,
  use `export --face txt` or `export --face livelink_csv`. `--dry-run` shows
  the requested `face` choice.
  `reference-fbx` exports the body streaming reference rig.
- For SMPL takes corrected with Flat Ground and Auto Floor Height, FBX, BVH
  and VMD export and streaming align the estimated motion floor to zero. Manual floor
  height retains its placement. To choose a floor for a saved take, use `correct
  PROJECT --mode flat --auto-floor` or `correct PROJECT --mode flat --floor 0`,
  with the take's `--model`. Include `--foot-lock` if foot correction is off.
- Use `--body-contact` or `--no-body-contact` on `reconstruct` or `correct`.
  Body Contact defaults off and runs in `--mode flat`. It uses the knees,
  shins, upper thighs and buttocks, pelvis, elbows and nearby forearms, head,
  and shoulders. The example above keeps **Foot** and **Hand** enabled for a
  roll. Head and shoulder clearance preserves already locked hand and foot
  poses. To inspect the red contact markers, open the corrected project in
  the desktop and turn on **Lock**. [Body Contact guide](USER_GUIDE.md#body-contact)
- `--hand-floor-guard` and `--knee-pin` (and their `--no-` forms) set the
  optional [Body Contact settings](USER_GUIDE.md#body-contact-options). Both
  default off and only take effect with `--body-contact` in `--mode flat`.
  Knee Pin is experimental.
- `--stay-in-place` and `--no-stay-in-place` set the experimental horizontal
  root correction on `reconstruct` or `correct`. It defaults off, requires
  `--foot-lock`, and uses automatic foot intervals and saved timing edits.
- `--finger-smoothing` and `--no-finger-smoothing` set Finger Smoothing on
  `reconstruct` or `correct`. It defaults off and is available for corrected
  ExMR, MAMMA and GVHMR with HandFlow. The export skeleton smooths tracked
  SMPL-X finger rotations with a 50 ms Gaussian standard deviation at any
  motion frame rate.
- Use `prepare-preview` to rebuild an older FBX/source reference from existing motion.
- Use `stream --target blender` with the Blender receiver. `--port` overrides
  the Blender port. The receiver can request a bake of the saved take. Use
  `stream --target unreal` with the Live Link sender and receiver, and add
  `--face` for actors with face data. `--wait` allows time to connect and
  `--seconds` limits the run. Ctrl+C stops a loop. See the
  [Blender streaming guide](USER_GUIDE.md#stream-bones-to-blender) and
  [Unreal setup and engine compatibility](UNREAL_LIVE_LINK.md).

The former `pear` command now points to [RGB MoCap Live](https://github.com/toyxyz/rgbmocap_live)
for real-time tracking.

## Model files and batch jobs

Use `models list` to find model keys and shared workflows.
`models download KEY` runs the normal download worker. Use
`models import KEY FILE` for a manual download, with `--replace` to replace a
ready file. `models remove KEY --dry-run` lists affected paths and workflows.
`models remove KEY --yes` performs the removal.

`batch QUEUE.json` accepts a version 1 JSON file containing arrays of CLI
arguments. Run it with `--dry-run` to check the plan. A dependent export can
be marked deferred until its reconstruction or correction has run. Jobs run
sequentially and stop at the first error by default. `--keep-going` continues
after a worker or input failure. Outputs from completed jobs remain available.

```json
{
  "version": 1,
  "jobs": [
    ["correct", "D:\\projects\\walk", "--model", "flowhmr", "--preset", "strong"],
    ["export", "D:\\projects\\walk", "--model", "flowhmr", "--format", "bvh",
      "--output", "D:\\out\\walk.bvh"]
  ]
}
```

Commands with `--dry-run` plan their operations without writing project or
output files. `--json` emits a result with `schema_version` and `ok`.
Progress and worker logs go to stderr. Exit status is 0 for success, 1 for
a runtime or processing failure, 2 for invalid arguments or inputs, and 130
for Ctrl+C after a command starts. Argument parser errors can occur before
JSON output is available.

Writing operations share the desktop and setup lock. Close the desktop
before starting one from the same installation. Use a single installation
to write to a workspace. After cancellation, existing worker receipts
determine which stages can be reused.
