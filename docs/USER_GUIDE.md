# RGB MoCap user guide

[Overview](../README.md) · [Build from source](BUILD.md)

A native Windows app for turning video into human motion, reviewing the body mesh
and animation bones, correcting hand/foot contacts, retargeting motion to humanoid
characters, and exporting animation for Blender or MMD. Processing runs locally.

Use this guide for Windows. The [Linux support guide](https://github.com/toyxyz/toyxyz_RGBMocap/blob/linux_support/docs/LINUX.md)
and [Apple Silicon support guide](https://github.com/toyxyz/toyxyz_RGBMocap/blob/macos_support/docs/MACOS.md)
cover experimental platform-specific setup and supported workflows.

For optional single-video capture of people together, see the
[PromptHMR setup and usage guide](models/PROMPTHMR.md). It supports fixed-camera
video by default and optional moving-camera tracking through a separate
`Setup_PromptHMR.cmd` runtime, with a People count and
Interaction Prompt option. It performs its own tracking and does not generate
animated fingers. Standard correction, retargeting and FBX controls apply.

For first-person video, ViDiHand2 captures hands and camera-driven head motion.
Run `Setup_ViDiHand2.cmd` to prepare its source for the installed FlowHMR
runtime. It offers optional arm IK and native skeleton FBX. [ViDiHand2 guide](FIRST_PERSON_ARMS.md)

## Character retargeting

Transfer a reconstructed person's motion to a character without running AI
inference again. Supported targets are **Mixamo FBX**, **Unreal Mannequin FBX** (UE4 or UE5 bone names such as `pelvis`, `spine_01` and `upperarm_l`), **VRM** and **PMX** humanoids. Mixamo FBX can be binary or ASCII, including older FBX 6.1 files.

1. Prepare the source person's motion and apply any contact edits.
2. Choose **File > Import Character...** and select the character file. It appears
   at the origin in its rest pose, below the source people in the **Track** tab.
3. Right-click the character and choose **Retarget > [source person]**. The status
   bar shows processing progress. Play or scrub the timeline to review the result.
   If the person has a saved **Track Face** result, the 3D viewport plays the
   face with the body on characters with matching relative ARKit shape keys or
   supported PMX vertex morphs. The preview uses smoothed expressions and the
   saved neutral calibration. Compatible PMX eye bones can also move in preview.
   Run **Retarget** again after tracking the face or changing its neutral frame.
4. Right-click the retargeted character and choose **Export Character...**, or
   select its row and use that command in **File**.

Up to **8 characters** can be imported per project. Each character can use a
different source person. Check or uncheck its row to show or hide it; use
**Remove Character** in its right-click menu to remove it from the project.
Character data and assigned motion are saved inside the project.

Mixamo FBX exports with the mesh embed its specular tint texture in the FBX
specular color channel. Blender's legacy FBX importer reads this texture.
Blender's newer importer may omit the connection when it opens a Blender-written FBX.

Characters are drawn in front of the SMPL source meshes, with **Bone Overlay**
above both. **Name** shows the list name above each visible person or character,
including characters still in their rest pose. Names stay upright and the same
screen size; crowded labels are separated. These controls change the preview only.

When retargeting SMPL-family motion, the target's clavicles follow the
captured movement relative to the chest. For an A-pose target, the app
aligns the clavicle reference using the upper-arm and clavicle angles of
both rigs. Targets closer to a T-pose receive less or no adjustment. After
updating, run **Retarget** again to apply the change to a saved character.
GEM-X Native77 follows the tracked shoulder segment on either rest pose
and uses the character's original clavicle length. GEM-X aligns limb, spine,
neck and finger directions to the captured skeleton. Run **Retarget** again
to update existing bakes. For an Unreal rig with only two spine bones,
use GEM-X or FlowHMR with SOMA-X. SMPL-based sources require at least
three distinct spine bones.

Retargeting uses the selected source motion and its applied contact timings.
**Apply Correction** also refreshes characters linked to the corrected source,
including hidden characters. After other source changes, run **Retarget** again.
A character marked **Needs retarget** must be updated before export.

Some PMX models name the middle of their three torso bones `上半身3` even
though it sits between `上半身` and `上半身2` in the hierarchy. The importer
recognizes this layout. For SMPL-family motion, PMX retargeting uses the
captured pelvis rotation even when the target pelvis and first torso bone
start at nearly the same position. This keeps that rig layout from adding
height to jumps. For an existing PMX animation, run **Retarget** again.

Unreachable hand/foot targets
are not solved by stretching bones. Large differences in body proportions may
require further editing in animation software. Travel distance can differ from
the source because motion is scaled to the target character's leg length;
shorter-legged characters may cover less ground, and longer-legged characters
may cover more. Source contact timings are retained.

Body retargeting animates mapped body and finger bones and the necessary body
helpers. Compatible face and eye channels can be added separately. The armature
object stays unkeyed. Hair, clothing and secondary physics are not simulated.

| Export option | Result |
| --- | --- |
| **FBX + Include character mesh** | Character mesh, skeleton and animation. Enable **Export Face** and choose **Character shape keys (FBX)** to bake supported expressions into the FBX. |
| **FBX, mesh unchecked** | Skeleton and animation only. |
| **VMD (PMX characters only)** | Body/finger motion at 30 fps for the same PMX model, with optional **PMX Face and Eye Motion (VMD)** under **Export Face**. |

PMX face retargeting uses existing vertex morphs for blinks, winks, mouth
opening, supported vowel shapes, smiles and brows. The 3D viewport and
face-enabled VMD or FBX export also use the tracked look coefficients to rotate
supported left and right eye bones. A matching directional ARKit morph takes
precedence for that direction. Existing eye rotation animation and drivers
take precedence over newly generated gaze keys. The gaze and vowel shapes
approximate the tracked expression. Reimport PMX characters added before vertex
morph import was supported, then run **Retarget**. The VMD uses the original
PMX names and skips morph names that are ambiguous or cannot fit in its 15-byte
CP932 field. Automatic expression mapping uses vertex morphs. Bone, group, UV
and material morphs require separate editing.

For a take corrected with **Flat Ground** and **Auto Floor Height**, character
FBX/VMD export places the estimated floor at world zero using one constant
vertical motion offset. Explicit manual floor heights retain their placement.

VMD **Position** defaults to **Keep original position**. **Place at origin**
centers the first frame horizontally and retains subsequent travel. **In Place**
centers the root horizontally throughout the take. Both modes retain height,
heading and bone animation. Each exported VMD uses its own starting position.

VMD **Root Motion Bone** defaults to **Automatic** in the app. With
**Export Foot IK (Experimental)** enabled, Automatic uses **Center (センター)**
when the PMX supports transferring root motion and the foot IK goals are
outside the Center hierarchy. Automatic uses **Current root** in other cases.
You can also select either bone explicitly.

**Center** moves root translation and rotation to the Center bone and leaves
the master root free for placement in MMD. This works with any **Position**
setting. An explicit Center export requires a compatible PMX hierarchy.

In Blender, import the Center VMD into a freshly imported PMX to verify the
master root is free. MMD Tools can reuse the current Action and keep
`全ての親` keys from a previously imported VMD.

**Export Foot IK (Experimental)** adds editable foot IK goals for compatible
PMX legs. It defaults off. The export bakes the retargeted FK foot position
and rotation into the IK controls after applying the selected root placement.
Foot IK stays enabled for the entire take on every compatible leg. The keys
can preserve the foot goals when you edit a body control such as Center
(センター), provided the foot IK controls are outside that bone's hierarchy.
The leg still has to be able to reach its goal after an edit.

The export keeps the baked thigh rotation and can retain the baked knee
rotation to guide the solver. Toe IK is enabled throughout when the rig and
take preserve the foot orientation with it. An incompatible leg uses baked
FK for the entire take. The export log reports IK coverage and warns if IK
changes the baked knee or foot pose. Check the VMD on the same PMX in MMD
before editing or blending it. In Blender, enable **Use Property Driver** on
the MMD model so MMD Tools can apply the VMD IK state.

Separate takes produce separate files. Both FBX options preserve the imported
character's original bone hierarchy and rest pose separately from its animation;
the first animation frame does not replace the rest pose. Existing retargeted
characters can be exported again to use the corrected FBX rest-pose handling.

Known humanoid mappings are automatic; custom bone mapping is not yet available.
Files missing required body bones are rejected with a message. The viewport shows
base-color textures at their original resolution, with simplified lighting rather
than a full material/physics renderer. Existing characters prepare a texture cache
in the background on first display; reimporting or retargeting is not required.
Textures are reused during playback. Oversized textures produce a clear error
instead of being silently reduced in resolution.

### Retargeting after a shared camera adjustment

In a shared **Find person** scene, **Adjust Camera > Apply** with
**Enable Correction** on recomputes contacts on the adjusted floor and updates
linked character animations. This also applies when you choose **Reset** and
then **Apply**. With correction off, a camera edit moves the existing animation
with the scene. Retargeting a corrected take after a camera edit uses the same
adjusted floor as the source motion.

If a character saved by an earlier version sinks or floats after a camera
adjustment, open the project with **Enable Correction** on and click **Apply
Correction**. This refreshes the linked characters from the saved reconstruction.
You can also run **Retarget** on the affected character using the corrected take.
See [manual camera adjustment](#adjust-the-camera-and-motion-together).

### Included Blender runtime

`install.cmd` installs a separate **Blender 4.5 LTS** runtime in
`runtime_character`. It runs in the background to import characters, evaluate rig
constraints, bake bone animation and export character FBX/VMD files. You do not
need to install or open Blender separately after running `install.cmd`. Keep this
folder with the app.

RGB MoCap performs the retargeting/contact calculations and viewport playback.
The Blender backend also provides a foundation for future format support and
animation-processing features; these are possibilities, not additional features
currently provided by the app. Hair/clothing physics remains unsupported.

The Git checkout does not include Blender binaries. `install.cmd` downloads the
pinned Blender runtime automatically. Development runs may set
`RGBMOCAP_BLENDER` to a compatible `blender.exe`; see [Build from source](BUILD.md).
Blender retains its GPL license and bundled notices; see [Third-party notices](../THIRD_PARTY_NOTICES.md).

## Install

**Tested configuration:** NVIDIA GeForce RTX 5090 (32 GB VRAM), AMD Ryzen 9
9950X, 96 GB RAM, Windows 11 Pro (64-bit). This is the tested configuration,
not a minimum specification. Other GPUs, drivers and clean Windows installations
have not yet been verified; compatibility reports are welcome.

On Windows 11 with Smart App Control set to **On**, see
[Smart App Control troubleshooting](#smart-app-control-on-windows-11) before running setup.

1. Install [Git for Windows](https://git-scm.com/download/win) with the option
   that makes Git available to Command Prompt and third-party programs. Open a
   new **Command Prompt** and check `git --version`. Clone into a short,
   writable folder such as `C:\RGBMoCap`.

   ```cmd
   git clone https://github.com/toyxyz/toyxyz_RGBMocap.git C:\RGBMoCap
   cd /d C:\RGBMoCap
   ```

   The commands below are for Command Prompt. In PowerShell, prefix each `.cmd` filename
   with `.\`. See [Windows path length troubleshooting](#windows-path-length-during-installation)
   if setup fails on a deeply nested path.
2. Run `install.cmd` with an internet connection. It downloads and verifies
   pinned Python environments, Blender 4.5.0, FFmpeg 7.1.1 and small upstream
   support files, and installs the included prebuilt motion-correction module.
   It prepares ExMR, FlowHMR and GVHMR runtimes, their supported add-ons, and
   the MAMMA camera alignment overlay.
   The AI runtimes remain
   separate; model weights/body data are not included. Downloads and free disk
   space are needed, and the install can take time.
3. Start `RGBMoCap.exe`, the console-free launcher built during setup. You can
   pin it to the taskbar. For startup diagnostics, run `RGBMoCap.cmd` from an
   open Command Prompt and keep that window open. It shows launch errors,
   exit codes and processing messages. Very long or high-volume output can be
   truncated. Use **Help > Check System** to check the installed runtimes.
4. In **Model Manager**, download or import the selected AI model files. Some
   models require registration and agreement to their provider's terms and must
   be downloaded manually.

**For MAMMA multi-video capture**, complete those steps, install Visual Studio
2022 C++ Build Tools with a Windows SDK and NVIDIA CUDA Toolkit 12.8, then close
the app and run:

```cmd
Setup_MAMMA.cmd
```

Review the restricted-use license prompt before accepting. Reopen the app,
select **MAMMA**, and prepare its files in **Model Manager**. Its **Runtime
Setup...** button shows readiness and setup instructions. The optional runtime
is not installed by `install.cmd` or `update.cmd`; ExMR, FlowHMR and GVHMR do not
need it. Follow the [MAMMA installation and model checklist](MAMMA.md) for exact
prerequisites, the locked-head body models and multi-video requirements.

**For PromptHMR single-video interaction capture**, complete the base installation
and the same C++/Windows SDK/CUDA Toolkit 12.8 prerequisites, close the app, then run:

```cmd
Setup_PromptHMR.cmd
```

Review its license prompt, reopen the app, select **PromptHMR** and prepare all
files in **Model Manager**. This setup is independent of MAMMA and is also excluded
from `install.cmd`/`update.cmd`. The [PromptHMR guide](models/PROMPTHMR.md) lists
the exact files, camera modes, native-build verification and repair steps.
The Model Manager's **Runtime Setup...** button shows instructions; it does not
run installation inside the app.

### Optional SAM 3.1 person tracker

After the base install, close RGB MoCap and run `Setup_SAM31.cmd`. This setup
reuses ExMR's Python and CUDA runtime and requires native NVIDIA CUDA bfloat16
support. Reopen the app, select ExMR, FlowHMR or GVHMR and choose **SAM 3.1**
next to **Find person**. In **Model Manager**, use **Auto Download** on
**SAM 3.1 Person Tracking (Optional)** or import the supported checkpoint.
The base install and updater leave this optional setup for you to run.
SAM 3.1 uses more VRAM than the Default YOLOv8x + OSNet tracker.
**Resource Mode > Automatic** offloads tracking state to CPU RAM when VRAM
is tight and can retry once after CUDA runs out of memory. **Low Memory**
starts with CPU offloading, which can use more system RAM.
See the [setup, usage and measured VRAM](models/SAM31.md#vram-use).

### Face capture

Turn on **Track Face** above **Processing Resources** to analyze faces when body
reconstruction finishes. On a saved project with prepared video, turning on
the checkbox starts face tracking directly. Face capture runs on CPU. The
first run downloads the pinned MediaPipe runtime and model into the app cache.

Projects save the **Track Face** checkbox. Reopening a project restores the
setting and reuses any current face tracking data. **Save Project As** includes
the facial data even when **Track Face** is off.

Three options under **Track Face** help with dance and other footage where
faces are small, turned or looking down. All are off by default, and a project
that leaves them off keeps its saved face tracking.

| Option | Effect |
|---|---|
| **Sensitive Detection** | Accepts faces that MediaPipe finds with low confidence. Each face must still belong to the person track. Tracks faces again. |
| **Jaw from Lips** | Opens the jaw by the inner-lip gap when the tracked jaw stays near closed. Tracks faces again. |
| **Steady Blinks** | Smoothed curves blink both eyes together, by the less closed eye above its resting level over the surrounding second. A lowered gaze no longer reads as half-closed eyes. Raw face exports keep the tracked values. |

A project shows the options its saved face tracking used. Changing a capture
option retracks the checked people and any people already in the saved face
results. Failed or cancelled tracking keeps the previous capture.

For a People scene, check the people to track. MAMMA and PromptHMR use the
saved actor motion and camera to locate each face in the primary camera.
The landmarks follow the visible source mesh for each person, including
SMPL-X, SMPL-H and SOMA.
Use **Face Overlay** next to **Bone Overlay** in the 3D Viewport header to
show or hide the landmarks. The overlay displays One Euro-smoothed landmarks and holds the latest valid
smoothed expression through detection gaps. Unreal face streaming automatically
uses smoothed ARKit coefficients from the same prepared playback cache. Smoothing
is calculated once in capture-time order on a background thread, so playback
speed, pausing, reverse seeks and loops do not change a frame's result. Blink/gaze
and lip landmarks respond faster than the quieter facial regions.
Original capture data remain unchanged; existing projects need no new capture. Before the first successful detection, the overlay
is empty. Distant, heavily turned
or obscured faces can lead to longer held intervals.

Turn on **Export Face** in the export dialog and choose a face format. Each
exported take with saved face tracking gets a face file beside the motion
export. **RGB MoCap Face (.txt)** is the default. This UTF-8, tab-separated
file includes these fields. **Smooth Face** is on by default for both face
formats. It applies channel-specific One Euro filtering to saved expression
values. Blink, gaze and speech channels respond faster than brow and cheek
channels. Uncheck it to export unsmoothed values; saved neutral-face calibration still applies. You can compare both
outputs from the same capture. The setting affects the exported expressions.

| Field | Meaning |
| --- | --- |
| `export_frame`, `export_seconds` | Frame and time in the exported motion. The first frame index is zero. An inserted reference pose and combined-scene offsets are reflected here. |
| `source_frame`, `source_seconds` | Zero-based frame in the prepared capture clip and time in the source video. |
| `state`, `last_detected_source_frame` | `tracked`, `held`, `missing` or `reference`, plus the source frame that supplied the expression. |
| ARKit channel names | Expression weights from 0 to 1. `tongueOut` is unsupported and uses zero where an expression is present. Missing values are blank. |

Choose **Unreal Live Link Face (.csv)** to save an iOS ARKit-style recording.

1. In Unreal Engine, enable **LiveLinkFaceImporter**, restart the editor, then
   import the CSV in the Content Browser. Unreal creates a **Level Sequence**.
2. Open that imported sequence in Sequencer and select the assembled MetaHuman
   actor in the level. In Unreal Engine 5.7, enable **Use Live Link** and
   **Use ARKit** in the actor's Details panel. Set **Live Link Subject** to the
   name on the imported track. Older MetaHuman Blueprints may show
   **Use ARKit Face** and **ARKit Face Subj**.
3. Play or scrub the imported sequence to preview the expressions. If the face
   stays still, expand the Live Link track and check for changing keys in a
   curve such as **JawOpen**. Check playback in this sequence before adding it
   to another sequence.

See the [Epic import and playback steps](https://dev.epicgames.com/documentation/en-us/unreal-engine/recording-face-animation-on-ios-device-in-unreal-engine#using-csv-facial-recordings-in-unreal-engine).

CSV timecodes follow the motion export timeline, including leading reference
frames and combined-scene offsets. A lost detection holds the latest tracked
expression when available. Frames with no available expression and reference
frames use zeros. `tongueOut` and the nine standalone head/eye rotation fields
are zero. The `eyeLook…` expression channels still carry tracked weights. Use
the exported body animation for head motion.

In **Export Character...**, FBX output can instead use **Character shape keys
(FBX)**. It animates the character's own ARKit shape keys or supported PMX
vertex morphs, so one FBX carries body,
fingers and face. Case and a `blendShape1.` style prefix are ignored. VRoid
models with perfect-sync blend shapes have such keys. It needs **Include
character mesh** and Track Face for that person. **Smooth Face** and the saved
neutral calibration use the same expression data as the face files. Detection
gaps hold the last expression. Frames before the first detection use the first
valid expression for embedded character animation. The log lists unmatched
channels and reports an error if the character has no supported face target.

In VMD, choose **PMX Face and Eye Motion (VMD)** to write the mapped morph and
eye curves into the 30 fps motion file. Choosing TXT or Unreal CSV instead
writes a separate face file. When exporting several takes with embedded face
animation, each selected take needs a valid face capture.
The facial mesh needs relative shape keys. To keep those keys in the FBX, the
export skips active non-armature modifiers on meshes receiving facial
animation and lists them in the log. Tracked weights take precedence over
drivers on the matching shape keys in the exported copy. The imported
character is unchanged.

### Face streaming to MetaHuman

Saved Track Face data can accompany each checked Unreal Live Link person. Enable **Face** on that source row in the separately installed RGB MoCap Connect plugin. No capture is started by streaming. Missing detections hold the last expression; missing face data do not block body motion. See [face streaming setup and limitations](UNREAL_LIVE_LINK.md#optional-metahuman-face-streaming).


### Set a neutral face

Select a person in the **Track** tab, move the timeline to a frame where that
person has open eyes and a relaxed mouth, then click **Set Neutral** beside
**Track Face**. This corrects a persistent detected blink/open-mouth bias for
that person. A fresh successful detection at the selected frame is required;
a held expression or missing face cannot be used. No face inference is started.

The selected frame becomes zero expression in preview, Unreal face streaming
and both face export formats. Other frames use the change from that baseline.
Landmark offsets are also recentered on the template's neutral face. The setting
applies across the person's takes in that capture; the note displays its capture
frame, which can differ from a trimmed take's frame number. Other people retain
their own calibration. **Reset** clears only the selected person's neutral.

Calibration is saved immediately in the project as face_neutral.json and is
included in Save Project As. Original face_capture.npz data remain untouched;
reopening the project restores calibration. Changing the source/tracking identity
invalidates an old baseline. Existing smoothing remains enabled for playback,
and the selected neutral frame stays exactly neutral after filtering. Smooth
Face in Export controls smoothing independently; calibration applies with it
on or off. Very poor/occluded detections still need a better capture or frame.

### Update the app

To update, close RGB MoCap and run `update.cmd` in the repository folder. It
refuses to overwrite tracked local edits, requires the `main` branch, pulls only
fast-forward changes and checks the runtimes. Back up or commit local changes
before updating. A direct `git pull` updates source only; close the app first,
and run `install.cmd` if dependencies change. The launcher will ask for setup if
it detects an incomplete update or a dependency mismatch.

If a download or installation fails, read the console message, check the internet
connection and free disk space, and rerun `install.cmd`. A completed download may
be reused. Do not delete `models`, `projects` or the remaining `.setup` state to
retry. If Git reports tracked local changes, run `git status --short`,
`git diff --name-only` and `git diff --cached --name-only` from the app folder
before updating. Preserve edits you want to keep. If you need a clean checkout,
clone into a separate folder and use the [model reuse steps](#reuse-models-in-a-new-installation).
Open your existing projects from their saved locations. `update.cmd` needs a Git
checkout on `main`; use `install.cmd` on a fresh clone if your original copy came
from a source ZIP.

The updater keeps completion/error reporting in Python and buffers its final CMD
commands before Git can replace the launcher. Successful installation therefore
does not resume at an old byte offset inside a new `update.cmd`. Failures retain
their nonzero exit status; running without arguments pauses at the end.

**One-time transition from older launchers:** an already-running old `update.cmd`
cannot gain this protection while it is being replaced. If installation says it
completed, followed only by an unexpected command error such as `'B' is not
recognized`, close that window and rerun the updated `update.cmd`. Do not delete
models, projects or setup state. To avoid the old CMD launcher for this transition,
open CMD in the app folder, close RGB MoCap, and run:

```cmd
runtime\python.exe -I -X utf8 -B tools\git_update.py
```

Read actual Git/download/installation errors before retrying; an incomplete
installation remains incomplete until verification succeeds. Force-closing the
console or deleting the running launcher is not a supported update path.

### Smart App Control on Windows 11

Smart App Control may block the unsigned private `python.exe` that
`install.cmd` starts from `.setup/python/`. It can also block the private
Python used by `RGBMoCap.cmd` after installation. Setup uses an app-local
runtime even when Python is already installed on the system. An installation
and launch path with Smart App Control set to **On** has yet to be verified.
See [reported issue #68](https://github.com/toyxyz/toyxyz_RGBMocap/issues/68)
and [Microsoft's Smart App Control overview](https://learn.microsoft.com/en-us/windows/apps/develop/smart-app-control/overview).

If Windows reports a block, open **Event Viewer > Applications and Services
Logs > Microsoft > Windows > CodeIntegrity > Operational**. Event **3077**
records the policy block. A related **3089** entry with
`TotalSignatureCount: 0` shows that the blocked file is unsigned. Match the
events by their activity ID and check the blocked filename. See
[Microsoft's App Control event reference](https://learn.microsoft.com/en-us/windows/security/application-security/application-control/app-control-for-business/operations/event-id-explanations).

### Windows path length during installation

The installer creates nested folders under `.setup\staging`. A deep checkout
or an extra folder from ZIP extraction can push the full path past the
legacy Windows `MAX_PATH` limit of 260 characters, even when the installation
folder itself has a short name. An affected operation may report
`[WinError 3] The system cannot find the path specified` or `[WinError 206]`.
Check the full path in the traceback. See [installation report #75](https://github.com/toyxyz/toyxyz_RGBMocap/issues/75).

**Use a shorter folder first.** Clone or extract the source into a short,
writable folder such as `C:\RGBMoCap`. Confirm that `install.cmd` is directly
inside that folder, then run it from there. After setup, open saved projects
from their existing locations and [reuse existing model files](#reuse-models-in-a-new-installation)
as needed.

**To keep the existing path**, run this command in PowerShell as Administrator.

```powershell
reg.exe add "HKLM\SYSTEM\CurrentControlSet\Control\FileSystem" /v LongPathsEnabled /t REG_DWORD /d 1 /f
```

Open a new terminal in the RGB MoCap folder and rerun `install.cmd`
(`.\install.cmd` in PowerShell). If the setting has yet to take effect, restart
Windows and retry. This setting applies to programs that declare long-path
support. The bundled setup Python declares it. A shorter installation path
can still help when another tool has its own path limit.
See [Microsoft's Windows path length guidance](https://learn.microsoft.com/en-us/windows/win32/fileio/maximum-file-path-limitation#enable-long-paths-in-windows-10-version-1607-and-later).

### Installation verification and repair

First installation, changed dependencies and missing/changed runtime files still
require full package hash and import checks. For up to seven days after a
successful full check, ordinary updates/retries can reuse that result when the
dependency/verifier identities and file inventory remain unchanged. This scans
file metadata instead of repeatedly reading every package payload. The cache
does not extend its own expiry. Size/timestamps are change detection, not a
cryptographic proof against deliberate tampering.

To force the full runtime checks, close the app and run:

```cmd
install.cmd --verify-all
```

`update.cmd --verify-all` also updates source and requests full verification.
Existing installations without verification metadata perform one full check
before gaining the faster retry path. The commands and separate runtime layout
are unchanged.

Setup completes the base runtime transaction before preparing the optional
MAMMA camera-alignment overlay. An overlay failure reports
**Installation complete with warnings** and leaves the base app usable.
Overlay verification requires a CUDA-capable NVIDIA GPU and a compatible driver.
If setup reports **Compatible NVIDIA GPU required** or CUDA is unavailable,
run `nvidia-smi` to check driver detection and use **Help > Check System** in
RGB MoCap to check the runtime. After resolving the reported error, rerun
`install.cmd`. The component summary is `.setup/git-components.json`.
Failed mandatory base installation or an unresolved update still blocks launch.
Do not manually remove `.setup/git-sync.pending` to bypass that protection.

MAMMA and PromptHMR package setup shows download progress and reuses
verified downloads. Rerun setup to resume a partially downloaded package.

Pinned support downloads retry transient network failures up to three attempts
with bounded waiting and validated partial-download recovery. HTTPS certificate
and final size/SHA-256 checks remain required. Permanent errors are reported
without an endless retry loop. Completed model/project files are not part of
this repair work.

On the tested PC, a separate-folder first install took about 10 min 32 sec with
previously verified package downloads reused; Blender and FFmpeg were downloaded.
A subsequent code update and runtime verification took about 1 min 55 sec. These
are single local tests, not estimates for a download with an empty cache or for
other PCs; connection speed and storage performance affect the time.

### Installed size

The measured model/runtime inventory, plus GeoCalib for automatic MAMMA gravity, totals approximately
**77.8 GB (72.5 GiB)** with the six full-body workflows and supported add-ons installed
and GEM-X CUDA file sharing available.
Blender and FFmpeg are included. The inventory excludes projects, imported
characters, exports, caches (including Python bytecode), retained download
archives, obsolete runtime generations and separately installed compiler tools.
Shared model files and hardlinks are counted once.

| Configuration | Runtime | Models | Total |
| --- | ---: | ---: | ---: |
| ExMR + FlowHMR + GVHMR, including supported add-ons | 12.35 GiB | 28.89 GiB | 41.23 GiB |
| MAMMA additional files | 6.11 GiB | 3.53 GiB | 9.65 GiB |
| PromptHMR additional files, Fixed Camera | 6.22 GiB | 6.13 GiB | 12.34 GiB |
| GEM-X additional files, with CUDA sharing | 2.13 GiB | 7.11 GiB | 9.24 GiB |
| **Six full-body workflows** | **26.81 GiB** | **45.66 GiB** | **72.46 GiB** |

ViDiHand2 reuses the installed FlowHMR runtime. Its roughly 6.1 GB of
dedicated weights are outside this inventory. MANO Right and VGGT-Omega can
be shared with other workflows. [ViDiHand2 setup](FIRST_PERSON_ARMS.md#local-runtime-setup)

The optional [SAM 3.1 tracker](models/SAM31.md#setup) adds about **1.75 GB**
(**1.63 GiB**) for its checkpoint and about **25 MiB** for the runtime overlay
measured on the test PC. It reuses the ExMR runtime. The table excludes it.

Without GEM-X DLL sharing, add about **2.95 GiB**.

Totals use unrounded bytes; rounded cells may not sum exactly. These are local
observations, not universal requirements. App source files add space beyond this
model/runtime inventory. MAMMA's added model size assumes the base installation's
VGGT-Omega is present; without it, its model set totals about 7.80 GiB. GeoCalib adds about 0.108 GiB for automatic gravity, counted once in the inventory. These totals include that addition to the earlier measured inventory. PromptHMR's
added model size includes SMPL Neutral, while its standard SMPL-X Neutral is
already counted in the base set. Its specific weights/support files alone total
about 6.09 GiB. Installed Python packages remain separate; verified identical
download archives can be reused without merging runtimes.

The totals above exclude optional PromptHMR moving-camera support: its verified
extension measured **18.6 MiB**, plus **1.55 GiB** of DroidCalib/Metric3D weights.
Including these adds about **1.57 GiB**, bringing the six full-body workflows to about
**74.03 GiB** with GEM-X sharing. Allow a separate
**6 GiB free during the native camera build**, excluding weights and compiler tools.

**MAMMA, PromptHMR and GEM-X are separate optional runtime installations.** After
`install.cmd`, run the setup for your model and prepare its weights in Model Manager.
Use [`Setup_GEMX.cmd`](models/GEMX.md#setup) for GEM-X.
`install.cmd` and `update.cmd` do not install these optional runtimes.

Final installed size is different from free space needed during setup. The base
installer estimates **32.4 GiB free before models**, including temporary work;
MAMMA and PromptHMR each ask for about **18 GiB free** and GEM-X asks for
**12 GiB free**, excluding models and compiler
tools. Download archives, C++ Build Tools, CUDA Toolkit and generated projects
need additional space. Earlier optional setup reports of 6.19 GiB (MAMMA) and
6.32 GiB (PromptHMR) included generated files excluded from this cache-free
inventory. See [MAMMA](MAMMA.md) and [PromptHMR](models/PROMPTHMR.md) for setup
scope. No clean-Windows or other-GPU installation test is claimed.

## Storage and cleanup

In the installed app, `<install folder>` means the folder containing
`RGBMoCap.cmd`. Close RGB MoCap and any installation or update before deleting files. Use **File →
Open Project Folder** to locate the current project; a **Save Project As** copy
may be outside the installation folder.

| Location | What you can remove and what happens |
| --- | --- |
| `<install folder>\cache\` | Its contents can be deleted. This includes `huggingface`, `torch`, ExMR support caches and PromptHMR's shared `prompthmr/torch` and `prompthmr/hf` downloads. They are recreated or downloaded again when needed; the next run may take longer and require internet access. Saved projects and the separate `models` library remain. |
| `<install folder>\projects\<project folder>\` | Delete an entire unwanted project folder. This removes its model results, prepared videos, previews, contact edits and imported/retargeted characters. Reprocessing requires the source video and AI inference; manual edits are lost. Keep projects you still need. |
| Your **Save Project As** destination | The same rule applies to each saved project folder at your chosen location. It contains a copy of the video and project data. Deleting it removes that copy; cleaning the default `projects` folder does not clean external copies. |
| `<install folder>\character_scenes\<session folder>\` | Contains characters imported before a project was opened. Old session folders can be deleted once those imports are no longer needed or have been copied into a saved project. Unsaved session imports are lost. |
| `<install folder>\.setup\downloads\`, `.setup\uv-cache\` and `.setup\tmp\` | Downloaded wheels and temporary cache can be removed only after installation or update completes. They are reused for repair and updates; deleting them may require downloading files again. Keep the rest of `.setup`, including the private Python and installation state. |
| `<install folder>\.setup\mamma-downloads\` | Optional MAMMA package/source download cache. Its contents can be removed after MAMMA setup finishes; repair may need to download them again. Keep `runtime_mamma` and `.setup/mamma-runtime.json`. |
| `<install folder>\.setup\prompthmr-downloads\` | Optional PromptHMR package/source download cache. Remove contents only after setup finishes; repair may need to download them again. Keep `runtime_prompthmr` and `.setup/prompthmr-runtime.json`. |
| `<install folder>\.setup\prompthmr-camera-downloads\` | Optional moving-camera source/package download cache. Its contents can be removed after setup finishes. Repair may download them again. Keep `runtime_prompthmr/camera-*` and `.setup/prompthmr-camera-runtime.json`. |
| `<install folder>\.setup\gemx-downloads\` | Verified GEM-X wheel and source download cache. Remove contents after setup finishes. Keep `runtime_gemx/`, `.setup/gemx-runtime.json` and the ExMR Python base. |
| `<install folder>\.setup\camera-alignment-downloads\` | Camera alignment archives for MAMMA. Setup can download them again when needed. |

On file systems that support hardlinks, **Save Project As** preserves shared
files within the new copy, including videos used by several people or takes.
The new project remains independent of the original. On other file systems
the save can require additional disk space for separate copies.

If a project's character index cannot be read, the app preserves a copy under
`characters/index.unreadable-*.json` before it saves a replacement. A failed
backup stops the save. Keep the backup when recovering the character list.

Repeated work mainly grows project data: each model has its own result folder.
Inside `exmr`, `flowhmr` or `gvhmr`, different processing ranges can add `clips`
subfolders. MAMMA and PromptHMR keep immutable `inference/<generation>` and
`results/<generation>` folders instead. Character imports/retargeting add
character data. These are saved work, not just
disposable caches. Do not delete individual model folders, `characters`, motion
tensors, preview files or receipt files from a project you want to keep; its
metadata can still reference them. Export or back up needed work, then remove an
unwanted project as a whole. Exported FBX/VMD files in other folders must be
managed separately.

Keep `models`, `runtime*`, `mocap`, `third_party`, bundled assets and
the remaining `.setup` repair files. Deleting these can remove required model
files or break the app. Downloaded model archives stored elsewhere can be removed after a successful installation/import if you do not
need an offline copy; keep a backup of manually acquired restricted models.

## Start here

For ExMR, FlowHMR and GVHMR:

1. Choose an **AI Motion Model**, then **File → Open Video...** (`Ctrl+O`).
   You can also click the empty **Movie Clip** panel or drop a video into the
   workspace.
2. Optionally [trim the **Video** track](#trim-the-clip-from-the-timeline)
   by dragging its edges or pressing `[` and `]` at the playhead. Both visible
   endpoints are included. The video track sets the range even when
   the source audio begins earlier or continues after the last video frame.
3. Use **Model Manager** to prepare the selected model's files.
4. For ExMR/FlowHMR/GVHMR with several people, use **Find person** and check
   who to reconstruct. MAMMA/PromptHMR track people during reconstruction.
5. Click **Reconstruct 3D**. Review the video, mesh and **Bone Overlay** together.
6. Adjust correction settings or contact timings, then click **Apply Correction**.
7. **File → Export...** saves the displayed, applied animation.

For synchronized multi-camera capture, select MAMMA before opening videos and
follow the [MAMMA workflow](MAMMA.md#reconstruct-and-export). It detects people
during reconstruction, so the **Find person** step is not used. PromptHMR also
tracks people during reconstruction; open one video, choose its camera mode and start with
**People = 2** and **Interaction Prompt** on. See [its workflow](models/PROMPTHMR.md#controls-and-supported-workflow).

To animate a character, follow [Character retargeting](#character-retargeting),
then use **Export Character...** for FBX or, for PMX, VMD.

**Open Project** restores saved results and settings. **Open Project Folder** opens
their location. **File > Open Recent Projects** lists up to ten local projects,
including projects saved before reconstruction. Hover over an entry to see its
full path. Missing or unreadable projects are skipped when the menu opens.
To reopen a moved project, use **Open Project...** at its new location.
The menu is available between processing jobs. **Save Project As**
(`Ctrl+Shift+S`) creates a new named project
folder at your chosen location and switches to that copy. It includes the video,
motion, people and contact edits for every model, including all MAMMA input videos
when present. Open its `project.json` to return to it. Each project manages
`exmr`, `gvhmr`, `flowhmr`, `mamma`, `prompthmr`, `gemx` and `vidihand2` result
folders as needed. Selecting a model
loads its saved motion; if it has no result, **Reconstruct 3D** creates its data in
that folder. Result selections, contact edits and settings stay separate by model.
New ExMR/FlowHMR/GVHMR processing ranges stay under that model's `clips` folder;
MAMMA and PromptHMR use their own inference/result generation folders. The previous project
folder format is not migrated; open the original video to create a new project.
Model weights remain in the app's model
library. Trimming preserves the original video. The default working clip runs
at 30 fps. Camera sampling preserves the motion frame count.

When reconstructing several people or visible takes with ExMR, FlowHMR or
GVHMR, RGB MoCap processes the same stage for each actor in turn using one loaded
model, then releases it before the next stage. ExMR connects keypoint, body/hand
features and motion phases in one worker. FlowHMR connects features and motion
for one person; its multi-person jobs retain separate phase grouping. GVHMR keeps
its observation and motion stages in one worker. Each actor keeps separate
motion, contacts and exports. This reduces repeated model loading; it does not
combine people into a larger GPU batch. Automatic and Low Memory still apply.
Optional GVHMR refinement/add-ons use their existing separate workers.

Automatic can overlap bounded CPU image preparation with GPU work when CPU/RAM
headroom permits; Low Memory disables that prefetch. For measured worker-startup
and feature-stage gains, see [resource modes and optimizations](PERFORMANCE.md).

### Trim the clip from the timeline

Move the playhead to the frame you want. Press `[` to set the start or `]`
to set the end. The end includes the frame under the playhead. You can also
set either boundary by dragging the edge of the **Video** track.

Use `Alt+[` to restore the first frame on the timeline and `Alt+]` to restore
the last frame. Each shortcut keeps the opposite boundary. **Reset Trim**
restores both. Keyboard trimming pauses playback and keeps the playhead in place.

The minimum trim length is four frames on a 30 fps timeline, eight at 60 fps
and sixteen at 120 fps. If a requested trim would be shorter, the app limits
how far the selected boundary can move. Playback and reconstruction use this
range, and the input video stays intact.

### Appearance

Choose **File > Settings...** to select **Dark** or **Light** and adjust
**UI Scale**. The scale is applied on top of the display scale and changes
text, buttons, and panels together. **Default** resets the choices to **Dark**
and **100%**. Select **OK** to apply and save your choices immediately.

### Motion FPS

The **Motion FPS** dropdown is below the Movie Clip preview, after the
person tracker and before **RIFE Frame Interpolation**. In a narrow pane,
the controls wrap onto additional rows.

- **30 fps (Default)** uses the standard 30 fps reconstruction workflow.
  Existing projects open in this mode unless they were saved in **Original FPS**.
- **Original FPS** uses the source video frame grid for person detection,
  reconstruction, motion correction, playback, character retargeting, and
  export. ExMR and FlowHMR support up to 120 fps. PromptHMR supports up to
  60 fps. The option requires constant frame rate input. Use **30 fps
  (Default)** for variable-frame-rate video and for other models.

When you change mode, RGB MoCap looks for a saved result for the selected
model and trim. If the new mode has no matching result, use **Reconstruct 3D**.
Each mode keeps its own results and contact timing. To apply foot locking,
turn on **Enable Correction** and **Foot**, then click **Apply Correction** on
the take for that frame-rate mode. A longer high-FPS trim contains more frames
and may need to be shortened to fit the model's frame or memory limits.
Select **Save Project As** to copy both modes and their saved results.

Moving-camera tracks follow the motion timeline. In FlowHMR, **Every Frame**
estimates the camera at every working frame. **Auto** may sample more sparsely
and interpolate. In ExMR, SimpleVO estimates rotation every eight working frames
and interpolates the rest. PromptHMR's moving-camera solver receives all working
frames. GVHMR, MAMMA, GEM-X and ViDiHand2 keep their 30 fps workflows.

BVH, FBX, Blender projects and preview videos use the motion's sample rate.
Blender and Unreal bake preserve the motion samples and their timing.
The 3D Viewport header shows the motion timeline rate. On a 60 Hz display,
120 fps motion plays at its normal speed while the viewport draws the latest
pose at the display cadence. Stepping through frames still reaches every pose.
Live streaming follows the same timeline, dropping late display updates when
the receiver or the workstation cannot keep up. For high-FPS live playback,
[build the current Unreal sender](UNREAL_LIVE_LINK.md#build-the-sender-locally)
or use the current Blender add-on. VMD keeps its 30 fps requirement, and Live Link
Face CSV represents timing on its 30 fps timecode grid.

### RIFE Frame Interpolation

**RIFE Frame Interpolation** is below the Movie Clip preview, next to **Motion
FPS**. It is available in **30 fps (Default)** mode and starts off for new
videos. Enable it to create a 30 fps working clip from a video below 30 fps before finding people
or reconstructing. Inputs at 30 fps or higher still use the standard converter.
The original video and audio are preserved.

In **Model Manager**, open a full-body model tab and use **Auto Download** on
**RIFE 4.9 / Frame Interpolation (Optional)**. One approximately 21 MB model is
shared by the full-body workflows and verified with SHA-256. ViDiHand2 uses
standard 30 fps preparation. It requires the
existing NVIDIA CUDA runtime and is excluded from **Download All**. You can
also download the pinned model manually and use **Import...** on the same row.

For ExMR, FlowHMR and GVHMR, run **Find person** again after changing the
option if people were already detected. The new working clip has its own person
detection and motion cache. In MAMMA, RIFE runs only on cameras below 30 fps
and places them on the common trim's 30 fps grid.

## Choose a model

The [model guide index](models/README.md) covers all seven workflows, including
required files, controls and supported exports. For real-time tracking, use
[RGB MoCap Live](https://github.com/toyxyz/rgbmocap_live).

These quality comparisons are **subjective observations from our test videos**,
not accuracy scores or a universal ranking. See the in-app **Model Guide** for
recorded speed and memory measurements. New sessions start with the offline model
you last selected, saved locally with Resource Safety.
**ExMR** is selected the first time, or when the remembered model's optional
runtime is not installed. Opening a project restores its saved model. **Prepare Preview**, below
**Reconstruct 3D**, prepares existing motion without running inference again.

| Model | Observed strengths | Finger animation |
| --- | --- | --- |
| **ExMR** | Generally fast, with good overall motion quality. | Included. |
| **FlowHMR** | Slow, but the best overall motion quality in our tests. | Included. |
| **GVHMR** | Lowest overall quality in our tests, but sometimes better for unusual poses such as backflips. | Optional **HandFlow**; not inferred by GVHMR itself. |
| **MAMMA** | Multi-view capture of human motion and interactions. Needs separate setup and overlapping synchronized views; outside the quality ranking above. | Included. |
| **PromptHMR** | Can improve relative placement and interactions between multiple people in one video. Fixed Camera is the default; Moving Camera needs optional camera setup. Overall motion quality was lower than ExMR in our subjective tests; contacts and depth can still be wrong. | No finger tracking; fixed neutral pose. |
| **GEM-X** | Fast processing with relatively low overall motion quality in our tests. One fixed-camera video and one automatically selected primary person. | Included. |
| **ViDiHand2** (experimental) | One first-person video. Camera-driven head motion and optional shoulder/elbow IK. | Included. |

All six full-body workflows support contact correction and portable Blender bundles.
ExMR, FlowHMR and GVHMR offer **Find person** for explicit people selection.
The tracker selector defaults to **Default**. Choose **SAM 3.1** to use a text
prompt and optional markers on the displayed video frame. See the
[SAM 3.1 setup and workflow](models/SAM31.md).
MAMMA and PromptHMR track people during reconstruction. These five SMPL-based
models offer a 52-bone overlay and FBX/BVH export. GEM-X uses the 77-bone SOMA
rig for its overlay and FBX, BVH and Blender exports. See the
[GEM-X guide](models/GEMX.md) for its setup, correction and retargeting workflow.

For ViDiHand2, use the regular Movie Clip and 3D Viewport. Select a camera mode,
reconstruct the clip, and adjust the first camera pose with the viewport gizmo.
**Apply Arm IK** works on saved results and **Auto Arm Length** fits a single
pair of segment lengths shared by both arms across the take. [ViDiHand2 workflow](FIRST_PERSON_ARMS.md)

### Object Tracking

**Object tracking and object FBX export are experimental and may be removed
in a future release.** Tracking accuracy is limited, and the estimated 3D
depth and orientation can be unstable across frames.
The tracker struggles with objects that appear small or move quickly in the video.

Object tracking works on Windows with a reconstructed **FlowHMR** clip.
It supports **Static Camera**. For moving footage SMPL-H requires **VGGT-Ω OPT**.
SOMA-X uses its own saved camera.
The **Track** tab lists people, imported characters and
then tracked objects. Use **Track Object** beside **Find person** after at
least one person's 3D motion is ready. One clip can contain multiple objects.

1. Install the optional SAM 3.1 runtime and weights using the
   [SAM 3.1 setup guide](models/SAM31.md#setup). Close RGB MoCap and run
   `Setup_MoSE3.cmd` from the app folder after the base installation. It uses
   Git on PATH to fetch the pinned source into `third_party/MoSE3` and checks
   that it imports in the existing ExMR runtime. Reopen RGB MoCap and choose
   **Auto Download** on **MoSE3 / Object Tracking (Optional)** in
   **FlowHMR > Model Manager** to verify or obtain its checkpoint and
   configuration under `models/mose3`. You can also import the two files
   separately. **Download All** skips the optional MoSE3 files.
   `RGB_MOCAP_MOSE3_SOURCE` and `RGB_MOCAP_MOSE3_WEIGHTS` can point to other
   folders. Review the [weight terms (CC BY-NC 4.0)](https://huggingface.co/mose3-tracker/MoSE3#license).
2. Choose **Sphere**, **Rod** or **Box** and click one or more points inside
   the object on a clear frame. Alt-click to add a red exclusion point on an
   unwanted part of the mask. Add an include point or region on the same
   frame to identify the target. Right-click either kind of SAM point to remove it.
   Click **Track Mask** to run SAM 3.1. The bright purple mask appears
   automatically and updates as you play or step through the clip. To correct it, choose
   **SAM Points**, click the object on a problematic frame and track the mask
   again. A short description or a Shift-drag box can improve propagation
   when click-only tracking drops the object. The mask still respects the
   include and exclusion points on the marked frame.
3. The dialog switches to **MoSE3 Points** when the mask is ready. Place points
   on the mask in a clear frame. For a **Sphere**, mark the center and up to
   four optional surface points. For a **Rod**, mark the grip end and then the
   far tip. A line connects the two points. Add up to six optional points
   along the rod. For a **Box**, mark three to eight visible corners or surface
   features that do not lie on a single line. Add points on more frames as
   needed. Right-click to undo the last point on the current frame.
4. Click **Track 3D**. Progress and cancellation stay in the dialog. When it
   completes, the object appears in the 3D viewport. Use **Add Object** to
   track another object. Jobs run one at a time.
5. The first working frame sets the initial size. If the object is hidden there,
   select a clear frame and click **Size Reference**. Depth and box thickness
   are estimates. Rod tracking estimates the long axis. The viewport
   interpolates position and rotation between successful tracking frames.
   It hides the object before the first and after the last successful frame.
   Reopen a saved project to see the same interpolation without retracking.
6. Right-click the object and choose **Edit Transform**. Drag the arrows to
   move, the rings to rotate, the colored squares to scale individual axes,
   or the center square to scale all axes equally. **OK** saves the local
   offset for the complete track, **Cancel** discards the edit, and **Reset**
   restores the automatic placement in the current edit.
7. Select the object in **Track** to show its **L hand** and **R hand** contact
   lanes in the main timeline. Choose a reconstructed person under **Contact with**
   or use the object's **Contact** context menu. Edits are saved for that object
   and person. Drag empty space to add an interval, drag its middle to move it,
   or drag an edge to resize it. Delete removes the selected interval, and
   Ctrl+Z / Ctrl+Y undo or redo an edit. **Reset Contacts** restores automatic
   timing. The 3D viewport shows the selected pair's active contact points.
   Select a person again to return to their foot, hand and body lanes.

For a **Rod**, **Fit Rod to Hand** in the object menu uses its contact
intervals to adjust the rod's depth and direction. On a one-person clip
the app uses that person automatically. On a multi-person clip choose
the person from **Contact** in the object menu. Automatic Rod intervals
use the hand's position relative to the mask in the source video. Edit
those intervals in the timeline to include or exclude frames from the fit.
The fit blends in and out within the contact intervals. Turn off **Fit Rod
to Hand** to view the original track with its transform offset.

8. Right-click an object in **Track** and choose **Export Object FBX…**.
   This exports one complete Sphere, Rod or Box mesh with its baked motion,
   saved transform offset and enabled **Fit Rod to Hand** adjustment. The
   exported animation uses the object's tracking frame rate and starts at
   frame 1 of the tracked clip. FBX uses the same interpolation as the
   viewport and holds the nearest valid pose outside the tracked interval.

Check the imported object's placement and motion before using it in production.
To remove a tracked object, right-click its row and choose **Delete Object…**.
Confirming removes the track and its saved hand contacts from this project.
The project stores object tracks, masks and edits. The tracking window accepts
up to 1,800 prepared frames per clip.

For a moving camera, **Track 3D** uses the saved FlowHMR camera path and measures
its translation scale using static background features and MoSE3 depth.
Choose a clip with a visible background when the camera moves across the
scene. The app reports a calibration error if it cannot separate camera
translation from object motion reliably. Tracks from a moving camera store
their working camera path for playback and rod hand fitting.

### Treadmill and walking-pad motion

Monocular motion models such as FlowHMR and ExMR estimate root movement from
the performer's pose and gait across frames. On a treadmill or walking pad,
the belt carries the planted foot backward relative to the hips while the
performer stays near the same spot in the room. That motion can give the model
enough information to reconstruct forward walking or running in 3D.

For a camera that stays fixed without zooming, choose **Static Camera**. Keep
the feet visible through each stride. After **Reconstruct 3D**, turn on
**Motion Path** in the viewport to see the estimated travel. Turn off
**Enable Correction** to inspect the original reconstruction.

Both previews below pair the input video with the FlowHMR result. The distance
and speed come from the original pelvis trajectory. Motion Correction changed
the measured forward distance by less than 1 cm in these examples.

| Preview | Camera setting | Clip | Estimated forward travel | Estimated speed |
| --- | --- | ---: | ---: | ---: |
| [Walking-pad walk](samples/walking-pad-locomotion.mp4) | Moving / Unknown - Auto | 4.93 s | 4.22 m | 0.90 m/s (2.0 mph) |
| [Treadmill sprint](samples/treadmill-sprint-locomotion.mp4) | Static Camera | 3.03 s | 14.55 m | 5.26 m/s (11.8 mph) |

The walking video displays 3.5 mph, and the sprint video is titled *18mph
Treadmill Sprint*. Those speeds come from the source videos. The output speed
is an estimate, so it can differ from the belt speed. When the performer lifts
each foot and puts it back in the same place on a fixed floor, the intended
stride length and travel path are ambiguous.

### MAMMA multi-view reconstruction

Select **MAMMA** before opening two or more synchronized fixed-camera videos.
There is no fixed camera-count maximum; available RAM and VRAM determine
practical capacity. Existing memory monitoring and OOM handling stay active.
See [input requirements and remaining app limits](MAMMA.md).
Camera thumbnails show four per row and switch the main preview without changing
the common 30 fps timeline or trim. VGGT estimates cameras by default;
**Import Camera Data...** accepts compatible JSON/MAMMA YAML calibration.
Motion Correction defaults on, preserves original motion and supports the same
contact editing and FBX workflow. **Save Project As** includes all camera videos.

Run **Setup_MAMMA.cmd** separately after the base installation; Model Manager >
**Runtime Setup...** explains its compiler prerequisites, disk use and restricted
licenses. Prepare the nine model assets through Model Manager. MAMMA detects and
matches people during reconstruction, so **Find person** is hidden. **People** can
be **0** for automatic detection or a fixed count. Enter only the number in **Reference Height (m)**; this
sets approximate VGGT scale and is unused with metric camera calibration.
For example, enter `1.70` for 170 cm; it does not force all actors to the same
height. Input videos must already start in sync and show the same performance.
Read [MAMMA setup, input assumptions and limits](MAMMA.md) before reconstruction.
The app uses SAM 2.1 and FP32 fitting; SAM 3.1 research tests remain separate.

## Recorded processing time and VRAM

Historical measurements on the tested PC above (30 fps inputs, October 2026).
Each single-video duration uses the same input across ExMR, FlowHMR and GVHMR.
MAMMA, PromptHMR and GEM-X used separate clips and timing scopes.
Compare those rows within their recorded conditions. The older four-model records predate
the latest Low Memory changes.

For mode comparisons and the latest applied acceleration, see
[measured memory savings and speedups](PERFORMANCE.md). Those tests use different
clips and timing scopes from this historical table.

| Video length | Model | Input videos | Processing time | Peak VRAM (GiB) | Peak RAM (GiB) |
| --- | --- | ---: | ---: | ---: | ---: |
| 7 seconds | ExMR | 1 | 1m 08s | 11.32 | 19.31 |
| 7 seconds | FlowHMR | 1 | 2m 49s | 14.89 | 22.19 |
| 7 seconds | GVHMR | 1 | 2m 01s | 5.08 | 12.47 |
| 15 seconds | ExMR | 1 | 1m 47s | 11.32 | 19.31 |
| 15 seconds | FlowHMR | 1 | 5m 16s | 10.79 | 16.97 |
| 15 seconds | GVHMR | 1 | 2m 45s | 5.08 | 11.06 |
| 25.7 seconds | ExMR | 1 | 1m 44s | 11.32 | 19.31 |
| 25.7 seconds | FlowHMR | 1 | 7m 32s | 10.67 | 16.94 |
| 25.7 seconds | GVHMR | 1 | 3m 00s | 5.08 | 12.42 |
| 13.8 seconds | MAMMA | 3 | 11m 52s | 6.47 | 9.11 |
| 14.1 seconds | PromptHMR | 1 | 3m 56s | 4.61 | 8.74 |
| 9.8 seconds | GEM-X | 1 | 1m 44s | 3.48 | — |

For ExMR, FlowHMR and GVHMR, times cover model-processing stages, excluding shared person
tracking, app contact correction and preview/export. GVHMR includes HTD, FootMR
and HandFlow. FlowHMR includes camera estimation and the original SAM path;
these timings predate Fast SAM. MAMMA used three synchronized videos resized
within 1920×1080, two people, SAM 2.1 and VGGT, with 413 frames at 30 fps
(13.77 seconds). Its 712.08-second total includes preparation, correction and
preview; memory peaks cover the four inference stages. See the
[MAMMA stage breakdown](MAMMA.md#recorded-processing-time-and-memory).

PromptHMR used 422 frames at 30 fps, two people and Interaction Prompt on. Its
time includes tracking, native inference/post-optimization and app correction/preview,
excluding public FBX writing. Peak CUDA reserved memory was 7.83 GiB. See its
[stage breakdown and validation](models/PROMPTHMR.md#recorded-validation).

GEM-X used 294 frames at 30 fps, one fixed-camera video and one person. Time
includes model verification, video preparation, inference and SOMA mesh evaluation.
Peak RAM was not separately measured. See the [GEM-X guide](models/GEMX.md#resources-and-troubleshooting).

VRAM is peak PyTorch **allocated** memory across workers, not total GPU usage
or reserved memory. RAM for ExMR/FlowHMR/GVHMR is peak private memory;
MAMMA/PromptHMR RAM is peak worker working set. Neither is total system RAM usage.
These are individual test runs,
not minimum hardware requirements or predictions for every video. Resolution,
camera motion, settings and available memory also affect results; a longer
video does not always use more VRAM or take proportionally longer.

## Prepare models

**Model Manager** opens one window for all workflows. The current workflow's
tab opens first. **Used by** lists the workflows that depend on each file.
**Dedicated** identifies a model used by one workflow. **Shared** lists every
workflow that uses the model, including optional features. The main workspace
shows the required files for the current reconstruction settings.

Open **Installed Models** to sort by file name, workflow or size. Filter by a
workflow and enable **Dedicated only** to see files that can be removed without
affecting other workflows. On any workflow tab or **Installed Models**, select
one or more installed models and click **Delete Selected**. The confirmation
shows the selected models, affected workflows and estimated reclaimed space.
Open **Show Details** for exact file paths. **Cancel** is the default. Deleting
a shared model removes it for every listed workflow.
Use the workflow tab to download or import it again. Some saved projects need
their body model for export.

The estimate counts known hardlinks once and accounts for links that remain.
Protected paths and independent runtime copies can remain on disk. Imports
keep their original source file.

| Action | Meaning |
| --- | --- |
| **Auto Download / Download All** | Download supported missing public files; completed files are kept if you cancel or retry. |
| **Manual Download...** | Show the exact file, provider link and download instructions. Use for files requiring registration or access approval. |
| **Import...** | Validate and register a file you already downloaded. |

Automatic downloads can fail, especially for files hosted on **Google Drive**.
If a download fails, use **Manual Download...** on that model's row, open the
provided link in your browser and download the exact file listed in the
instructions. Use **Import...** directly in the manual download window, or on
the same model row, to select the downloaded file. The instructions can stay
open while you download and import. If it comes in an archive, extract the
required file first. Import checks
the file and places it in the correct model folder; check that the row is ready
before reconstructing.

Some models **do not support automatic download** because their providers
require account registration, access approval and/or acceptance of license terms
before downloading. This is separate from a temporary download failure. Use
**Manual Download...** to visit the provider's site, complete its requirements
in your browser, download the required file, then use **Import...** on the
matching row. The app cannot complete these steps on your behalf.

Registered body/hand models must be obtained under their provider's terms.
Follow the manager's exact file instructions; model families are not interchangeable.
The app does not need your provider password or access token.

| Used by | Registered or access-controlled files |
| --- | --- |
| ExMR / GVHMR | [SMPL-X v1.1 neutral](https://smpl-x.is.tue.mpg.de/download.php): import `models/smplx/SMPLX_NEUTRAL.npz` from the downloaded archive. The app stores it under `models/body_models/smplx/`. |
| FlowHMR with VGGT-1B-Commercial | Request [access](https://huggingface.co/facebook/VGGT-1B-Commercial) and import `model.safetensors` in Model Manager. |
| FlowHMR with SMPL-H | [AMASS SMPL-H neutral](https://mano.is.tue.mpg.de/download.php): Extended SMPL+H model, `smplh/neutral/model.npz` (16 shape components). |
| ExMR / GVHMR HandFlow | [MANO](https://mano.is.tue.mpg.de/download.php): `MANO_RIGHT.pkl` from `mano_v1_2.zip`. |
| ExMR / FlowHMR | [SAM 3D Body](https://huggingface.co/facebook/sam-3d-body-dinov3): supported `model.ckpt`, `model_config.yaml` and `assets/mhr_model.pt`, each in its matching row. |
| FlowHMR with VGGT-Omega / MAMMA automatic cameras | [VGGT-Omega](https://huggingface.co/facebook/VGGT-Omega): supported `vggt_omega_1b_512.pt`, shared under `models/flowhmr/`. Not needed for FlowHMR Static Camera or MAMMA Manual Camera Data. |
| MAMMA automatic cameras · PromptHMR + GeoCalib | [GeoCalib](https://github.com/cvg/GeoCalib) estimates background vertical direction. Both workflows reuse `models/pear/geocalib-pinhole.tar`. |
| MAMMA | [Registered MAMMA downloads](https://mamma.is.tue.mpg.de/): `mamma_mask_full_cvpr.ckpt` and `verts_512.pkl`. Follow the matching Model Manager rows. |
| MAMMA | [SMPL-X with removed head bun (NPZ, 392 MB)](https://smpl-x.is.tue.mpg.de/download.php): import the neutral, male and female locked-head bodies into `models/mamma/smplx/`. Standard SMPL-X v1.1 is not interchangeable. |

MAMMA's [complete ten-asset checklist](MAMMA.md#prepare-model-files) also covers
SAM 2.1, YOLO12x and OpenCLIP. Its runtime setup and model imports are separate
steps; a ready runtime does not mean the models are ready.

### Reuse models in a new installation

After installing the app in a new location, close both copies of the app and
copy the **entire `models` folder** from the old installation into the new
installation folder, beside the new **RGBMoCap.cmd**:

```text
Old installation/models/  →  New installation/models/
```

The destination must be `<new installation>/models/`, not
`<new installation>/models/models/`. Keep all subfolders,
configuration files, `.receipt.json` files and license files together. Copy
first and keep the old files until the new installation works.

Open the new app and check **Model Manager** for each model you use. If a copied
file is not marked ready, use **Import...** on its row and select that file
from the copied folder to validate it again. Copying can change file timestamps,
and newer releases may require a different model version; follow the row's
**Manual Download...** instructions if validation fails.

Let `install.cmd` create the new runtime folders; do not copy the old `runtime*`
folders over them. The `models` folder contains model files only. Saved work
is in separate project folders, which can be copied separately and opened
with **File → Open Project**.

## Model and processing settings

Changes to camera, smoothing or feature settings take effect on **Reconstruct 3D**.
GVHMR refinement checkboxes also select saved preview/export results. If the
selected result is missing, reconstruct it; the app reports it as unavailable.

**File → Save Settings as Default** saves the starting options for new videos
and the next app launch. The confirmation window lists GVHMR's **HTD Refine**,
**FootMR** and **HandFlow**, FlowHMR's sampling, Fast SAM and HaMeR options, ExMR's
camera and smoothing, both models' **Refine Camera Rotation**, PromptHMR's camera
and interaction, GEM-X's **Smoothing**, **VGGT-Ω OPT** for FlowHMR and MAMMA, correction mode and locks,
**Track Face** with its three options and **Resource Mode**.
The saved **Automatic** or **Low Memory** mode applies to new MAMMA inputs too.
Project data such as trim, floor height, pelvis offset, people counts and MAMMA
calibration belong to the project. Its saved model settings and result selections
take priority. **File → Reset Default Settings** restores the built-in defaults,
including **Automatic**, for the next video or app launch.
The confirmation window lists the current values that would be saved or the
built-in values that would be restored. Select **OK** to apply the change or
**Cancel** to close the window. The current video keeps its settings. The status
line and Console report the result.

| Setting | Function and when to use it |
| --- | --- |
| **FlowHMR / ExMR → Refine Camera Rotation** | Optional background refinement of the saved moving-camera display track. Default off. Validates small rotation corrections; unreliable samples retain the original. No motion re-inference. |
| **ExMR → Camera** | Static Camera for a camera that stays still without zooming; Moving Camera / SimpleVO when it moves. |
| **ExMR → Smooth Motion** | Reduce small changes between frames. Off keeps the unsmoothed result. |
| **GEM-X → Smoothing** | Default Off. Weak, Normal or Strong reduces frame-to-frame jitter in the GEM-X body motion, mainly shaking legs and feet, before Motion Correction. Root height is kept. Stronger settings can turn short seated contacts into knee contacts. See the [GEM-X guide](models/GEMX.md#smoothing). |
| **FlowHMR → Fast SAM** | Speed up body/hand image processing with the same model files. Small numerical differences can affect motion and automatic contacts. |
| **FlowHMR → Fast SAM Acceleration** | Three default-on switches: **Adaptive Batching**, **GPU Hand Crops** and **4-Frame Hand Sampling**. Automatic selects 1, 2, 4, 8 or 16 spatial frames; Low Memory or disabling batching uses one. Four-frame hand sampling interpolates intermediate hand features: faster with less VRAM, but finger accuracy, body/wrist motion and contacts can change. Off uses every hand frame. Used only with Fast SAM, on Reconstruct 3D. Tooltips and the [FlowHMR guide](models/FLOWHMR.md#controls) explain measurements and differences. Query size, hand interval, batch selection and OOM retries appear in Console and CMD. |
| **FlowHMR → Body Model / Camera Model** | Defaults to SMPL-H and VGGT-Omega. See [commercial motion settings](../README.md#flowhmr-motion-for-commercial-projects) for SOMA-X and VGGT-1B-Commercial. Run **Reconstruct 3D** to generate new motion. |
| **FlowHMR → HaMeR Finger Refinement** | Default off. Aims to improve finger tracking accuracy with every-frame HaMeR inference using ExMR crops and Gaussian rotation smoothing, preserving FlowHMR body/wrists/trajectory. Enables and locks Fast SAM and 4-Frame Hand Sampling while on. Slower and may still jitter; this is not ExMR learned HandMR inference. Prepare shared HaMeR/MANO files in Model Manager. Uses the existing ExMR runtime from install.cmd. Reconstruct 3D after changing it. |
| **FlowHMR → Camera / Sampling** | Start with Moving / Unknown - Auto for moving or uncertain cameras. Static Camera skips camera estimation for locked footage. Explicit frame intervals control camera analysis only; denser sampling uses more memory. |
| **FlowHMR / MAMMA → VGGT-Ω OPT** | On by default for VGGT-Omega. Reduces VGGT camera VRAM with BF16 and PyTorch SDPA on compatible GPUs. Switch it off for standard VGGT inference. Applies on Reconstruct 3D and works with Low Memory. Static Camera and Manual Camera Data skip VGGT. [Measured VRAM](PERFORMANCE.md#vggt-camera-memory-with-opt) |
| **GVHMR → HTD Refine** | Improve body-motion consistency over time. Runs before FootMR when both are enabled. |
| **GVHMR → FootMR** | Refine ankle angles from foot observations. Separate from foot contact locking. |
| **GVHMR → HandFlow** | Add finger tracking while preserving the selected body and wrist motion. Requires additional weights and MANO. |
| **Analyze 2D** | Prepare GVHMR refinement observations separately. Reconstruct 3D includes this step when needed. |
| **MAMMA → Camera Calibration** | VGGT-Omega + GeoCalib estimates fixed-camera placement and background vertical direction before 3D fitting. Manual Camera Data uses your compatible JSON/MAMMA YAML calibration without automatic gravity changes. |
| **MAMMA → Import Camera Data...** | Import calibration with camera names matching video filenames without extensions, original pixel intrinsics and metric translations. See the exact [camera format](MAMMA.md#manual-cameras). |
| **MAMMA → People** | Default 0 automatically detects people during reconstruction; set 1–8 if someone is missed or background people are included. Count each person once across all cameras. Find person is hidden. |
| **MAMMA → Reference Height (m)** | Numeric approximate standing height, default 1.70 m. Sets VGGT scene scale, not every actor's height; unused with metric manual calibration. |
| **PromptHMR → Camera / People / Interaction Prompt** | People defaults to 2; 0 detects automatically up to eight. Interaction Prompt defaults on; off follows the official default video path. Fixed Camera is the default; optional Moving Camera uses DroidCalib + Metric3D after camera setup and two additional model downloads. Fixed Camera + GeoCalib and Moving Camera + GeoCalib use the shared Scene Gravity / GeoCalib file. No animated fingers. These settings apply on Reconstruct 3D. See the [PromptHMR guide](models/PROMPTHMR.md). |
| **PromptHMR → FastCam World Correction (Experimental)** | Off by default. Uses PromptHMR's existing models and estimates to refine the camera and actor trajectories. Opt in with `Setup_FastCam.cmd` or PromptHMR setup, then enable the option and click **Reconstruct 3D**. The installer and updater maintain an opted-in copy. See [FastCam setup](models/PROMPTHMR.md#optional-fastcam-world-correction). |
| **Resource Mode** | Automatic uses the fast path when GPU memory is sufficient and selects supported Low Memory paths when needed. Low Memory uses CPU loading/offloading and existing bounded image processing; it can be slower and use more RAM. The selection and reason appear in Console and the CMD window. |
| **Resource Safety** | Default on, directly below Resource Mode. On retains low-RAM/Windows headroom stopping and the PyTorch VRAM allocation limit. Off bypasses those limits; Automatic batching, Low Memory selection and actual allocation-error recovery remain. Saved locally, independently of projects. See [details](PERFORMANCE.md#resource-safety). |
| **Prepare Preview** | Rebuild mesh/skeleton previews from existing motion without running the AI model again. Useful for older projects. |
| **Cancel Job** | Stop queued processing; completed results are kept. |

The mouse wheel scrolls the right settings panel even above a closed selection
list or number field, without changing its value. Click/type, use keyboard arrows
or the field's buttons to edit. A focused field also accepts Ctrl+wheel. Open
selection lists retain their own normal scrolling.

Processing shows the current step, progress and elapsed time. **Step left** estimates
the current step; **Total left** estimates the queue when timing data is available.
Use **Console** for details and errors. Loading or unmeasured work shows activity
instead of an invented percentage. FlowHMR is limited to 5,000 frames per take
(about 166.7 seconds); available memory may require a shorter clip. MAMMA's
adapter accepts 4–1,800 common frames and at most eight people. It requires
two or more synchronized fixed-camera videos, with no fixed camera-count
maximum. PromptHMR accepts one fixed- or moving-camera video, 4–1,800 working frames at
30 fps and up to eight people. Four thumbnails per row is only a layout choice. These limits do not
guarantee that a workload fits RAM or VRAM.

Processing is allowed to start without a predicted RAM/VRAM minimum. While it
runs with Resource Safety enabled, the app monitors actual available RAM and
Windows allocation headroom. If either becomes low, it stops the processing job
and shows the available memory in the error message. Disabling Resource Safety
bypasses this stop and the PyTorch VRAM cap; it does not disable actual
allocation-error reporting or the supported OOM retry paths. The app also reports actual CPU/GPU allocation failures.
Completed stages are retained for retry. ExMR Low Memory prepares Sapiens' existing
FP16 layers on CPU and loads body/hand weights on CPU before GPU transfer; its
body/hand feature batches remain 8. FlowHMR Low Memory offloads SAM and VGGT
transformer blocks. MAMMA Low Memory offloads VGGT camera blocks; its masks,
landmarks and fitting retain their existing bounded settings. GVHMR and add-ons
retain their adaptive image batches and full-context attention handling.
Automatic chooses these paths per operation from the current GPU budget and
can retry a supported operation once after CUDA OOM. It does not change the
saved Automatic selection, precision, video resolution, frame count or fitting
iterations. CPU offloading needs RAM: actual RAM shortage can still stop the job.
PromptHMR keeps the validated one-image batch and full temporal context in both
modes; extra block offloading is not implemented. Trim or close other GPU apps
if it cannot fit. No mode guarantees that every model or video fits. A sudden large
allocation can still fail before the next monitor check.

Low Memory primarily reduces **VRAM**, not system RAM. In earlier short paired
checks, ExMR fell **5.68 → 3.87 GiB** allocated VRAM while RAM working set changed
**11.88 → 11.94 GiB**; FlowHMR fell **6.10 → 2.77 GiB** while RAM rose
**8.42 → 8.75 GiB**. GVHMR's short test had no meaningful whole-job saving.
MAMMA's paired full-pipeline saving was not recorded; only the shared VGGT
component has a controlled offload comparison. See [conditions, times and component measurements](PERFORMANCE.md).
These are observations, not minimum requirements. The newest CPU prefetch is
disabled in Low Memory; FlowHMR SAM also uses one-frame batches in that mode.

With Resource Safety enabled, GPU allocator budgets use ComfyUI's external-use margin: 600 MiB on Windows,
or 700 MiB on GPUs larger than 15 GiB, subtracted from currently free VRAM.
All six full-body workflows use this rule. FlowHMR and ExMR use the same margin. Inference working memory is
part of the allowed budget. This is not a guarantee of free VRAM: other apps
and allocations outside PyTorch can still consume it.

## Motion Correction

Motion Correction stabilizes support on the feet, hands and body using the
existing reconstruction. Original and corrected results are stored separately.
For new work, **Enable Correction** and **Foot** default on. **Hand** and **Body**
default off. Projects retain their saved selections.

| Setting | Function and meaning |
| --- | --- |
| **Enable Correction** | Show the corrected result. Turn it off to use the original motion and hide its correction tracks. Saved contact timings remain available when correction is enabled again. |
| **Correction Mode → Flat Ground** | Use one correction floor for level ground. |
| **Correction Mode → Multi Level** | Keep contacts at their inferred heights for stairs, slopes and changing levels. The single floor controls are inactive. Terrain geometry is not reconstructed. |
| **Foot / Hand** | Correct only checked contact types. Disabling one retains its saved timing edits. Hand correction adjusts the arm for support contacts while retaining hand orientation. |
| **Body** | Enable [Body Contact](#body-contact) for kneeling, sitting, crawling and rolling on a flat floor. Use **Apply Correction** to update the result. |
| **Hand Floor Guard / Knee Pin (Experimental)** | Optional [Body Contact settings](#body-contact-options), off by default and available while **Body** is on. Hand Floor Guard keeps free hands above the floor; Knee Pin holds resting knees in place. |
| **Stay in Place (Experimental)** | With **Foot** enabled, move the whole body horizontally to counter sliding during foot contacts. Off by default. Use **Apply Correction** after changing the option or contact timing. |
| **Finger Smoothing** | Smooth tracked finger rotations over time to remove frame-to-frame finger jitter. Off by default. Use **Apply Correction** after changing it. |
| **Lock Preset** | Weak allows more original movement; Normal balances holding and smooth transitions; Strong holds more uncertain contacts and may resist intentional sliding. |
| **Auto Floor Height** | Estimate the contact floor from the animated foot soles. Turn off to enter a manual height. |
| **Floor Height (World Y)** | Floor height in metres along the vertical axis. Higher values raise the correction floor; the gray reference grid stays at zero. |
| **Pelvis Height Offset (from Auto)** | Zero keeps automatic hip adjustment. Positive values undo some automatic lowering; negative values lower the hips further during contact. Raising can weaken foot locks. |
| **Apply Correction** | Commit current settings and timeline timings, update the source preview/export, and recalculate linked characters. |

The timeline shows correction rows enabled for the selected person's take.
**Foot** displays L foot and R foot, **Hand** displays L hand and R hand, and
**Body** in Flat Ground displays a red summary of the 12 body regions.
Click the summary to seek or use its arrow to expand the region tracks.
Two detail rows fit in the default layout. Scroll for more regions or use
Ctrl+wheel over the details to zoom in time. Selecting an object displays its
hand contact tracks.

In an enabled track, drag empty space to add an interval, drag the interval to
move it, or drag its edges to resize it. Delete removes the selected interval.
Right-click a track name and choose **Apply Contact to Entire Track** to add one
manual interval across the take, or **Clear Entire Track** to remove all contacts
in that track, including detected ones. The row name is highlighted in blue
while its menu is open. From the **Body** summary name you can
choose the region directly. Ctrl+Z and Ctrl+Y undo and redo. **Reset This Track
to Automatic** restores detected timing for that region. **Reset Locks** restores
all regions for the selected take. Click **Apply Correction** to update the
motion and 3D markers. You can use this on an existing reconstruction to
generate the new head and shoulder contacts.

The **Options** group shows the enabled **Stay in Place** and **Hand Floor Guard**
tracks in gold and green, respectively. Each row sets the frames its
option works on. Use the arrow to the right of **Options** to open or close the
group. It opens with a project when one of the two options is on. A row is
enabled while its option is on. It starts as one interval over the whole clip,
which is what the option does without the row. To use the option on some frames
only, drag the interval's edges to shorten it. For a second part, drag a new
interval on the empty part of the row. An empty row says **Off**: the option
then works on no frame. Right-click a row for **Add Range Here**, **Delete
Selected Range** and **Reset This Track to Whole Clip**, or its name for
**Apply Range to Entire Track** and **Clear Entire Track**. From the **Options**
name you can choose the row directly. These rows are not part of the red
**Body** row. **Reset Locks** leaves them as they are, like the command line's
`contacts reset`: use **Reset This Track to Whole Clip** on a row instead.

The two rows are saved with the contact timing. A version of RGB MoCap without
them opens the project and uses each option on the whole clip. If that version
saves a contact edit in the project, the two rows are dropped: back in this
version they show the whole clip again, and nothing says so. Check them before
you click **Apply Correction**.

Use **Stay in Place (Experimental)** for standing motion when an inferred foot
slides. The option uses the left and right foot contact tracks, including manual
timing edits. It offsets horizontal movement shared by the grounded feet before
the regular contact solve. Between contacts it preserves relative travel.
Review the result on steps, turns, and weight shifts, where this can also remove
intended movement.

To use **Stay in Place** on part of the clip, edit its row under **Options**
(see above). Only the drift inside the intervals is removed. After an interval,
the whole body stays moved by the amount removed inside it, so nothing jumps at
its edges. Foot locks already active when the correction starts keep their
existing anchors, including when one lock spans the start of the interval.
The temporal solve can still make small pose adjustments before the interval.

### Finger Smoothing

Use **Finger Smoothing** when tracked fingers jitter, as in fast dance footage.
In **Motion Correction**, the checkbox appears for corrected ExMR, MAMMA and
GVHMR with HandFlow. Select one of these results and enable correction to use
the option. FlowHMR's **HaMeR Finger Refinement** affects inference and GEM-X
**Smoothing** filters the native body result. Both are separate settings. **Apply
Correction** prepares the export skeleton with a Gaussian filter over each
finger rotation. Its standard deviation is 50 ms, equivalent to 1.5 frames
at 30 fps, so **Original FPS** uses the same filter duration. The skeleton
preview, FBX and BVH exports and **Export Character...** use the smoothed
fingers. The SMPL-X mesh and saved correction retain the tracked values.
On a dance clip retargeted to a VRoid character,
finger jitter fell by about 40% while the finger range stayed within a few
degrees.

### Applying correction and checking contacts

Apply pending changes before export; stale corrected export is blocked. Automatic
hand detection is intended for stable support such as a floor, or raised supports
in Multi Level. Inspect its timing. Hanging poses, object interaction and larger
animation edits are best handled in a 3D animation editor. Contact detection is
an estimate and can leave residual sliding or penetration.

### Body Contact

Body Contact checks 12 surface regions. The left and right sides each have
a knee, shin, upper thigh and buttock, elbow and nearby forearm, and shoulder
region. The central pelvis and head each have their own region.

1. Enable **Motion Correction → Enable Correction** and choose **Flat Ground**.
2. Enable **Body**. For rolls with hand and foot support, enable **Foot** and
   **Hand** as well. Click **Apply Correction**.
3. Turn on **Lock** below the 3D viewport and scrub through the motion. A red
   dot shows the detected Body Contact point. The matching red disc shows its
   projection onto the correction floor. Compare the mesh with the disc
   to check for gaps or penetration. Expand **Body** to review or edit
   the 12 body regions below the four foot and hand tracks. While **Body**
   is expanded, the region name appears beside each active red point.

For kneeling and sitting, the lowest detected knee, shin or seat region can
move the whole body vertically. Locked feet and palms take priority over an
extra knee or elbow goal on the same side. Inspect any resulting gaps or
sliding at these contacts.

For rolls, the head and shoulders can add a limited upward correction
between existing hand and foot locks. This pass keeps locked poses in place
and preserves head and spine rotations. Some floor penetration can remain
when a pose is already far below the floor or a lock limits the available
lift. Manual head and shoulder intervals set when each region can request
lift. The lift eases in and out around those frames.
Inspect the roll from the side with **Lock** on.

#### Body Contact options

Two optional settings below **Body** are off by default. They apply only while
**Body** is on and **Flat Ground** is selected. Click **Apply Correction** after
changing them. With both off, the result is the same as Body Contact alone.

- **Hand Floor Guard** keeps the palm and fingers of a free hand from sinking
  below the correction floor, for example while crawling or sitting with
  the arms down. It bends the elbow with the same fixed-length arm solve as
  Hand Lock. Only the arm changes, and the lift eases in and out. The elbow
  correction is limited to 30 degrees, and the guard reduces lift when needed
  to avoid sudden elbow movement. Some penetration can remain. Hand Lock
  contacts keep priority. To use it on some frames only, edit its row under
  **Options** in the timeline. Outside the intervals it does not lift the
  arms. At each edge the lift eases in or out inside the interval over at least
  0.2 seconds, and longer when the hand is deep in the floor there. Put the edges
  where the hands are off the floor. At an edge placed while a hand rests on the
  floor, you see that hand rise onto the floor or sink back into it over those
  frames, and it stays partly below the floor while it does (up to 4 cm on a
  push-up clip).
- **Knee Pin (Experimental)** holds each resting knee or shin on one floor point
  for the length of its contact, to reduce knee sliding in kneeling and
  crawling. Only the hip and knee rotate. The foot keeps its orientation, and
  the root and torso are unchanged. Foot Lock takes priority on planted frames.
  Short gaps in automatic contacts can be bridged if the knee stays in place.
  Gaps in edited knee/shin timings keep the existing pose. Frames where the
  ankle would turn too far or the knee/shin would sink farther into the floor
  also keep the existing pose. The knee can look stiff when the performer
  really slides it. Compare it with Knee Pin off before you export.

## People, preview and navigation

| Control | Function |
| --- | --- |
| **Find person** | For ExMR, FlowHMR and GVHMR, choose **Default** or [SAM 3.1](models/SAM31.md#track-people) and run discovery. Check the People rows you want to reconstruct. Without discovery, automatic tracking selects one person and may switch identity during overlap. MAMMA and PromptHMR track people during reconstruction and hide this button. |
| **People checkboxes / selected row** | Checked rows control visibility and ExMR/FlowHMR/GVHMR reconstruction targets. MAMMA/PromptHMR reconstruct their detected/requested people together. The selected row controls timeline and contact editing. |
| **Character checkboxes / selected row** | Show or hide imported characters independently of source people. Select a character to export it; right-click it for Retarget, Export Character or Remove Character. |
| **People → ?** | Open instructions for people selection, names, colors and takes. The list footer shows only current status or warnings. |
| **Rename... / color square** | Right-click a row to rename it; click its square to change display color. The name is also used for FBX filenames and rig names. |
| **Take selector** | Switch between a person's saved frame ranges. Each row shows whether the chosen motion result is ready or needs work. Long tracking gaps can create separate takes, and reconstructing a different trim can save an overlapping range. |
| **Overlays / Bone Overlay** | Show video observations / source export bones. Bone Overlay is drawn above source meshes and imported characters. Display only. |
| **Pixelate / Hide video** | Display only. Pixelate uses adjustable blocks in the Movie Clip, Camera Preview and source thumbnails. Hide video shows a notice and removes the thumbnails. The display choice is remembered locally. |
| **Audio** | Use **Audio** next to **Hide video** in the Movie Clip header to toggle preview sound (on by default). MAMMA uses the selected camera. Turn this off before playback if changing speed causes a crash. The app remembers this choice locally. Export Preview still includes available source audio. |
| **View direction / Frame All** | Choose a camera direction / fit visible people in the 3D view. Left drag orbits, middle/right drag pans, wheel zooms. |
| **Floor Grid / Correction Floor** | Show the gray zero-height reference grid / orange correction floor preview. Neither applies correction. |
| **Motion Path / Follow Actor** | Show the person's path / move the viewing camera with the person. |
| **Lock** | Show active hand and foot contacts as horizontal discs in timeline colors. Hand discs are at palm height. [Body Contact](#body-contact) uses red points and discs on the correction floor. This control only changes the display. |
| **Name** | Show list names above visible people and imported characters. Text stays upright and the same screen size as you move the camera. Rename a person from the list's right-click menu. |
| **Timeline ruler / blue frame box** | Click or drag the ruler to seek, or click the Camera row. Contact edits keep the playhead in place. Use the wheel to zoom and middle drag or Shift+wheel to pan. |
| **Playback / frame number / speed** | Press Space to play or pause. Use the arrows to step one frame or Shift+arrows to step one second. Enter a frame number to jump. Playback speed affects preview only. |
| **Loop** | Repeat the trimmed clip by default. Turn Loop off to play once and hold the last frame. Press Play after it stops to restart the clip. |
| **Trim shortcuts** | `[` sets the start at the current frame. `]` sets the inclusive end. `Alt+[` and `Alt+]` reset their respective edges to the first or last frame on the timeline. |
| **Timeline Frame All / Reset Trim** | Fit the full timeline / restore the full clip range. |

For screen recording, these privacy controls apply only to the on-screen
previews and source thumbnails. **Find person**, **Track Object** and
**Reconstruct 3D** use unobscured frames from the source video or the clip
prepared for processing. Tools that need points on the source image, such as
the SAM 3.1 prompt dialog, can still show the original. **Export Preview**
includes the original video and available source audio.

ExMR/FlowHMR/GVHMR process checked people independently; MAMMA and PromptHMR
reconstruct people together from their respective inputs. Results are shown in a shared scene.
People share correction mode/floor; timings and pelvis offsets remain per person/take.
Apply Correction updates all available takes, including hidden ones. Checked
takes with missing base motion are listed in Console and can be reconstructed separately.
Relative depth and contacts between people are estimates; collision avoidance is not provided.

## Stream bones to Blender

1. Download the [RGB MoCap Bone Stream ZIP](../blender_addon/rgbmocap_bone_stream.zip?raw=1). In Blender 4.5 or later, open **Edit > Preferences > Add-ons**. If you previously installed the single-file build, remove that add-on before installing the ZIP.
2. Open the menu in the upper-right corner of **Add-ons**, choose **Install from Disk**, select the ZIP, and enable **RGB MoCap Bone Stream**. Keep the ZIP intact for installation.
3. In RGB MoCap, open a project with prepared offline motion. In the left **Stream** tab, choose **Blender** and check the people to send. The default target is **None**. The Stream checkboxes are independent of the **Track** tab's visibility checkboxes.
   People with saved takes stay in the list while their stream skeletons are unavailable. Use **Prepare Stream Previews** to rebuild missing skeletons for the selected result from saved motion. The Stream checkboxes stay selected while the scene refreshes. If a take still needs Motion Correction, apply it in People or choose a result that has been prepared.
4. In Blender's 3D Viewport, press **N**, open **RGB MoCap > RGB MoCap Bone Stream**, and click **Connect**. The default port is **49168**. Play or scrub the RGB MoCap timeline to update the armatures. The stream is tied to the Blender scene and view layer used when connecting. Returning to them resumes the preview.

![Blender viewport with a streamed armature and the RGB MoCap Bone Stream panel showing Port, Disconnect, Bake, and Clean](images/blender-bone-stream-ui.png)

*The Blender sidebar after connecting one person. **Port** matches RGB MoCap,
**Disconnect** ends the connection, **Bake** saves the motion as a Blender
Action, and **Clean** reviews inactive stream rigs.*

If the port is already in use, choose another **Port** in RGB MoCap's **Stream** tab and enter the same number in Blender. Press Enter or leave the RGB MoCap port field to apply. **Reset** restores **49168** if available. Changing the active port requires reconnecting in Blender. If the new port is unavailable, an existing stream keeps its old port. The app returns to the default when relaunched.

The add-on receives live bone poses, including root motion, with each person's rest skeleton. It updates the viewport without creating keyframes. The connection is local to this computer and supports offline people.

**Disconnect** leaves the Blender objects in place. Connecting to the same person and rest skeleton reuses the existing armature and its edits. Unchecking a person in RGB MoCap hides that armature in Blender. Changing the target to **None** closes the stream.

Use **Clean** in Object Mode to review and remove inactive stream rigs in the current scene. While connected, checked people keep their rigs through gaps in their takes. Clean also preserves rigs referenced by other Blender objects, shared rigs, and completed bakes. After disconnecting, all otherwise eligible inactive stream rigs can be removed. Blender asks before removing them and requires a new confirmation if the connection, scene, or view layer changes.

Use **Bake** in Object Mode to save all recorded frames for the active streaming armature as a new Blender Action. If only one armature is streaming, Bake uses it automatically. The action includes root motion and uses the existing Blender scene FPS. Gaps between takes hold the previous pose until the next recorded frame. RGB MoCap can bake up to 36,000 timeline frames. After success, the app unchecks that person and the armature becomes a regular Blender object. Other people remain connected. Save the Blender file to keep the action. Use matching versions of RGB MoCap and the add-on for all controls.

## Stream bones to Unreal Live Link

In **Stream > Target**, choose **Unreal Live Link** and check prepared offline people.
Set up the sender once with
[`Setup_UnrealStream.cmd --prebuilt`](UNREAL_LIVE_LINK.md#install-a-prebuilt-sender)
for a matching Win64 Epic Launcher build, or use the
[local build option](UNREAL_LIVE_LINK.md#build-the-sender-locally) with an
installed Unreal Engine 5.6+ and Visual Studio C++ tools. In Unreal enable
Live Link and UDP Messaging, then add **Message Bus Source > RGB MoCap**.
The stream includes body and finger bones, reference poses and bone lengths.
Use [RGB MoCap Connect](../unreal_plugin/RGBMoCapMetaHuman/README.md) to connect
MetaHumans or UE5 Manny and Quinn. Select **Target type** for each new
connection. Face applies to MetaHumans. The mannequin uses body motion.
See the [full setup, network and retarget guide](UNREAL_LIVE_LINK.md).

Use **Bake...** in RGB MoCap Connect to save the connected take directly to an
Unreal Animation Sequence. The clip can stay paused. With **Face** enabled on
a MetaHuman and saved **Track Face** results, the plugin also saves a
synchronized `_Face` sequence. Put both assets on the matching Sequencer tracks.
See [Bake and Face playback](UNREAL_LIVE_LINK.md#bake-a-connected-take).

Use **Export Reference FBX...** for the highlighted person at a ready timeline
frame to create a matching source Skeletal Mesh for Unreal IK retargeting.
The reference preserves the current 52-bone or SOMA Native77 rest skeleton.
It uses the existing Blender runtime and does not include motion or the human mesh.

## FBX and Blender

**File → Export...** opens the options for the selected source model.
For ViDiHand2, **File → Export...** saves the native first-person skeleton
as FBX for import into Blender or another animation tool. [ViDiHand2 export behavior](FIRST_PERSON_ARMS.md#arm-ik)
For SMPL-based motion, choose **FBX (.fbx)**, **BVH (.bvh)** or
**Blender project + video (.blend)**. The optional leading reference frame defaults off.
For **FBX profile → Generic / Blender**, choose **Rest pose → T-pose**
(default) or **A-pose**.
T-pose sets horizontal upper arms. A-pose sets the upper arms 54° below
horizontal, based on the mean of the two upper-arm angles measured in
[Epic's MetaHuman body reference rigs](https://github.com/EpicGames/MetaHuman-DNA-Calibration/tree/main/data/body).
The rest pose selection works with Maya compatibility, per-person origin
placement and, where offered, symmetrical rest. It preserves the recorded
poses and length of each bone. To insert the selected reference at the start
of the motion, enable **Add T-pose before motion** or **Add A-pose before
motion**, depending on the selection.
GEM-X offers [Native77 FBX, BVH and Blender exports](#gem-x-soma-blender-bundles).
For **Generic / Blender** FBX, enable **FBX Compatibility (Maya)** to use the
included Blender runtime for the final export. The file retains the skeleton's rest pose and
animation and can also be opened in Blender. This option defaults off.
For the stock Unreal skeleton and optional skinned mesh, see [UE5 Mannequin FBX](#ue5-mannequin-fbx).

For SMPL BVH, choose **Generic / Blender** (default) or **3ds Max Biped** in the
**BVH profile** list.
When there are multiple takes to choose from, **Export scope** offers three choices.

- **Current take** exports the displayed result and is the default for one checked person.
- **All takes for checked people** is the default when several people are checked.
- **Selected takes → Choose takes…** lets you check individual ready takes across
  people. The list shows each person's name, frame range and status. This selection
  is independent of the People visibility checkboxes.

The options window stays open if any requested take is unavailable. It lists each
blocked take with its person, frame range, reason and suggested action. In
**Choose takes…**, click a row to read its details. Choose **Apply Correction**
when the saved correction is out of date, **Prepare Preview** when the export
skeleton or preview needs rebuilding, or **Reconstruct 3D** when the take has no
saved motion. You can also choose only the ready takes and export those first.
MAMMA whole-scene export uses the requested takes and retains the original scene
timeline and cameras.

Separate-file exports preserve each take's frame count and shared placement.
Duplicate filenames get suffixes. A combined Blender export keeps the relative
start times of the exported takes.

SMPL source-person exports use a 52-bone hierarchy with **Hips** as root and plain
anatomical names by default. The Biped profile renames exported joints as described
below. It retains
actor lengths, SMPL-neutral curved limbs/feet, calibrated rest axes and straight
open fingers. The optional reference frame goes before the original motion and
uses its initial root position. The original motion starts one frame later
at the same frame rate.

**Place at origin** and **Symmetrical rest pose** default off and apply only to
source-skeleton FBX/BVH exports, including both BVH profiles. They are unavailable
for Blender project exports and do not change imported-character exports.
PMX character export offers its own [VMD position control](#character-retargeting).

- **Place at origin:** move each person's first exported root position to X=0,
  Z=0, preserving its height, facing and subsequent travel. People are centered
  independently, so their relative scene placement is intentionally removed.
  Multiple exported takes of one person share the first exported take's constant
  offset rather than resetting at every tracking gap. An optional leading reference
  frame uses the same centered start.
- **Symmetrical rest pose:** average paired left/right segment lengths and mirror
  their reference directions, including shoulders, feet, hands, fingers and end
  tips. The central spine/neck/head chain is vertical. Motion timing and canonical
  animation rotations are retained, but the changed reference proportions move
  animated joint/end positions; existing hand/foot contacts are not re-solved.
  Source motion, correction results, viewport geometry and cached bind data remain
  unchanged. The option is a reference skeleton change, not an added T-pose frame.

The export options window keeps the same size when switching formats. It also
reopens with the choices from your last **Continue...**: format, profiles, rest pose,
the leading reference frame, origin placement, symmetrical rest and **Export Face**
settings, saved locally independently of projects. Export scope, chosen takes and
Blender project settings are not remembered. A choice the selected model does not
offer, such as **3ds Max Biped** for GEM-X, shows its default. **Export Character...**
remembers its format, mesh and face choices in the same way. Click **Defaults** to
restore the export options for the current window while keeping the export scope
and chosen takes. **Continue...** or **Save** remembers the restored preferences.
**Cancel** keeps the previously saved preferences.

BVH uses the same 52-bone hierarchy, metre units and Y up, including finger bones
and terminal tips. Import into Blender with **Scale 1 / Forward -Z / Up Y**.
The **3ds Max Biped** profile follows the PR #18 conversion: it uses Character
Studio names (for example, Spine becomes Chest and LeftArm becomes LeftShoulder)
and uniform **ZXY** rotation channels. All 52 joints, fingers, offsets, terminal
tips and keyed poses are retained, with no unit conversion or source-cache edits.
Changing Euler order can change interpolation between keys. Use Generic/Blender
when preserving the existing channel encoding is important. The optional leading
T-pose works with either profile and retains the first motion frame's root position.

In 3ds Max, create a Biped and load the file through **Motion > Motion Capture**.
See [Autodesk's BVH import steps](https://download.autodesk.com/global/docs/motionbuilder2014/en_us/files/Importing_Importing_.bvh_files_into_3ds_Max.htm).
This compatibility profile was checked numerically and imported in Blender;
3ds Max itself was not available for validation. Biped's own retargeting and limb
constraints may affect the result.

BVH cannot store FBX Pre/PostRotation or arbitrary rest-bone roll; the rest axes
can consequently look different. Use FBX when explicit rest transforms are needed.

**Export Character...** preserves the imported target character's own hierarchy
and original rest pose; it does not replace them with the 52-bone source rig.
Character FBX animation is stored on bones, with no armature-object keyframes.

In Blender use **Scale 1**, **Automatic Bone Orientation off**, **Use Pre/Post
Rotation on**, **Ignore Leaf Bones on** and **Animation Offset 1**. The file supplies
frame rate and axes. **Armature Data → Rest Position** shows the rest pose.
The first frame in **Pose Position** shows animation, which can differ from rest.
Use the character workflow above for supported humanoids, or retarget the source
FBX in your animation software.

### Preview video

Choose **File > Export 3D MP4...** with **Camera Preview** checked or
**Track Camera** active to render just the selected mannequin through the
tracked camera on a plain gray background. This omits the original image,
grid, floor, skeleton, contact markers, other actors, objects and interface.
The output uses the source dimensions rounded to even pixels up to 3840 x 2160,
the overlap of the timeline trim and selected take, and available source audio.

With both camera controls off, the same command saves the ordinary 3D view.
Enable **Floor Grid**, **Correction Floor** or **Lock** to include overlays
in that view. Navigation controls and frame counters are omitted.

Use **File > Export Preview...** to choose an MP4 save location. The timeline's
trimmed range is saved with the currently selected input camera on the left and
the actual 3D viewport on the right. The exported video uses unobscured source
frames even when **Pixelate** or **Hide video** is on. Arrange the viewport before exporting:
the current angle, framing, Follow Actor setting, visible people/characters and
viewport overlays are retained. No new AI inference or correction is run.

The output uses the timeline frame rate and source audio when available.
Both panels keep their aspect ratios; the current viewport capture and decoded
video preview determine detail, with the combined image bounded to 3840 × 2160.
Progress and Cancel are available during saving. Completion/cancellation restores
the original frame and view; an incomplete export does not replace an existing
destination.

<a name="fbx-and-streaming-floor-height"></a>

### FBX, BVH and streaming floor height

SMPL-based FBX, Generic and Biped BVH, and streaming reference rigs use the
rest body's lowest sole vertex to set the rig's floor. For a take corrected
with **Flat Ground** and **Auto Floor Height**, standalone FBX/BVH exports
and Blender/Unreal streaming place the estimated motion floor at world zero.
The same constant offset is used for all corrected actors sharing a scene
floor. This preserves vertical motion and contact timing. **Auto Floor Height**
off keeps the explicit manual floor height. The viewport and synchronized
portable Blender projects use the recorded scene coordinates.

For older takes, use **Prepare Preview** to rebuild the reference rig from
existing motion. The final character's foot shape and retarget settings can
still leave a small contact error.

### Portable Blender projects

For SMPL-based motion, choose **Blender project + video (.blend)** under
**File > Export...** and select a **Blender output** layout.

- **Separate Blender files** creates a portable folder for each selected person
  or take. Each folder contains a `.blend`, `video.mp4` and the export report.
- **One Blender file** puts all selected people and takes in one `.blend`
  scene, with their shared placement and relative start times. Each take is
  visible during its recorded interval. Camera markers switch the background
  video as playback moves between intervals. Identical clips share one
  exported video file. Keep the video files beside the `.blend`.

Each layout creates new folders and adds a number if a folder already exists.
Apply pending corrections or prepare a stale preview before exporting.

Open the `.blend` in Blender 4.5 or newer. **Numpad 0** enters the source-camera
view and **Space** plays. The skeleton is editable; its object has no animated
transform. The synchronized source video is a viewport camera background, not
a render background. Move the **whole folder**, keeping the video beside the
project. The app uses its existing Blender runtime to build the bundle; no
additional runtime or AI inference is needed.

**Export saved camera tracking** defaults on. FlowHMR/ExMR can use the saved
rotation and approximate movement estimate. **Camera movement scale** defaults
to the current display scale; 0 fixes the center. **Refine Camera Rotation**
starts with the corresponding sidebar setting and exports only validated
background corrections. Disabling tracking exports the first saved camera as a
fixed camera. These choices affect only the exported camera, never body motion.
Movement scale and reconstruction error can prevent exact video alignment; this
is not measured camera calibration. The export report records the choices.
An optional T-pose adds one animation frame and delays the video and camera
timeline to keep playback synchronized. In **One Blender file**, the option
adds one shared lead-in frame for the takes that start first.

### GEM-X SOMA Blender bundles

GEM-X FBX and BVH contain the shaped SOMA Native77 skeleton and its 30 fps
animation. Both formats offer **Place at origin**. FBX offers a choice of A- or
T-pose for the rest pose and optional leading frame. BVH uses the
**Generic / Blender** profile and the native rest pose for its optional leading frame.

The native bundle opens in the **SOMA Motion** scene with an editable 77-bone
reference rig and a separate baked mesh. **Input Video** is a synchronized
video scene. Keep the `.blend`, `surface.pc2` and `video.mp4` together. The
selected applied correction is included, and the rig's animation is keyed on
bones. Edits to the rig leave the baked surface as exported.

For character FBX or VMD, first retarget to a supported character. See the
[GEM-X guide](models/GEMX.md#reconstruct-and-export).

### MAMMA whole-scene Blender projects

When MAMMA is selected, the Blender format also shows **MAMMA whole scene: body
meshes and all cameras**. Enable it and use **Export scope** to choose which takes
to include. The file includes all saved calibrated cameras, synchronized video
panels, and a separate camera-view scene for each camera. It keeps the original
common timeline. The leading reference frame option is unavailable for this export.

Body surfaces are baked **PC2 mesh caches**, including the selected applied
correction. Reference armatures are separate editable skeletons; they are **not
deformation rigs** for the meshes. Keep the `.blend`, `videos/` and `meshes/`
together. Changing a reference skeleton does not deform its cached body.
The presentation floor/lights are aids, not reconstructed scene geometry.
Camera backgrounds are viewport references; the overview's video panels are
image-textured geometry. Each camera scene excludes those panels.

This mode needs the saved MAMMA inference/calibration, matching undistorted
working videos and current body-mesh/skeleton previews. Use Apply Correction or
Prepare Preview if requested; export does not rerun MAMMA. Nonzero distortion
or unsupported camera skew is rejected rather than silently exported incorrectly.
PC2 disk usage is about **120 KiB per frame per person** (10,475 vertices),
in addition to videos, skeleton animation and the Blender file. Copies and
mesh baking run outside the GUI with visible activity/progress and cancellation.

## UE5 Mannequin FBX

Use this source export profile with saved SMPL-based motion or GEM-X Native77
motion. RGB MoCap retargets the take to the stock UE5 Manny or Quinn rig,
including finger motion and leg reach calculated from the target lengths.
Horizontal ankle spacing scales with the target's leg length, within each
leg's reach. The export uses the bundled Blender runtime and works on a PC
without Unreal.

Both rig-only and skinned FBXs store the stock mannequin bind pose and keep
the take's frame rate and frame count. The A/T rest pose and leading frame
controls are available under **Generic / Blender**. Re-export any older
Manny or Quinn FBX that imported with an animation frame as its rest pose
or with incorrect foot spacing.

The bundled Simple meshes are derived from the Unreal Engine 5.7.4 Third Person
template. [Epic asset notice](../third_party/ue5_mannequin/NOTICE.md)

1. Open **File > Export...** and choose **FBX (.fbx)**. Set **FBX profile** to
   **UE5 Mannequin (Manny/Quinn)** and choose Manny or Quinn under
   **Target mannequin**. Select the take or takes to export.
2. Under **Root movement**, keep **Root Motion** to put horizontal travel on
   the root bone, scaled to the target's leg length from a local origin. Choose
   **In Place** to remove that travel. Both modes keep vertical motion and heading
   on the pelvis.
3. Leave **Include Mannequin Mesh** off to export the rig and animation for an
   existing Unreal mannequin. Enable it to include the selected skinned mesh in
   the same FBX. The mesh includes geometry, normals, UVs and skin weights.
   Assign materials in Unreal.

| Unreal project | Import settings |
| --- | --- |
| Existing stock mannequin | In the legacy importer, turn off **Import Mesh**, turn on **Import Animations**, and select **SK_Mannequin**. In Interchange, use **Import Only Animations** and select the same skeleton. |
| No mannequin assets | Export with **Include Mannequin Mesh**, then import as a **Skeletal Mesh** with **Import Animations** on and leave **Skeleton** empty. Unreal creates the mesh, skeleton and Animation Sequence together. |

When reusing the stock **SK_Mannequin**, use the same Manny or Quinn mesh for the
animation preview and **Asset Details > Animation > Retarget Source Asset**.
That sets the source proportions for the chosen target, including Quinn's
pelvis height. Use the Animation Sequence in Sequencer or an Animation
Blueprint. For gameplay root-motion extraction, also turn on **Enable Root
Motion** in the Animation Sequence. Project-specific corrective pose
processing and materials come from the Unreal project.

For a missing or invalid bundled reference or mesh error, close RGB MoCap and
run the normal [installation verification or repair](#installation-verification-and-repair).
For Unreal streaming setup, see [Unreal Live Link](UNREAL_LIVE_LINK.md).

## Track Camera in the 3D viewport

Check **Camera Preview** under the 3D viewport header to see a live corner view
of the visible 3D meshes through the tracked camera. Orbit the main view or
scrub the timeline while the inset follows the video. Click the inset to
enlarge it. Click **Track Camera** again to return to the previous view.
The checkbox is separate from the **Camera Preview** view selector entry,
which shows the source video and skeleton. The inset stays out of MP4 exports.

Open a reconstructed take and click **Track Camera** above the scene, or
choose it in the view selector. Play or scrub to see the mesh framed like the
source. Click again to return to the orbit view. **Camera** by itself displays
the camera wireframe in the orbit view.

For ExMR, this view estimates camera motion from the original paired world
and camera poses. It works with existing static-camera takes. The estimate can
include actor tracking errors, especially on cuts and cropped subjects.
**Low confidence** indicates sparse reliable body landmarks. For new moving
footage choose **Moving Camera / SimpleVO** before reconstruction. Standard
FlowHMR and GVHMR use their saved camera data, which may be fixed. The
tracked view leaves motion, correction, camera calibration and exports of
skeletons unchanged.

### Camera mannequin styles

Enable the **Camera Preview** checkbox or open **Track Camera**. Use the
list beside **Follow** to choose how the selected person appears in the
camera and its export.

- **Sport** is the default camera style. It adds an opaque, fitted athletic
  top and shorts to the selected person's original mesh. The outfit follows
  the same surface through every pose, including turns and close-ups. The
  face, hands, fingers, feet and body proportions keep the original animation.
- **Original** uses the usual mesh appearance. The live inset can also
  show other visible actors and characters in this mode.

Both styles use the active camera, cuts, lens and framing. Sport requires
the prepared original mesh. For standard FlowHMR it also needs the registered
SMPL-H neutral model. The selection applies to this session and leaves the
orbit view, video overlay, saved motion and FBX/BVH exports unchanged.

For a clean video of the figure, keep the inset or **Track Camera** active
and choose **File > Export 3D MP4...**. To place the original video beside
the figure, open **Track Camera** and use **File > Export Preview...**.

### Add cameras and edit cuts

With **Camera Preview** checked, move to a frame in the take. Drag to orbit,
middle-drag to pan and use the wheel to adjust the camera distance. Click
**+ Camera** to save this viewpoint and start a shot at the playhead. The
inset shows the saved angle fitted to the recording's aspect ratio. In
**Track Camera**, **+ Camera** takes a snapshot of the active camera at
that frame. Each shot starts with the saved position and angle. You can
animate individual shots with **Move…**. Follow and framing controls
still apply across the take.

Select a camera in the list to cut to it at the current frame. Select
**Video** to return to the estimated camera path. On the timeline, click
the **Camera** row to seek or right-click and choose **Cut to**. Each cut
lasts up to the next cut or the end of the take. The **…** menu includes
**Jump to edit** and **Remove cut**. Removing a cut extends the preceding
shot and keeps the camera available for reuse.

To rename or delete a camera, move to one of its shots and open **…**.
Deleting a camera switches all its shots to **Video**. To change the angle
everywhere it appears, keep the inset open, adjust the orbit view and choose
**Replace with orbit view**. These edits leave existing lens keys in place.

### Resize camera clips and animate a move

On the **Camera** row, drag a purple handle to change **IN** or **OUT**.
Drag the middle of a camera clip to move both edges together and keep its
duration. Adjacent shots grow or shrink to fill the space. Trimming the
first or last camera reveals **Video**. Release to save or press **Esc**
to cancel. Video trim, lens keys and framing keys stay at their original
frames. Zoom the timeline with the wheel for finer adjustments.

Click inside a shot and choose **Move…**, or right-click the shot and
select **Camera motion…**. Each shot has its own settings, even when you
reuse a camera.

- **Smooth in** eases from the previous shot's final position, angle and
  lens. Enter the number of intermediate motion frames. **Cut** switches
  instantly. The first shot has no incoming transition. Shortening a clip
  limits the transition so it reaches the new view by the last frame.
- **Orbit** turns the camera around the person's hips over the entire
  shot. Use **90°** for a quarter turn, **−90°** to reverse direction or
  **360°** for a full turn. Resizing the shot changes the speed.
- **Reset** followed by **OK** restores a hard cut and zero orbit.
  The shaded ramp shows the transition and the angle appears on the clip.

### Animate focal length

Choose a preset under **mm** or type a value from 1 to 1,000 with up to two
decimal places. Click **Set lens** to save a key at the displayed frame.
The focal length is a full-frame equivalent based on 36 mm along the longer
image edge, including portrait footage. It describes the virtual field of
view and does not identify the physical lens used to shoot the video.

Gold diamonds mark keys. Before the first key the camera uses its own lens.
After the last key it holds that setting until the next cut. The transition
on the destination key controls how the focal length changes from the previous
key in the same shot.

| Transition | Result |
| --- | --- |
| **Step** | Hold the previous lens until the destination frame. |
| **Linear** | Change focal length by the same amount each frame. |
| **Smooth** | Start and finish the zoom gradually. |

For a gradual zoom from the original view, choose **… > Key native lens**,
move forward, set a longer focal length, choose **Smooth** and click **Set lens**.
To return to the original lens, key the native lens again. Use **Remove lens
key** to delete a key. Cuts and lens keys use the take's motion frames, so
repeated video samples of the same motion frame share an edit.

### Follow a subject and key the framing

Use the controls below the 3D viewport with the inset or enlarged camera.

- **Camera smooth** starts at 65%. Release to apply. Increase it to smooth
  longer camera movements. Zero uses the raw camera estimate. Only the
  virtual camera is stabilized. Joint animation and video pixels are untouched.
- **Follow > Video / Keys** uses the active camera and saved framing keys.
  Choose **Head**, **Chest**, **Hips**, a hand or a foot to follow it for the
  whole take. Each new selection starts in **Pan only**. This mode moves the
  camera sideways and vertically. Lens keys and changes in subject depth
  still affect the apparent size of the subject.
- **X** and **Y** place the target in the frame, measured from the left and
  top. They start at the target's position when you select it. For dancing,
  try **Head** with **X 50%** and **Y 22%** to leave room for the body.
  **Center** places the target in the middle, also without zooming.
- **Follow ease** smooths the camera's response to the point independently.
  Zero follows the point exactly. Higher values allow some movement in frame.
  Select **Zoom** explicitly for a custom vertical span in centimeters.
  Larger values zoom out. Existing camera keys retain their original spans.
- **Pick** pauses playback. Click the mannequin in the 3D view or inset to
  follow the closest point on a body segment. Right-click to cancel. Choose
  **Custom** to return to the last picked point. **Video / Keys** restores
  the original framing and keys. These preferences are saved with the keys
  and used for the clean MP4.

To animate framing in **Track Camera**, select **Video / Keys**.
For a close-up, pause on a frame, choose a body part, set the vertical span
in centimeters and click **Set key**. A smaller span zooms in. Add another
key to hold or change focus. To animate from the original framing and back,
add **Auto** keys just before and after the close-up. Outside the keyed
range the automatic view is used. **Jump to key** seeks to an edit.
**Delete key** removes the current framing key. Cameras, cuts, moves, lenses,
framing keys and follow settings persist locally under
`config/camera_guides/` for the matching source, person, model and take timing.
If an older guide was shared by people with identical take times, each person
starts with those settings. New edits save separately for the selected person.

The video skeleton uses the saved source camera even when you reframe the
3D view. If a guide is unreadable, RGB MoCap keeps the camera available and
disables editing to protect the file. The status message identifies the file.
Back it up before repairing it or moving it out of the guides folder.

For a clean mannequin render, use **File > Export 3D MP4...**.
**File > Export Preview...** pairs the viewport with the original video.

## Saved cameras and Camera Preview

For reconstructed offline motion, **Overlays** above the left video preview also
shows the reconstructed skeleton projected through the selected saved camera.
It defaults on and is independent of the right viewport's **Bone Overlay** and
**Camera** switches. MAMMA projects all visible people into the selected camera
thumbnail. No new reconstruction or Camera Preview selection is needed to enable it.

For a separate alignment view, choose **Camera Preview** in the 3D viewport's
view selector. It shows the current source video with the displayed source
skeleton projected through the saved camera. **Bone Overlay** controls the bones.
Playback and seeking share the existing decoded video frame; no second video
is decoded. For MAMMA, select a camera thumbnail to inspect that view. Middle-drag
and wheel pan/zoom the preview; **Frame All** restores its image framing. Choosing
a normal view returns to the 3D scene.

Enable **Camera** below the 3D viewport to show saved cameras as wire frustums
with an image-top triangle. This switch defaults off and affects display only.
It does not recalibrate cameras, alter motion/correction or reframe the 3D view.
Camera motion follows the source timeline; available displacement paths are
bounded display samples. Saved cameras can be outside the current 3D framing;
zoom out or orbit to inspect them.

- MAMMA displays all saved fixed camera calibrations in the fitted shared world.
- PromptHMR Moving Camera displays its saved native DroidCalib/Metric3D rotation
  and translation. That same estimated trajectory drives source-video overlays,
  Camera Preview and Blender camera animation. Fixed Camera retains one camera.
- FlowHMR displays saved rotation and the estimated VGGT displacement path.
  Its displacement has no measured metric scale, so the path is approximate.
- ExMR in Moving Camera mode can estimate camera displacement from the original
  paired world/camera root positions. This includes inference error and is not a
  measured camera trajectory. Static Camera mode retains a fixed position.
- When **Camera** is enabled in the ordinary 3D view, **Motion x** controls the
  estimated movement display: 1 uses the estimate, 0 keeps the camera center fixed.
  The default is 1 for FlowHMR/ExMR estimates. PromptHMR uses its native trajectory
  without this display-scale adjustment. This affects camera gizmos and their path only; source video
  overlays keep the calibrated projection and exports/motion remain unchanged.
  ExMR movement requires a reference take covering the complete video; otherwise
  the app shows rotation only with a notice.
- Other offline results display their committed reference camera when available;
  this does not imply a complete moving-camera reconstruction.

FlowHMR and ExMR offer **Refine Camera Rotation** below their camera setting.
It defaults off. When enabled, the app optionally post-processes saved moving-camera
rotation using background features, following PR #18. It excludes known actor boxes,
validates against held-out matches, accepts corrections up to 2 degrees, and
interpolates corrections between sampled frames. Rejected samples retain the
original rotation. This can help small camera errors but may do nothing when
background texture/matching is poor or camera motion is large. Static-camera
results are skipped.

The operation runs on the CPU when saved cameras are needed for an enabled video
overlay, Camera Preview or camera gizmo. Progress and elapsed time are visible;
the accepted count and processing time appear in Console/CMD. Disabling the option
restores the original saved camera immediately through the background loader.
Validated results are reused within the session while input stamps remain current.
The checkbox is kept in workspace view settings when the workspace is saved.
No extra models, packages or runtime installation are required.

Refinement affects the video bone overlay, Camera Preview and viewport camera
orientation. For a portable Blender project, enable **Export saved camera
tracking** and **Refine Camera Rotation** in the export dialog to include the
refined orientation. Camera centers, the saved camera track, source poses,
contact correction and FBX/BVH animation retain their original values. With the option
off, FlowHMR retains its saved VGGT tracking and ExMR its saved SimpleVO
tracking without this additional operation. Failures keep the original camera
and display a notice.

### Adjust the camera and motion together

For a reconstructed **ExMR**, **GVHMR** or **FlowHMR** take or shared scene, choose **Adjust Camera**
under **Camera** (**Camera / Sampling** for FlowHMR). Drag the arrows to move the first camera along a world axis or
drag a colored ring to rotate it. The motion follows the camera against the
fixed world grid. This is useful for correcting a consistent tilt or height error.

![FlowHMR camera adjustment mode with axis arrows, rotation rings, and Apply, Cancel, and Reset controls](images/manual-camera-adjustment.png)

*In this FlowHMR example, the arrows move Camera 1 along the world axes and the rings rotate it.*

- **Apply** saves the placement for the take or shared scene and updates the
  motion preview from the existing reconstruction. For a scene created with
  **Find person**, one adjustment moves the camera and every reconstructed take
  together, including people currently hidden in the viewport. In-app retargets, Blender and Unreal live
  streams, and new exports use the applied placement. If Motion Correction is
  enabled, the app recomputes contacts in the adjusted world with the current
  floor and contact settings and
  [updates linked characters](#retargeting-after-a-shared-camera-adjustment).
- **Cancel** discards the edit.
- **Reset** previews the original estimated camera and motion. Click **Apply**
  to make that reset persistent.

The edit applies the same rotation and translation at every frame. A portable
Blender export with saved camera tracking includes the adjusted camera and motion
in the same scene. For an older project with missing or stale preview data, run
**Prepare Preview** to rebuild it from the saved reconstruction. Local pose errors and errors that vary with the camera trajectory
can still be visible.

The preview uses the saved calibration (or its optional display-only background
rotation refinement), without fitting cameras to corrected bodies. Correction can intentionally move bones away from the video. Inference,
calibration and body-fit errors remain visible. Calibrations with lens distortion
currently use a pinhole overlay and show a limitation warning. Missing/stale
camera data shows a notice; prepare the selected preview instead of substituting
another result.

## Development and license

See [Build from source](BUILD.md) for environment setup, editing and release builds.
Original RGB MoCap code/documentation uses the [MIT License](../LICENSE).
Third-party code, derived modifications, weights and body data keep their own
terms; see [Third-party notices](../THIRD_PARTY_NOTICES.md).

## Real-time tracking

Install [RGB MoCap Live](https://github.com/toyxyz/rgbmocap_live) separately for
PEAR real-time tracking from webcams or video. To update an existing RGB MoCap
installation, close the app and run `update.cmd` in the same folder. Setup keeps
your projects, model files and former PEAR assets in place. If your saved startup
model was PEAR, RGB MoCap opens with ExMR.

The **Stream** tab still sends saved motion to
[Blender](#stream-bones-to-blender) or [Unreal Live Link](#stream-bones-to-unreal-live-link).
MAMMA automatic calibration uses GeoCalib. If setup reused the legacy alignment
overlay, keep `runtime_pear/` and
`models/pear/geocalib-pinhole.tar` for that calibration path.

## International filenames

Video, project, character and export paths support Unicode filenames, including
Japanese, Korean, Chinese, Cyrillic and Western European accents. The Windows
launchers and Python workers use explicit UTF-8, and image file I/O avoids
OpenCV's Windows filename code-page limitation. The interface remains English.

If a text-encoding error occurs, record the complete error and the operation
that triggered it. Updating code is preferable to renaming all files or changing
the Windows system language. VMD retains its format-defined CP932 name fields;
this restriction is separate from the filename used to save it.
