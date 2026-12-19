# RGB MoCap Lens — user guide

[中文版](USER_GUIDE.zh-CN.md) · [Technical notes and experiment results](README.md)

> **Scope:** This guide documents the historical fixed-camera, single-person GVHMR Lens prototype tested on an Apple Silicon Mac. This contribution is isolated experimental source, not a ready-to-install official release. Current upstream macOS already has Adjust Camera; the historical [integration.patch](integration.patch) does not apply cleanly to it. The instructions below assume the older local application with the prototype integrated. Checking out this contribution alone will not add the controls.

## 1. Quick start

1. Launch the installed application with the Lens prototype integrated, or its historical demonstration launcher if already available locally.
2. Choose **File → Open Project...** to load a reconstructed single-person GVHMR project, or **File → Open Video...** to import a fixed-camera clip.
3. Select GVHMR and wait for the project and video to load.
4. If initial reconstruction already exists, you can explore orientation and posture without running AI inference for every angle change. For a new clip, confirm the camera and then reconstruct it.

The two new controls are in the File menu and below Prepare Preview in the processing section:

| Location | Original UI label and English meaning | Purpose |
|---|---|---|
| File menu or below Prepare Preview | **01 镜头确认…** (Lens confirmation) | Confirm intrinsics, camera pitch and horizon roll |
| Same location, below lens confirmation | **02 视角与体态…** (View and posture) | Orthographic side comparisons, posture refinement and independent BVH export |

The prototype also binds Ctrl+Shift+L and Ctrl+Shift+J respectively; see the actual shortcut display in the macOS menu.

## 2. Confirm the camera

Open **01 镜头确认**. The slider below the video selects a reference frame. A blue cross marks the principal point; an orange line in manual mode indicates the assumed horizon.

| Parameter (original UI) | Example for 1080×1920 footage | Meaning |
|---|---:|---|
| Focal length — 焦距 f | Default ≈ 2202.91 px | Pinhole focal length in pixels; default is the image diagonal |
| Principal point — 主点 X | 540 px | Horizontal principal-point coordinate; image center by default |
| Principal point — 主点 Y | 960 px | Vertical principal-point coordinate; image center by default |
| Total pitch — 总仰角 ↑ 正 | +13° | Positive for an upward-facing camera; negative for downward |
| Horizon roll — 地平线倾角 ↘ 正 | 0° | Compensates sideways tilt of the image horizon |
| Estimate orientation — 方向由模型估计 | Unchecked for this trial | Checked uses the model's estimated orientation; unchecked allows manual angles |

Click **确认镜头** (Confirm lens), then open **02 视角与体态**. The historical demonstration launcher uses **确认并看侧面** (Confirm and view the side) to open the next dialog directly.

- **13° is a trial assumption, not a measured angle or a universal dance setting.** The original model estimated about +5° in this example, so the adjustment is approximately an additional +8°.
- A known true horizon can help estimate camera pitch. The seam between the wall and floor is generally not the horizon. Keep automatic estimation if reliable reference information is unavailable.
- Changing focal length or the principal point changes camera intrinsics and requires Reconstruct 3D again. Orientation changes can first be explored in the second dialog with existing reconstruction.
- The implementation uses a pinhole model and does not estimate lens distortion. The camera and its intrinsics should remain essentially stationary throughout the clip.

## 3. View and posture

The dialog shows three panes: original video (原视频), original side (原始侧面), and compensated side (补偿后). The latter two are orthographic side views with an estimated pelvis-to-shoulder-midpoint lean angle and the foot-height difference.

### A. Inspect global backward lean

1. Uncheck **头颈与上背调整** (Head/neck and upper-back refinement).
2. Set **额外微调** (Additional fine adjustment) to 0° to use the confirmed total pitch from step 2.
3. Select frame 166 in the frame-number box (about 5.5 seconds at 30 fps in this example).
4. Compare the middle and right figures. Try small additional shifts such as ±0.5° or ±2°.

The local test used a fixed-camera dance clip of 781 frames at 30 fps (26.03 seconds). These estimates come from the same initial reconstruction with hypothesized total pitch +13°, horizon roll 0°, and the local posture refinement disabled:

| Frame | Original backward trunk lean | After orientation adjustment |
|---|---:|---:|
| 40 | 9.2° | 1.5° |
| 166 | 13.7° | 5.9° |

These numbers document a reproducible observation. They are not measurements of the real performer and do not establish improved 3D accuracy.

### B. Inspect head, neck and upper back

1. Select frame 40.
2. Check **头颈与上背调整** and increase strength gradually from 0% to 30%, 50% or 80%.
3. Examine the head, neck, shoulders and upper back, preserving the performer's actual nods, upward gaze and dance poses.
4. Play the full motion at half or quarter speed, then check its side view and feet.

In the historical frame-40 local trial, 80% strength reduced the reconstructed anterior head offset relative to the shoulder midpoint from about 5.2 cm to 1.2 cm. The strength setting has no clinical or biomechanical interpretation. Its effect on shoulder positions can also change the displayed trunk lean slightly.

### C. Controls

| Original control | Meaning and use |
|---|---|
| 播放 / 上一帧 / 下一帧 / frame number | Play, step backward/forward, or select a frame |
| 原速 / 半速 / 1/4 倍速 | Original, half, or quarter playback speed |
| 额外微调 −15° to +15° | Additional rotation relative to confirmed pitch; 微调归零 resets it to zero |
| −2°, +2° buttons | Set the additional adjustment to the indicated value |
| 头颈与上背调整 | Toggle local posture refinement |
| Strength 0–100% | Amount of local posture refinement |
| 保留最低脚底高度 | Preserve the original lowest foot height each frame by vertical translation; not full foot locking or contact dynamics |
| 另存校正 BVH | Export the current adjustment over the full clip to a new BVH file |

Do not force every pose to be upright. Genuine motion can include forward lean, backward lean and lifted feet. Compare the video and side previews over time.

## 4. Export to Blender

1. In **02 视角与体态**, click **另存校正 BVH** (Save adjusted BVH as) when satisfied.
2. Choose a new filename such as `Dance-Lens13-Neck50.bvh`, then wait for all frames to be exported. This panel leaves the original project intact.
3. In Blender, use File → Import → Motion Capture (.bvh). If unavailable, check the BVH importer for the Blender version being used.
4. This prototype's BVH is metric and Y-up. Start with Scale 1 and verify the BVH source axes against Blender's Z-up ground. Set the timeline frame rate to that of the source (30 fps in this example) and inspect front, side and back views.
5. BVH contains an armature and motion. A visible character mesh requires binding or retargeting to a character. Create and move a Blender camera around the character to render reference animations from different views.

**Important:** The main application's regular export does not automatically include the independent side-view dialog's adjustments. Export from that dialog to preserve them. It uses initial GVHMR reconstruction and does not combine HTD, HandFlow, full contact correction or dynamics into this output. The historical 781-frame BVH test used +13° total pitch, 0° horizon roll and 80% posture strength, without foot locking or height preservation.

## 5. Process a new clip

1. Choose single-person footage recorded with a fixed camera, with the whole body visible and limited occlusion.
2. Select GVHMR, import the clip, and open lens confirmation.
3. Use measured intrinsics and orientation if available, or retain the default intrinsics and automatic orientation estimate.
4. Run Reconstruct 3D, then wait for the initial reconstruction and its preview.
5. Open **02 视角与体态**. Inspect global lean first, then local posture separately.
6. Play all frames and check foot sliding, intersections, arm and head motion. Save a new BVH.

## 6. How does this relate to upstream Adjust Camera?

| Feature | macos_support (reference revision dated 2026-12-10) | Historical Lens prototype |
|---|---|---|
| 3D placement | Rotate and translate the camera and character together after reconstruction | Confirm camera parameters before inference and explore orientation afterwards |
| Intrinsics | Adjust Camera placement does not re-estimate intrinsics | Editable focal length and principal point; changes require reconstruction |
| Local joints | Rigid camera placement preserves local joint poses | Optional head/neck and upper-back refinement |
| Contacts | Recompute contacts after applying the placement | Optional lowest-foot-height preservation in the independent dialog; no complete contact integration |
| Scope | Several supported models and shared scenes | Fixed-camera, single-person initial GVHMR reconstruction |

The approaches can complement each other. See the [README](README.md) for integration considerations and experiment limitations.

## 7. Troubleshooting

| Issue | What to check |
|---|---|
| Both controls are missing | Confirm that the historical Lens prototype has been integrated. The contribution under `contrib/` alone does not change the upstream UI. |
| The second dialog will not open | Wait for loading and background work. Check that the initial GVHMR reconstruction and its current preview exist. |
| The dialog asks to reconstruct again | Focal length or principal point may have changed. Run Reconstruct 3D. |
| The body still leans after correction | Check camera orientation, other frames, and the performer's true pose. A rigid rotation cannot resolve every monocular depth ambiguity. |
| Feet float or slide | Try lowest-foot-height preservation, bearing in mind that it does not solve contact or support forces. |
| Motion is unchanged in Blender | Verify that the new BVH came from **另存校正 BVH** in the adjustment dialog. |
| Adjust again after reopening | Confirm the camera and posture values again. The independent dialog does not automatically overwrite the original project with adjusted settings or motion. |

## 8. Pre-export checklist

- [ ] Confirm fixed camera, one person, and initial GVHMR reconstruction.
- [ ] Record focal length, principal point, total pitch, roll, additional adjustment, posture strength and foot-height option.
- [ ] Compare at least three keyframes and the full clip; avoid overcorrecting intended motion.
- [ ] Inspect foot contact and shoulder, elbow, wrist and head motion.
- [ ] Save a separate BVH; verify frame rate and skeleton axes.
- [ ] Inspect rotating-camera views in Blender.

This guide documents historical local implementation and testing. No third-party footage, model weights, body assets, projects, runtime binaries or generated motions are distributed. End-to-end integration with current upstream, measured camera calibration and synchronized side-view ground-truth validation remain outstanding.
