# Fixed-camera GVHMR lens and posture prototype

For the historical prototype's operating instructions, see the [English user guide](USER_GUIDE.en.md) or the [中文使用教程](USER_GUIDE.zh-CN.md). These guides assume an already integrated local prototype.

Thank you for RGB MoCap. We use monocular capture to create animations for free camera movement in Blender. In a fixed-camera dance test, the reconstructed character looked close to the source view but appeared to lean backwards when inspected from the side. This motivated an experiment with explicit camera calibration before reconstruction and a separate posture preview.

This directory preserves the experimental source from our local Mac 1.0.0 standalone build for discussion. It is isolated from the application and intentionally does not change any production behavior on the current branch. The original integration patch is included for reviewing how the prototype was connected to the older application. It does not apply cleanly to current upstream.

## What we tried

1. Estimated center of mass and inspected its vertical projection relative to near-ground feet. At frame 70 it was approximately 5.7 cm behind the support interval. A small spine/pelvis adjustment moved this to 3.7 cm behind.
2. Tested coordinated whole-body adjustments on frames 40–99 with fixed foot positions. The count of frames behind the support interval fell from 55 to zero in that trial. In a separate MuJoCo experiment, withdrawing root assistance while retaining joint drives for 0.4 s produced a posterior pelvis deviation of about 9.7 cm for the small adjustment and about 2.2 cm for the coordinated adjustment. These were model-dependent simulations. The coordinated version also appeared hunched.
3. Returned to initial GVHMR reconstruction. We hypothesized that the fixed camera was tilted upwards and tested an additional 8 degrees of pitch. At frame 166 the estimated pelvis-to-shoulder backward tilt decreased from 13.7 to 5.9 degrees. Estimated left/right foot height difference increased from 1.8 to 2.3 cm in that preview.
4. Separated head/neck and upper-back refinement from camera orientation. At frame 40, the estimated anterior offset of the head relative to the shoulder midpoint decreased from 5.2 to 1.2 cm at an illustrative 80% strength. At frame 70, an existing upward head pose was essentially unchanged.

The final local Lens prototype uses steps 3–4. Its tested 781-frame, 30 fps BVH export used a hypothesized total pitch of +13 degrees, zero roll and 80% posture strength, without foot locks, height preservation or simultaneous dynamics correction.

## Implementation

- `mocap/lens_geometry.py`: pinhole model with user-supplied focal length and principal point, pitch/roll and horizon geometry; global root transformation that preserves the camera-space pose. Camera axes are right/down/forward and world up is +Y. The horizon satisfies l = K^(-T) n, with n the world up vector expressed in camera coordinates. Intrinsics participate in inference; a manual orientation is applied to the reconstructed global motion before subsequent refinement.
- `mocap/lens_ui.py`: fixed-camera confirmation dialog; allows automatic orientation or explicit calibration from known horizon information or camera parameters. The floor/background seam is not a reliable horizon.
- `mocap/pitch.py`, `pitch_ui.py`, `pitch_render.cpp`: separate side-view exploration of an initial take and corrected BVH export. Optionally preserves the minimum foot height by translation.
- `mocap/neck_pass.py`: adjustable head/neck and upper-back pose trial, independent of lens orientation.
- `integration.patch`: historical changes to app entry point, workspace controls, worker fingerprint, tracking and GVHMR inference. Some hunks are incompatible with the current repository. The demo-specific launcher and plist are omitted.
- `tests/lens_check.py`, `tests/lens_cpu.py`: original local, asset-dependent validation scripts. They require a compatible original runtime and GVHMR project; P points to the local project and W to a temporary working directory. Neither project assets nor weights are distributed here.
- `tests/test_lens_geometry.py`: independent synthetic geometry tests; run with Python, NumPy and SciPy from this directory using `python -m unittest discover -s tests -p 'test_*.py'`.

## Integration proposal

Current upstream already has a shared **Adjust Camera** feature for ExMR, GVHMR and FlowHMR. We propose discussing whether its camera-placement mechanism can be reused for the manual pitch/roll confirmation and how to expose calibrated focal length and principal point before GVHMR inference. Keep the original take, camera reference, contact correction and downstream exports coherent. The prototype's posture slider should remain independent and optional.

The original desktop prototype was tested locally on Apple Silicon. The current branch has not been tested end-to-end with these experimental files. The supplied two asset-dependent scripts are historical; the synthetic checks only validate the camera geometry.

## Limits

The source footage did not have measured camera parameters or synchronized side-view ground truth. The 13-degree setting is a trial assumption, and the numbers above are estimates from the reconstructed model, not ground-truth human measurements. The approach assumes a stationary camera with fixed intrinsics and no substantial uncorrected lens distortion. It cannot resolve all monocular depth ambiguities. Dynamic poses may intentionally lean beyond a support interval. Posture editing can change intended motion and should remain opt-in. A useful next validation would reconstruct from one calibrated camera and compare against a second synchronized view.

Only original source and documentation are included. No restricted model weights, registered body models, footage, user projects, generated animations, installed runtimes or credentials are included. Original RGB MoCap licensing is retained.

References: [GVHMR](https://zju3dv.github.io/gvhmr/) and [OpenCV camera model](https://docs.opencv.org/4.x/d9/d0c/group__calib3d.html).
