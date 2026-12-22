# Third-party notices

Original RGB MoCap code and documentation use the root [MIT License](LICENSE).
That grant does not relicense third-party code, upstream-derived modifications,
model weights or body data. This is a short guide to the major components;
retained license files and provider agreements contain the full terms.

## AI tools and models

ViDiHand2 setup fetches the [pinned upstream source](https://github.com/NTUYWANG103/ViDiHand/tree/23cf80c292f2fb2db20caa1dee96516a63ee30a7).
Model Manager obtains the [pinned checkpoints](https://huggingface.co/WANG-XIXI/ViDiHand/tree/5117c7a34939cd6a2af0da12859237a38ede4276/vidihand_v2)
separately. Confirm source and checkpoint permissions with the provider for your
intended use. MANO and the optional VGGT-Omega camera checkpoint retain their
own terms. [ViDiHand2 setup](docs/FIRST_PERSON_ARMS.md) · [Research citation](docs/CITATIONS.md#vidihand2)

Optional RIFE frame interpolation uses an inference-only adaptation of the
[ComfyUI-Frame-Interpolation RIFE network](https://github.com/Fannovel16/ComfyUI-Frame-Interpolation/tree/26545cc2dd95bc3d27f056016300673bdeee78f5/vfi_models/rife).
The [upstream MIT license](third_party/RIFE/LICENSE) is retained. Model Manager
downloads the pinned RIFE 4.9 weights separately and verifies their SHA-256.

PromptHMR's optional moving-camera support downloads [DroidCalib](https://github.com/boschresearch/DroidCalib)
(AGPL-3.0), [LieTorch](https://github.com/princeton-vl/lietorch) (BSD-3-Clause),
Eigen and torch-scatter with their provider licenses into the local support
build. [Metric3D](https://github.com/YvanYin/Metric3D) source/weights retain their
provider terms. Compatibility adapters do not relicense those sources or remove
AGPL obligations. Neither camera weights nor compiled extensions are checked into
this repository. See the [PromptHMR camera guide](docs/models/PROMPTHMR.md#moving-camera-setup-and-behavior).

PromptHMR's experimental FastCam option retrieves verified optimizer files from
[WorldHMR-FastCam](https://github.com/chien90190/worldhmr-fastcam) under its
[research license](https://github.com/chien90190/worldhmr-fastcam/blob/9a51161def35034bd31e27e9e78105bdab0e3ff2/LICENSE).
The optional setup downloads verified source files directly from upstream after
the user reviews and accepts the license. RGB MoCap includes the integration adapter.
See the [FastCam setup guide](docs/models/PROMPTHMR.md#optional-fastcam-world-correction).


Character import, baking and portable scene export use a separate, unmodified Blender 4.5 LTS runtime
(GPL; bundled license and source information in `runtime_character`). The scoped
FBX sampler in `mocap/retarget/selective_fbx.py` retains Blender's GPL terms.
The VRM add-on, mmd_tools and OpenCC retain their own notices under
`third_party/character_import` (VRM_LICENSE.txt, VRM_MIT.txt, VRM_NOTICE.txt,
MMD_LICENSE.txt, OPENCC_LICENSE.txt). User-imported character files and textures stay in the user's workspace.

The UE5 Mannequin FBX profile includes Manny and Quinn mesh and reference rig
data derived from Epic Games' installed Unreal Engine 5.7.4 Third Person
template. The [Epic asset notice](third_party/ue5_mannequin/NOTICE.md) records
their source, conversion and applicable Unreal Engine EULA. RGB MoCap uses
Unreal® Engine template assets. Unreal® is a trademark or registered trademark
of Epic Games, Inc. in the United States of America and elsewhere.
Unreal® Engine, Copyright 1998 – 2026, Epic Games, Inc. All rights reserved.

| Component | License / essential conditions |
| --- | --- |
| [MediaPipe](https://github.com/google-ai-edge/mediapipe) | Optional CPU face capture. The app downloads hash-pinned Python wheels, the [Face Landmarker model bundle](https://developers.google.com/edge/mediapipe/solutions/vision/face_landmarker) and canonical face geometry on first use. [MediaPipe license](https://github.com/google-ai-edge/mediapipe/blob/v0.10.32/LICENSE), [Face Blendshape model card](https://storage.googleapis.com/mediapipe-assets/Model%20Card%20Blendshape%20V2.pdf). |
| [Google GNM Head](https://github.com/google/gnm) | Optional face reader (Windows). The app downloads the [GLR landmark model](https://huggingface.co/google/glr-v4) and the [GMR regressor](https://huggingface.co/google/gmr-v4) in Model Manager, and on first use hash-pinned [LiteRT](https://github.com/google-ai-edge/LiteRT) wheels. All are Apache-2.0. `mocap/gnm_to_arkit.npz` and `mocap/face_gnm.npz` are small tables made from GNM's head mesh. Two libraries of Microsoft's [DirectX Shader Compiler](https://github.com/microsoft/DirectXShaderCompiler) come from its own release, under the [LLVM and MIT licenses](https://github.com/microsoft/DirectXShaderCompiler/blob/main/LICENSE.TXT) and Microsoft's terms for `dxil.dll`. |
| [GVHMR](https://github.com/zju3dv/GVHMR) | Educational, research and nonprofit use only; derived changes must be open-source and noncommercial. [License](third_party/GVHMR/LICENSE). |
| [ExMR](https://github.com/twehrbein/ExMR) / [FootMR](https://github.com/twehrbein/FootMR) | GVHMR-derived educational, research and nonprofit terms. [ExMR license](third_party/ExMR/LICENSE), [FootMR license](third_party/FootMR/LICENSE). |
| [FlowHMR](https://github.com/flowhmr/flowhmr) | Apache-2.0 source. [License](third_party/FlowHMR/LICENSE). The [checkpoint terms](https://huggingface.co/fafsaf1/flowhmr-0.46B#license) restrict pretrained weight use to non-commercial educational, research and nonprofit purposes and allow commercial use of generated motion. Supporting models have separate terms below. |
| [NVIDIA GEM-X](https://github.com/NVlabs/GEM-X) (optional Windows runtime) | The downloaded [source](https://github.com/NVlabs/GEM-X/blob/4aef1452e5df171deff4f293c08e643eb450981e/LICENSE) defaults to Apache-2.0. Its [attributions](https://github.com/NVlabs/GEM-X/blob/4aef1452e5df171deff4f293c08e643eb450981e/ATTRIBUTIONS.md) identify OpenMDW 1.1, SAM License and other file-level terms. NVIDIA identifies the associated model as governed by the NVIDIA Open Model License in its [model card](https://huggingface.co/nvidia/GEM-X). |
| [NVIDIA SOMA-X](https://github.com/NVlabs/SOMA-X) / [OpenMMLab RTMPose detector archive](https://github.com/open-mmlab/mmpose/tree/main/projects/rtmpose) | FlowHMR's experimental SOMA-X option uses the neutral shape and template rig. GEM-X uses the native SOMA identity, [SOMA-X assets](https://huggingface.co/nvidia/SOMA-X) (Apache-2.0) and the [py-soma-x 0.3.3 wheel](https://pypi.org/project/py-soma-x/0.3.3/). The HumanArt YOLOX ONNX checkpoint is downloaded separately under its provider's applicable terms. See [GEM-X setup and assets](docs/models/GEMX.md#sources-and-terms). |
| [PromptHMR](https://github.com/yufu-wang/PromptHMR) (optional single-video runtime) | [Non-commercial scientific research license](https://github.com/yufu-wang/PromptHMR/blob/main/LICENSE). Restricted source is downloaded into the user's separate runtime, not bundled in this repository. Weights, SMPL data and supporting checkpoints retain their own terms. SAM2/Detectron2/ViTPose and runtime dependencies retain their notices. See [setup and use](docs/models/PROMPTHMR.md). |
| [HTD-Refine](https://github.com/ant-research/HTD-Refine) | AGPL-3.0-only. [License](third_party/HTD-Refine/LICENSE). PVA-Net/checkpoints retain their applicable model terms. |
| [HandFlow](https://github.com/mxxu00/HandFlow) / [HaMeR](https://github.com/geopavlakos/hamer) | MIT source, with retained notices for upstream-derived parts. [HandFlow license](third_party/HandFlow/LICENSE), [HaMeR license](third_party/HaMeR/LICENSE.md). Weights and WiLoR detector files retain provider terms. |
| [Sapiens2](https://github.com/facebookresearch/sapiens2) | Sapiens2 License covers its software and models. [License](third_party/ExMR/third_party/sapiens2/LICENSE.md). |
| [SAM 3D Body](https://github.com/facebookresearch/sam-3d-body) / MHR assets | SAM source uses the [SAM License](third_party/FlowHMR/third_party/sam-3d-body/LICENSE). Feature weights and MHR geometry retain provider terms; obtain access and import supported assets locally. |
| [SAM 3.1](https://github.com/facebookresearch/sam3) (optional person tracking) | [Meta SAM terms](https://github.com/facebookresearch/sam3/blob/f1647e8d0c1d280991f4d1b7d974c2704537fe66/LICENSE). Setup downloads the pinned source separately. Model Manager downloads the [public Comfy-Org FP16 checkpoint](https://huggingface.co/Comfy-Org/sam3.1/blob/5febd4769e8802cdfdb75e1f733abd8c68434a85/checkpoints/sam3.1_multiplex_fp16.safetensors). |
| [MoSE3](https://github.com/mose3-tracker/MoSE3) (experimental object tracking) | `Setup_MoSE3.cmd` fetches the pinned [BSD-3-Clause source](https://github.com/mose3-tracker/MoSE3/blob/bfd2ab3dbda6b2808473855567137d37cd6413d4/LICENSE) and retains upstream license notices. Model Manager obtains the optional [CC BY-NC 4.0 weights](https://huggingface.co/mose3-tracker/MoSE3). |
| [DINOv3](https://github.com/facebookresearch/dinov3) | Separate [DINOv3 License](third_party/FlowHMR/third_party/dinov3/LICENSE.md) for its code/models. |
| [Fast SAM 3D Body](https://github.com/yangtiming/Fast-SAM-3D-Body) | Fork contributions: [MIT](third_party/FlowHMR/third_party/fast-sam-3d-body/LICENSE); upstream-derived code: [SAM License](third_party/FlowHMR/third_party/fast-sam-3d-body/SAM_LICENSE). Uses the same separately licensed model assets. |
| [MAMMA](https://mamma.is.tue.mpg.de/) (optional multi-view runtime) | Registered noncommercial/restricted-use software and weights, with separate locked-head SMPL-X body-data terms. Obtain the code and assets directly under the provider agreement; neither is bundled in this repository. The original app connector does not relicense them. Restricted MAMMA and pytorch_sdf source/native modules are fetched and built on the user's PC, not bundled. SAM 2 uses Apache-2.0; its weights and OpenCLIP weights retain their provider terms. See [MAMMA setup](docs/MAMMA.md). |
| [VGGT-1B-Commercial](https://huggingface.co/facebook/VGGT-1B-Commercial) | Optional FlowHMR camera checkpoint. Access requires approval. Follow the [Meta license and use restrictions](https://huggingface.co/facebook/VGGT-1B-Commercial/blob/main/LICENSE). |
| [VGGT-Omega](https://huggingface.co/facebook/VGGT-Omega) | [FAIR Noncommercial Research License](third_party/FlowHMR/third_party/vggt-omega/LICENSE). Official checkpoint requires provider access and local import. |
| [SMPL / SMPL-X](https://smpl-x.is.tue.mpg.de/modellicense.html), [SMPL-H / MANO](https://mano.is.tue.mpg.de/license.html) | Registered body/hand models and model-derived data retain their provider restrictions. The installed smplx software has separate noncommercial Model & Software terms. Obtain the required files under your own agreement; registration does not authorize public redistribution. |
| [Kimodo MotionCorrection](https://github.com/nv-tlabs/kimodo) | [Apache-2.0](third_party/KimodoMotionCorrection/LICENSE). The correction backend is used; Kimodo motion generation is not included. |
| [Ultralytics YOLO](https://www.ultralytics.com/license) | AGPL-3.0, including pretrained models by default, or a separate applicable provider agreement. |
| [HMR2](https://github.com/shubham-goel/4D-Humans), [ViTPose](https://github.com/ViTAE-Transformer/ViTPose), [OSNet](https://github.com/KaiyangZhou/deep-person-reid) | MIT, Apache-2.0 and MIT source respectively, subject to retained component notices. [OSNet license](third_party/OSNet/LICENSE). Checkpoint conditions remain separate. |

## GUI and video runtime

| Component | License / essential conditions |
| --- | --- |
| [Qt for Python / PySide6](https://doc.qt.io/qtforpython-6/licenses.html) | LGPLv3/GPLv3/commercial routes as applicable to the included components. Retain notices and satisfy the applicable replacement/relinking requirements. |
| [FFmpeg](https://ffmpeg.org/legal.html) / [PyAV](https://github.com/PyAV-Org/PyAV) | PyAV's wrapper is BSD. This build's FFmpeg executables and PyAV FFmpeg libraries identify as GPLv3+; applicable source and redistribution obligations remain. |

Other runtime packages retain their included licenses. Supporting notices include
[PyTorch3D transforms (BSD)](native_compat/LICENSE),
[Noto Sans KR (SIL OFL)](assets/fonts/OFL.txt), and
[Eigen / pybind11 notices](third_party/KimodoMotionCorrection/notices).

## Attribution and local adaptations

- GVHMR: copyright 2022–2023, 3D Vision Group, Zhejiang University.
  ExMR / FootMR: copyright 2025–2026, Leibniz University Hannover, with retained
  GVHMR notices. Follow the upstream publication/citation instructions, including
  Wehrbein and Rosenhahn (ExMR, arXiv:2610.26213; FootMR, 3DV 2026),
  and the original GVHMR work. [Papers and BibTeX](docs/CITATIONS.md) cover
  the supported motion models and optional refinement models.
- Kimodo MotionCorrection: copyright 2026, NVIDIA Corporation & Affiliates.
  Local changes add explicit contact targets, bounded solving and anatomical guards.
- OSNet: Kaiyang Zhou; original MIT notices and model-zoo provenance are retained.
- Windows adapters add model import, selected-person processing, bounded workers,
  shared-scene placement, preview/export and compatibility fixes. Upstream-derived
  portions keep their original terms, including the SAM-derived portions of
  `mocap/flow_sam.py`. Checkpoints and original inference outputs are kept separate
  from contact correction. Source revisions are recorded in retained
  `RGB_MOCAP_PROVENANCE.json` files and compatibility patches in
  `tools/prepare_upstream.py`.

Code-license labels do not establish permission for every weight or training
dataset. AGPL obligations, noncommercial restrictions and model redistribution
permissions are not waived by separate worker processes or separate labeling.
Keep original notices and any required corresponding source/build materials when
distributing. The private development folder may contain registered models,
derived caches and user projects; it is not a cleared public release package.

## MAMMA camera alignment support

MAMMA automatic pre-fitting gravity uses [GeoCalib](https://github.com/cvg/GeoCalib)
(Apache-2.0), with original license retained beside the downloaded source;
Kornia/Kornia-rs keep their wheel licenses. Setup pins sources/wheels in
`installer/camera-alignment.json` and installs a separate support overlay over the
existing Flow runtime. VGGT retains its existing upstream/model terms; its weight
file is reused, not bundled again. GeoCalib's public checkpoint is obtained
separately through Model Manager under CC BY 4.0; the upstream
LICENSE-WEIGHTS is retained with support files. No TensorRT engine/runtime is distributed.


## Optional Unreal Live Link sender

The optional provider/commandlet source is in
`developer-build/unreal-live-link`. Its authored module can be installed from a
matching prebuilt sender ZIP or compiled against the user's Unreal Engine.
The prebuilt Live Link bundles contain RGB MoCap's authored modules and support
files. They use the user's separate Unreal Engine installation and project
assets under their respective terms. The receiver uses Unreal's built-in
Live Link Message Bus Source. See the [Unreal Live Link guide](docs/UNREAL_LIVE_LINK.md).
