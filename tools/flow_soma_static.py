"""FlowHMR inference and SOMA-X conversion for static or moving cameras.

The app calls run through flow_soma_job.py. Standalone outputs lack the
session receipts and correction pair required for a published take.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
FLOW = ROOT / 'third_party' / 'FlowHMR'


def isolate(camera=None):
    """Diagnostic for this worker process, not an OS sandbox."""
    if not sys.flags.isolated or not sys.dont_write_bytecode:
        raise RuntimeError('Run this worker with -I -B')
    deny = {'hmr4d', 'gvhmr', 'smplx', 'smplh', 'smpl', 'manopth', 'mano', 'vggt', 'vggt_omega'}
    if camera == 'vggt_omega':
        deny.remove('vggt_omega')
    elif camera not in (None, 'vggt_commercial'):
        raise ValueError('Unknown camera')
    blocked = ('flowhmr.core.math', 'flowhmr.core.bodymodels', 'flowhmr.evaluation',
               'flowhmr.core.motion.postprocess', 'flowhmr.core.framework.net_utils',
               'flowhmr.pipeline.v2m_inference')
    seen = set()

    def check_modules():
        if any(k.split('.')[0].lower() in deny or k.startswith(blocked) for k in sys.modules):
            raise RuntimeError('Unexpected model dependency in SOMA worker')

    def audit(event, args):
        if event == 'import' and (args[0].split('.')[0].lower() in deny or args[0].startswith(blocked)):
            raise ImportError('Disabled model dependency: ' + args[0])
        if event != 'open' or not isinstance(args[0], (str, bytes)):
            return
        p = Path(os.fsdecode(args[0]))
        if (deny.intersection(x.lower() for x in p.parts)
                or p.name.lower().startswith(('hmr4d', 'gvhmr', 'smpl_skeleton', 'j_regressor'))
                or (camera != 'vggt_omega' and p.name.lower().startswith('vggt_omega'))
                or p.name.lower() in ('flow_prediction.pt', 'initial_joints.npz', 'flow_world.json')):
            raise PermissionError('Forbidden input: ' + p.name)
        if p.suffix.lower() in ('.pt', '.pth', '.ckpt', '.safetensors', '.pkl'):
            if camera and p.name in ('model.safetensors', 'vggt_omega_1b_512.pt'):
                from mocap.models import BY_KEY
                key = 'flow_vggt' if camera == 'vggt_omega' else 'flow_vggt_commercial'
                if p.resolve() == BY_KEY[key].path.resolve():
                    seen.add(p.name)
                    return
            if p.name not in ('flow_tokens.pt', 'flowhmr_latest.ckpt', 'model.ckpt', 'mhr_model.pt'):
                raise PermissionError('Unexpected weights: ' + p.name)
            seen.add(p.name)

    check_modules()
    sys.addaudithook(audit)
    os.environ['HF_HUB_OFFLINE'] = '1'
    sys.path[:0] = [str(ROOT), str(ROOT / 'runtime_flow'), str(FLOW)]
    return check_modules, seen


def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def verified_models():
    from mocap.paths import MODELS
    folder = MODELS / 'flowhmr'
    paths = {FLOW / 'assets/motion_stats.json': '6e0f2c4f5b24fe5805c93ed8b25728e466269941070a545640e51b180c315908',
             folder / 'config.yml': '5deae01800c031975558bf9675819e8d1e24803414f692b8b5c2196b266c64d7',
             folder / 'flowhmr_latest.ckpt': 'b7eb06b119feaf5ad7287bafdb2fff38d42dfc22ea9d256f8cdd2ada26dfc53a'}
    for path, expected in paths.items():
        if digest(path) != expected:
            raise ValueError('Unsupported FlowHMR asset: ' + path.name)
    return folder, {p.name: value for p, value in paths.items()}


def moving_camera(target, state):
    """Select exactly one verified asset, without activating the SMPL-H runtime."""
    import torch
    from mocap import flow_backend as backend
    from mocap.models import BY_KEY, ready
    from mocap.storage import sha256
    options = state['flow_options']
    model = BY_KEY[backend.camera_asset(options)]
    if not ready(model) or digest(model.path) != model.expected_sha256:
        raise ValueError('Import the supported checkpoint in Model Manager: ' + model.name)
    n = state['frames']
    backend.validate_length(n)
    interval = backend.camera_interval(n, options['camera_interval'])
    def emit(event, **kw):
        if kw.get('message'):
            print(kw['message'], flush=True)
    backend.camera(target, emit)
    if model.key == 'flow_vggt_commercial':
        from mocap.flow_commercial import VERSION
        implementation = sha256(ROOT/'mocap/flow_commercial.py')
        policy = dict(version=VERSION, bf16=torch.cuda.is_bf16_supported())
    else:
        from mocap.vggt_camera_opt import enabled, available
        implementation = sha256(FLOW/'flowhmr/utils/runtime_vggt_camera.py')
        policy = dict(vggt_opt=enabled(options) and available())
    k = backend._moving_camera_intrinsics(target, state)
    return k, dict(model=options['camera_model'], sha256=model.expected_sha256,
                   implementation=implementation, interval=interval, intrinsics=k.tolist(), **policy)


def fresh_features(project, target):
    """Copy video and boxes only. Never write to the source session."""
    import shutil
    import numpy as np
    import torch
    from mocap import flow_backend, flow_sam
    from mocap.flow_camera import static_camera
    from mocap.motion_fps import saved_rate
    from mocap.models import BY_KEY
    from mocap.result_artifacts import file_stat

    state = json.loads((project / 'project.json').read_text(encoding='utf8'))
    if state.get('people_root'):
        raise ValueError('Expected a prepared actor clip')
    fast = flow_sam.saved_fast_sam(project, state)
    sam = {k: BY_KEY[k] for k in ('flow_sam', 'flow_sam_config', 'flow_mhr')}
    for item in sam.values():
        if digest(item.path) != item.expected_sha256:
            raise ValueError('Unexpected SAM asset: ' + item.name)
    for name in ('input.mp4', 'tracking.npz', 'project.json'):
        shutil.copyfile(project / name, target / name)
    k = camera = None
    if state['flow_options']['camera_interval'] == -1:
        from mocap.manual_lens import calibrated
        k = calibrated(state)
        values = static_camera(state['frames'], state['width'], state['height'])
        if k is not None:
            values['K'][:] = k
        np.savez(target / 'flow_camera.npz', **values)
    else:
        if '_shared_camera' in state:
            camera = state['_shared_camera']
            k = np.asarray(camera['intrinsics'], float)
            shutil.copyfile(project/'camera-slice.npz', target/'flow_camera.npz')
        else:
            k, camera = moving_camera(target, state)
    original_load, original_hub = torch.load, torch.hub.load

    def local_hub(repo, model, *args, **kwargs):
        if repo != 'facebookresearch/dinov3' and Path(repo).name != 'facebookresearch_dinov3_main':
            raise ValueError('Only the local DINOv3 backbone is supported')
        kwargs['source'] = 'local'
        return original_hub(str(FLOW / 'third_party/dinov3'), model, *args, **kwargs)

    def verified_load(path, *args, **kwargs):
        if isinstance(path, (str, Path)) and Path(path).resolve() == sam['flow_sam'].path.resolve():
            kwargs.setdefault('weights_only', False)
        return original_load(path, *args, **kwargs)

    # Select Fast SAM before upstream prepends the original SAM implementation.
    import importlib
    if fast:
        flow_sam.configure_fast_environment()
    sys.path.insert(0, str(flow_sam.source_root(fast)))
    importlib.import_module('sam_3d_body')
    from flowhmr.utils import runtime_sam_features as runtime
    old_paths = runtime.SAM3D_CKPT_PATH, runtime.SAM3D_MHR_PATH
    try:
        runtime.SAM3D_CKPT_PATH = str(sam['flow_sam'].path)
        runtime.SAM3D_MHR_PATH = str(sam['flow_mhr'].path)
        torch.load, torch.hub.load = verified_load, local_hub
        with torch.inference_mode():
            flow_backend.features(target, lambda *a, **kw: None, k)
    finally:
        torch.load, torch.hub.load = original_load, original_hub
        runtime.SAM3D_CKPT_PATH, runtime.SAM3D_MHR_PATH = old_paths

    receipt = dict(identity=dict(stage='flow_features', frames=state['frames'], fps=float(saved_rate(state)),
                   inputs={k: file_stat(target / k) for k in ('input.mp4', 'tracking.npz')}),
                   outputs={k: file_stat(target / k) for k in ('flow_tokens.pt', 'flow_placement.json')})
    if k is not None:
        receipt['identity']['camera_intrinsics'] = k.tolist()
    (target / 'flow_features_receipt.json').write_text(json.dumps(receipt), encoding='utf8')
    return {k: item.expected_sha256 for k, item in sam.items()}, camera


def require_static(state, *, fresh=False):
    options = state.get('flow_options', {})
    if state.get('people_root') or (options.get('hamer') and not fresh) or options.get('camera_interval') != -1:
        raise ValueError('Requires a standalone static FlowHMR clip without HaMeR')


def load_take(project, camera=None, *, fresh=False):
    import numpy as np
    import torch
    from mocap.motion_fps import saved_rate
    from mocap.result_artifacts import file_stat

    def read(name):
        return json.loads((project / name).read_text(encoding='utf-8'))

    state = read('project.json')
    if camera is None:
        require_static(state, fresh=fresh)
    n, fps = state['frames'], float(saved_rate(state))
    if not 1 <= fps <= 240 or not isinstance(n, int) or n < 1:
        raise ValueError('Invalid timing')
    receipt = read('flow_features_receipt.json')
    if (receipt['identity']['stage'] != 'flow_features' or receipt['identity'].get('frames') != n
            or not np.isclose(receipt['identity'].get('fps', 0), fps)):
        raise ValueError('Missing saved SAM provenance')
    for name in ('flow_tokens.pt', 'flow_placement.json'):
        if receipt['outputs'][name] != list(file_stat(project / name)):
            raise ValueError('Saved features changed: ' + name)
    for name in ('input.mp4', 'tracking.npz'):
        if receipt['identity']['inputs'].get(name) != list(file_stat(project / name)):
            raise ValueError('Saved feature inputs changed: ' + name)
    from mocap.flow_camera import static_camera
    from mocap.manual_lens import calibrated
    manual = calibrated(state)
    expected = camera['intrinsics'] if camera else (manual.tolist() if manual is not None else None)
    k = expected if expected is not None else static_camera(1, state['width'], state['height'])['K'][0]
    placement = read('flow_placement.json')
    if (receipt['identity'].get('camera_intrinsics') != expected
            or receipt['identity'].get('code', {}).get('hamer_boxes')
            or not np.allclose(placement['intrinsics'], k, rtol=1e-6)):
        raise ValueError('Incompatible saved SAM camera or hand settings. Use --fresh-sam.')
    anchors = placement['camera_pelvis']
    with np.load(project / 'flow_camera.npz', allow_pickle=False) as data:
        cameras = data['camera_RT_yup']
        if cameras.shape != (n,4,4) or not np.isfinite(cameras).all():
            raise ValueError('Incomplete camera sequence')
        r = cameras[:, :3, :3]
        if (int(data['camera_sampling_interval']) != (camera['interval'] if camera else -1)
                or not np.allclose(r.swapaxes(-1,-2) @ r, np.eye(3), atol=2e-4)
                or not np.allclose(np.linalg.det(r), 1, atol=2e-4)
                or (not camera and not np.allclose(cameras, np.diag([1., -1., -1., 1.])))):
            raise ValueError('Camera data does not match the requested sampling or rotation')
    tokens = torch.load(project / 'flow_tokens.pt', map_location='cpu', weights_only=True)
    if tokens.shape != (n, 3072) or not torch.isfinite(tokens).all():
        raise ValueError('Invalid SAM tokens')
    return state, fps, cameras, anchors, tokens


def hand_progress(event, **fields):
    if fields.get('message'):
        print(fields['message'], flush=True)


def generate(pipeline, tokens, cameras, anchors, state, seed, hands=None):
    import torch
    from mocap.flow_camera import relative_camera
    from mocap.motion_fps import first_second
    from mocap.flow_placement import placement_fit
    from mocap.flow_soma.motion import convert

    n = len(tokens)
    relative = relative_camera(torch.as_tensor(cameras, dtype=torch.float32))
    with torch.inference_mode():
        features = dict(feature=tokens[None].float().cuda(),
                        camera_R=relative[:, :3, :3].reshape(1, n, 9).cuda())
        result = pipeline.generate(feature=features, seeds=[seed], length=n, cfg_scale=1.)
        if hands is not None:
            from mocap.flow_hamer import apply_hands
            result = apply_hands(dict(result, rot6d=result['rot6d'].cpu()), hands, hand_progress)
        raw = {k: result[k][0].cpu().numpy() for k in ('rot6d', 'shapes', 'pelvis_world', 'foot_contacts')}
    import numpy as np
    shot = state.get('_shared_camera')
    first = np.asarray(shot['first'])[:3,:3] if shot else cameras[0,:3,:3]
    fit = placement_fit(raw['pelvis_world'], anchors, cameras, first, first_second(state))
    pose = convert(raw['rot6d'], raw['shapes'], raw['pelvis_world'],
                   rotation=fit['rotation'], offset=fit['offset'])
    if raw['foot_contacts'].shape != (n, 4) or not torch.isfinite(result['foot_contacts']).all():
        raise ValueError('Invalid foot contact channels')
    return raw, pose, fit


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('project', type=Path, nargs='+')
    parser.add_argument('--output', type=Path, required=True, help='New directory outside all projects')
    parser.add_argument('--fresh-sam', action='store_true', help='Recompute SAM from video and saved boxes')
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--preview', action='store_true', help='Bake the optional Native77 viewport mesh')
    parser.add_argument('--align-limbs', action='store_true',
                        help='Align knee and elbow roll from SOMA skin for all skeleton outputs')
    parser.add_argument('--fbx', action='store_true', help='Write an animated 77-bone FBX')
    args = parser.parse_args()
    run(args, *isolate())


def run(args, check, seen):
    import numpy as np
    import torch
    from mocap.compute_policy import gpu_memory_fraction
    from mocap.paths import PROJECTS, MODELS
    from mocap.flow_soma.raw_flow import build
    from mocap.flow_soma.output import write_take
    from mocap.flow_soma.assets import HASHES
    out = args.output.resolve()
    if any(out.is_relative_to(p.resolve()) for p in [PROJECTS, MODELS, *args.project]):
        raise ValueError('Choose an independent output directory')
    torch.set_num_threads(4)
    if not torch.cuda.is_available():
        raise RuntimeError('Use the installed FlowHMR CUDA runtime')
    budget = gpu_memory_fraction(*torch.cuda.mem_get_info())
    if budget <= 0:
        raise RuntimeError('Insufficient free VRAM')
    torch.cuda.set_per_process_memory_fraction(budget)
    folder, models = verified_models()
    surface_folder = MODELS / 'gemx'
    if args.preview or args.align_limbs:
        from mocap.flow_soma.surface import SURFACE_ASSETS, template
        template(surface_folder)
        models.update(SURFACE_ASSETS)
    out.mkdir(parents=True, exist_ok=False)
    pipeline = None
    for i, project in enumerate(args.project):
        seen.clear()
        files = ('project.json', 'flow_camera.npz', 'flow_placement.json', 'flow_tokens.pt',
                 'flow_features_receipt.json')
        sam = {}
        hands = None
        camera = None
        if args.fresh_sam:
            from tempfile import TemporaryDirectory
            files = ('project.json', 'input.mp4', 'tracking.npz')
            inputs = {name: digest(project / name) for name in files}
            with TemporaryDirectory(dir=out) as tmp_features:
                sam, camera = fresh_features(project, Path(tmp_features))
                state, fps, cameras, anchors, tokens = load_take(Path(tmp_features), camera, fresh=True)
                if state['flow_options'].get('hamer'):
                    from mocap.flow_hamer import predict_hands
                    pipeline = None
                    hands = predict_hands(Path(tmp_features), len(tokens), hand_progress)
                if camera:
                    camera_bytes = (Path(tmp_features)/'flow_camera.npz').read_bytes()
        else:
            inputs = {name: digest(project / name) for name in files}
            state, fps, cameras, anchors, tokens = load_take(project)
        # One decoder across clip rates. Keep the actual rate for the take and exports.
        if pipeline is None:
            pipeline, weights = build(FLOW, folder, 'cuda')
        raw, pose, fit = generate(pipeline, tokens, cameras, anchors, state, args.seed, hands)
        check()
        if any(digest(project / key) != value for key, value in inputs.items()):
            raise RuntimeError('Saved take changed during generation')
        tmp = out / f'.pending-{i:03d}'
        tmp.mkdir()
        if camera:
            (tmp/'flow_camera.npz').write_bytes(camera_bytes)
        np.savez(tmp / 'raw.npz', **raw)
        np.savez(tmp / 'native77.npz', **pose)
        limb_version = write_take(tmp, pose, fps, surface_folder, align_limbs=args.align_limbs,
                                  preview=args.preview, fbx=args.fbx)
        check()
        loaded = sorted(k for k in sys.modules if k.startswith('flowhmr.'))
        record = dict(modules=loaded, version=1, body_model='soma_x', camera=camera['model'] if camera else 'static', frames=len(tokens),
                      camera_details=camera,
                      fps=fps, seed=args.seed, calibration=HASHES, inputs=inputs, models=models,
                      network=weights, torch=torch.__version__, numpy=np.__version__,
                      rotation=fit['rotation'].tolist(), offset=fit['offset'].tolist(),
                      camera_height=fit['camera_height'],
                      source='video and saved boxes' if args.fresh_sam else 'saved SAM features',
                      experimental=True, preview='soma-lbs-v1' if args.preview else None,
                      limb_alignment=limb_version,
                      sam_assets=sam, hamer=hands is not None, files_opened_this_take=sorted(seen),
                      outputs={p.name: digest(p) for p in tmp.iterdir()})
        (tmp / 'receipt.json').write_text(json.dumps(record, indent=2), encoding='utf8')
        tmp.rename(out / f'{i:03d}')
        print('Completed', i, len(tokens), 'frames', flush=True)


if __name__ == '__main__':
    main()
