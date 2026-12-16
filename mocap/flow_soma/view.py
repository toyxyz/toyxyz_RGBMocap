"""Read and display one verified Native77 take in either viewer."""
import json
from ..storage import sha256 as digest


def open_take(folder):
    from mocap.bone_overlay import geometry
    from mocap.gemx_result import ASSET, MESH, POSE, load_variant
    from mocap.mesh_data import adjacency
    from mocap.preview_data import ProjectPreview, FrameArray, motion_summary

    record = json.loads((folder / 'receipt.json').read_text('utf8'))
    if (record['version'] != 1 or record['body_model'] != 'soma_x'
            or record.get('preview') != 'soma-lbs-v1'
            or not 0 < record['fps'] <= 1000 or not 0 < record['frames']
            or any(digest(folder / name) != record['outputs'][name] for name in (ASSET, MESH, POSE))):
        raise ValueError('Missing or stale FlowHMR SOMA-X preview. Regenerate with --preview.')
    data = ProjectPreview(folder)
    try:
        if record.get('limb_alignment') is not None:
            import numpy as np
            key = 'limb-axes.npz'
            if (record['limb_alignment'] not in ('soma-surface-v1', 'soma-surface-v2', 'soma-surface-v3')
                    or digest(folder / key) != record['outputs'][key]):
                raise ValueError('Stale SOMA limb directions')
            with np.load(folder / key, allow_pickle=False) as axes:
                poles = axes['poles']
                if (axes['version'].item() != record['limb_alignment']
                        or poles.shape != (record['frames'], 4, 3)
                        or not np.allclose(np.linalg.norm(poles, axis=-1), 1.)
                        or axes['names'].tolist() != ['Left knee', 'Right knee', 'Left elbow', 'Right elbow']):
                    raise ValueError('Invalid SOMA limb directions')
                data.arrays['limb_poles'] = poles
        load_variant(data, record['frames'], 'initial', folder, geometry, adjacency, motion_summary, FrameArray)
    except Exception:
        data.close()
        raise
    return data, record['fps']


def bind_view(view, data, *, fit=True):
    view.native_required = True
    view.raw_asset = view.target_asset = data.target_assets['initial']
    view.native_vertices = data.arrays['initial_native']
    view.target_frames = data.arrays['initial_rig']
    view.limb_poles = data.arrays.get('limb_poles')
    view.set_motion(data.arrays['initial_joints'], data.summaries['initial_joints'])
    if fit:
        view.set_follow(False)
        view.frame_all()
