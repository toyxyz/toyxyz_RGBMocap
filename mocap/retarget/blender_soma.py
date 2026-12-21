"""Bake Native77 rotations directly onto the existing character rest skeleton."""

import json
from pathlib import Path

import bpy
from mathutils import Matrix
import numpy as np

from mocap.gemx_result import FPS, MESH, POSE, load_rig
from mocap.gemx_retarget import BODY, finger_mapping, rest_swings
from .blender_bake import A, align, curves, key_values, rotation
from .file_paths import io_path, save_blend
from .mapping import body_trajectory_root


def bake(out, kind, project, motion=None, *, flow_fps=None):
    motion = project if motion is None else motion
    bpy.ops.wm.open_mainfile(filepath=io_path(out / f'{kind}-rest.blend'))
    rig = json.loads(Path(io_path(out / f'{kind}-rig.json')).read_text(encoding='utf-8'))
    arm = bpy.data.objects[rig['armature']]
    arm.animation_data_clear()
    with np.load(io_path(out / f'{kind}-canonical.npz'), allow_pickle=False) as data:
        targets = data['names'].tolist()
    source_rig = load_rig(Path(io_path(project)))
    source_indices = {name: i for i, name in enumerate(source_rig['names'])}
    source_rest = source_rig['rest']
    native = np.load(io_path(motion / POSE), mmap_mode='r', allow_pickle=False)
    surface = np.load(io_path(motion / MESH), mmap_mode='r', allow_pickle=False)
    mapping = dict(zip(targets, BODY))
    mapping.update(finger_mapping(kind, arm.data.bones.keys(), rig['semantic']))
    if kind == 'pmx' and '腰' in arm.data.bones:
        mapping['腰'] = 'Hips'
    root_name = body_trajectory_root(
        {b.name: b.parent.name if b.parent else None for b in arm.data.bones}, targets)
    if rig.get('trajectory_root', root_name) != root_name:
        raise ValueError('Character hierarchy changed after import. Import the character again.')
    needed = set(mapping)
    for name in mapping:
        ancestor = arm.data.bones[name].parent
        while ancestor is not None:
            needed.add(ancestor.name)
            ancestor = ancestor.parent
    bones = [bone for bone in arm.data.bones if bone.name in needed]
    rest = {bone.name: np.array(arm.matrix_world @ bone.matrix_local) for bone in bones}
    axes = {name: rotation(matrix[:3, :3]) for name, matrix in rest.items()}
    heads = {name: matrix[:3, 3] for name, matrix in rest.items()}
    left, right = (source_rest[source_indices[side + 'Leg'], :3, 3] @ A.T for side in ('Left', 'Right'))
    source_lateral = left - right
    target_lateral = heads[targets[1]] - heads[targets[2]]
    yaw = np.arctan2(target_lateral[1], target_lateral[0]) - np.arctan2(source_lateral[1], source_lateral[0])
    axes_map = np.array(Matrix.Rotation(float(yaw), 3, 'Z')) @ A
    # The experimental FlowHMR v3 display rig has straight reference limbs.
    # Transport the signed surface roll onto each target's actual rest shaft.
    shafts = {}
    if flow_fps is not None:
        if not np.isfinite(flow_fps) or not 1 <= flow_fps <= 240:
            raise ValueError('Invalid FlowHMR frame rate')
        for a, b in ((1,4), (4,7), (2,5), (5,8), (16,18), (18,20), (17,19), (19,21)):
            source = source_rest[source_indices[BODY[b]], :3, 3] - source_rest[source_indices[BODY[a]], :3, 3]
            target = heads[targets[b]] - heads[targets[a]]
            if min(np.linalg.norm(source), np.linalg.norm(target)) < 1.e-6:
                raise ValueError('Invalid retarget limb length')
            shafts[targets[a]] = align(target, axes_map @ source)
        from .flow_hands import hand_offsets
        source = {key: source_rest[j, :3, 3].astype(float) for key, j in source_indices.items()}
        vectors = {}
        for name, key in mapping.items():
            if key in ('LeftHand', 'RightHand'):
                wrist = targets.index(name)
                vector = heads[name] - heads[targets[wrist - 2]]
            elif 'Hand' in key:
                vector = np.array(arm.matrix_world @ arm.data.bones[name].tail_local) - heads[name]
            else:
                continue
            vectors[key] = axes_map.T @ vector
        offsets = hand_offsets(source, vectors, align)
        for name, key in mapping.items():
            if key in offsets:
                shafts[name] = axes_map @ offsets[key] @ axes_map.T
    else:
        source = {key: source_rest[j, :3, 3] for key, j in source_indices.items()}
        shafts = rest_swings(mapping, heads, source, axes_map, align)
    # Rig yaw belongs to the bind pose. Camera placement is in app world
    # space and must be applied outside that yaw, including for tilted cameras.
    placed_axes = axes_map
    placement = None
    if flow_fps is not None:
        receipt = json.loads(Path(io_path(motion / 'receipt.json')).read_text(encoding='utf-8'))
        if receipt.get('placement') is not None:
            placement = np.asarray(receipt['placement'], dtype=float)
            r, t = placement[:3, :3], placement[:3, 3]
            placed_axes = A @ r @ A.T @ axes_map @ r.T
    clavicles = {}
    for collar, upper in ((13, 16), (14, 17)):
        shoulder, arm_joint = targets[collar], targets[upper]
        source_collar, source_arm = (source_indices[BODY[i]] for i in (collar, upper))
        rest_direction = heads[arm_joint] - heads[shoulder]
        tracked = (native[:, source_arm, :3, 3] - native[:, source_collar, :3, 3]) @ placed_axes.T
        clavicles[shoulder] = rest_direction, tracked
    target_length = sum(np.linalg.norm(heads[targets[a]] - heads[targets[b]]) for a, b in ((1, 4), (4, 7), (2, 5), (5, 8)))
    source_length = sum(np.linalg.norm(source_rest[source_indices[BODY[a]], :3, 3] -
                                       source_rest[source_indices[BODY[b]], :3, 3]) for a, b in ((1, 4), (4, 7), (2, 5), (5, 8)))
    if min(source_length, target_length) <= 1e-6:
        raise ValueError('Character or SOMA leg length is invalid.')
    scale = target_length / source_length

    for bone in arm.pose.bones:
        bone.matrix_basis.identity()
        if bone.name in mapping or (kind == 'pmx' and bone.name.startswith('腰キャンセル')):
            for constraint in bone.constraints:
                constraint.mute = True
    hinges = {}
    if kind == 'pmx' and flow_fps is not None:
        from .pmx_hinge import hinge_chain
        for i in (1, 2):
            hip, knee, ankle = (targets[j] for j in (i, i+3, i+6))
            pb = arm.pose.bones[knee]
            if (not pb.parent or pb.parent.name != hip or arm.pose.bones[ankle].parent != pb
                    or not pb.use_ik_limit_x or not any(c.type == 'IK' for c in pb.constraints)
                    or not all(getattr(pb, 'lock_ik_'+k) or
                               (getattr(pb, 'use_ik_limit_'+k) and abs(getattr(pb, 'ik_max_'+k)) < 1e-5
                                and abs(getattr(pb, 'ik_min_'+k)) < 1e-5) for k in 'yz')):
                continue
            def capture(key):
                j = source_indices[mapping[key]]
                delta = native[:, j, :3, :3] @ source_rest[j, :3, :3].T
                return placed_axes @ delta @ axes_map.T @ shafts[key]
            hinges[hip], hinges[knee] = hinge_chain(
                capture(hip), capture(knee), heads[knee]-heads[hip], heads[ankle]-heads[knee],
                axes[knee][:,0], (pb.ik_min_x, pb.ik_max_x), align)
    world, positions = {}, {}
    n = len(native)
    for bone in bones:
        name = bone.name
        parent = bone.parent.name if bone.parent else None
        if parent:
            pre = world[parent] @ axes[parent].T @ axes[name]
            positions[name] = positions[parent] + (world[parent] @ axes[parent].T @ (heads[name] - heads[parent]))
        else:
            pre = np.broadcast_to(axes[name], (n, 3, 3))
            positions[name] = heads[name]
        world[name] = pre
        if name not in mapping:
            continue
        j = source_indices[mapping[name]]
        delta = native[:, j, :3, :3] @ source_rest[j, :3, :3].T
        desired = placed_axes @ delta @ axes_map.T
        if name in hinges:
            desired = hinges[name]
        elif name in shafts:
            desired = desired @ shafts[name]
        if name in clavicles:
            rest_direction, tracked = clavicles[name]
            # Preserve the source roll while aiming the target shoulder segment.
            # The native T-pose clavicle can differ from either target rest pose.
            swing = np.stack([align(old, actual) for old, actual in zip(desired @ rest_direction, tracked)])
            desired = swing @ desired
        world[name] = desired @ axes[name]
        local = pre.swapaxes(-1, -2) @ world[name]
        q = np.array([tuple(Matrix(m.tolist()).to_quaternion().normalized()) for m in local])
        for frame in range(1, n):
            if q[frame] @ q[frame - 1] < 0:
                q[frame] *= -1
        pb = arm.pose.bones[name]
        pb.rotation_mode = 'QUATERNION'
        pb.rotation_quaternion = q[0]
        pb.keyframe_insert('rotation_quaternion', frame=1)
        key_values(arm, pb.path_from_id('rotation_quaternion'), q)

    native_root = native[:, 0, :3, 3] @ (A if flow_fps is None else placed_axes).T
    start = native_root[0].copy()
    # Preserve the source starting X/Z in app space and its height above the
    # preview floor. Scale travel by the character's original leg proportions.
    start[2] = float(surface[0, :, 1].min()) * scale
    if placement is not None:
        # Recover the original floor pivot before character scaling.
        start = axes_map @ (r.T @ (native[0, 0, :3, 3] - t))
        start[2] = ((surface[0] - t) @ r[:, 1]).min() * scale
        hip = heads[targets[0]]
        start = A @ r @ A.T @ (hip + start) + A @ t - hip
    desired_hips = heads[targets[0]] + start + (native_root - native_root[0]) * scale
    shift = desired_hips - positions[targets[0]]
    pb = arm.pose.bones[root_name]
    if any(not c.mute and c.influence > 0 for c in pb.constraints):
        raise ValueError('A constrained character trajectory root cannot be baked safely.')
    locations = shift @ np.linalg.inv(rest[root_name][:3, :3]).T
    pb.location = locations[0]
    pb.keyframe_insert('location', frame=1)
    key_values(arm, pb.path_from_id('location'), locations)
    if any(not curve.data_path.startswith('pose.bones[') for curve in curves(arm.animation_data.action)):
        raise ValueError('Unexpected armature object animation.')
    scene = bpy.context.scene
    scene.frame_start, scene.frame_end = 1, n
    if flow_fps is None:
        scene.render.fps, scene.render.fps_base = FPS, 1.
    else:
        scene.render.fps = round(flow_fps)
        scene.render.fps_base = scene.render.fps / flow_fps
    scene.frame_set(1)
    save_blend(out / 'animation.blend')
    return arm, sorted(set(mapping) | {root_name})
