"""Blender background pass: rewrite a source FBX for Cascadeur's Quick Rigging.

- Native77 (GEM-X SOMA) bones get Mixamo names (LeftUpLeg is the thigh, LeftLeg the shin).
- Each elbow, knee and the middle neck joint becomes a pure hinge: the upper bone rolls about its own axis and
  the lower bone turns about one fixed axis. Joint and end bone keep their world transforms.
- The rest pose bends each joint on that axis, so Quick Rigging finds the hinge.
- No leaf bones. A .qrigcasc template that maps the skeleton is written beside the FBX.
"""

import json
import math
from pathlib import Path
import sys

import bpy
import numpy as np

# (upper, lower, end, rest bend in degrees) per hinge joint, Mixamo names without the side.
# Error after Quick Rigging on the GEM-X take: knees 19° with a straight rest, 7° at 10°, under 1° at 20°.
# Toes stay as recorded: a toe hinge needs the foot rolled up to 24° off the take.
LIMBS = (('Arm', 'ForeArm', 'Hand', 20.0), ('UpLeg', 'Leg', 'Foot', 20.0))
NECK = ('Neck', 'Neck1', 'Head', 15.0)  # the template leaves Neck1 unmapped; the rig holds its rest bend (11.8° -> 4.7°)
MIN_SIN = 0.2  # bends below asin(0.2) do not define a hinge

NATIVE77 = {
    'Spine1': 'Spine', 'Spine2': 'Spine1', 'Chest': 'Spine2', 'Neck1': 'Neck', 'Neck2': 'Neck1',
    'HeadEnd': 'HeadTop_End',
}
for _s in ('Left', 'Right'):
    NATIVE77.update({_s + 'Leg': _s + 'UpLeg', _s + 'Shin': _s + 'Leg', _s + 'ToeEnd': _s + 'Toe_End',
                     _s + 'HandThumbEnd': _s + 'HandThumb4'})
    for _f in ('Index', 'Middle', 'Ring', 'Pinky'):
        _b = _s + 'Hand' + _f
        NATIVE77.update({_b + '1': _b + '0', _b + '2': _b + '1', _b + '3': _b + '2', _b + '4': _b + '3',
                         _b + 'End': _b + '4'})

TEMPLATE = (
    ('Body', 'Body', (('pelvis', 'Hips'), ('stomach', 'Spine'), ('chest', 'Spine2'), ('neck', 'Neck'), ('head', 'Head'))),
    ('Body', 'Left arm', (('clavicle_l', 'LeftShoulder'), ('arm_l', 'LeftArm'), ('forearm_l', 'LeftForeArm'), ('hand_l', 'LeftHand'))),
    ('Body', 'Right arm', (('clavicle_r', 'RightShoulder'), ('arm_r', 'RightArm'), ('forearm_r', 'RightForeArm'), ('hand_r', 'RightHand'))),
    ('Body', 'Left leg', (('thigh_l', 'LeftUpLeg'), ('calf_l', 'LeftLeg'), ('foot_l', 'LeftFoot'), ('toe_l', 'LeftToeBase'))),
    ('Body', 'Right leg', (('thigh_r', 'RightUpLeg'), ('calf_r', 'RightLeg'), ('foot_r', 'RightFoot'), ('toe_r', 'RightToeBase'))),
)
FINGERS = (('Thumb', 'thumb', 'Thumb'), ('Index finger', 'index_finger', 'Index'), ('Middle finger', 'middle_finger', 'Middle'),
           ('Ring finger', 'ring_finger', 'Ring'), ('Pinky', 'pinky', 'Pinky'))


def progress(current, message):
    print('@@BLEND@@' + json.dumps(dict(current=current, total=4, message=message)), flush=True)


def fcurves_of(action):
    try:
        return list(action.fcurves)
    except AttributeError:
        return [fc for layer in action.layers for strip in layer.strips for bag in strip.channelbags for fc in bag.fcurves]


def roll(axis, angle):
    axis = axis / np.linalg.norm(axis)
    k = np.array(((0, -axis[2], axis[1]), (axis[2], 0, -axis[0]), (-axis[1], axis[0], 0)))
    return np.eye(3) + math.sin(angle) * k + (1 - math.cos(angle)) * k @ k


def signed_angle(a, b, axis):
    return math.atan2(float(np.cross(a, b) @ axis), float(a @ b))


def sample(arm, frames):
    scene = bpy.context.scene
    names = [b.name for b in arm.pose.bones]
    out = np.zeros((len(frames), len(names), 4, 4))
    for i, f in enumerate(frames):
        scene.frame_set(f)
        for j, n in enumerate(names):
            out[i, j] = np.array(arm.pose.bones[n].matrix)
    return names, out


def limb_hinges(names, pose, joints):
    """Mean bend axis of each joint in its upper bone's frame (bone Y is the bone)."""
    hinges = {}
    for key, (u, l, h, _) in joints.items():
        u, l, h = (names.index(n) for n in (u, l, h))
        normals = []
        for m in pose:
            d1 = m[l, :3, 3] - m[u, :3, 3]
            d2 = m[h, :3, 3] - m[l, :3, 3]
            d1 /= np.linalg.norm(d1); d2 /= np.linalg.norm(d2)
            c = np.cross(d1, d2)
            if np.linalg.norm(c) >= MIN_SIN:
                normals.append(m[u, :3, :3].T @ (c / np.linalg.norm(c)))
        if not normals:
            hinges[key] = None
            continue
        n = np.mean(normals, axis=0)
        n[1] = 0.0  # perpendicular to the bone
        hinges[key] = n / np.linalg.norm(n)
    return hinges


def bend_rest(arm, joints, hinges):
    """Turn each lower bone's subtree about its joint by the limb's rest bend on its hinge."""
    bpy.ops.object.mode_set(mode='EDIT')
    eb = arm.data.edit_bones
    from mathutils import Matrix
    for key, h in hinges.items():
        if h is None:
            continue
        u, l, _, degrees = joints[key]
        upper, fore = eb[u], eb[l]
        axis = np.array(upper.matrix.to_3x3()) @ h
        r = roll(axis, math.radians(degrees))
        pivot = np.array(fore.head)
        t = np.eye(4); t[:3, :3] = r; t[:3, 3] = pivot - r @ pivot
        mt = Matrix(t.tolist())
        chain = [fore] + list(fore.children_recursive)
        mats = {b.name: mt @ b.matrix for b in chain}
        lengths = {b.name: b.length for b in chain}
        for b in chain:
            b.use_connect = False
        for b in chain:
            b.matrix = mats[b.name]
            b.length = lengths[b.name]
        fore.use_connect = True
    bpy.ops.object.mode_set(mode='OBJECT')


def pure_hinge(names, pose, rest, joints, hinges):
    """Rewrite upper and lower bones so each joint only turns about its hinge; end bones keep their pose."""
    pose = pose.copy()
    report = {}
    for key, h in hinges.items():
        if h is None:
            continue
        u, l, hd = (names.index(n) for n in joints[key][:3])
        rel_rest = rest[u, :3, :3].T @ rest[l, :3, :3]
        bend_rest_angle = signed_angle(rest[u, :3, 1], rest[l, :3, 1], rest[u, :3, :3] @ h)
        n_frames = len(pose)
        phis = np.full(n_frames, np.nan)
        for i in range(n_frames):
            U = pose[i, u, :3, :3]
            d1 = U[:, 1]
            d2 = pose[i, hd, :3, 3] - pose[i, l, :3, 3]; d2 /= np.linalg.norm(d2)
            c = np.cross(d1, d2)
            if np.linalg.norm(c) >= MIN_SIN:
                phis[i] = signed_angle(U @ h, c / np.linalg.norm(c), d1)
        good = np.flatnonzero(~np.isnan(phis))
        if len(good) == 0:
            continue
        unwrapped = np.unwrap(phis[good])
        phis = np.interp(np.arange(n_frames), good, unwrapped)
        hand_err = 0.0
        for i in range(n_frames):
            U = pose[i, u, :3, :3]
            d1 = U[:, 1]
            U2 = roll(d1, phis[i]) @ U
            axis = U2 @ h
            d2 = pose[i, hd, :3, 3] - pose[i, l, :3, 3]; d2 /= np.linalg.norm(d2)
            theta = signed_angle(d1, d2 - axis * (d2 @ axis), axis)
            F2 = U2 @ roll(h, theta - bend_rest_angle) @ rel_rest
            length = np.linalg.norm(pose[i, hd, :3, 3] - pose[i, l, :3, 3])
            hand_err = max(hand_err, float(np.linalg.norm(pose[i, l, :3, 3] + F2[:, 1] * length - pose[i, hd, :3, 3])))
            pose[i, u, :3, :3] = U2
            pose[i, l, :3, :3] = F2
        report[key] = dict(end_shift_m=round(hand_err, 5))
    return pose, report


def write_keys(arm, names, pose, frames):
    """Key every bone so its armature-space matrix equals pose (hands and children keep theirs)."""
    rest = {b.name: np.array(b.matrix_local) for b in arm.data.bones}
    parent = {b.name: (b.parent.name if b.parent else None) for b in arm.data.bones}
    action = bpy.data.actions.new(arm.animation_data.action.name)
    old = arm.animation_data.action
    arm.animation_data.action = action
    bpy.data.actions.remove(old)
    from mathutils import Matrix
    index = {n: j for j, n in enumerate(names)}
    keys = {n: np.zeros((len(frames), 10)) for n in names}
    for i in range(len(frames)):
        for n in names:
            p = parent[n]
            if p is None:
                basis = np.linalg.inv(rest[n]) @ pose[i, index[n]]
            else:
                ref = pose[i, index[p]] @ np.linalg.inv(rest[p]) @ rest[n]
                basis = np.linalg.inv(ref) @ pose[i, index[n]]
            loc, rot, sca = Matrix(basis.tolist()).decompose()
            q = np.array(rot)
            if i and q @ keys[n][i - 1, 3:7] < 0:
                q = -q
            keys[n][i] = np.concatenate((loc, q, sca))
    for n in names:
        pb = arm.pose.bones[n]
        pb.rotation_mode = 'QUATERNION'
        for path, count, offset in (('location', 3, 0), ('rotation_quaternion', 4, 3), ('scale', 3, 7)):
            for c in range(count):
                fc = action.fcurve_ensure_for_datablock(arm, f'pose.bones["{n}"].{path}', index=c)
                fc.keyframe_points.add(len(frames))
                co = np.empty(2 * len(frames)); co[0::2] = frames; co[1::2] = keys[n][:, offset + c]
                fc.keyframe_points.foreach_set('co', co)
                fc.keyframe_points.foreach_set('interpolation', [1] * len(frames))  # LINEAR
                fc.update()


def write_template(arm, path):
    chain = {}
    for b in arm.data.bones:
        p, names = b.parent, []
        while p is not None:
            names.insert(0, p.name); p = p.parent
        chain[b.name] = names
    def entry(bone, joint):
        if joint not in chain:
            raise ValueError('Cascadeur template joint is missing: ' + joint)
        return {'Bone name': bone, 'Joint name': joint, 'Joint path': chain[joint]}
    titles = {}
    for title, section, pairs in TEMPLATE:
        titles.setdefault(title, []).append({'Section': section, 'Names': [entry(b, j) for b, j in pairs]})
    for side, title, s in (('Left', 'Left hand', 'l'), ('Right', 'Right hand', 'r')):
        sections = []
        for section, bone, finger in FINGERS:
            names = [f'{side}Hand{finger}{k}' for k in (1, 2, 3)]
            if all(n in chain for n in names):
                sections.append({'Section': section, 'Names': [entry(f'{bone}_{s}_{k}', n) for k, n in zip((1, 2, 3), names)]})
        if len(sections) == len(FINGERS):
            titles[title] = sections
    doc = {'Document': [{'Title': t, 'Sections': s} for t, s in titles.items()], 'Settings': {'Is align pelvis': False}}
    path.write_text(json.dumps(doc, indent=1), encoding='utf-8')


def export(work):
    source, target, template = work / 'source.fbx', work / 'cascadeur.fbx', work / 'cascadeur.qrigcasc'
    bpy.ops.wm.read_factory_settings(use_empty=True)
    progress(0, 'Loading skeleton for Cascadeur')
    bpy.ops.import_scene.fbx(filepath=str(source), anim_offset=0, automatic_bone_orientation=False,
                             use_prepost_rot=True, ignore_leaf_bones=True)
    scene = bpy.context.scene
    arms = [o for o in scene.objects if o.type == 'ARMATURE']
    if len(arms) != 1 or arms[0].animation_data is None or arms[0].animation_data.action is None:
        raise ValueError('Expected one animated source armature for the Cascadeur FBX.')
    arm = arms[0]
    bpy.context.view_layer.objects.active = arm
    action = arm.animation_data.action
    fps_base = scene.render.fps_base
    if fps_base != 1.0:
        # Blender 4.5 imports key times using render.fps alone (fbx_compatibility_scene.py).
        for curve in fcurves_of(action):
            for key in curve.keyframe_points:
                key.co.x /= fps_base
                key.handle_left.x /= fps_base
                key.handle_right.x /= fps_base
            curve.update()
    first, last = (int(round(x)) for x in action.frame_range)
    frames = list(range(first, last + 1))
    scene.frame_start, scene.frame_end = first, last

    bones = arm.data.bones
    if 'LeftShin' in bones and 'RightShin' in bones:
        temp = {}
        for old, new in NATIVE77.items():
            if old in bones:
                bones[old].name = '__tmp__' + new; temp['__tmp__' + new] = new
        for t, new in temp.items():
            bones[t].name = new

    progress(1, 'Making elbows and knees pure hinges')
    names, pose = sample(arm, frames)
    joints = {side + lower: (side + u, side + lower, side + e, deg)
              for side in ('Left', 'Right') for u, lower, e, deg in LIMBS
              if all(side + n in names for n in (u, lower, e))}
    if all(n in names for n in NECK[:3]):
        joints[NECK[1]] = NECK
    hinges = limb_hinges(names, pose, joints)
    bend_rest(arm, joints, hinges)
    rest = np.array([np.array(arm.data.bones[n].matrix_local) for n in names])
    pose, report = pure_hinge(names, pose, rest, joints, hinges)
    write_keys(arm, names, pose, frames)

    progress(2, 'Writing Cascadeur FBX')
    # Blender writes each bone's default transform from the pose shown at export time,
    # and Cascadeur rigs that pose. Show the rest pose on a frame outside the baked range.
    rest_frame = first - 1
    for fc in fcurves_of(arm.animation_data.action):
        value = 1.0 if (fc.data_path.endswith('scale') or (fc.data_path.endswith('rotation_quaternion') and fc.array_index == 0)) else 0.0
        fc.keyframe_points.insert(rest_frame, value, options={'FAST'}).interpolation = 'CONSTANT'
        fc.update()
    scene.frame_start, scene.frame_end = first, last
    scene.frame_set(rest_frame)
    bpy.ops.object.select_all(action='DESELECT')
    arm.select_set(True)
    result = bpy.ops.export_scene.fbx(
        filepath=str(target), use_selection=True, object_types={'ARMATURE'},
        axis_forward='-Z', axis_up='Y', add_leaf_bones=False, primary_bone_axis='Y', secondary_bone_axis='X',
        bake_anim=True, bake_anim_use_all_bones=True, bake_anim_use_all_actions=False,
        bake_anim_use_nla_strips=False, bake_anim_step=1.0, bake_anim_simplify_factor=0.0)
    if result != {'FINISHED'}:
        raise RuntimeError('Blender did not finish writing the Cascadeur FBX.')
    write_template(arm, template)
    progress(4, 'Cascadeur FBX written')
    (work / 'cascadeur.json').write_text(json.dumps(dict(
        hinges={k: (None if v is None else [round(float(x), 4) for x in v]) for k, v in hinges.items()},
        ends=report, bones=len(names), frames=len(frames))), encoding='utf-8')


if __name__ == '__main__':
    export(Path(sys.argv[sys.argv.index('--') + 1]))
