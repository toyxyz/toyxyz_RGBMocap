"""Blender background pass: rewrite a source FBX for Cascadeur's Quick Rigging.

- Native77 (GEM-X SOMA) bones get Mixamo names (LeftUpLeg is the thigh, LeftLeg the shin).
- Each elbow, knee and the middle neck joint becomes a pure hinge: the upper bone rolls about its segment and
  the lower bone turns about one fixed axis. Joint and end bone keep their world transforms.
  The axis is the main normal of the plane the joint bends in; SMPL exports also pass their mesh-calibrated
  axes (hinge_axes.json), used when that plane is not well defined. A joint without a valid axis is left unchanged.
- The rest pose bends each joint by a fixed angle about that axis, so the plane Quick Rigging takes from the
  rest pose is the plane the motion bends in.
- No leaf bones. A .qrigcasc template that maps the skeleton is written beside the FBX.

prepare() and write_template() also serve imported characters (retarget/blender_io.py), whose bones play the
Mixamo roles through a role map; with a skinned mesh the bind pose is kept and the rest bend is only shown.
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
MIN_FRAMES = 5  # frames that must show the axis
MIN_PLANE_SHARE = 0.8  # share of the bend-normal spread along the estimated axis
MIN_FLEXION_SHARE = 0.8  # share of the bend on the flexion side of the axis
MAX_TURNED_SHARE = 0.1  # share of frames whose bend plane may turn more than 90 degrees away from the hinge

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


def unit(v):
    n = float(np.linalg.norm(v))
    return v / n if np.isfinite(n) and n > 1e-9 else None


def rotation_vector(r):
    """Axis times angle of a rotation matrix."""
    angle = math.acos(min(1.0, max(-1.0, (float(np.trace(r)) - 1.0) / 2.0)))
    if angle < 1e-7:
        return np.zeros(3)
    if angle > math.pi - 1e-3:
        w, v = np.linalg.eigh((r + r.T) / 2.0)
        return v[:, -1] * angle
    return np.array((r[2, 1] - r[1, 2], r[0, 2] - r[2, 0], r[1, 0] - r[0, 1])) / (2.0 * math.sin(angle)) * angle


def principal_axis(vectors, weights):
    """Sign-free main direction of unit vectors (opposite vectors agree instead of cancelling) and its share."""
    m = np.einsum('n,ni,nj->ij', weights, vectors, vectors)
    values, axes = np.linalg.eigh(m)
    return axes[:, -1], float(values[-1] / max(values.sum(), 1e-12))


def segments(pose, u, l, e):
    s1 = pose[:, l, :3, 3] - pose[:, u, :3, 3]
    s2 = pose[:, e, :3, 3] - pose[:, l, :3, 3]
    return s1, s2


def find_hinge(names, pose, joint, given=None):
    """Hinge axis of one joint in its upper bone's frame, perpendicular to the upper segment, on the flexion side.

    The axis is the main normal of the plane the joint bends in (sign-free, so opposite normals cannot cancel):
    Quick Rigging takes its hinge from that plane, and it needs the least upper-bone roll. given, the
    mesh-calibrated axis in the upper bone's frame (SMPL exports), is used when that plane is not well defined.
    Returns (axis or None, report).
    """
    u, l, e = (names.index(n) for n in joint[:3])
    U = pose[:, u, :3, :3]
    s1, s2 = segments(pose, u, l, e)
    lengths = np.linalg.norm(s1, axis=1), np.linalg.norm(s2, axis=1)
    if not (np.isfinite(pose[:, (u, l, e)]).all() and lengths[0].min() > 1e-6 and lengths[1].min() > 1e-6):
        return None, dict(skipped='degenerate segments')
    a1 = unit(np.einsum('fji,fj->i', U, s1 / lengths[0][:, None]))  # upper segment in the upper frame
    if a1 is None:
        return None, dict(skipped='degenerate segments')
    cross = np.cross(s1 / lengths[0][:, None], s2 / lengths[1][:, None])
    sines = np.linalg.norm(cross, axis=1)
    bent = sines >= MIN_SIN
    normals = np.einsum('fji,fj->fi', U[bent], cross[bent] / sines[bent][:, None])  # bend normals, upper frame
    weights = sines[bent]
    if len(normals) < MIN_FRAMES:
        return None, dict(skipped='the joint never bends enough to show its axis')
    plane, share = principal_axis(normals, weights)
    report = dict(plane_share=round(share, 3))
    if share >= MIN_PLANE_SHARE:
        axis = plane
        report['source'] = 'bend plane'
    else:
        calibrated = None if given is None else np.asarray(given, float)
        if calibrated is None or calibrated.shape != (3,) or not np.isfinite(calibrated).all() or unit(calibrated) is None:
            return None, dict(skipped=f'the bend plane wanders ({share:.2f} of the spread on one axis) '
                                      'and no calibrated axis is available')
        axis = unit(calibrated)
        report['source'] = 'calibrated'
    h = unit(axis - a1 * float(axis @ a1))
    if h is None:
        return None, dict(skipped='the axis runs along the upper bone')
    report['tilt_deg'] = round(math.degrees(math.acos(min(1.0, abs(float(axis @ h))))), 3)
    report['off_bend_plane_deg'] = round(math.degrees(math.acos(min(1.0, abs(float(plane @ h))))), 2)
    if weights @ np.sign(normals @ h) < 0:
        h = -h
    flexion = float(weights[(normals @ h) > 0].sum() / weights.sum())
    if flexion < MIN_FLEXION_SHARE:
        return None, dict(skipped=f'the joint bends to both sides ({flexion:.2f} on one side)')
    report['flexion_share'] = round(flexion, 3)
    return h, report


def hinge_offset(names, pose, joint, h):
    """Lower bone frame relative to the hinge: lower = upper @ roll(h, theta) @ offset, for the source's mean twist.

    The offset maps the lower segment onto the upper segment, so theta is the bend between the two segments.
    """
    u, l, e = (names.index(n) for n in joint[:3])
    U, L = pose[:, u, :3, :3], pose[:, l, :3, :3]
    s1, s2 = segments(pose, u, l, e)
    a1 = unit(np.einsum('fji,fj->i', U, s1 / np.linalg.norm(s1, axis=1)[:, None]))
    b2 = unit(np.einsum('fji,fj->i', L, s2 / np.linalg.norm(s2, axis=1)[:, None]))  # lower segment, lower frame
    total = np.zeros((3, 3))
    for i in range(len(pose)):
        d1, d2 = s1[i] / np.linalg.norm(s1[i]), s2[i] / np.linalg.norm(s2[i])
        theta = signed_angle(d1, d2 - (U[i] @ h) * float(d2 @ (U[i] @ h)), U[i] @ h)
        total += roll(h, -theta) @ U[i].T @ L[i]
    w, _, vt = np.linalg.svd(total)
    offset = w @ np.diag((1.0, 1.0, np.linalg.det(w @ vt))) @ vt
    c = offset @ b2
    fix = roll(np.cross(c, a1), math.atan2(np.linalg.norm(np.cross(c, a1)), float(c @ a1))) if np.linalg.norm(np.cross(c, a1)) > 1e-9 else np.eye(3)
    return fix @ offset, a1, b2


def hinge_joints(roles, parents):
    """Hinge joints of the skeleton: key (the Mixamo role of the lower bone) -> (upper, lower, end bone, rest bend).

    roles maps Mixamo role names to bone names. Neck1, the middle neck joint, is the bone between Neck and Head.
    """
    roles = dict(roles)
    neck, head = roles.get('Neck'), roles.get('Head')
    if 'Neck1' not in roles and neck and head:
        middle = parents.get(head)
        if middle not in (None, neck) and parents.get(middle) == neck:
            roles['Neck1'] = middle
    joints = {}
    for side in ('Left', 'Right'):
        for u, lower, e, degrees in LIMBS:
            bones = [roles.get(side + n) for n in (u, lower, e)]
            if all(bones):
                joints[side + lower] = (*bones, degrees)
    bones = [roles.get(n) for n in NECK[:3]]
    if all(bones):
        joints[NECK[1]] = (*bones, NECK[3])
    return joints


def bent_rest(arm, joints, hinges, offsets):
    """Armature-space rest matrices with each lower bone exactly at its limb's rest bend about the hinge (its subtree
    follows rigidly), so the plane Quick Rigging sees in the rest pose is the plane the motion bends in.
    Returns (matrices of every bone, names of the bones that moved)."""
    out = {b.name: np.array(b.matrix_local) for b in arm.data.bones}
    moved = set()
    for key, h in hinges.items():
        if h is None:
            continue
        u, l, _, degrees = joints[key]
        target = out[u][:3, :3] @ roll(h, math.radians(degrees)) @ offsets[key][0]
        r = target @ out[l][:3, :3].T
        pivot = out[l][:3, 3]
        t = np.eye(4); t[:3, :3] = r; t[:3, 3] = pivot - r @ pivot
        chain = [l] + [b.name for b in arm.data.bones[l].children_recursive]
        for n in chain:
            out[n] = t @ out[n]
        moved.update(chain)
    return out, moved


def set_rest(arm, matrices):
    """Give the named bones these armature-space rest matrices, keeping their lengths."""
    from mathutils import Matrix
    bpy.ops.object.mode_set(mode='EDIT')
    bones = [arm.data.edit_bones[n] for n in matrices]
    lengths = {b.name: b.length for b in bones}
    connected = {b.name: b.use_connect for b in bones}
    for b in bones:
        b.use_connect = False
    for b in bones:
        b.matrix = Matrix(matrices[b.name].tolist())
        b.length = lengths[b.name]
    for b in bones:
        # Only a moved chain's first bone reconnects; reconnecting its children would snap them onto their parents.
        if b.parent is None or b.parent.name not in matrices:
            b.use_connect = connected[b.name]
    bpy.ops.object.mode_set(mode='OBJECT')


def hinge_rolls(names, pose, joint, h, a1):
    """Per-frame roll of the upper bone about its segment that lines the hinge up with the bend plane,
    or None when no frame bends enough to show the plane."""
    u, l, e = (names.index(n) for n in joint[:3])
    n_frames = len(pose)
    phis = np.full(n_frames, np.nan)
    for i in range(n_frames):
        U = pose[i, u, :3, :3]
        d1 = U @ a1
        d2 = unit(pose[i, e, :3, 3] - pose[i, l, :3, 3])
        c = np.cross(d1, d2)
        if np.linalg.norm(c) >= MIN_SIN:
            phis[i] = signed_angle(U @ h, c / np.linalg.norm(c), d1)
    good = np.flatnonzero(~np.isnan(phis))
    if len(good) == 0:
        return None
    # The roll only lines the hinge up with the bend plane; which side the joint bends to is the sign of
    # theta. A frame bent the other way flips the bend normal by 180 degrees, so the roll is taken modulo
    # 180 degrees and kept continuous: the axis stays put and theta turns negative instead of the limb flipping.
    folded = (phis[good] + math.pi / 2) % math.pi - math.pi / 2
    return np.interp(np.arange(n_frames), good, np.unwrap(folded, period=math.pi))


def drop_turned_hinges(names, pose, joints, hinges, offsets, axes):
    """Rolls for each hinge. A joint whose bend plane turns more than 90 degrees from the hinge on a large
    share of frames has no single hinge (the roll would carry a half turn to the end of the clip): it is
    left unchanged, like a joint without a clear axis."""
    rolls = {}
    for key in list(offsets):
        phis = hinge_rolls(names, pose, joints[key], hinges[key], offsets[key][1])
        if phis is None:
            continue
        turned = float(np.mean(np.abs(phis) > math.pi / 2))
        if turned > MAX_TURNED_SHARE:
            axes[key]['skipped'] = f'its bend plane turns more than 90 degrees from the hinge on {turned:.0%} of frames'
            hinges[key] = None
            del offsets[key]
            print(f'Cascadeur profile: {key} left unchanged: {axes[key]["skipped"]}.', flush=True)
            continue
        rolls[key] = phis
    return rolls


def pure_hinge(names, pose, joints, hinges, offsets, rolls):
    """Rewrite upper and lower bones so each joint only turns about its hinge: the upper bone rolls about its
    segment, the lower bone is upper @ roll(h, theta) @ offset. Joint and end bone keep their world transforms."""
    pose = pose.copy()
    report = {}
    for key, phis in rolls.items():
        h = hinges[key]
        u, l, e = (names.index(n) for n in joints[key][:3])
        offset, a1, b2 = offsets[key]
        n_frames = len(pose)
        end_shift = roll_max = turn_max = 0.0
        for i in range(n_frames):
            U, L = pose[i, u, :3, :3], pose[i, l, :3, :3]
            d1 = U @ a1
            U2 = roll(d1, phis[i]) @ U
            axis = U2 @ h
            d2 = unit(pose[i, e, :3, 3] - pose[i, l, :3, 3])
            theta = signed_angle(d1, d2 - axis * float(d2 @ axis), axis)
            L2 = U2 @ roll(h, theta) @ offset
            length = np.linalg.norm(pose[i, e, :3, 3] - pose[i, l, :3, 3])
            end_shift = max(end_shift, float(np.linalg.norm(pose[i, l, :3, 3] + L2 @ b2 * length - pose[i, e, :3, 3])))
            roll_max = max(roll_max, abs(math.degrees(phis[i])))
            turn_max = max(turn_max, math.degrees(np.linalg.norm(rotation_vector(L.T @ L2))))
            pose[i, u, :3, :3] = U2
            pose[i, l, :3, :3] = L2
        if not np.isfinite(pose[:, (u, l)]).all():
            raise ValueError(f'The {key} hinge produced non-finite bones.')
        report[key] = dict(end_shift_m=round(end_shift, 5), upper_roll_max_deg=round(roll_max, 2),
                           lower_change_max_deg=round(turn_max, 2))
    return pose, report


def write_keys(arm, names, pose, frames):
    """Key every bone so its armature-space matrix equals pose (hands and children keep theirs).
    The first frame holds its key (constant interpolation): it is the rest pose shown before the motion."""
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
                fc.keyframe_points[0].interpolation = 'CONSTANT'
                fc.update()


def prepare(arm, frames, roles, given=None, *, keep_bind=False):
    """Make the elbows, knees and middle neck joint of arm pure hinges over frames and key the result, with the
    bent rest pose keyed on the frame before the motion (show it while exporting: Cascadeur rigs that pose).

    roles maps Mixamo role names to bone names; given holds mesh-calibrated hinge axes by joint key.
    The bent rest also becomes the armature rest, unless keep_bind: a skinned mesh keeps the bind pose it was
    weighted in, and the bend is then only the pose shown at export.
    Constraints are removed once sampled, so the keys alone drive the bones.
    """
    names, pose = sample(arm, frames)
    for bone in arm.pose.bones:
        for constraint in list(bone.constraints):
            bone.constraints.remove(constraint)
    parents = {b.name: (b.parent.name if b.parent else None) for b in arm.data.bones}
    joints = hinge_joints(roles, parents)
    given = given or {}
    hinges, axes = {}, {}
    for key, joint in joints.items():
        hinges[key], axes[key] = find_hinge(names, pose, joint, given.get(key))
        if hinges[key] is None:
            print(f'Cascadeur profile: {key} left unchanged: {axes[key]["skipped"]}.', flush=True)
    offsets = {key: hinge_offset(names, pose, joints[key], h) for key, h in hinges.items() if h is not None}
    rolls = drop_turned_hinges(names, pose, joints, hinges, offsets, axes)
    bent, moved = bent_rest(arm, joints, hinges, offsets)
    if not keep_bind:
        set_rest(arm, {n: bent[n] for n in moved})
    pose, report = pure_hinge(names, pose, joints, hinges, offsets, rolls)
    rest_pose = np.array([bent[n] for n in names])[None]
    write_keys(arm, names, np.concatenate((rest_pose, pose)), [frames[0] - 1, *frames])
    return dict(hinges={k: (None if v is None else [round(float(x), 4) for x in v]) for k, v in hinges.items()},
                axes=axes, ends=report, bones=len(names), frames=len(frames))


def write_template(arm, path, roles):
    """Quick Rigging template mapping Cascadeur's rig points to the bones that play each Mixamo role."""
    chain = {}
    for b in arm.data.bones:
        p, names = b.parent, []
        while p is not None:
            names.insert(0, p.name); p = p.parent
        chain[b.name] = names
    def entry(bone, role):
        joint = roles.get(role)
        if joint not in chain:
            raise ValueError('Cascadeur template joint is missing: ' + role)
        return {'Bone name': bone, 'Joint name': joint, 'Joint path': chain[joint]}
    titles = {}
    for title, section, pairs in TEMPLATE:
        titles.setdefault(title, []).append({'Section': section, 'Names': [entry(b, j) for b, j in pairs]})
    for side, title, s in (('Left', 'Left hand', 'l'), ('Right', 'Right hand', 'r')):
        sections = []
        for section, bone, finger in FINGERS:
            names = [f'{side}Hand{finger}{k}' for k in (1, 2, 3)]
            if all(roles.get(n) in chain for n in names):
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
    native77 = 'LeftShin' in bones and 'RightShin' in bones
    if native77:
        temp = {}
        for old, new in NATIVE77.items():
            if old in bones:
                bones[old].name = '__tmp__' + new; temp['__tmp__' + new] = new
        for t, new in temp.items():
            bones[t].name = new
    roles = {b.name: b.name for b in bones}  # Mixamo names

    progress(1, 'Making elbows and knees pure hinges')
    given_file = work / 'hinge_axes.json'
    given = json.loads(given_file.read_text(encoding='utf-8')) if given_file.is_file() else {}
    report = prepare(arm, frames, roles, given)

    progress(2, 'Writing Cascadeur FBX')
    scene.frame_start, scene.frame_end = first, last
    scene.frame_set(first - 1)
    bpy.ops.object.select_all(action='DESELECT')
    arm.select_set(True)
    result = bpy.ops.export_scene.fbx(
        filepath=str(target), use_selection=True, object_types={'ARMATURE'},
        axis_forward='-Z', axis_up='Y', add_leaf_bones=False, primary_bone_axis='Y', secondary_bone_axis='X',
        bake_anim=True, bake_anim_use_all_bones=True, bake_anim_use_all_actions=False,
        bake_anim_use_nla_strips=False, bake_anim_step=1.0, bake_anim_simplify_factor=0.0)
    if result != {'FINISHED'}:
        raise RuntimeError('Blender did not finish writing the Cascadeur FBX.')
    write_template(arm, template, roles)
    progress(4, 'Cascadeur FBX written')
    (work / 'cascadeur.json').write_text(json.dumps(report), encoding='utf-8')


if __name__ == '__main__':
    export(Path(sys.argv[sys.argv.index('--') + 1]))
