"""Apply ARKit eye-look coefficients to the independent PMX eye bones."""
import numpy as np

from .blender_face import key_name, read_face_track
from .pmx_face import native_key, vertex_morph_names


def gaze_angles(channels, weights, morphs):
    """Return subject-left yaw and upward pitch in radians for each eye."""
    direct = {key_name(name) for name in morphs}
    signals = {key_name(name): weights[:, i] for i, name in enumerate(channels)
               if key_name(name) not in direct}
    zero = np.zeros(len(weights), dtype=np.float32)
    result = {}
    for eye, outward in (('Left', 1), ('Right', -1)):
        names = [f'eyelook{direction}{eye.lower()}' for direction in ('out', 'in', 'up', 'down')]
        if any(name in signals for name in names):
            out, inward, up, down = (signals.get(name, zero) for name in names)
            # The coefficients express relative motion, so use bounded angular gains.
            result[eye] = np.deg2rad(np.column_stack(((out - inward) * (22 * outward),
                                                      (up - down) * 15)))
    return result


def bake_gaze(scene, arm, path, start, end):
    """Add eye curves to the current process's loaded body action."""
    from mathutils import Quaternion, Vector
    from .blender_bake import curves

    channels, weights = read_face_track(path, end - start + 1)
    angles = gaze_angles(channels, weights, vertex_morph_names(scene.objects))
    animation = arm.animation_data
    if not angles or animation is None or animation.action is None:
        return set()
    fcurves = curves(animation.action)
    animated_paths = {curve.data_path for curve in fcurves}
    animated_paths.update(curve.data_path for curve in animation.drivers)
    aliases = {
        'Left': ('左目', '目.l', 'lefteye', 'eye_l'),
        'Right': ('右目', '目.r', 'righteye', 'eye_r'),
    }
    coordinates = np.empty((len(weights), 2), dtype=np.float32)
    coordinates[:, 0] = np.arange(start, end + 1)
    keyed = set()
    for eye, samples in angles.items():
        accepted_names = aliases[eye]
        bones = [bone for bone in arm.pose.bones
                 if not getattr(bone, 'is_mmd_shadow_bone', False)
                 and (native_key(bone.name) in accepted_names
                      or native_key(getattr(getattr(bone, 'mmd_bone', None), 'name_j', '')) in accepted_names)]
        if len(bones) != 1:
            continue
        bone = bones[0]
        rotation_path = bone.path_from_id('rotation_quaternion')
        if any(bone.path_from_id(property_name) in animated_paths for property_name in
               ('rotation_quaternion', 'rotation_euler', 'rotation_axis_angle')):
            continue
        base = bone.matrix_basis.to_quaternion().normalized()
        # Imported PMX rest axes are +X toward the subject's left, -Y forward,
        # and +Z up. Convert those axes through each eye's own bind rotation.
        bind = bone.bone.matrix_local.to_quaternion().normalized()
        inverse_bind = bind.inverted()
        yaw_axis = inverse_bind @ Vector((0, 0, 1))
        pitch_axis = inverse_bind @ Vector((-1, 0, 0))
        bone.rotation_mode = 'QUATERNION'
        values = np.asarray([tuple(base @ Quaternion(yaw_axis, float(yaw))
                                   @ Quaternion(pitch_axis, float(pitch)))
                             for yaw, pitch in samples], dtype=np.float32)
        for i in range(4):
            curve = fcurves.new(rotation_path, index=i)
            coordinates[:, 1] = values[:, i]
            curve.keyframe_points.add(len(values))
            curve.keyframe_points.foreach_set('co', coordinates.ravel())
            for point in curve.keyframe_points:
                point.interpolation = 'LINEAR'
            curve.update()
        keyed.add(bone.name)
    return keyed
