"""Add editable foot goals to the exported FK baseline for standard PMX legs."""
from dataclasses import dataclass
import math
import unicodedata

import bpy
from mathutils import Matrix

from .file_paths import io_path


@dataclass
class IkTarget:
    control: object
    effector: object
    bind_basis: object
    converter: object

    def position(self):
        return self.effector.matrix @ self.bind_basis.translation

    def local_basis(self, pose):
        control = self.control
        return control.bone.convert_local_to_pose(
            pose, control.bone.matrix_local,
            parent_matrix=control.parent.matrix,
            parent_matrix_local=control.parent.bone.matrix_local, invert=True)

    def local_offset(self, position):
        return self.local_basis(Matrix.Translation(position)).translation

    def follow_effector(self):
        # Use the rest-axis offset so the controller's child toe goal swings
        # with the FK foot, including on rigs with differently rolled bones.
        return self.local_basis(self.effector.matrix @ self.bind_basis)


@dataclass
class Leg:
    name: str
    target: IkTarget
    thigh: object
    knee: object
    ankle: object
    ankle_converter: object
    foot_bones: tuple
    toe: IkTarget | None

    @property
    def joints(self):
        return self.thigh, self.knee, self.ankle


def native_name(bone):
    return bone.mmd_bone.name_j or bone.name


def writable_control(control, motion):
    from .vmd_export import name_bytes

    name = native_name(control)
    try:
        name_bytes(name, 15)
    except ValueError:
        return False
    meta = control.mmd_bone
    return (control.parent is not None and name not in motion.boneAnimation
            and not (meta.has_additional_rotation or meta.has_additional_location)
            and not any(not c.mute and c.influence > 0 for c in control.constraints))


def ik_target(arm, motion, names, owner, count, scale, converter):
    controls, effectors = names
    if len(controls) != 1 or len(effectors) != 1:
        return None
    control, effector = controls[0], effectors[0]
    if effector.parent != owner or not writable_control(control, motion):
        return None
    if not any(c.type == 'IK' and c.target == arm and c.subtarget == control.name
               and c.chain_count == count and c.is_valid for c in owner.constraints):
        return None
    if not any(c.type == 'DAMPED_TRACK' and c.target == arm
               and c.name.startswith('mmd_ik_target') and c.subtarget in (owner.name, control.name)
               for c in effector.constraints):
        return None
    bind_basis = effector.bone.matrix_local.inverted() @ control.bone.matrix_local
    return IkTarget(control, effector, bind_basis, converter(control, 1. / scale, invert=True))


def find_legs(arm, motion, scale, converter):
    names = {}
    for bone in arm.pose.bones:
        if not bone.is_mmd_shadow_bone:
            names.setdefault(unicodedata.normalize('NFKC', native_name(bone)), []).append(bone)
    legs = []
    for side in '左右':
        hip_names, knee_names, ankle_names, foot_controls, toe_controls, toe_names = (
            names.get(side + suffix, ()) for suffix in ('足', 'ひざ', '足首', '足IK', 'つま先IK', 'つま先')
        )
        if len(hip_names) != 1 or len(knee_names) != 1:
            continue
        thigh, knee = hip_names[0], knee_names[0]
        target = ik_target(arm, motion, (foot_controls, ankle_names), knee, 2, scale, converter)
        if target is None or knee.parent != thigh:
            continue
        control, ankle = target.control, target.effector
        if any(native_name(bone) not in motion.boneAnimation for bone in (thigh, knee, ankle)):
            continue
        if any(bone in control.parent_recursive for bone in (thigh, knee, ankle)):
            continue
        if ankle.mmd_bone.has_additional_rotation or ankle.mmd_bone.has_additional_location:
            continue
        # Some PMX models skin the whole shoe to a separate append chain.
        # Verify that its orientation survives IK as well as the ankle's.
        deform = [bone for bone in arm.pose.bones if not bone.is_mmd_shadow_bone
                  and bone.mmd_bone.has_additional_rotation
                  and bone.mmd_bone.additional_transform_bone == ankle.name]
        foot_bones = {ankle.name: ankle}
        for bone in (ankle, *deform):
            foot_bones[bone.name] = bone
            foot_bones.update((child.name, child) for child in bone.children_recursive
                              if not child.is_mmd_shadow_bone and child.bone.use_deform)
        toe = ik_target(arm, motion, (toe_controls, toe_names), ankle, 1, scale, converter)
        if toe is not None:
            grants = [bone.mmd_bone for bone in arm.pose.bones if not bone.is_mmd_shadow_bone
                      and bone.mmd_bone.additional_transform_bone == toe.control.name]
            if toe.control.parent != control or toe.control.children or any(
                    meta.has_additional_rotation or meta.has_additional_location for meta in grants):
                toe = None
        legs.append(Leg(native_name(control), target, thigh, knee, ankle,
                        converter(ankle, 1. / scale, invert=True), tuple(foot_bones.values()), toe))
    return legs


def compatible_pose(before, after, *, require_bend=True):
    """Keep the source-informed knee plane, including its twist near extension."""
    hip, knee, ankle = (matrix.translation for matrix in before)
    femur, shin = knee - hip, ankle - knee
    length = femur.length + shin.length
    if femur.length < 1e-6 or shin.length < 1e-6:
        return False
    if require_bend and femur.angle(shin) < math.radians(3.):
        return False
    if (after[2].translation - ankle).length > min(.003, .005 * length):
        return False
    if (after[1].translation - knee).length > min(.020, .03 * length):
        return False
    for original, solved in zip(before, after):
        agreement = abs(original.to_quaternion().dot(solved.to_quaternion()))
        if agreement < math.cos(math.radians(5.) * .5):
            return False
    return True


def preserve_ankle_rotation(ankle, original):
    """Cancel the shin's IK rotation change in the ankle's keyed local rotation."""
    location, rotation, scale = ankle.matrix_basis.decompose()
    offset = ankle.matrix.to_quaternion().rotation_difference(original)
    rotation = (rotation @ offset).normalized()
    ankle.matrix_basis = Matrix.LocRotScale(location, rotation, scale)
    return rotation


def stable_ranges(samples):
    """Drop abrupt changes and switch modes only near the baked knee position."""
    max_step = .008
    accepted = list(samples)
    for i, (left, right) in enumerate(zip(samples, samples[1:])):
        if left is not None and right is not None and (right - left).length > max_step:
            accepted[i] = accepted[i + 1] = None
    flags = [False] * len(samples)
    first = 0
    for end, delta in enumerate([*accepted, None]):
        if delta is None:
            start, stop = first, end
            while 0 < start < stop and accepted[start].length > max_step:
                start += 1
            while start < stop < len(samples) and accepted[stop - 1].length > max_step:
                stop -= 1
            if stop - start >= 4:
                flags[start:stop] = [True] * (stop - start)
            first = end + 1
    if flags and flags[0] and not all(flags):
        # Importers that only apply the first IK state should start a mixed
        # track in FK. Recheck the new start boundary and minimum span.
        return stable_ranges([None, *samples[1:]])
    return flags


def write_targets(motion, target, track, rotations=None):
    from mmd_tools.core.vmd import BoneFrameKey

    linear = ([20] * 8 + [107] * 8) * 4
    keys = motion.boneAnimation[native_name(target.control)]
    previous = None
    for frame, location in enumerate(track):
        key = BoneFrameKey()
        key.frame_number = frame
        key.location = location
        key.rotation = rotations[frame] if rotations is not None else (0., 0., 0., 1.)
        if previous is not None and sum(a * b for a, b in zip(previous, key.rotation)) < 0:
            key.rotation = tuple(-value for value in key.rotation)
        previous = key.rotation
        key.interp = linear
        keys.append(key)


def vmd_rotation(converter, rotation):
    q = converter.convert_rotation((rotation.x, rotation.y, rotation.z, rotation.w))
    return q.x, q.y, q.z, q.w


def foot_preserved(leg, reference):
    return all(abs(q.dot(bone.matrix.to_quaternion())) >= math.cos(math.radians(.75) * .5)
               for bone, q in zip(leg.foot_bones, reference))


def add_foot_ik(path, rest, scale, count):
    from mmd_tools.core.vmd import File, PropertyFrameKey
    from mmd_tools.core.vmd.importer import BoneConverter, VMDImporter
    from mmd_tools.utils import makePmxBoneMap

    if not rest.is_file():
        return 'Foot IK unavailable for this take. Exported the baked FK motion.'
    path = io_path(path)
    motion = File()
    motion.load(filepath=path)
    bpy.ops.wm.open_mainfile(filepath=io_path(rest), load_ui=False)
    arm = next((obj for obj in bpy.context.scene.objects if obj.type == 'ARMATURE'), None)
    if arm is None:
        return 'Foot IK unavailable for this PMX rig. Exported the baked FK motion.'
    legs = find_legs(arm, motion, scale, BoneConverter)
    if not legs:
        return 'No compatible PMX foot IK chains. Exported the baked FK motion.'

    scene = bpy.context.scene
    scene.frame_set(1)
    VMDImporter(path, scale=scale, bone_mapper=makePmxBoneMap, frame_margin=0).assign(arm)
    if any(target.control.mmd_ik_toggle for leg in legs
           for target in (leg.target, leg.toe) if target is not None):
        return 'Could not disable IK in the reference pose. Exported the baked FK motion.'
    locations = [[] for _ in legs]
    foot_rotations = [[] for _ in legs]
    toes = [[] for _ in legs]
    rotations = [[] for _ in legs]
    safe = [[] for _ in legs]
    toe_safe = [[] for _ in legs]
    reference_tracks = [[] if leg.toe is not None else None for leg in legs]
    reference_knees = [None] * len(legs)
    for frame in range(count):
        scene.frame_set(frame + 1)
        bpy.context.view_layer.update()
        before = [[arm.matrix_world @ bone.matrix for bone in leg.joints] for leg in legs]
        foot_reference = [[bone.matrix.to_quaternion() for bone in leg.foot_bones] for leg in legs]
        ankle_bases = [leg.ankle.matrix_basis.copy() for leg in legs]
        knee_bases = [leg.knee.matrix_basis.copy() for leg in legs]
        toe_goals = [leg.toe.position() if leg.toe is not None else None for leg in legs]
        for leg, track, angles in zip(legs, locations, foot_rotations):
            target = leg.target
            basis = target.follow_effector()
            track.append(tuple(target.converter.convert_location(basis.translation)))
            angles.append(vmd_rotation(target.converter, basis.to_quaternion()))
            target.control.matrix_basis = basis
            target.control.mmd_ik_toggle = True
        bpy.context.view_layer.update()
        for leg, goal, track in zip(legs, toe_goals, toes):
            if goal is not None:
                # This target stays neutral if a player leaves toe IK on. Its
                # parent is the animated foot controller, so encode it after
                # updating that controller, even on frames that will use FK.
                offset = leg.toe.local_offset(goal)
                track.append(tuple(leg.toe.converter.convert_location(offset)))
                leg.toe.control.location = offset
        ankle_agreement = []
        for leg, reference, track in zip(legs, foot_reference, rotations):
            ankle_agreement.append(abs(leg.ankle.matrix.to_quaternion().dot(reference[0])))
            q = preserve_ankle_rotation(leg.ankle, reference[0])
            track.append(vmd_rotation(leg.ankle_converter, q))
        bpy.context.view_layer.update()
        for leg, reference, foot, ankle_basis, flags, agreement in zip(
                legs, before, foot_reference, ankle_bases, safe, ankle_agreement):
            after = [arm.matrix_world @ bone.matrix for bone in leg.joints]
            delta = after[1].translation - reference[1].translation
            # Bound the correction on legacy players that retain the first FK
            # state throughout a mixed track.
            compatible = agreement >= math.cos(math.radians(5.) * .5) and compatible_pose(reference, after)
            flags.append(delta if compatible and foot_preserved(leg, foot) else None)
        if any(goal is not None for goal in toe_goals):
            for leg in legs:
                if leg.toe is not None:
                    leg.toe.control.mmd_ik_toggle = True
            bpy.context.view_layer.update()
            for leg, foot, flags in zip(legs, foot_reference, toe_safe):
                flags.append(leg.toe is not None and foot_preserved(leg, foot))
                if leg.toe is not None:
                    leg.toe.control.mmd_ik_toggle = False
                    leg.toe.control.matrix_basis.identity()
        # Try the reference layout for the whole take. The thigh keeps its
        # original FK keys while the knee solver starts from the rest pose.
        if any(track is not None for track in reference_tracks):
            for leg, track, ankle_basis in zip(legs, reference_tracks, ankle_bases):
                if track is not None:
                    leg.knee.matrix_basis.identity()
                    leg.ankle.matrix_basis = ankle_basis
            bpy.context.view_layer.update()
            for leg, foot, track in zip(legs, foot_reference, reference_tracks):
                if track is not None:
                    q = preserve_ankle_rotation(leg.ankle, foot[0])
                    track.append(vmd_rotation(leg.ankle_converter, q))
                    leg.toe.control.mmd_ik_toggle = True
            bpy.context.view_layer.update()
            for i, (leg, reference, foot, track) in enumerate(zip(legs, before, foot_reference, reference_tracks)):
                if track is not None:
                    after = [arm.matrix_world @ bone.matrix for bone in leg.joints]
                    knee_delta = after[1].translation - reference[1].translation
                    last_delta = reference_knees[i]
                    stepped = last_delta is not None and (knee_delta - last_delta).length > .008
                    if (stepped or not compatible_pose(reference, after, require_bend=False)
                            or not foot_preserved(leg, foot)):
                        reference_tracks[i] = None
                    reference_knees[i] = knee_delta
                    leg.toe.control.mmd_ik_toggle = False
        for leg, ankle_basis, knee_basis in zip(legs, ankle_bases, knee_bases):
            leg.target.control.mmd_ik_toggle = False
            leg.target.control.matrix_basis.identity()
            leg.ankle.matrix_basis = ankle_basis
            leg.knee.matrix_basis = knee_basis
        if frame % 120 == 0:
            print(f'CHARACTER: Checking foot IK {frame + 1}/{count}', flush=True)

    switches = {0: {}}
    results = []
    mixed = False
    for leg, track, angles, toe_track, ankle_rotations, samples, toe_checks, reference in zip(
            legs, locations, foot_rotations, toes, rotations, safe, toe_safe, reference_tracks):
        use_ik = [True] * count if reference is not None else stable_ranges(samples)
        if not any(use_ik):
            continue
        mixed |= not all(use_ik)
        if reference is not None:
            ankle_rotations = reference
            knee_keys = motion.boneAnimation[native_name(leg.knee)]
            knee_keys[:] = knee_keys[:1]
            knee_keys[0].location = (0., 0., 0.)
            knee_keys[0].rotation = (0., 0., 0., 1.)
            write_targets(motion, leg.toe, [(0., 0., 0.)])
        use_toe = reference is not None or (leg.toe is not None and len(toe_checks) == count and all(
            valid for enabled, valid in zip(use_ik, toe_checks) if enabled))
        results.append(f'{leg.name} {sum(use_ik)}/{count}' + (' with toe IK' if use_toe else ''))
        previous = None
        for key in motion.boneAnimation[native_name(leg.ankle)]:
            if use_ik[key.frame_number]:
                key.rotation = ankle_rotations[key.frame_number]
            if previous is not None and sum(a * b for a, b in zip(previous, key.rotation)) < 0:
                key.rotation = tuple(-value for value in key.rotation)
            previous = key.rotation
        write_targets(motion, leg.target, track, angles)
        if leg.toe is not None and reference is None:
            write_targets(motion, leg.toe, toe_track)
        controls = [leg.name]
        if use_toe:
            controls.append(native_name(leg.toe.control))
        switches[0].update(dict.fromkeys(controls, use_ik[0]))
        for frame in range(1, count):
            if use_ik[frame] != use_ik[frame - 1]:
                # Keep the previous value until the switch even in importers
                # that interpolate the IK property between keys.
                switches.setdefault(frame - 1, {}).update(dict.fromkeys(controls, use_ik[frame - 1]))
                switches.setdefault(frame, {}).update(dict.fromkeys(controls, use_ik[frame]))
    if not results:
        return 'Foot IK did not preserve the baked knee motion. Exported the baked FK motion.'
    first = motion.propertyAnimation[0]
    first.ik_states = list((dict(first.ik_states) | switches[0]).items())
    for frame in sorted(switches.keys() - {0}):
        key = PropertyFrameKey()
        key.frame_number = frame
        key.ik_states = list(switches[frame].items())
        motion.propertyAnimation.append(key)
    motion.save(filepath=path)
    message = 'Foot IK frames: ' + ', '.join(results) + '.'
    return message + (' Other frames or legs use the baked FK motion.' if mixed or len(results) < len(legs) else '')
