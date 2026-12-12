"""PMX motion export using the bundled MMD Tools coordinate conversion.

Stream body/finger keys and optional facial morph keys at MMD's fixed 30 Hz.
Outputs target the same PMX rig.
"""
import json,math,struct,sys,unicodedata,uuid
from collections import Counter
from pathlib import Path
from .file_paths import io_path
import bpy,addon_utils
from mathutils import Matrix,Quaternion


def name_bytes(name,size,kind='bone'):
    try:raw=name.encode('cp932')
    except UnicodeEncodeError as exc:raise ValueError(f'VMD cannot encode {kind} name: {name}') from exc
    if b'\0' in raw or not raw:raise ValueError(f'Invalid VMD {kind} name: {name}')
    if len(raw)>size:raise ValueError(f'VMD {kind} name exceeds {size} bytes: {name}')
    return raw.ljust(size,b'\0')


def rotation_carrier(arm, root, compensate):
    """Keep native hidden grant helpers unkeyed; carry the waist turn above them.

    MMD ignores hidden bone animation but still evaluates its grants. Blender
    does not, so baking inverse grants onto hidden waist-cancel bones is unsafe.
    Move the whole-body transform to the existing trajectory root instead.
    This changes VMD channels only, never the stored rig or baked motion.
    """
    hidden = [arm.pose.bones[n] for n in compensate if arm.data.bones[n].hide]
    if not hidden:
        return None, []
    sources = {pb.mmd_bone.additional_transform_bone for pb in hidden}
    if len(sources) != 1:
        raise ValueError('VMD export cannot safely bake these hidden PMX grant controls.')
    waist = arm.pose.bones[next(iter(sources))]
    if (waist.mmd_bone.name_j or waist.name) != '腰' or waist == root or root.bone.hide:
        raise ValueError('VMD waist cancellation requires a visible ancestor motion root.')
    for pb in hidden:
        if (not pb.name.startswith('腰キャンセル') or
                abs(pb.mmd_bone.additional_transform_influence + 1.) > 1e-6 or
                'mmd_additional_location' in compensate[pb.name]):
            raise ValueError('Unsupported hidden PMX grant; refusing an incorrect VMD export.')
    chain = []
    parent = waist.parent
    while parent is not None and parent != root:
        chain.append(parent)
        parent = parent.parent
    if parent != root or any(not c.mute and c.influence > 0 for pb in [root, waist]+chain for c in pb.constraints):
        raise ValueError('VMD waist cancellation requires an unconstrained ancestor motion root.')
    return waist, chain


def identity_basis(bone):
    basis = bone.matrix_basis
    return all(abs(basis[row][col] - float(row == col)) <= 1e-5
               for row in range(4) for col in range(4))


class IncompatibleCenter(ValueError):
    """The PMX cannot transfer its motion to Center for this export."""


def center_motion_bone(arm, root, names):
    error = 'Cannot export with Center (センター). Choose Current root for this PMX model.'
    candidates = [pb for pb in arm.pose.bones
                  if not pb.is_mmd_shadow_bone and (pb.mmd_bone.name_j or pb.name) == 'センター']
    if len(candidates) != 1 or root.parent is not None:
        raise IncompatibleCenter(error)
    center = candidates[0]
    if center == root or center.bone.hide:
        raise IncompatibleCenter(error)
    chain = []
    parent = center.parent
    while parent is not None and parent != root:
        chain.append(parent)
        parent = parent.parent
    if parent != root:
        raise IncompatibleCenter(error)
    for pb in [root, center, *chain]:
        meta = pb.mmd_bone
        if (meta.has_additional_rotation or meta.has_additional_location
                or any(not c.mute and c.influence > 0 for c in pb.constraints)):
            raise IncompatibleCenter(error)
    affected = {center.name, *(pb.name for pb in center.children_recursive)}
    if names - affected - {root.name}:
        raise IncompatibleCenter(error)
    # Any vertex influenced by a bone outside Center would lose the root transform.
    for obj in bpy.context.scene.objects:
        if obj.type != 'MESH' or not any(m.type == 'ARMATURE' and m.object == arm for m in obj.modifiers):
            continue
        outside = {group.index for group in obj.vertex_groups
                   if group.name in arm.data.bones and group.name not in affected
                   and arm.data.bones[group.name].use_deform}
        if outside and any(weight.group in outside and weight.weight > 0
                           for vertex in obj.data.vertices for weight in vertex.groups):
            raise IncompatibleCenter(error)
    # Native grants read channels directly. Moving those channels would also
    # change the grant, even when its recipient is already beneath Center.
    for pb in arm.pose.bones:
        meta = pb.mmd_bone
        if (meta.additional_transform_bone in {root.name, center.name}
                and (meta.has_additional_rotation or meta.has_additional_location)
                and abs(meta.additional_transform_influence) > 1e-6):
            raise IncompatibleCenter(error)
    return center, chain


def export_vmd(folder, target, transform, label, placement='original', root_bone='root', *, foot_ik=False, face_weights=None):
    if placement not in ('original', 'origin', 'in-place'):
        raise ValueError('Unsupported VMD placement option.')
    if root_bone not in ('auto', 'root', 'center'):
        raise ValueError('Unsupported VMD root bone option.')
    if root_bone == 'auto' and foot_ik:
        try:
            _export_vmd(folder, target, transform, label, placement, 'center', foot_ik,
                        automatic=True, face_weights=face_weights)
        except IncompatibleCenter:
            print('CHARACTER: Center is incompatible with independent foot IK on this take. Using Current root.', flush=True)
        else:
            print('CHARACTER: Root motion saved on Center (センター).', flush=True)
            return
    _export_vmd(folder, target, transform, label, placement, 'root' if root_bone == 'auto' else root_bone,
                foot_ik, face_weights=face_weights)


def vmd_face_tracks(scene, arm, face_weights, start, end, fps, count):
    from mmd_tools.core.model import FnModel
    from .blender_face import face_track
    from .pmx_face import sample_vmd_weights

    model = FnModel.find_root_object(arm)
    if model is None:
        return (), ()
    native = Counter(morph.name for morph in model.mmd_root.vertex_morphs)
    names, weights, _ = face_track(scene.objects, face_weights, end - start + 1, pmx=True)
    candidates = []
    for index, name in enumerate(names):
        if native[name] != 1:
            print(f'CHARACTER: Skipping missing or ambiguous PMX morph name {name}.', flush=True)
            continue
        try:
            candidates.append((index, name_bytes(name, 15, 'morph')))
        except ValueError as error:
            print(f'CHARACTER: {error}', flush=True)
    encoding_counts = Counter(encoded for _, encoded in candidates)
    tracks = [(index, encoded) for index, encoded in candidates if encoding_counts[encoded] == 1]
    if len(tracks) != len(candidates):
        print('CHARACTER: Skipping PMX morphs with colliding VMD names.', flush=True)
    if not tracks:
        return (), ()
    indices, encoded = zip(*tracks)
    sampled = sample_vmd_weights(weights[:, indices], fps, count)
    print(f'CHARACTER: VMD face: {len(encoded)} PMX morph tracks', flush=True)
    return encoded, sampled


def _export_vmd(folder, target, transform, label, placement, root_bone, foot_ik, *, automatic=False, face_weights=None):
    sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'third_party/character_import'))
    addon_utils.enable('mmd_tools',default_set=False,persistent=False)
    from mmd_tools.core.vmd.importer import BoneConverter
    from .mapping import A
    import numpy as np
    bpy.ops.wm.open_mainfile(filepath=io_path(folder/'animation.blend'),load_ui=False)
    arm=next(o for o in bpy.context.scene.objects if o.type=='ARMATURE')
    info=json.loads(Path(io_path(folder/'bake.json')).read_text(encoding='utf8'))
    rig=json.loads(Path(io_path(folder/'pmx-rig.json')).read_text(encoding='utf8'))
    names=set(info['keyed_bones']);compensate={}
    scene = bpy.context.scene
    start, end = scene.frame_start, scene.frame_end
    eyes = set()
    if face_weights:
        from .pmx_gaze import bake_gaze
        eyes = bake_gaze(scene, arm, face_weights, start, end)
        names.update(eyes)
        if eyes:
            print(f'CHARACTER: VMD face: {len(eyes)} PMX eye bone tracks', flush=True)
    # Native PMX grant/cancel rules still run in MMD, even when the Blender
    # bake muted them. Cancel that contribution instead of applying it twice.
    for pb in arm.pose.bones:
        muted={c.name for c in pb.constraints if c.mute}
        if 'mmd_additional_rotation' in muted or 'mmd_additional_location' in muted:
            if pb.mmd_bone.additional_transform_bone:
                names.add(pb.name);compensate[pb.name]=muted
    root=arm.pose.bones[rig['trajectory_root']]
    root_rest = root.bone.matrix_local.copy()
    inverse_root_rest = root_rest.inverted()
    inverse_root_axes = inverse_root_rest.to_3x3()
    planar_offset = None
    waist, carrier_chain = rotation_carrier(arm, root, compensate)
    if waist is not None:
        names.add(root.name)
        names.add(waist.name)
        # These controls must remain at native identity; their grant now also
        # sees identity at the waist. Do not emit ineffective hidden keys.
        for name in list(compensate):
            if arm.data.bones[name].hide:
                compensate.pop(name)
                names.discard(name)
    ik_controls = {c.subtarget for pb in arm.pose.bones for c in pb.constraints
                   if c.type == 'IK' and c.subtarget in arm.pose.bones}
    ik = {arm.pose.bones[name].mmd_bone.name_j or name for name in ik_controls}
    center = None
    if root_bone == 'center':
        center, center_chain = center_motion_bone(arm, root, names)
        if automatic:
            foot_goals = [arm.pose.bones[name] for name in ik_controls
                          if unicodedata.normalize('NFKC', arm.pose.bones[name].mmd_bone.name_j or name)
                          in ('左足IK', '右足IK')]
            if not foot_goals or any(goal == center or center in goal.parent_recursive for goal in foot_goals):
                raise IncompatibleCenter('The PMX needs foot IK goals outside the Center hierarchy.')
        center_rest = center.bone.matrix_local.copy()
        root_to_center = center_rest.inverted() @ root_rest
        center_to_root = inverse_root_rest @ center_rest
        center_has_keys = center.name in names
        names.discard(root.name)
        names.add(center.name)
    bones=[pb for pb in arm.pose.bones if pb.name in names and not pb.is_mmd_shadow_bone]
    encoded=[name_bytes(pb.mmd_bone.name_j or pb.name,15) for pb in bones]
    if len(set(encoded))!=len(encoded):raise ValueError('Duplicate PMX names cannot be exported to VMD')
    needed=set(names)
    needed.update(arm.pose.bones[n].mmd_bone.additional_transform_bone for n in compensate)
    sample_bones=[pb for pb in arm.pose.bones if pb.name in needed]
    scale=json.loads(Path(io_path(folder/'import.json')).read_text(encoding='utf8')).get('mmd_import_scale',.08)
    converters={pb.name:BoneConverter(pb,1./scale,invert=True) for pb in sample_bones}
    if center is not None:
        root_label = root.mmd_bone.name_j or root.name
        if root_label in ik or any((pb.mmd_bone.name_j or pb.name) == root_label for pb in bones):
            raise IncompatibleCenter('This PMX requires keys with the original root name. Choose Current root.')
    ik_names=[name_bytes(n,20) for n in sorted(ik)]
    fps=scene.render.fps/scene.render.fps_base
    count=max(1,math.ceil((end-start)/fps*30-1e-8)+1)
    face_names, face_samples = (vmd_face_tracks(scene, arm, face_weights, start, end, fps, count)
                                if face_weights else ((), ()))
    if face_weights and not (face_names or eyes):
        raise ValueError('The character has no supported PMX facial morphs or eye bones.')
    world=arm.matrix_world.copy()
    if transform is not None:
        C=np.eye(4);C[:3,:3]=A
        world=Matrix((C@np.asarray(transform)@C.T).tolist())@world
    temp=target.with_name('.'+target.stem+'-'+uuid.uuid4().hex+'.partial.vmd')
    previous={};linear=bytes([20]*4+[20]*4+[107]*4+[107]*4)*4
    try:
        with open(io_path(temp),'wb') as f:
            f.write(b'Vocaloid Motion Data 0002'.ljust(30,b'\0'))
            # The header is informational; bone names remain strict and exact.
            title=label.encode('cp932',errors='replace')[:20]
            while title:
                try:title.decode('cp932');break
                except UnicodeDecodeError:title=title[:-1]
            f.write(title.ljust(20,b'\0'));f.write(struct.pack('<I',count*len(bones)))
            for frame in range(count):
                sample=min(end,start+frame*fps/30)
                scene.frame_set(int(sample),subframe=sample-int(sample));bpy.context.view_layer.update()
                carrier_basis = None
                if waist is not None:
                    # A static, identity chain is required so that relocating
                    # the turn preserves every body pivot, not just orientation.
                    if any(not identity_basis(pb) for pb in carrier_chain):
                        raise ValueError('Animated PMX controls between root and waist require a separate VMD solve.')
                    deform = world @ waist.matrix @ waist.bone.matrix_local.inverted()
                    carrier_basis = inverse_root_rest @ deform @ root_rest
                root_basis = carrier_basis if carrier_basis is not None else inverse_root_rest @ world @ root.matrix
                if placement != 'original':
                    # Measure the final root after scene placement and waist grant compensation.
                    if planar_offset is None or placement == 'in-place':
                        planar_offset = (root_rest @ root_basis).translation
                        planar_offset.z = 0.0
                    root_basis.translation = root_basis.translation - inverse_root_axes @ planar_offset
                if center is not None:
                    if any(not identity_basis(pb) for pb in center_chain):
                        raise IncompatibleCenter('Animated PMX controls above Center prevent transfer. Choose Current root.')
                    # VMD stores translation and rotation only.
                    root_motion = Matrix.LocRotScale(root_basis.translation, root_basis.to_quaternion().normalized(), None)
                    center_basis = root_to_center @ root_motion @ center_to_root
                    if center_has_keys:
                        center_basis = center_basis @ center.matrix_basis
                values={}
                for pb in sample_bones:
                    basis=pb.matrix_basis
                    if pb==root:
                        basis=root_basis
                    elif pb==center:
                        # Re-express the root transform around the Center pivot,
                        # then compose with Center's own animation.
                        basis=center_basis
                    elif pb==waist:
                        basis=Matrix.Identity(4)
                    q=basis.to_quaternion().normalized();conv=converters[pb.name]
                    values[pb.name]=(conv.convert_location(basis.translation),conv.convert_rotation((q.x,q.y,q.z,q.w)))
                for pb,encoded_name in zip(bones,encoded):
                    loc,q=values[pb.name];loc=loc.copy();q=q.copy()
                    if pb.name in compensate:
                        meta=pb.mmd_bone;grant_loc,grant_q=values[meta.additional_transform_bone]
                        muted=compensate[pb.name];weight=meta.additional_transform_influence
                        if 'mmd_additional_rotation' in muted:
                            grant=Quaternion(grant_q.axis,grant_q.angle*weight)
                            q=q@grant.inverted()
                        if 'mmd_additional_location' in muted:loc-=grant_loc*weight
                    q.normalize()
                    if pb.name in previous and q.dot(previous[pb.name])<0:q.negate()
                    previous[pb.name]=q.copy()
                    f.write(encoded_name);f.write(struct.pack('<I3f4f',frame,*loc,q.x,q.y,q.z,q.w));f.write(linear)
                if frame%60==0:print(f'CHARACTER: Saving VMD {frame+1}/{count}',flush=True)
            f.write(struct.pack('<I', len(face_names)*count))
            for frame, weights in enumerate(face_samples):
                for name, weight in zip(face_names, weights):
                    f.write(struct.pack('<15sIf', name, frame, weight))
            f.write(struct.pack('<3I',0,0,0)) # camera, light, shadow
            f.write(struct.pack('<IIBI',1,0,1,len(ik_names)))
            for name in ik_names:f.write(name+b'\0') # disable IK: retain baked FK contacts
        if foot_ik:
            from .vmd_foot_ik import add_foot_ik
            message = add_foot_ik(temp, folder / 'pmx-rest.blend', scale, count)
            print('CHARACTER: ' + message, flush=True)
        Path(io_path(temp)).replace(io_path(target))
    finally:Path(io_path(temp)).unlink(missing_ok=True)
