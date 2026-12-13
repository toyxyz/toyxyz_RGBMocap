"""Known humanoid import and compact, bone-driven viewport data."""
import json
import sys
import struct
from contextlib import contextmanager
from pathlib import Path
import numpy as np
import bpy
import addon_utils
from .mapping import A, PARENTS, body_mapping, body_trajectory_root
from .file_paths import io_path, save_blend


@contextmanager
def preserve_fbx_specular_tint(enabled):
    if not enabled:
        yield
        return

    from io_scene_fbx import export_fbx_bin
    sockets = getattr(export_fbx_bin, 'PRINCIPLED_TEXTURE_SOCKETS_TO_FBX', None)
    if sockets is None or any(channel == b'SpecularColor' for _, channel in sockets):
        yield
        return

    # Blender 4.5 imports FBX SpecularColor textures as Specular Tint,
    # but its exporter only writes the reflection strength texture by default.
    export_fbx_bin.PRINCIPLED_TEXTURE_SOCKETS_TO_FBX = sockets + (
        ('specular_tint_texture', b'SpecularColor'),
    )
    try:
        yield
    finally:
        export_fbx_bin.PRINCIPLED_TEXTURE_SOCKETS_TO_FBX = sockets


def report(message):
    print('CHARACTER: '+message, flush=True)


def import_character(filename, out):
    Path(io_path(out)).mkdir(parents=True,exist_ok=True)
    kind={'.fbx':'mixamo','.vrm':'vrm','.pmx':'pmx'}[filename.suffix.lower()]
    bpy.ops.wm.read_factory_settings(use_empty=True)
    addons=Path(__file__).resolve().parents[2]/'third_party/character_import'
    sys.path.insert(0,str(addons))
    semantic={}
    report('Importing '+filename.name)
    if kind=='mixamo':
        bpy.ops.wm.fbx_import(filepath=str(filename))
    elif kind=='vrm':
        addon_utils.enable('io_scene_vrm',default_set=True,persistent=False)
        bpy.ops.import_scene.vrm(filepath=str(filename))
        with open(io_path(filename),'rb') as f:
            if f.read(4)!=b'glTF':raise ValueError('Invalid VRM container')
            f.read(8);length,chunk=struct.unpack('<II',f.read(8))
            if length>32*1024*1024:raise ValueError('VRM metadata is too large')
            gltf=json.loads(f.read(length))
        ext=gltf['extensions']
        if 'VRM' in ext:
            semantic={b['bone']:gltf['nodes'][b['node']]['name'] for b in ext['VRM']['humanoid']['humanBones'] if 'node' in b}
        else:
            semantic={k:gltf['nodes'][b['node']]['name'] for k,b in ext['VRMC_vrm']['humanoid']['humanBones'].items()}
            # Normalize VRM 1's thumb labels to the three physical phalanges
            # used by the common finger mapper (VRM 0 terminology).
            for side in ('left','right'):
                thumb=[semantic.get(side+'Thumb'+part) for part in ('Metacarpal','Proximal','Distal')]
                for part,name in zip(('Proximal','Intermediate','Distal'),thumb):
                    if name:semantic[side+'Thumb'+part]=name
    else:
        addon_utils.enable('mmd_tools',default_set=True,persistent=False)
        bpy.ops.mmd_tools.import_model(filepath=str(filename),types={'MESH','ARMATURE','MORPHS'},
                                       scale=.08,log_level='ERROR')
    arms=[o for o in bpy.context.scene.objects if o.type=='ARMATURE']
    if len(arms)!=1:raise ValueError('Import one humanoid armature per character file.')
    arm=arms[0]
    parents={bone.name:bone.parent.name if bone.parent else None for bone in arm.data.bones}
    mapping=body_mapping(kind,parents,semantic,parents=parents)
    trajectory_root=body_trajectory_root(parents,mapping)
    for o in bpy.context.scene.objects:
        o.animation_data_clear()
        if o.type=='MESH':
            for mod in o.modifiers:
                if mod.type=='NODES':mod.show_viewport=False;mod.show_render=False
    for pb in arm.pose.bones:pb.matrix_basis.identity()
    bpy.context.view_layer.update()
    # Place the native rest shape at the scene origin, without scaling its bones.
    from mathutils import Vector
    hip=arm.matrix_world@arm.data.bones[mapping[0]].head_local
    meshes=[o for o in bpy.context.scene.objects if o.type=='MESH']
    bottom=min((o.matrix_world@Vector(c)).z for o in meshes for c in o.bound_box)
    shift=Vector((-hip.x,-hip.y,-bottom))
    for obj in bpy.context.scene.objects:
        if obj.parent is None:obj.location+=shift
    bpy.context.view_layer.update()
    rest=np.array([arm.matrix_world@arm.data.bones[n].head_local for n in mapping])@A
    limb=np.array([1,2,4,5,7,8,10,11,16,17,18,19,20,21])
    if np.any(np.linalg.norm(rest[limb]-rest[PARENTS[limb]],axis=1)<1e-5):
        raise ValueError('The humanoid rig has zero-length body segments.')
    meshes=[o for o in bpy.context.scene.objects if o.type=='MESH']
    count=sum(len(o.data.vertices) for o in meshes)
    if not 0<count<=1_000_000:raise ValueError('Character preview supports 1 to 1,000,000 vertices.')
    rig=dict(kind=kind,armature=arm.name,semantic=semantic,trajectory_root=trajectory_root,bones=[dict(name=b.name,parent=b.parent.name if b.parent else None) for b in arm.data.bones],meshes=[dict(name=o.name,vertices=len(o.data.vertices)) for o in meshes])
    Path(io_path(out/f'{kind}-rig.json')).write_text(json.dumps(rig,ensure_ascii=False),encoding='utf8')
    np.savez(io_path(out/f'{kind}-canonical.npz'),rest=rest,names=mapping,parents=PARENTS)
    from .blender_geometry import register
    report('Registering soles, palms and humanoid proportions')
    register(out,kind,rig,arm,mapping,rest)
    bpy.ops.file.pack_all()
    save_blend(out/f'{kind}-rest.blend')
    preview(out,arm,None,1)
    metadata=dict(kind=kind,name=filename.stem,vertices=count,bones=len(arm.data.bones))
    if kind=='pmx':metadata['mmd_import_scale']=.08
    Path(io_path(out/'import.json')).write_text(json.dumps(metadata),encoding='utf8')
    from .blender_textures import extract
    report('Preparing original-resolution textures')
    extract(out)


def vertex_colors(obj):
    """Sample packed base-color textures once. Runtime uses a bounded color buffer."""
    mesh=obj.data
    result=np.zeros((len(mesh.vertices),4),np.float32);hits=np.zeros(len(mesh.vertices),np.int32)
    materials=[]
    for mat in mesh.materials:
        col=np.array(mat.diffuse_color if mat else (.65,.65,.65,1),float)
        tex=None
        if mat and mat.use_nodes:
            nodes=mat.node_tree.nodes
            bs=next((n for n in nodes if n.type=='BSDF_PRINCIPLED'),None)
            if bs:
                inp=bs.inputs.get('Base Color')
                if inp:
                    col=np.array(inp.default_value)
                    if inp.is_linked:
                        node=inp.links[0].from_node
                        if node.type=='TEX_IMAGE' and node.image:tex=node.image
            if tex is None:
                node=next((n for n in nodes if n.type=='TEX_IMAGE' and n.image and ('shade' not in n.name.lower())),None)
                if node:tex=node.image
        pixels=None
        if tex and tex.size[0]*tex.size[1]<=16_777_216:
            pixels=np.empty(tex.size[0]*tex.size[1]*4,np.float32)
            tex.pixels.foreach_get(pixels);pixels=pixels.reshape(tex.size[1],tex.size[0],4)
        materials.append((col,pixels))
    uv=mesh.uv_layers.active
    for polygon in mesh.polygons:
        col,pixels=materials[min(polygon.material_index,len(materials)-1)] if materials else (np.array([.65,.65,.65,1]),None)
        for li in polygon.loop_indices:
            vi=mesh.loops[li].vertex_index;c=col
            if pixels is not None and uv:
                u,v=uv.data[li].uv;c=pixels[int((v%1)*pixels.shape[0])%pixels.shape[0],int((u%1)*pixels.shape[1])%pixels.shape[1]]
            result[vi]+=c;hits[vi]+=1
    result/=np.maximum(hits[:,None],1)
    return result[:,:3]


def preview(out,arm,keyed,n,face_weights=None):
    from .selective_fbx import body_dependencies
    metadata=Path(io_path(out/'import.json'))
    kind=json.loads(metadata.read_text(encoding='utf-8'))['kind'] if metadata.exists() else next(p.stem.split('-')[0] for p in Path(io_path(out)).glob('*-rig.json'))
    dynamic=set(keyed or [])|body_dependencies(kind,arm)
    if not keyed:dynamic={b.name for b in arm.data.bones}
    scene = bpy.context.scene
    if face_weights is not None and kind == 'pmx':
        from .pmx_gaze import bake_gaze
        try:
            eyes = bake_gaze(scene, arm, face_weights, scene.frame_start, scene.frame_end)
            dynamic.update(eyes)
            if eyes:
                report(f'Face preview: {len(eyes)} PMX eye bones')
        except (OSError, ValueError, KeyError, TypeError) as error:
            report(f'Eye preview unavailable: {error}')
    dynamic={name for name in dynamic if name in arm.data.bones}
    palette=sorted(dynamic);index={name:i for i,name in enumerate(palette)}
    # Unkeyed descendants inherit the nearest moving bone's deformation.
    owner={}
    for bone in arm.data.bones:
        b=bone
        while b is not None and b.name not in index:b=b.parent
        owner[bone.name]=index[b.name] if b else len(palette)
    vertices=[];colors=[];faces=[];rows=[];influences=[];offset=0
    meshes=[obj for obj in scene.objects if obj.type=='MESH']
    for obj in meshes:
        mesh=obj.data;mesh.calc_loop_triangles();M=np.array(obj.matrix_world)
        v=np.empty(len(mesh.vertices)*3);mesh.vertices.foreach_get('co',v);v=v.reshape(-1,3)
        vertices.append((v@M[:3,:3].T+M[:3,3])@A);colors.append(vertex_colors(obj))
        faces.extend([[offset+i for i in t.vertices] for t in mesh.loop_triangles]);offset+=len(v)
        for vertex in mesh.vertices:
            weights={}
            for g in vertex.groups:
                name=obj.vertex_groups[g.group].name
                if name in owner:weights[owner[name]]=weights.get(owner[name],0)+g.weight
            total=sum(weights.values())
            if total<=1e-8:weights={len(palette):1.};total=1.
            rows.append((len(influences),len(weights)))
            influences.extend((bone,w/total) for bone,w in weights.items())
    from mocap.mesh_data import adjacency
    vertices=np.concatenate(vertices).astype('float32');faces=np.asarray(faces,np.uint32)
    offsets,neighbors=adjacency(faces,len(vertices))
    np.savez(io_path(out/'preview.npz'),vertices=vertices,colors=np.concatenate(colors),faces=faces,weights=np.asarray(influences,np.float32),rows=np.asarray(rows,np.uint32),offsets=offsets,neighbors=neighbors)
    if face_weights is not None:
        from .face_preview import FILE, write_preview
        face_path = out / FILE
        try:
            matched = write_preview(face_path, meshes, A, face_weights, n, pmx=kind=='pmx')
            if matched:
                report(f'Face preview: {matched} mapped morphs')
        except (OSError, ValueError, KeyError, TypeError) as error:
            report(f'Face preview unavailable: {error}')
    frames=np.lib.format.open_memmap(io_path(out/'preview-frames.npy'),mode='w+',dtype='float32',shape=(n,len(palette)+1,4,4))
    C=np.eye(4);C[:3,:3]=A.T
    rest_inv={name:(arm.matrix_world@arm.data.bones[name].matrix_local).inverted() for name in palette}
    for i in range(n):
        scene.frame_set(i+1);bpy.context.view_layer.update()
        for j,name in enumerate(palette):
            frames[i,j]=C@np.array(arm.matrix_world@arm.pose.bones[name].matrix@rest_inv[name])@C.T
        frames[i,-1]=np.eye(4)
        if i%30==0:report(f'Preparing animation preview {i+1}/{n}')
    frames.flush();del frames


def main(args):
    mode,folder,*rest=args;out=Path(folder)
    if mode=='import':import_character(Path(rest[0]),out)
    elif mode=='textures':
        kind=json.loads(Path(io_path(out/'import.json')).read_text(encoding='utf8'))['kind']
        if kind not in {'mixamo','vrm','pmx'}:raise ValueError('Unsupported character kind')
        bpy.ops.wm.open_mainfile(filepath=io_path(out/f'{kind}-rest.blend'),load_ui=False)
        from .blender_textures import extract
        extract(out)
    elif mode in ('bake','bake_soma'):
        if mode=='bake_soma':
            from .blender_soma import bake
            arm,keyed=bake(out,rest[0],Path(rest[1]),Path(rest[2]) if len(rest)>2 else None)
            face_weights=Path(rest[3]) if len(rest)>3 else None
        else:
            from . import blender_bake
            blender_bake.OUT=out
            arm,keyed=blender_bake.bake(rest[0],'motion','stance')
            face_weights=Path(rest[1]) if len(rest)>1 else None
        n=bpy.context.scene.frame_end
        preview(out,arm,keyed,n,face_weights)
        Path(io_path(out/'bake.json')).write_text(json.dumps(dict(keyed_bones=keyed,frames=n,object_animation_channels=0)),encoding='utf8')
    elif mode=='export':
        from .selective_fbx import body_only_sampler,body_dependencies
        from mathutils import Matrix
        import uuid
        folder=Path(rest[0]);target=Path(rest[1]);transform=json.loads(rest[2])
        options=json.loads(rest[4]) if len(rest)>4 else {}
        fmt=options.get('format','fbx')
        if fmt not in {'fbx','vmd'}:raise ValueError('Unsupported character export format')
        include_mesh = options.get('include_mesh', True)
        face_weights = options.get('face_weights')
        if face_weights and fmt == 'fbx' and not include_mesh:
            raise ValueError('Character shape keys require FBX export with the mesh included.')
        kind=json.loads(Path(io_path(folder/'import.json')).read_text(encoding='utf8'))['kind']
        if fmt=='vmd':
            if kind!='pmx':raise ValueError('VMD export requires a PMX character')
            from .vmd_export import export_vmd
            export_vmd(folder, target, transform, rest[3], options.get('vmd_placement', 'original'),
                       options.get('vmd_root_bone', 'root'), foot_ik=options.get('vmd_foot_ik', False),
                       face_weights=face_weights)
            return
        bpy.ops.wm.open_mainfile(filepath=io_path(folder/'animation.blend'),load_ui=False)
        arm=next(o for o in bpy.context.scene.objects if o.type=='ARMATURE')
        arm.name=rest[3]
        info=json.loads(Path(io_path(folder/'bake.json')).read_text(encoding='utf8'))
        kind=json.loads(Path(io_path(folder/'import.json')).read_text(encoding='utf8'))['kind']
        if transform is not None:
            C=np.eye(4);C[:3,:3]=A
            M=Matrix((C@np.asarray(transform)@C.T).tolist())
            for obj in bpy.context.scene.objects:
                if obj.parent is None:obj.matrix_world=M@obj.matrix_world
        bpy.ops.object.select_all(action='DESELECT')
        cascadeur = options.get('fbx_profile', 'generic') == 'cascadeur'
        types={'ARMATURE','MESH'} if include_mesh else {'ARMATURE'}
        for obj in bpy.context.scene.objects:
            if obj.type in types:obj.select_set(True)
        bpy.context.view_layer.objects.active=arm
        allowed = set(info['keyed_bones']) | body_dependencies(kind, arm)
        if face_weights:
            from .blender_face import bake_face, verify_fbx_face
            scene = bpy.context.scene
            path = Path(face_weights)
            eyes = set()
            if kind == 'pmx':
                from .pmx_gaze import bake_gaze
                eyes = bake_gaze(scene, arm, path, scene.frame_start, scene.frame_end)
                allowed.update(eyes)
                if eyes:
                    report(f'FBX face: {len(eyes)} PMX eye bones')
            face_channels = bake_face(bpy.context.selected_objects, path,
                                      scene.frame_start, scene.frame_end, report,
                                      pmx=kind=='pmx', allow_empty=bool(eyes))
        temp=target.with_name('.'+target.stem+'-'+uuid.uuid4().hex+'.partial.fbx')
        template=partial_template=None
        try:
            if cascadeur:
                # Cascadeur profile (fbx_cascadeur_scene.py): hinge elbows, knees and neck, the bent rest shown
                # at export, all bones keyed, no leaf bones, and a Quick Rigging template beside the FBX.
                from ..fbx_cascadeur_scene import fcurves_of, prepare, write_template
                from ..export_options import companion_paths
                from .mapping import character_roles
                rig=json.loads(Path(io_path(folder/f'{kind}-rig.json')).read_text(encoding='utf8'))
                parents={b.name:(b.parent.name if b.parent else None) for b in arm.data.bones}
                roles=character_roles(kind,list(parents),rig.get('semantic',{}),parents)
                scene=bpy.context.scene
                # Blender writes FBX key times from scene frames. Start the motion on frame 0, as the
                # generic export and the SOMA profile do, so Cascadeur pastes it from frame 0.
                shift=scene.frame_start
                if shift:
                    for action in bpy.data.actions:
                        for curve in fcurves_of(action):
                            for key in curve.keyframe_points:
                                key.co.x-=shift;key.handle_left.x-=shift;key.handle_right.x-=shift
                            curve.update()
                    scene.frame_start,scene.frame_end=0,scene.frame_end-shift
                frames=list(range(scene.frame_start,scene.frame_end+1))
                report('Making elbows and knees pure hinges for Cascadeur')
                prepare(arm,frames,roles,keep_bind=include_mesh)
                scene.frame_set(frames[0]-1)
                template=companion_paths(target,dict(format='fbx',fbx_profile='cascadeur'))[0]
                partial_template=template.with_name('.'+template.stem+'-'+uuid.uuid4().hex+'.partial'+template.suffix)
                write_template(arm,Path(io_path(partial_template)),roles)
                with preserve_fbx_specular_tint(kind == 'mixamo' and include_mesh):
                    status = bpy.ops.export_scene.fbx(filepath=io_path(temp),use_selection=True,object_types=types,add_leaf_bones=False,
                        bake_anim=True,bake_anim_use_all_bones=True,bake_anim_use_all_actions=False,bake_anim_use_nla_strips=False,
                        bake_anim_step=1.0,bake_anim_simplify_factor=0.,use_mesh_modifiers=True,path_mode='COPY',embed_textures=True)
            else:
                with body_only_sampler(arm, allowed), preserve_fbx_specular_tint(kind == 'mixamo' and include_mesh):
                    # Explicit terminal markers keep Blender's Ignore Leaf Bones
                    # option from removing real terminal finger bones.
                    status = bpy.ops.export_scene.fbx(filepath=io_path(temp),use_selection=True,object_types=types,add_leaf_bones=True,
                        bake_anim=True,bake_anim_use_all_bones=False,bake_anim_use_all_actions=False,bake_anim_use_nla_strips=False,
                        bake_anim_simplify_factor=0.,use_mesh_modifiers=True,path_mode='COPY',embed_textures=True)
            if 'FINISHED' not in status:
                raise RuntimeError('Blender could not export the character FBX.')
            if face_weights:
                verify_fbx_face(temp, *face_channels)
            # The FBX and its Cascadeur template are published together: if either fails, both
            # previous files are kept.
            from ..workflow_jobs import publish_outputs
            pairs=[(Path(io_path(temp)),Path(io_path(target)))]
            if template is not None:pairs.append((Path(io_path(partial_template)),Path(io_path(template))))
            publish_outputs(pairs)
        finally:
            Path(io_path(temp)).unlink(missing_ok=True)
            if partial_template is not None:Path(io_path(partial_template)).unlink(missing_ok=True)
    else:raise ValueError('Unknown character operation')
