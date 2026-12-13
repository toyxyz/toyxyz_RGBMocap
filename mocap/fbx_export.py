"""Cancellable, transactional FBX export of the selected committed generation."""
import json
import os
from pathlib import Path
import numpy as np
from .motion_tools import selected_export
from .result_artifacts import file_stat


def run(request, emit=lambda *a, **k:None, *, align_floor=True):
    from .blend_support import build, cleanup, partial
    from .fbx_writer import write
    from .gemx_result import is_project
    from .first_person.rig import is_project as is_first_person_take, export_rig, sampled
    from .scene_export import context
    from .export_options import align_auto_floor, centered_transform, recorded_auto_floor, companion_paths
    request=Path(request)
    if request.stat().st_size>4*1024**2:raise ValueError('Export request is too large')
    rows=json.loads(request.read_text(encoding='utf-8'))
    if not isinstance(rows,list) or not 1<=len(rows)<=4096:raise ValueError('Invalid export request')
    staged=[];origins={};committed=[];native_checks=[]
    work_dirs=[];compatibility_dirs=[];cascadeur_dirs=[]
    try:
        destinations = {Path(row['target']).resolve() for row in rows}
        if len(destinations) != len(rows):raise ValueError('Duplicate export destination')
        profile_names = [row.get('fbx_profile', 'generic') for row in rows]
        if any(name not in ('generic', 'ue5_mannequin', 'cascadeur') for name in profile_names):
            raise ValueError('Unknown FBX profile.')
        for row, profile in zip(rows, profile_names):
            if profile == 'cascadeur' and (row.get('fbx_compatibility') or row.get('prepend_tpose')):
                raise ValueError('The Cascadeur profile writes its own rest pose through Blender; '
                                 'turn off FBX Compatibility and the leading T-pose.')
        companions = [companion_paths(row['target'], dict(format='fbx', fbx_profile=profile))
                      for row, profile in zip(rows, profile_names)]
        for row, extra in zip(rows, companions):
            if any(path.resolve() in destinations for path in extra):
                raise ValueError('Duplicate export destination')
            if not row.get('replace_existing', True):
                existing = [path for path in (Path(row['target']), *extra) if path.exists()]
                if existing:
                    raise ValueError('Destination exists: ' + ', '.join(str(path) for path in existing))
        if len({str(path.resolve()).casefold() for extra in companions for path in extra}) != sum(map(len, companions)):
            raise ValueError('Duplicate export destination')
        mannequin_profiles = {}
        if 'ue5_mannequin' in profile_names:
            from .ue5_reference import TARGETS, load_profiles, skin_for
            for row, profile in zip(rows, profile_names):
                if profile != 'ue5_mannequin':
                    continue
                if row.get('ue5_target') not in TARGETS:
                    raise ValueError('Choose Manny or Quinn as the FBX target.')
                if any(row.get(key) for key in ('fbx_compatibility', 'prepend_tpose',
                                                'place_at_origin', 'symmetric_rest', 'fbx_rest_pose')):
                    raise ValueError('UE5 Mannequin export uses the stock mannequin rest pose and axis settings.')
            mannequin_profiles = load_profiles()
        for i,row in enumerate(rows):
            mannequin = mannequin_profiles[row['ue5_target']] if profile_names[i] == 'ue5_mannequin' else None
            skin = skin_for(row['ue5_target']) if mannequin is not None and row.get('ue5_include_mesh', False) else None
            project=Path(row['project']);kind=row['kind'];target=Path(row['target'])
            source=selected_export(project,kind)
            if source is None or source.resolve()!=Path(row['source']).resolve():
                raise ValueError('Selected target motion changed. Prepare Preview and export again.')
            if target.suffix.lower()!='.fbx':raise ValueError('Choose an FBX destination')
            temporary=partial(target,request)
            output=temporary
            work=None
            compatible = row.get('fbx_compatibility', False)
            cascadeur = profile_names[i] == 'cascadeur'
            if is_first_person_take(project):
                if compatible or cascadeur or mannequin is not None:
                    raise ValueError('ViDiHand2 exports its native first-person skeleton.')
                if source.resolve() in destinations:
                    raise ValueError('An export destination overlaps the saved take.')
                stamp=file_stat(source)
                staged.append((output,target,work))
                committed.append((project,kind,[source,source],[stamp,stamp],None))
                names,parents,frames,fps=export_rig(sampled(project))
                count=len(names)
                # Keep the forearm bind axis parent-aligned. Importers can
                # otherwise weld a wrist on the tail and discard its gap keys.
                bind_axes = frames[0, :, :3, :3].copy()
                for joint, parent in enumerate(parents):
                    if parent >= 0 and not names[joint].endswith('UpperArm') and names[joint] != 'Head':
                        bind_axes[joint] = bind_axes[parent]
                write(temporary,names,parents,frames[0,:,:3,3],bind_axes,
                      np.broadcast_to(np.eye(3),(count,3,3)),np.zeros((count,3)),frames,fps,
                      rig_name=row.get('rig_name','ViDiHand2'),expected_bones=count,
                      animated_joint_positions=True)
                continue
            if compatible or cascadeur or mannequin is not None:
                work=temporary
                work.mkdir()
                owner=work/'.rgbmocap-owner'
                try:
                    owner.write_text(request.stem,encoding='utf-8')
                except OSError:
                    owner.unlink(missing_ok=True)
                    work.rmdir()
                    raise
                work_dirs.append(work)
                if compatible:
                    compatibility_dirs.append(work)
                    temporary=work/'source.fbx'
                    output=work/'compatible.fbx'
                elif cascadeur:
                    cascadeur_dirs.append(work)
                    temporary=work/'source.fbx'
                    output=work/'cascadeur.fbx'
                else:
                    temporary=output=work/'mannequin.fbx'
            if is_project(project):
                from .gemx_skeleton_export import write as write_soma

                def progress(done,total):
                    emit('progress',stage='save_fbx',current=i*total+done,total=len(rows)*total,message='Export SOMA FBX')

                staged.append((output,target,work))
                native_checks.append(write_soma(temporary,row,source,destinations,'fbx',progress,ue5_target=mannequin,ue5_skin=skin,emit=emit))
                continue
            meta=project/(kind+'_mixamo.json');info=json.loads(meta.read_text(encoding='utf-8'))
            paths=[meta,source]
            for key in ('asset_file','frames_file'):
                if Path(info[key]).name!=info[key]:raise ValueError('Invalid committed file path')
                paths.append(project/info[key])
            floor_receipt = project / f'{kind}_correction.json'
            if align_floor and kind.startswith('corrected_') and floor_receipt.is_file():
                paths.append(floor_receipt)
            if destinations.intersection(p.resolve() for p in paths):raise ValueError('An export destination overlaps a committed source file.')
            stamps=[file_stat(p) for p in paths]
            scene=row.get('scene')
            if scene is not None and context(scene['root'],project)!=scene:raise ValueError('Scene placement changed. Export again.')
            staged.append((output,target,work))
            committed.append((project,kind,paths,stamps,scene))
            with np.load(project/info['asset_file'],allow_pickle=False) as data:
                needed=('parents','fbx_rest','fbx_rest_frames','fbx_display_frames','fbx_tip_local')
                if not all(k in data for k in needed):raise ValueError('FBX rest pose is unavailable. Use Prepare Preview first.')
                a={k:data[k] for k in needed}
                if cascadeur and 'export_basis' in data and not row.get('symmetric_rest',False):
                    # Mesh-calibrated elbow/knee hinge axes in each FBX upper bone's frame
                    # (FBX bone frame = exported frame @ display, exported frame = anatomical world @ basis).
                    from .mixamo_rig import BODY_NAMES, HINGES
                    basis=data['export_basis']
                    axes={BODY_NAMES[middle]:(a['fbx_display_frames'][upper].T@basis[upper].T@np.asarray(axis,float)).tolist()
                          for upper,middle,_,axis in HINGES}
                    (work/'hinge_axes.json').write_text(json.dumps(axes),encoding='utf-8')
                symmetric=None
                if row.get('symmetric_rest',False):
                    if not all(k in data for k in ('rest','ends')):raise ValueError('Symmetric rest data is unavailable. Use Prepare Preview first.')
                    symmetric=dict(rest=data['rest'],ends=data['ends'])
            frames=np.load(project/info['frames_file'],mmap_mode='r',allow_pickle=False)
            try:
                transform = None if scene is None else scene['transform']
                if align_floor:
                    transform = align_auto_floor(transform, recorded_auto_floor(project, kind))
                transform = np.eye(4) if transform is None else np.asarray(transform, dtype=float)
                if row.get('place_at_origin',False):
                    transform=centered_transform(transform,frames[0,0,:3,3],origins,row.get('origin_group',str(project)))
                def progress(done,total):
                    emit('progress', stage='save_fbx', current=i*total+done, total=len(rows)*total,
                         message='Export UE5 Mannequin FBX' if mannequin is not None else 'Export FBX: '+kind)
                if mannequin is not None:
                    from .ue5_fbx import export_retargeted
                    positions = frames[:, :, :3, 3]
                    rotations = frames[:, :, :3, :3] @ a['fbx_display_frames']
                    export_retargeted(temporary, info['names'], a['fbx_rest'], a['fbx_rest_frames'],
                                      positions, rotations, info['fps'], mannequin,
                                      in_place=row.get('ue5_in_place', False), emit=emit,
                                      source_tip_local=a['fbx_tip_local'], transform=transform, skin=skin)
                else:
                    write(temporary,info['names'],a['parents'],a['fbx_rest'],a['fbx_rest_frames'],
                          a['fbx_display_frames'],a['fbx_tip_local'],frames,info['fps'],
                          transform=transform,progress=progress,
                          rig_name=row.get('rig_name','SourceAnimation'),prepend_tpose=row.get('prepend_tpose',False),
                          symmetric_bind=symmetric,rest_pose=row.get('fbx_rest_pose'))
            finally:frames._mmap.close()
        for work in compatibility_dirs:
            build(work,'fbx_compatibility_scene.py',emit,'save_fbx')
            if not (work/'compatible.fbx').is_file():
                raise RuntimeError('Blender did not create the compatible FBX.')
            (work/'source.fbx').unlink()
        for work in cascadeur_dirs:
            build(work,'fbx_cascadeur_scene.py',emit,'save_fbx')
            if not (work/'cascadeur.fbx').is_file() or not (work/'cascadeur.qrigcasc').is_file():
                raise RuntimeError('Blender did not create the Cascadeur FBX and rig template.')
            (work/'source.fbx').unlink()
        for verify in native_checks:verify()
        for project,kind,paths,stamps,scene in committed:
            if [file_stat(p) for p in paths]!=stamps or selected_export(project,kind)!=paths[1]:
                raise ValueError('Motion generation changed during export. Retry.')
            if scene is not None and context(scene['root'],project)!=scene:raise ValueError('Scene placement changed during export. Retry.')
        from .workflow_jobs import publish_outputs
        for (temporary, target, work), row, extra in zip(staged, rows, companions):
            # An FBX and its Cascadeur template are published together: if either fails,
            # both previous files are kept.
            pairs = [(temporary, target)]
            if work is not None and work in cascadeur_dirs:
                pairs.append((work/'cascadeur.qrigcasc', extra[0]))
            publish_outputs(pairs, replace=row.get('replace_existing', True))
        return len(staged)
    finally:
        for output,_,work in staged:
            if work is None:output.unlink(missing_ok=True)
        for work in work_dirs:cleanup(work,request)
        request.unlink(missing_ok=True)
