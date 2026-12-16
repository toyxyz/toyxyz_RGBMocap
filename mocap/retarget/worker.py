"""Transactional import/retarget jobs. A failed job never replaces a usable character."""
import json,os,shutil,subprocess,sys,time
from pathlib import Path
from uuid import uuid4
from zipfile import BadZipFile
from mocap.storage import atomic_json
from .file_paths import io_path
from .runtime import blender

BAKED_FACE_FORMATS = {'shape_keys': 'fbx', 'pmx_morphs': 'vmd'}

def report(text):print('CHARACTER: '+text,flush=True)

def invoke(mode,out,*args):
    command=[str(blender()),'-b','--factory-startup','--disable-autoexec','--threads','3','--python-exit-code','1','--python',str(Path(__file__).with_name('blender_entry.py')),'--',mode,str(out),*map(str,args)]
    env=dict(os.environ,PYTHONUTF8='1',PYTHONIOENCODING='utf-8')
    with (out/'blender.log').open('a',encoding='utf8') as log:
        p=subprocess.Popen(command,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,encoding='utf8',errors='replace',env=env,creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
        tail=[]
        for line in p.stdout:
            log.write(line);tail=(tail+[line])[-25:]
            if line.startswith('CHARACTER:'):print(line.strip(),flush=True)
        p.stdout.close()
        if p.wait():raise RuntimeError('Character processing failed:\n'+''.join(tail)[-2500:])

def face_weights(take,path,smooth):
    """Write the take's tracked ARKit weights for baking onto the character's shape keys."""
    import numpy as np
    from ..face_export import character_weights
    if not take.get('source'):
        raise ValueError('Character face needs the source take. Retarget the character again.')
    channels,weights=character_weights(take['source'],smooth=smooth)
    np.savez(io_path(path),channels=np.asarray(channels),weights=weights)
    return str(path)


def preview_face_weights(project, folder):
    from ..face_data import FILE, root_for

    try:
        if (root_for(project) / FILE).is_file():
            path = folder / 'face-preview-weights.npz'
            face_weights(dict(source=str(project)), path, smooth=True)
            return (path,)
    except (OSError, ValueError, KeyError, TypeError, BadZipFile, EOFError) as error:
        report(f'Face preview unavailable: {error}')
    return ()


def export_take(job, out, take, target, weights=None):
    folder = Path(job['animation']) / take['folder']
    options = dict(format=job.get('format', 'fbx'), include_mesh=job.get('include_mesh', True))
    if weights is not None:
        options['face_weights'] = weights
    if options['format'] == 'vmd':
        options['vmd_placement'] = job.get('vmd_placement', 'original')
        options['vmd_root_bone'] = job.get('vmd_root_bone', 'root')
        options['vmd_foot_ik'] = job.get('vmd_foot_ik', False)
    transform = take.get('transform')
    receipt_path = folder / 'receipt.json'
    if 'flow_soma' not in take and take.get('source') and receipt_path.is_file():
        from ..export_options import align_auto_floor, recorded_auto_floor
        from ..result_artifacts import file_stat

        receipt = json.loads(receipt_path.read_text(encoding='utf-8'))
        kind = receipt.get('result')
        source = Path(take['source'])
        from ..scene_floor import scene_root
        root = scene_root(source)
        if root is not None:
            from ..camera_alignment import SCENE_FILENAME, read_scene
            if (root / SCENE_FILENAME).is_file():
                from ..motion_tools import result_is_current
                if kind and not result_is_current(source, kind):
                    raise ValueError('Scene motion changed. Retarget the character again before exporting.')
                if read_scene(root) is not None:
                    from ..scene_export import context
                    transform = context(root, source)['transform']
        correction_report = source / f'{kind}_correction.json'
        expected = receipt.get('source_stats', {}).get(str(correction_report))
        if correction_report.is_file():
            if expected is not None and file_stat(correction_report) != expected:
                raise ValueError('Motion Correction changed. Retarget the character again before exporting.')
            if root is not None and not receipt.get('shared_camera_contacts'):
                correction = json.loads(correction_report.read_text(encoding='utf-8'))
                if (correction.get('shared_floor') or {}).get('camera_aligned'):
                    raise ValueError('This character uses an outdated adjusted floor. Retarget it again before exporting.')
            if expected is not None:
                aligned = align_auto_floor(transform, recorded_auto_floor(source, kind))
                if aligned is not transform:
                    transform = aligned.tolist()
    invoke('export',out,folder,target,json.dumps(transform),job['source_name'],json.dumps(options))


def remove_export_temp(path):
    try:
        path.unlink(missing_ok=True)
    except OSError as error:
        report(f'Could not remove temporary export file {path}: {error}')


def publish_face_takes(staged, targets):
    """Preserve every existing destination if publishing any take fails."""
    backups = {}
    published = []
    try:
        for target in targets:
            if target.exists() or target.is_symlink():
                backup = target.with_name(f'.rgbmocap-{uuid4().hex}.backup')
                try:
                    os.link(target, backup, follow_symlinks=False)
                except OSError:
                    try:
                        shutil.copy2(target, backup, follow_symlinks=False)
                    except OSError:
                        remove_export_temp(backup)
                        raise
                backups[target] = backup
        for pending, target in zip(staged, targets):
            pending.replace(target)
            published.append(target)
    except OSError as error:
        recovery_paths = []
        for target in reversed(published):
            backup = backups.pop(target, None)
            try:
                if backup is None:
                    target.unlink()
                else:
                    backup.replace(target)
            except OSError:
                recovery_paths.append(str(backup if backup is not None else target))
        if recovery_paths:
            raise RuntimeError(f'Could not roll back the character export. Recovery files: {", ".join(recovery_paths)}') from error
        raise
    finally:
        for backup in backups.values():
            remove_export_temp(backup)


def export_takes(job, out):
    takes, files = job['takes'], job['files']
    baked_format = BAKED_FACE_FORMATS.get(job.get('face_format')) if job.get('export_face') else None
    if baked_format is None:
        for i, (take, target) in enumerate(zip(takes, files), 1):
            report(f'Exporting character take {i}/{len(takes)}')
            export_take(job, out, take, target)
        return

    if baked_format == 'vmd' and job.get('format') != 'vmd':
        raise ValueError('PMX facial morphs require VMD export.')
    if baked_format == 'fbx' and (job.get('format', 'fbx') != 'fbx' or not job.get('include_mesh', True)):
        raise ValueError('Character shape keys require FBX export with the mesh included.')
    targets = [Path(io_path(file)) for file in files]
    if len(takes) != len(targets) or len(set(targets)) != len(targets):
        raise ValueError('Character export requires a distinct output file for each take.')
    weights = [
        face_weights(take, out / f'face-{i}.npz', job.get('smooth_face', False))
        for i, take in enumerate(takes)
    ]
    staged = [target.with_name(f'.rgbmocap-{uuid4().hex}.{baked_format}') for target in targets]
    try:
        for i, (take, pending, face) in enumerate(zip(takes, staged, weights), 1):
            report(f'Exporting character take {i}/{len(takes)}')
            export_take(job, out, take, pending, face)
        publish_face_takes(staged, targets)
    finally:
        for pending in staged:
            remove_export_temp(pending)


def main(args):
    # Packaged workers run with -I, which ignores PYTHONIOENCODING/PYTHONUTF8.
    # QProcess decodes these pipes as UTF-8, regardless of the Windows locale.
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, 'reconfigure'):
            stream.reconfigure(encoding='utf-8', errors='backslashreplace')
    request=Path(args[args.index('--request')+1]);job=json.loads(request.read_text(encoding='utf8'))
    out=Path(job['output']);out.mkdir(parents=True,exist_ok=False);start=time.perf_counter()
    if job['mode']=='adopt':
        rows=[]
        for c in job['characters']:
            report('Saving imported character '+c['name'])
            shutil.copytree(Path(job['source'])/c['asset'],out/c['id']/'asset')
            rows.append(dict(c,asset=job['prefix']+'/'+c['id']+'/asset'))
        result=dict(characters=rows)
    elif job['mode']=='import':
        invoke('import',out,job['file'])
        result=json.loads((out/'import.json').read_text(encoding='utf8'))
    elif job['mode']=='export':
        export_takes(job, out)
        if job.get('export_face') and job.get('face_format') not in BAKED_FACE_FORMATS:
            from ..face_export import publish
            rows=[(dict(project=take['source'],target=target,rig_name=job['source_name'],
                        face_format=job.get('face_format','txt'),smooth_face=job.get('smooth_face',False)),None,False)
                  for take,target in zip(job['takes'],job['files']) if take.get('source')]
            publish(rows,lambda _event,message:report(message))
        result=dict(files=job['files'])
    else:
        from .source import prepare,stamp
        from mocap import gemx_result
        asset=Path(job['asset']);kind=json.loads((asset/'import.json').read_text(encoding='utf-8'))['kind'];takes=[]
        for i,take in enumerate(job['takes']):
            folder=out/f'take-{i}';folder.mkdir()
            report(f'Take {i+1}/{len(job["takes"])}: preparing selected source')
            for name in [f'{kind}-rest.blend',f'{kind}-rig.json',f'{kind}-canonical.npz',f'{kind}-contact-geometry.npz','import.json']:
                shutil.copy2(asset/name,folder/name)
            project=Path(take['project'])
            native = 'flow_soma' in take
            face = preview_face_weights(project, folder) if job.get('preview_face') else ()
            if native:
                from ..flow_soma.character import resolve_take
                ref = take['flow_soma']
                folder_source, pair, files = resolve_take(project, job['result'], ref)
                receipt = dict(frames=pair['frames'], fps=pair['fps'], source_stats=stamp(files))
                diagnostic = dict(source='FlowHMR SOMA-X', flow_soma=ref)
                report('Baking FlowHMR SOMA-X ' + ref['variant'])
                invoke('bake_flow_soma', folder, kind, folder_source, pair['fps'], *face)
                resolve_take(project, job['result'], ref)
            elif gemx_result.is_project(project):
                from mocap.motion_tools import result_is_current
                from mocap.gemx_correct import selected
                if not result_is_current(project, job['result']):
                    raise ValueError('The selected native SOMA result is unavailable.')
                state=gemx_result.manifest(project)
                files=('project.json',gemx_result.RECEIPT,*gemx_result.FILES)
                folder_source = project if job['result']=='initial' else selected(project)[0]
                files = [project/name for name in files]
                if folder_source != project:
                    from mocap.gemx_correct import RECORD
                    files += [project/RECORD, folder_source/gemx_result.POSE, folder_source/gemx_result.MESH]
                receipt=dict(frames=state['frames'],fps=state['fps'],source_stats=stamp(files))
                diagnostic=dict(source='SOMA Native77',method='rest-relative')
                report(f'Take {i+1}/{len(job["takes"])}: baking native SOMA motion')
                invoke('bake_soma',folder,kind,project,folder_source,*face)
            else:
                from .pipeline import run
                receipt=prepare(project,job['result'],folder)
                report(f'Take {i+1}/{len(job["takes"])}: solving contact retargeting')
                diagnostic=run(folder,kind)
                report(f'Take {i+1}/{len(job["takes"])}: baking body bones')
                invoke('bake',folder,kind,*face)
            if face:
                remove_export_temp(Path(io_path(face[0])))
            if stamp(map(Path,receipt['source_stats']))!=receipt['source_stats']:
                raise RuntimeError('Source changed during retargeting. Apply your changes and retarget again.')
            atomic_json(folder/'receipt.json',dict(receipt,diagnostic=diagnostic))
            takes.append(dict(folder=f'take-{i}',start=take['start'],frames=receipt['frames'],fps=receipt['fps'],transform=take.get('transform'),source=take['project']))
            if native:
                takes[-1]['flow_soma'] = ref
        result=dict(takes=takes,source_name=job['source_name'],result=job['result'])
    result['seconds']=time.perf_counter()-start
    atomic_json(out/'complete.json',result)
    report('Complete')

if __name__=='__main__':main(sys.argv[1:])
