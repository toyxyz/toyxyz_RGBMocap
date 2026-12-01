"""Atomic, cancellable PromptHMR pipeline for one video scene."""
from pathlib import Path
import argparse,gc,hashlib,json,math,os,subprocess,sys,time,uuid
from .storage import atomic_json,sha256
from .result_artifacts import file_stat

STAGES=('prompthmr_prepare','prompthmr_track','prompthmr_pose','prompthmr_world','prompthmr_publish')


def emit(kind,**data):
    print('@@MOCAP@@'+json.dumps(dict(type=kind,**data),ensure_ascii=False),flush=True)


def options(value):
    count=value.get('people',2)
    if isinstance(count,bool) or not isinstance(count,int) or not 0<=count<=8:raise ValueError('PromptHMR People must be 0 (automatic) or 1–8.')
    interaction=value.get('interaction',True)
    if not isinstance(interaction,bool):raise ValueError('Invalid PromptHMR interaction option.')
    camera=value.get('camera','static')
    if camera not in ('static','moving','static_geocalib','moving_geocalib'):
        raise ValueError('Invalid PromptHMR camera mode.')
    camera, _, hint = camera.partition('_')
    gravity = value.get('gravity', hint or 'spec')
    if gravity not in ('spec','geocalib'):
        raise ValueError('Invalid PromptHMR gravity method.')
    fastcam=value.get('fastcam',False)
    if not isinstance(fastcam,bool):raise ValueError('Invalid PromptHMR FastCam option.')
    result=dict(people=count,interaction=interaction)
    if camera=='moving':result['camera']=camera
    if gravity=='geocalib':result['gravity']=gravity
    if fastcam:result['fastcam']=True
    return result


def request(path):
    path=Path(path)
    if path.stat().st_size>2*1024**2:raise ValueError('PromptHMR request is too large.')
    job=json.loads(path.read_text(encoding='utf8'))
    if job.get('version')!=1:raise ValueError('Unsupported PromptHMR request.')
    if not all(math.isfinite(float(job[k])) for k in ('start','end')) or not 0<=job['start']<job['end']:
        raise ValueError('Invalid PromptHMR trim range.')
    source=Path(job['video']).resolve()
    if not source.is_file() or source.suffix.lower() not in ('.mp4','.mov','.avi','.mkv','.webm','.m4v'):raise ValueError('Open a supported video file first.')
    job['root']=Path(job['root']).resolve();job['video']=str(source);job['options']=options(job.get('options',{}))
    from .correction_settings import correction_options
    correction_options(job['correction'])
    if not isinstance(job.get('correction_enabled'),bool):raise ValueError('Invalid correction selection.')
    return job


def work_for(job):
    work=(job['root']/job.get('work','')).resolve()
    if not job.get('work') or not work.is_relative_to(job['root']/'prompthmr/inference'):raise ValueError('Invalid PromptHMR generation path.')
    return work


def validate_inputs(job):
    from .models import BY_KEY
    if file_stat(job['video'])!=job['identity']['input']['stat']:raise ValueError('The video changed during processing. Previous results were preserved.')
    for key,stamp in job['identity']['models'].items():
        if file_stat(BY_KEY[key].path)!=stamp:raise ValueError('A PromptHMR model changed during processing. Previous results were preserved.')
    if job['options'].get('camera')=='moving':
        from .prompthmr_camera_runtime import configuration as camera_configuration
        cfg=camera_configuration()
        if {k:cfg[k] for k in ('support_id','base_id','compute_capability','files')}!=job['identity'].get('camera_runtime'):
            raise ValueError('PromptHMR camera support changed during processing. Previous motion was preserved.')
    if job['options'].get('gravity')=='geocalib':
        from .prompthmr_gravity import identity
        if job['identity'].get('gravity_runtime')!=identity():
            raise ValueError('GeoCalib support changed during processing. Previous motion was preserved.')
    if job['options'].get('fastcam'):
        from . import prompthmr_fastcam as fastcam
        if job['identity'].get('fastcam')!=dict(revision=fastcam.REVISION,adapter=sha256(Path(fastcam.__file__))):
            raise ValueError('FastCam support changed during processing. Previous motion was preserved.')


def prepare(path,job):
    from .prompthmr_cache import inference_code_hash, default_video_code_hash, rife_video_code_hash, reuse_pose
    from .rife_video import RECIPE, recipe, convert
    from .prompthmr_runtime import configuration
    from .prompthmr_models import required_keys
    from .models import BY_KEY,ready
    from .video import probe,executable,original_timing,original_frames,write_original_clip,trim_video_filter
    from .motion_fps import ORIGINAL,rate_fields,saved_mode
    from .project_workspace import create,read
    from .paths import ROOT
    cfg=configuration()
    keys = required_keys(job['options'])
    absent = [BY_KEY[key].name for key in keys if not ready(BY_KEY[key])]
    if absent:raise ValueError('Prepare these models in Model Manager: '+', '.join(absent))
    source=Path(job['video'])
    info=probe(source)
    offset=float(read(job['root']).get('time_offset',0)) if (job['root']/'project.json').is_file() else 0.
    local_start,local_end=job['start']-offset,job['end']-offset
    native=saved_mode(job)==ORIGINAL
    if native:
        rate, frames = original_timing(source,'prompthmr')
        first,last=original_frames(rate,frames,local_start,local_end)
        job.update(start=offset+float(first/rate),end=offset+float(last/rate),**rate_fields(rate))
        n=last-first
        if n>1800:
            raise ValueError('PromptHMR supports up to 1,800 frames per trim at the selected frame rate.')
    else:
        n=round((job['end']-job['start'])*30)
        if not 0<=local_start<local_end<=info['duration']+1e-3 or not 4<=n<=1800:
            raise ValueError('Use a trim of 4–1,800 frames (at 30 fps) within the source video. No frames were dropped.')
    interpolation = recipe(job.get('interpolation') == RECIPE, info['fps']) if not native else ''
    job['interpolation'] = interpolation
    identity=dict(version=1,input=dict(path=job['video'],stat=file_stat(job['video'])),start=job['start'],frames=n,
        options={key:value for key,value in job['options'].items() if key!='fastcam'},
        models={k:file_stat(BY_KEY[k].path) for k in keys},runtime=cfg['managed_id'],engine=cfg['engine_files'],
        code={name:inference_code_hash(ROOT/'mocap'/name) for name in ('prompthmr_pipeline.py','image_io.py')})
    if interpolation:
        identity['interpolation'] = interpolation
        identity['code']['prompthmr_pipeline.py'] = rife_video_code_hash(ROOT/'mocap/prompthmr_pipeline.py')
    if job['options'].get('camera')=='moving':
        from .prompthmr_camera_runtime import configuration as camera_configuration
        camera_cfg=camera_configuration(verify=True)
        identity['camera_runtime']={k:camera_cfg[k] for k in ('support_id','base_id','compute_capability','files')}
        identity['code'].update({name:sha256(ROOT/'mocap'/name) for name in ('prompthmr_camera.py','prompthmr_camera_runtime.py')})
        pipeline = ROOT/'mocap/prompthmr_pipeline.py'
        identity['code']['prompthmr_pipeline.py'] = rife_video_code_hash(pipeline) if interpolation else default_video_code_hash(pipeline)
    if native:
        identity.update(rate_fields(rate), source_frames=[first,last])
        identity['code'].update({name:sha256(ROOT/'mocap'/name) for name in
                                 ('motion_fps.py','video.py','prompthmr_pipeline.py')})
    pose_key=hashlib.sha256(json.dumps(identity,sort_keys=True).encode()).hexdigest()[:24]
    token=pose_key
    if job['options'].get('gravity')=='geocalib':
        from .prompthmr_gravity import identity as gravity_identity
        identity['gravity_runtime'] = gravity_identity()
        token += '-geo-' + hashlib.sha256(json.dumps(identity['gravity_runtime'],sort_keys=True).encode()).hexdigest()[:12]
    if job['options'].get('fastcam'):
        from . import prompthmr_fastcam as fastcam
        from .prompthmr_fastcam_install import source_folder
        folder=source_folder()
        fastcam.source_files(folder)
        job['fastcam_source']=str(folder)
        identity['options']=job['options']
        identity['fastcam']=dict(revision=fastcam.REVISION,adapter=sha256(Path(fastcam.__file__)))
        token+= '-fastcam-'+hashlib.sha256(json.dumps(identity['fastcam'],sort_keys=True).encode()).hexdigest()[:12]
    work=job['root']/'prompthmr/inference'/token;cached=False
    try:
        receipt=json.loads((work/'complete.json').read_text(encoding='utf8'))
        cached=receipt['identity']==identity and all(file_stat(work/k)==v for k,v in receipt['outputs'].items())
    except (OSError,ValueError,KeyError,TypeError):pass
    if work.exists() and not cached:work=work.with_name(token+'-'+uuid.uuid4().hex[:12])
    create(job['root'],Path(job['video']),info,'prompthmr')
    work.mkdir(parents=True,exist_ok=True)
    job.update(work=work.relative_to(job['root']).as_posix(),frames=n,identity=identity,cached=cached,source=info,
               pose_key=pose_key,pose_cached=not cached and reuse_pose(work,pose_key))
    atomic_json(path,{**job,'root':str(job['root'])})
    if cached:
        emit('progress',current=1,total=1,message='Reusing verified PromptHMR inference.');return
    atomic_json(work/'pending.json',identity)
    if job['pose_cached']:
        emit('progress',current=1,total=1,message='Reusing verified PromptHMR tracking, pose and camera.')
        return
    vf=trim_video_filter(local_start,local_end,'fps=30,scale=trunc(iw/2)*2:trunc(ih/2)*2')
    if native:
        write_original_clip(source, work/'input.mp4', rate, first, last)
    elif interpolation:
        convert(Path(job['video']), work/'input.mp4', local_start, n, emit=emit)
    else:
        subprocess.run([executable('ffmpeg'),'-v','error','-i',job['video'],'-an','-vf',vf,'-frames:v',str(n),'-fps_mode','cfr',
            '-c:v','libx264','-preset','fast','-crf','18','-pix_fmt','yuv420p','-threads','2',str(work/'input.mp4')],check=True,creationflags=0x08000000)
    result=probe(work/'input.mp4')
    if result['frames']!=n or abs(result['fps']-(float(rate) if native else 30))>.001:
        raise ValueError('Working video frame count does not match the selected trim.')
    atomic_json(work/'media.json',result)


def link_assets(engine,links=None):
    from .models import BY_KEY,ready
    from .prompthmr_models import LINKS
    import shutil
    for key,name in (LINKS if links is None else links).items():
        model=BY_KEY[key]
        if not ready(model):raise ValueError('Missing or unverified model: '+model.name)
        p=engine/name;p.parent.mkdir(parents=True,exist_ok=True)
        if p.is_file() and p.samefile(model.path):continue
        if p.exists():p.unlink()
        try:os.link(model.path,p)
        except OSError:
            # An alternate model drive may disallow hard links. Explicit local
            # model copies are bounded to this profile, never automatic downloads.
            print('PromptHMR: cross-drive model copy required for '+model.path.name,flush=True)
            shutil.copy2(model.path,p)


def save_result(value,target):
    import joblib
    tmp=target.with_name(target.name+'.'+uuid.uuid4().hex+'.tmp')
    try:joblib.dump(value,tmp,compress=0);os.replace(tmp,target)
    finally:tmp.unlink(missing_ok=True)


def numpyify(value):
    import torch
    if isinstance(value,dict):return {k:numpyify(v) for k,v in value.items()}
    if isinstance(value,torch.Tensor):return value.detach().cpu().numpy()
    return value


def inference(stage,job,engine):
    import torch,joblib,numpy as np
    from .compute_policy import gpu_memory_fraction
    from .memory_mode import announce,requested_mode
    from .progress_events import tqdm_events
    work=work_for(job)
    use_geocalib = job['options'].get('gravity')=='geocalib'
    if use_geocalib:
        from .prompthmr_models import CAMCALIB_KEY, LINKS
        link_assets(engine, {key:name for key,name in LINKS.items() if key!=CAMCALIB_KEY})
    else:
        link_assets(engine)
    torch.set_num_threads(4);torch.manual_seed(0)
    free,total=torch.cuda.mem_get_info();torch.cuda.set_per_process_memory_fraction(gpu_memory_fraction(free,total))
    announce(stage,requested_mode(),'PromptHMR keeps the validated one-image batch and full temporal context in both modes. Additional block offloading is not implemented; Resource Safety controls the RAM/VRAM stop limits.',emit)
    os.chdir(engine);sys.path.insert(0,str(engine))
    from .prompthmr_cache import configure_downloads
    configure_downloads(work)
    os.environ.update(MPLCONFIGDIR=str(work/'mpl-cache'),YOLO_CONFIG_DIR=str(work/'yolo-cache'))
    from pipeline import Pipeline
    pipe=Pipeline(static_cam=job['options'].get('camera')!='moving');pipe.cfg.num_max_people=job['options']['people'] or 8
    pipe.images,pipe.seq_folder=pipe.load_frames(str(work/'input.mp4'),str(work/'frames'))
    if len(pipe.images)!=job['frames']:raise ValueError('PromptHMR decoded a different frame count.')
    from .motion_fps import ORIGINAL, saved_mode
    if saved_mode(job)==ORIGINAL:
        fps=job['fps_num']/job['fps_den']
        if abs(pipe.fps-fps)>.001:
            raise ValueError('PromptHMR changed the original video frame rate.')
        pipe.cfg.fps=fps
    pipe.cfg.seq_folder=pipe.seq_folder
    pipe.results=dict(camera={},people={},timings={},masks=None,has_tracks=False,has_hps_cam=False,has_hps_world=False,has_slam=False,has_2d_kpts=False,has_post_opt=False)
    previous={'prompthmr_pose':'tracking.pkl','prompthmr_world':'camera-motion.pkl'}
    if stage in previous:pipe.results=joblib.load(work/previous[stage])
    with tqdm_events(emit):
        if stage=='prompthmr_track':
            pipe.run_detect_track()
            if not pipe.results['people']:raise ValueError('No people were found. Use a trim with the intended people visible near the beginning.')
            save_result(pipe.results,work/'tracking.pkl')
        elif stage=='prompthmr_pose':
            if not use_geocalib:
                from pipeline.spec import run_cam_calib
                emit('progress',current=0,total=0,message='Estimate camera intrinsics and gravity')
                pipe.results['spec_calib']=run_cam_calib(pipe.images,out_folder=str(work/'spec'),save_res=True,stride=max(1,len(pipe.images)//30),method='spec',first_frame_idx=0)
            if job['options'].get('camera')=='moving':
                from .prompthmr_camera import estimate
                estimate(pipe,emit)
            else:pipe.camera_motion_estimation()
            pipe.estimate_2d_keypoints()
            from pipeline.phmr_vid import PromptHMRVideoDataset
            original=PromptHMRVideoDataset.__getitem__
            def item(dataset,index):
                batch=original(dataset,index);batch['interaction']=job['options']['interaction'];return batch
            PromptHMRVideoDataset.__getitem__=item
            emit('progress',current=0,total=0,message='PromptHMR image and full-context video motion')
            try:pipe.hps_estimation()
            finally:PromptHMRVideoDataset.__getitem__=original
            save_result(numpyify(pipe.results),work/'camera-motion.pkl')
            if job.get('pose_key'):
                from .prompthmr_cache import write_pose_receipt
                validate_inputs(job)
                write_pose_receipt(work,job['pose_key'])
        elif stage=='prompthmr_world':
            if use_geocalib:
                from .prompthmr_gravity import infer
                infer(pipe,work,emit)
            use_fastcam=job['options'].get('fastcam',False)
            label='FastCam' if use_fastcam else 'native'
            emit('progress',current=0,total=0,message=f'Shared world placement and {label} post-optimization')
            pipe.world_hps_estimation();pipe.results=numpyify(pipe.results);save_result(pipe.results,work/'world-before-postopt.pkl')
            if use_fastcam:
                from .prompthmr_fastcam import optimize
                optimize(pipe.results,pipe.images,pipe.smplx,job['fastcam_source'])
                print('PromptHMR FastCam: '+json.dumps(pipe.results['fastcam']),flush=True)
            else:
                pipe.post_optimization()
            result=numpyify(pipe.results)
            # Masks/features are upstream intermediates, not UI playback data.
            for person in result['people'].values():
                for key in ('masks','prhmr_img_feats'):person.pop(key,None)
            save_result(result,work/'results.pkl')
            validate_inputs(job)
            atomic_json(work/'complete.json',dict(identity=job['identity'],outputs={name:file_stat(work/name) for name in ('results.pkl','input.mp4','media.json')}))
            (work/'pending.json').unlink(missing_ok=True)
        else:raise ValueError('Unknown PromptHMR inference stage.')
    del pipe;gc.collect();torch.cuda.empty_cache()


def _run(argv=None,engine=None):
    parser=argparse.ArgumentParser();parser.add_argument('stage',choices=STAGES);parser.add_argument('--request',type=Path,required=True)
    args=parser.parse_args(argv);started=time.monotonic();job=request(args.request)
    if args.stage=='prompthmr_prepare':prepare(args.request,job)
    else:
        validate_inputs(job)
        if args.stage=='prompthmr_publish':
            from .prompthmr_publish import publish
            publish(job,emit)
        elif job.get('pose_cached'):
            from .prompthmr_cache import verified_pose
            if not verified_pose(work_for(job),job['pose_key']):
                raise ValueError('Cached PromptHMR pose changed during processing. Previous motion was preserved.')
            if args.stage=='prompthmr_world':inference(args.stage,job,engine)
            else:emit('progress',current=1,total=1,message='Verified shared PromptHMR pose cache')
        elif not job.get('cached'):inference(args.stage,job,engine)
        else:emit('progress',current=1,total=1,message='Verified PromptHMR inference cache')
    emit('complete',stage=args.stage,cached=job.get('cached',False),elapsed=time.monotonic()-started)
    return 0


def main(argv=None,engine=None):
    try:
        from .image_io import unicode_image_paths
        with unicode_image_paths():
            return _run(argv,engine)
    except Exception as error:
        import traceback
        traceback.print_exc()
        message=str(error)
        if isinstance(error,MemoryError) or 'out of memory' in message.lower():
            message='PromptHMR ran out of memory and stopped. Shorten the trim, reduce People or close other GPU applications. Both resource modes retain one-image batches; additional PromptHMR offloading is not implemented.'
        emit('failed',message=message)
        return 1
