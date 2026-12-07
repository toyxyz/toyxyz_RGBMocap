"""One project, independent model result directories, and small UI metadata."""
from pathlib import Path
import json
import os
from .storage import atomic_json
from .motion_tools import require_offline_tool as require_supported_tool, require_supported_project
from .motion_fps import DEFAULT, ORIGINAL, saved_mode

VERSION = 2


def read(root):
    value=json.loads((Path(root)/'project.json').read_text(encoding='utf-8'))
    if value.get('workspace_version')!=VERSION:
        raise ValueError('This is not a model-folder project. Create a new project from the video.')
    require_supported_tool(value['active_model'])
    for model in value.get('models',{}):require_supported_tool(model)
    return value


def is_workspace(project):
    try:
        return json.loads((Path(project)/'project.json').read_text(encoding='utf-8')).get('workspace_version')==VERSION
    except (OSError,ValueError):return False


def root_for(project,state=None):
    project=Path(project).resolve()
    state=state if state is not None else json.loads((project/'project.json').read_text(encoding='utf-8'))
    if state.get('workspace_version')==VERSION:
        read(project)
        return project
    relative=state.get('workspace_root')
    if relative is None:return None
    root=(project/relative).resolve()
    if root==project or not project.is_relative_to(root):raise ValueError('Invalid workspace location')
    read(root)
    return root


def child(root,relative,model=None):
    root=Path(root).resolve();path=(root/relative).resolve()
    boundary=root/model if model else root
    if path==root or not path.is_relative_to(boundary):raise ValueError('Invalid model project location')
    return path


def model_project(root,model,state=None,*,fps_mode=None):
    require_supported_tool(model)
    state=state if state is not None else read(root)
    entry=state.get('models',{}).get(model,{})
    mode=saved_mode(entry) if fps_mode is None else fps_mode
    relative=entry.get('original_active',f'{model}/original') if mode==ORIGINAL else entry.get('active',model)
    path=child(root,relative,model)
    if (path/'project.json').is_file() and require_supported_project(path).key!=model:
        raise ValueError('Saved model identity does not match its folder. Its files were preserved.')
    return path


def range_key(start,end,*,rate=None,frames=None,source_hash=None):
    import hashlib
    if rate is not None:
        return hashlib.sha256(f'{frames[0]}|{frames[1]}|{rate}|{source_hash}|original-v1'.encode()).hexdigest()[:14]
    return hashlib.sha256(f'{start:.6f}|{end:.6f}|working-v1'.encode()).hexdigest()[:14]


def matching_timing_project(root,model,mode,trim):
    base=Path(root)/model
    missing=base/('original' if mode==ORIGINAL else 'clips')
    paths=sorted(missing.glob('*/project.json'))
    if mode==DEFAULT:
        paths=[base/'project.json',*paths]
    if model=='prompthmr':
        paths=sorted((base/'results').glob('*/project.json'),key=lambda path:path.stat().st_mtime_ns,reverse=True)
    for path in paths:
        try:
            state=json.loads(path.read_text(encoding='utf-8'))
        except (OSError, ValueError):
            continue
        if saved_mode(state)==mode and max(abs(state['start']-trim[0]),abs(state['end']-trim[1]))<=0.5/state['fps']+1e-6:
            from .people_store import load_people, safe_child
            if (path.parent/'prompthmr_pending.json').exists():
                continue
            try:
                group=load_people(path.parent)
            except (OSError, ValueError):
                continue
            if group:
                people=group['people']
                person=next((row for row in people if row['id']==group.get('active')),None)
                if person and person.get('takes'):
                    return safe_child(path.parent,person['takes'][0]['project'])
            return path.parent
    return missing


def create(root,source,info,model):
    require_supported_tool(model)
    root=Path(root).resolve()
    if (root/'project.json').exists():
        read(root)
        return root
    root.mkdir(parents=True,exist_ok=True)
    atomic_json(root/'project.json',dict(workspace_version=VERSION,name=root.name,
        source=info,media=None,time_offset=0.,active_model=model,models={},view={},origins=[]))
    return root


def set_active(root,model,project=None,view=None,*,fps_mode=None,settings=None):
    state=read(root);require_supported_tool(model)
    state['active_model']=model
    entry=state.setdefault('models',{}).setdefault(model,{})
    if project is not None:
        project=Path(project).resolve()
        child(root,project.relative_to(Path(root).resolve()),model)
        mode=saved_mode(json.loads((project/'project.json').read_text(encoding='utf-8')))
        relative=project.relative_to(Path(root).resolve()).as_posix()
        entry['original_active' if mode==ORIGINAL else 'active']=relative
        state['reference']=relative
        fps_mode=mode
    if fps_mode == ORIGINAL:
        entry['fps_mode']=ORIGINAL
    elif fps_mode == DEFAULT:
        entry.pop('fps_mode',None)
    if view is not None:
        entry['view']=view
        state['view']=view
    if settings is not None:
        previous=entry.get('settings')
        entry['settings']={**(previous if isinstance(previous,dict) else {}),**settings}
    atomic_json(Path(root)/'project.json',state)
    return state


def media_path(root,state=None):
    root=Path(root).resolve();state=state if state is not None else read(root)
    return child(root,state['media']) if state.get('media') else Path(state['source']['path'])


def inherit(parent,target,state):
    root=root_for(parent,state)
    if root is not None:state['workspace_root']=os.path.relpath(root,target)
    return state
