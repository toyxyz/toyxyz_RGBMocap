"""Sparse contact timing records. Frames are zero-based, end-exclusive."""
import json
import math
from pathlib import Path

from .option_tracks import OPTION_TRACKS

BASES=('initial','refined','footmr_initial','footmr_refined')
BASES=(*BASES,*('handflow_'+name for name in BASES))
FOOT_COLORS=('#56b6a7','#c78f5f')
BODY_COLORS=('#ff625f','#bf2528')
BODY_TRACKS=(
    ('knee',0,'L knee'),('knee',1,'R knee'),
    ('shin',0,'L shin'),('shin',1,'R shin'),
    ('thigh',0,'L thigh / seat'),('thigh',1,'R thigh / seat'),
    ('elbow',0,'L elbow'),('elbow',1,'R elbow'),
    ('shoulder',0,'L shoulder'),('shoulder',1,'R shoulder'),
    ('hip',0,'Pelvis'),('head',0,'Head'),
)
BODY_KEYS={f'{kind}_{side}':(kind,side) for kind,side,_ in BODY_TRACKS}
# Correction options limited to frame ranges (option_tracks.py, the timeline's Options group). Saved in the edit
# file's 'options' and read with the body tracks; a missing track means the whole clip.
TRACK_KEYS=(*BODY_KEYS,*(track.key for track in OPTION_TRACKS))


def normalize_track(track, frames=None, *, join_adjacent=False):
    result=[]
    for start,end in sorted(track):
        if not isinstance(start,int) or not isinstance(end,int) or not 0<=start<end or (frames is not None and end>frames):
            raise ValueError('Contact intervals must be within the motion frame range')
        if result and (start<result[-1][1] or (join_adjacent and start==result[-1][1])):
            result[-1]=(result[-1][0],max(end,result[-1][1]))
        else:
            result.append((start,end))
    return result


def normalize_ranges(ranges, frames):
    if len(ranges) not in (2,4):raise ValueError('Expected two foot or four foot/hand tracks')
    return [None if track is None else normalize_track(track,frames) for track in ranges]


def apply_timing_overrides(active, ranges):
    manual=[False]*active.shape[1]
    if ranges is not None:
        for column,track in enumerate(normalize_ranges(ranges,len(active))[:active.shape[1]]):
            if track is None:continue
            manual[column]=True
            active[:,column]=False
            for start,end in track:
                active[start:end,column]=True
    return manual


def timing_pair(ranges, first):
    """Return None when neither side has a manual override."""
    pair=ranges[first:first+2] if ranges is not None else []
    return pair if any(track is not None for track in pair) else None


def body_overrides(body):
    return {BODY_KEYS[key]:track for key,track in body.items() if key in BODY_KEYS}


def range_mask(ranges, frames):
    """[frames] booleans, True on the frames inside the [start, end) intervals of an option track."""
    import numpy as np
    inside=np.zeros(frames,bool)
    for start,end in normalize_track(ranges,frames):inside[start:end]=True
    return inside


def timeline_timing(report, frames, generated, automatic, edited, body, revision, applied_revision):
    body_report=report.get('body_contacts',{})
    detected={key:[] for key in BODY_KEYS}
    for segment in body_report.get('segments',[]):
        if not isinstance(segment,dict):continue
        key=f"{segment.get('kind')}_{segment.get('side')}"
        start,end=segment.get('start'),segment.get('end')
        if key in detected and type(start) is int and type(end) is int and 0<=start<end<=frames:
            detected[key].append((start,end))
    auto_body=body_report.get('automatic_ranges',detected)
    generated=generated+[normalize_track(detected[key],frames,join_adjacent=True) for key in BODY_KEYS]
    automatic=automatic+[normalize_track(auto_body.get(key,[]),frames,join_adjacent=True) for key in BODY_KEYS]
    for tracks in (generated,automatic):tracks.extend([(0,frames)] for _ in OPTION_TRACKS)  # option tracks: whole clip
    overrides=(list(edited or [])+[None]*4)[:4]+[body.get(key) for key in TRACK_KEYS]
    baseline=automatic if revision!=applied_revision else generated
    return dict(ranges=[auto if manual is None else manual for auto,manual in zip(baseline,overrides)],
                automatic=automatic,overrides=overrides,manual=any(track is not None for track in overrides))


def segment_ranges(segments):
    return [[(int(s['start']),int(s['end'])) for s in segments if s['foot']==foot] for foot in range(2)]


def state_path(project, base):
    if base not in BASES:raise ValueError('Unknown foot-lock base')
    return Path(project)/f'footlock_{base}_state.json'


def contact_state(project, base):
    path=state_path(project,base)
    return json.loads(path.read_text(encoding='utf-8')) if path.exists() else {}


def contact_revision(project, base):
    return contact_state(project,base).get('revision')


def read_contact_edits(project, base, context):
    state=contact_state(project,base)
    if not state.get('manual'):return None,{},state.get('revision'),''
    if any(state.get(key)!=context.get(key) for key in ('frames','fps','sources')):
        return None,{},state.get('revision'),'Saved contact timing edits belong to older motion; automatic contacts are used. Review the tracks.'
    filename=state.get('file')
    if filename not in (f'footlock_{base}_edit0.json',f'footlock_{base}_edit1.json'):
        raise ValueError('Invalid foot-lock edit file')
    data=json.loads((Path(project)/filename).read_text(encoding='utf-8'))
    if data.get('revision')!=state['revision']:raise ValueError('Incomplete foot-lock save; edit the tracks again')
    ranges=data.get('ranges')
    if ranges is not None:ranges=normalize_ranges(ranges,context['frames'])
    body=normalize_body({**data.get('body',{}),**data.get('options',{})},context['frames'])
    return ranges,body,state['revision'],''


def read_edit(project, base, context):
    ranges,_,revision,warning=read_contact_edits(project,base,context)
    return ranges,revision,warning


def normalize_body(body, frames):
    if not isinstance(body,dict) or set(body)-set(TRACK_KEYS):
        raise ValueError('Unknown body contact track')
    return {key:normalize_track(track,frames) for key,track in body.items()}


def save_edit(project, base, ranges, context, *, body=None):
    """Two bounded payload slots plus an atomic small commit record."""
    import uuid
    from .storage import atomic_json
    frames=int(context['frames']);fps=float(context['fps'])
    if frames<1 or not math.isfinite(fps) or fps<=0:raise ValueError('Invalid foot-lock time base')
    previous=contact_state(project,base)
    revision=uuid.uuid4().hex
    ranges=normalize_ranges(ranges,frames) if ranges is not None else None
    if ranges is not None and all(track is None for track in ranges):ranges=None
    body=normalize_body(body or {},frames)
    state={**context,'revision':revision,'manual':ranges is not None or bool(body)}
    if state['manual']:
        filename=f'footlock_{base}_edit{0 if previous.get("file","").endswith("edit1.json") else 1}.json'
        payload={'revision':revision,'ranges':ranges,'body':{key:track for key,track in body.items() if key in BODY_KEYS}}
        options={key:track for key,track in body.items() if key not in BODY_KEYS}
        if options:payload['options']=options  # older versions read only 'body', ignore this and use the whole clip
        atomic_json(Path(project)/filename,payload)
        state['file']=filename
    atomic_json(state_path(project,base),state)
    return state


def contact_levels(track,frame):
    """Sparse per-stance heights; None means the legacy common floor."""
    import bisect
    if not track or track.get('mode','flat')!='multi_level':return None
    heights=[]
    for foot in (0,1):
        rows=track['levels'][foot];slot=bisect.bisect_right(track['level_starts'][foot],frame)-1
        heights.append(rows[slot][2] if slot>=0 and frame<rows[slot][1] else float('nan'))
    return heights

